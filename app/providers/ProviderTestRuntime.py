"""Runtime provider della validazione Python -> Go, indipendente dal task ID.

Supporta i servizi AWS/S3 e DynamoDB con i wrapper originali SeBS.
Le altre categorie non sono implicitamente dichiarate supportate.
Nessun sorgente originale e' modificato.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import uuid
from pathlib import Path

from app.providers.ProviderEnvironment import ProviderEnvironment
from app.providers.ProviderGoSdk import ProviderGoSdk
from app.providers.ProviderStateSetup import ProviderStateSetup
from app.providers.ProviderNativeRuntime import ProviderNativeRuntime
from app.providers.ProviderRuntimeProfile import ProviderTestError
from app.providers.ProviderHttpFixture import (ProviderHttpFixture, fixture_metadata,
                                                  verified_fixture)
from app.validation.HumanevalCases import UnsupportedTestFormat
from app.validation.SeBSCases import SeBSCaseExtractor
from app.validation.ProviderPythonReference import ProviderPythonReferenceRunner
from app.validation.PythonReference import ReferenceRunResult
from app.validation.OutputComparator import ComparisonResult, OutputComparator


class ProviderAwareComparator(OutputComparator):
    def __init__(self, runtime: 'ProviderTestRuntime') -> None:
        self.runtime = runtime

    def compare(self, suite, result):
        if suite.comparator == self.runtime.COMPARATOR:
            return self.runtime.validate_go(suite, result)
        return super().compare(suite, result)


class ProviderTestRuntime:
    """Contratto condiviso fra orchestratore, reference, Go e Debugger.

    L'attivazione deriva dal resolver, senza flag provider manuale.
    La sorgente non determina mai un endpoint pubblico.
    Un nuovo servizio aggiungera' un proprio adattatore per setup/reset,
    lasciando invariati orchestratore e strumenti LLM.
    """

    COMPARATOR = SeBSCaseExtractor.PROVIDER_COMPARATOR
    REFERENCE_IMAGE = "spec2faas-sebs-aws-python-reference:py311-boto3-1.44.11"

    def __init__(self, *, repository, source, provider: str = "aws",
                 fixture_path: Path | None = None, docker: str = "docker") -> None:
        self.repository = repository
        self.source = source
        self.provider = provider
        self.docker = docker
        self.fixture_path = fixture_path
        self.bucket = "spec2faas-provider-" + uuid.uuid4().hex[:24]
        if provider != "aws":
            raise UnsupportedTestFormat("provider_sdk_not_yet_implemented")
        candidate = source.candidate
        if (candidate.source_id not in SeBSCaseExtractor.SOURCE_IDS
                or candidate.language != "python" or candidate.role != "benchmark_handler_source"
                or len(source.tests) != 1):
            raise UnsupportedTestFormat("provider_original_python_suite_not_available")
        self.state_setup = ProviderStateSetup.create(repository, source, namespace=self.bucket)
        self.service = self.state_setup.service
        wrapper_module = self.state_setup.wrapper_module
        if fixture_path is not None and not self.state_setup.allows_fixture:
            raise ProviderTestError("--provider-fixture only applies to attested HTTP downloads")
        # Il routing si basa sui moduli effettivamente importati dal sorgente,
        # non sul nome 120.uploader o su un ID di funzione predefinito.
        tree = ast.parse(source.code)
        if not any(isinstance(node, ast.ImportFrom) and node.level == 1
                   and any(alias.name == wrapper_module for alias in node.names)
                   for node in ast.walk(tree)):
            raise UnsupportedTestFormat("provider_source_has_no_supported_storage_dependency")
        wrapper_path = (repository.root / "sources" / candidate.source_id /
                        f"benchmarks/wrappers/aws/python/{wrapper_module}.py").resolve()
        if not wrapper_path.is_relative_to(repository.root) or not wrapper_path.is_file():
            raise UnsupportedTestFormat("provider_original_wrapper_missing")
        self.wrapper = wrapper_path.read_bytes()
        self.wrapper_sha256 = hashlib.sha256(self.wrapper).hexdigest()
        self.go_sdk = ProviderGoSdk(docker=docker, service=self.service)
        self.profile = self.state_setup.profile
        self.native_runtime: ProviderNativeRuntime | None = None
        self._library_source: str | None = None
        self.bindings = self.state_setup.bindings
        self.persistent_s3 = False
        self.deployment_http_audit = False
        self.session: ProviderEnvironment | None = None
        self.http_proxy: ProviderHttpFixture | None = None
        self.reference_runner = ProviderPythonReferenceRunner(docker=docker, profile=self.profile)
        self.comparator = ProviderAwareComparator(self)
        self.files = {
            "function/__init__.py": b"",
            "function/function.py": self.source.code.encode("utf-8"),
            f"function/{wrapper_module}.py": self.wrapper,
            "benchmark_input.py": self.source.tests[0].content.encode("utf-8"),
            "aws_config.ini": b"[default]\ns3 =\n    addressing_style = path\n",
        }
        self.files.update(self.state_setup.files or {})
        self._image_id: str | None = None
        self.reference_image = self.REFERENCE_IMAGE + self.profile.reference_suffix
        self.extractor = SeBSCaseExtractor(generator_bindings=self.bindings)
        if self.state_setup.requires_plan:
            if self.profile.native_dependency:
                self.native_runtime = ProviderNativeRuntime(docker=docker, profile=self.profile.native_dependency)
                self.native_runtime.before_reference()
            self._image_id = self._ensure_image()
            if self.native_runtime is not None:
                self.native_runtime.after_reference(reference_tag=self.reference_image, reference_id=self._image_id)
            if self.profile.source_inspection is not None:
                self._library_source = self.profile.read_library_source(docker=self.docker, image=self._image_id)
        raw_suite = self.state_setup.prepare_suite(source=source, extractor=self.extractor,
            runner=self.reference_runner, image=self.reference_execution_image, files=self.files)
        from dataclasses import replace
        self.suite = replace(raw_suite, comparator=self.COMPARATOR)
        if len(self.suite.cases) != 1:
            raise UnsupportedTestFormat("provider_multiple_cases_not_yet_supported")
        event = self.suite.cases[0].args[0]
        metadata = fixture_metadata(source.tests[0].content, event)
        self.fixture_url = metadata[0] if metadata else None
        self.fixture_md5 = metadata[1] if metadata else None
        if metadata is None and not self.state_setup.requires_plan:
            raise UnsupportedTestFormat("provider_original_test_setup_not_supported")
        self.fixture: bytes | None = None
        self.fixture_sha256: str | None = None

    @property
    def reference_execution_image(self) -> str:
        # The library context and the actual reference must come from the same
        # immutable image, even if a local image tag is subsequently changed.
        if self.profile.immutable_reference and self._image_id is not None:
            return self._image_id
        return self.reference_image

    def go_prompt_context(self) -> str:
        contract = self.go_sdk.prompt_context(original_wrapper=self.wrapper.decode("utf-8"),
                                               **self.state_setup.prompt_options())
        assets = self.state_setup.asset_setup
        return contract + self.profile.prompt_suffix(native_runtime=self.native_runtime,
            assets=assets.assets if assets is not None else None, library_source=self._library_source)

    @property
    def go_runtime_image(self):
        return self.native_runtime.image_id if self.native_runtime is not None else None

    @property
    def go_auxiliary_files(self):
        assets = self.state_setup.asset_setup
        return assets.go_auxiliary_files if assets is not None else {}

    def native_deployment_contract(self) -> dict:
        """Snapshot of the locally attested runtime, not an archived Docker ID.

        The profile declares the required files and environment; asset setup
        has already verified the original catalogue entries. No task-specific
        branches, new downloads or changes to generated Go are needed here.
        """
        native = self.native_runtime
        profile = self.profile
        if (native is None or not profile.native_dependency
                or native.profile != profile.native_dependency
                or not isinstance(native.image_id, str)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", native.image_id)
                or not isinstance(native.binary_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", native.binary_sha256)
                or not isinstance(native.image_tag, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", native.image_tag)):
            raise ProviderTestError("Native deployment runtime not locally attested")
        files = self.go_auxiliary_files
        expected = {spec.target_path for spec in profile.auxiliary_files}
        if set(files) != expected or any(type(data) is not bytes or self.files.get("function/" + name) != data
                                         for name, data in files.items()):
            raise ProviderTestError("Native deployment auxiliary files do not match profile")
        variables = {}
        for item in profile.environment:
            key, sep, value = item.partition("=")
            if (not sep or not re.fullmatch(r"[A-Z_][A-Za-z0-9_]*", key)
                    or not re.fullmatch(r"[A-Za-z0-9_./:-]+", value) or key in variables):
                raise ProviderTestError("Invalid native deployment environment")
            variables[key] = value
        return {"profile": profile.native_dependency, "image": native.image_tag,
                "image_id": native.image_id, "environment": variables,
                "auxiliary_sha256": {name: hashlib.sha256(data).hexdigest()
                                     for name, data in sorted(files.items())},
                "provenance": json.loads(json.dumps(native.provenance()))}

    def prepare(self, source):
        if (source.candidate.candidate_id != self.source.candidate.candidate_id
                or source.candidate.source_sha256 != self.suite.source_sha256):
            raise ProviderTestError("Suite provider riferita ad altro sorgente")
        return self.suite

    def _ensure_image(self) -> str:
        checked = subprocess.run([self.docker, "image", "inspect", "--format", "{{.Id}}",
                                  self.reference_image], capture_output=True, text=True,
                                 timeout=20, check=False)
        if checked.returncode == 0:
            return checked.stdout.strip()
        dockerfile = self.profile.reference_dockerfile(self.native_runtime)
        result = subprocess.run([self.docker, "build", "--pull=false", "--tag",
                                 self.reference_image, "-"], input=dockerfile,
                                capture_output=True, text=True, timeout=self.profile.build_timeout_seconds, check=False)
        if result.returncode:
            raise ProviderTestError("Build immagine reference provider fallita: "
                                    + (result.stderr or result.stdout)[-600:])
        inspected = subprocess.run([self.docker, "image", "inspect", "--format", "{{.Id}}",
                                    self.reference_image], capture_output=True, text=True,
                                   timeout=20, check=False)
        if inspected.returncode:
            raise ProviderTestError("Immagine reference non disponibile dopo il build")
        return inspected.stdout.strip()

    def __enter__(self) -> 'ProviderTestRuntime':
        try:
            if self.fixture_url is not None:
                self.fixture = verified_fixture(self.fixture_url, self.fixture_md5,
                                                path=self.fixture_path)
                self.fixture_sha256 = hashlib.sha256(self.fixture).hexdigest()
            elif self.fixture_path is not None:
                raise ProviderTestError("Fixture fornita, ma il test non dichiara URL e checksum")
            if self._image_id is None:
                self._image_id = self._ensure_image()
            self.session = ProviderEnvironment(provider=self.provider, docker=self.docker, persistent_s3=self.persistent_s3)
            self.session.start()
            self.state_setup.attach(self.session)
            if self.fixture is not None:
                self.files["http_fixture.bin"] = self.fixture
                self.http_proxy = ProviderHttpFixture(session=self.session,
                                                       url=self.fixture_url, data=self.fixture,
                                                       docker=self.docker)
                self.http_proxy.provider_deployment_audit = self.deployment_http_audit
                self.http_proxy.start()
            return self
        except BaseException as exc:
            self.__exit__(type(exc), exc, exc.__traceback__)
            raise

    def __exit__(self, exc_type, exc, tb):
        errors = []
        try:
            if self.http_proxy:
                self.http_proxy.close()
                self.http_proxy = None
        except Exception as error:
            errors.append(error)
        try:
            if self.persistent_s3:
                self.state_setup.discard_session()
            else:
                self.state_setup.close()
        except Exception as error:
            errors.append(error)
        try:
            if self.session:
                self.session.close()
                self.session = None
        except Exception as error:
            errors.append(error)
        if errors:
            message = "Provider cleanup incomplete: " + "; ".join(str(e) for e in errors)
            if exc is not None:
                exc.add_note(message)
            else:
                raise ProviderTestError(message)

    @property
    def client(self):
        """S3 control client, exposed for infrastructure diagnostics."""
        return getattr(self.state_setup, 'client', None)

    @client.setter
    def client(self, value):
        self.state_setup.client = value

    def clear_state(self) -> None:
        self.state_setup.clear()

    def reset_inputs(self) -> None:
        self.state_setup.reset()

    def _payload(self, *, mode: str, output: dict | None = None) -> dict:
        payload = {
            "protocol": "sebs_provider_reference_v1", "mode": mode,
            "handler_module": "function.function", "entry_point": "handler",
            "storage_module": "function." + self.state_setup.wrapper_module,
            "expected_event": self.suite.cases[0].args[0],
        }
        payload.update(self.state_setup.validation_payload())
        if self.fixture is not None:
            payload.update({"fixture_file": "http_fixture.bin",
                            "fixture_sha256": self.fixture_sha256,
                            "fixture_url": self.fixture_url})
        if output is not None:
            payload["output"] = output
        return payload

    def verify(self, source, suite, *, python_environment=None) -> ReferenceRunResult:
        if source.candidate.candidate_id != self.source.candidate.candidate_id or suite != self.suite:
            raise ProviderTestError("Suite provider non coerente")
        if not self.session:
            raise ProviderTestError("Sessione provider non avviata")
        self.reset_inputs()
        answer = self.reference_runner.run(session=self.session, image=self.reference_execution_image,
                                           files=self.files, payload=self._payload(mode="reference"))
        if answer.get("storage_checked") is not True and answer.get("status") == "passed":
            raise ProviderTestError("Reference dichiarata valida senza controllo del provider")
        return ReferenceRunResult(
            candidate_id=suite.candidate_id, task_id=suite.task_id,
            source_sha256=suite.source_sha256, test_sha256=suite.test_sha256,
            status=answer["status"], total_cases=len(suite.cases),
            checked_cases=answer["checked_cases"],
            failed_case_id=None if answer["status"] == "passed" else suite.cases[0].case_id,
            error_type=answer.get("error_type"), error_message=answer.get("error_message"),
        )

    def before_go_execution(self):
        self.reset_inputs()

    def validate_output(self, output: dict) -> dict:
        """Apply the existing original oracle to an output in the live provider state.

        Does not run the handler again or reset the state. Shared with profiling.
        """
        if not self.session or not isinstance(output, dict):
            raise ProviderTestError("Sessione/output non valido per validazione provider")
        answer = self.reference_runner.run(
            session=self.session, image=self.reference_execution_image, files=self.files,
            payload=self._payload(mode="validate", output=output),
        )
        if answer["status"] == "setup_error":
            raise ProviderTestError("Errore infrastrutturale del validatore provider: "
                                    + str(answer.get("error_message")))
        if answer["status"] == "passed" and (answer.get("storage_checked") is not True
                                              or answer.get("checked_cases") != 1):
            raise ProviderTestError("Output dichiarato valido senza controllo del provider")
        return answer

    def validate_go(self, suite, execution) -> ComparisonResult:
        if suite.comparator != self.COMPARATOR or suite.candidate_id != execution.candidate_id or suite.test_sha256 != execution.test_sha256:
            raise ValueError("Validazione Go con suite provider non coerente")
        if not execution.completed or len(execution.cases) != len(suite.cases):
            return ComparisonResult(suite.candidate_id, "not_executed", len(suite.cases), 0,
                                    error_message=f"Esecuzione Go non completata: {execution.status}")
        # Il validatore usa il provider DOPO l'invocazione Go; non viene mai chiamato
        # con storage=None, ne' sostituito da una comparazione JSON inventata.
        for case in execution.cases:
            if case.status != "returned" or not isinstance(case.value, dict):
                return ComparisonResult(suite.candidate_id, "execution_error", len(suite.cases), 0,
                                        case.case_id, case.error_message or "Output Go non valido")
            answer = self.validate_output(case.value)
            if answer["status"] != "passed":
                return ComparisonResult(suite.candidate_id, "failed", len(suite.cases), 0,
                                        case.case_id, answer.get("error_message") or
                                        answer.get("error_type") or "Validatore originale SeBS: fallito")
        return ComparisonResult(suite.candidate_id, "passed", len(suite.cases), len(suite.cases))

    def verified_deployment_http_proxy(self):
        """Only the original, checksum-attested provider fixture may be exposed."""
        proxy = self.http_proxy
        if (not self.deployment_http_audit or self.provider != "aws" or self.service != "s3"
                or self.session is None or proxy is None or proxy.session is not self.session
                or not proxy.provider_deployment_audit or len(self.suite.cases) != 1
                or not self.fixture or proxy.data != self.fixture or proxy.url != self.fixture_url
                or fixture_metadata(self.source.tests[0].content, self.suite.cases[0].args[0])
                   != (self.fixture_url, self.fixture_md5)
                or hashlib.md5(self.fixture).hexdigest() != self.fixture_md5
                or hashlib.sha256(self.fixture).hexdigest() != self.fixture_sha256):
            raise ProviderTestError("Provider HTTPS deployment fixture not attested by original test")
        return proxy

    def runtime_docker_args(self) -> list[str]:
        if not self.session:
            raise ProviderTestError("Sessione provider non avviata")
        args = self.session.workload_docker_args()
        if self.http_proxy:
            args += self.http_proxy.workload_docker_args()
        return args

    def validated_go_environment(self, execution, comparison, *, runner) -> dict:
        """Attest the SDK environment of the actually validated Go revision.

        The ordinary EnvironmentPreparation is deliberately bypassed for
        provider workloads; never invent a successful generic build manifest.
        """
        suite = self.suite
        if (execution is None or comparison is None or not execution.completed
                or execution.language != "go" or execution.candidate_id != suite.candidate_id
                or execution.test_sha256 != suite.test_sha256
                or not re.fullmatch(r"[0-9a-f]{64}", execution.code_sha256)
                or tuple(c.case_id for c in execution.cases) != tuple(c.case_id for c in suite.cases)
                or not comparison.passed or comparison.candidate_id != suite.candidate_id
                or comparison.total_cases != len(suite.cases)):
            raise ProviderTestError("Revisione Go provider non attestata dalla suite")
        if (not self.go_sdk.image_id or runner.provider_runtime is not self
                or runner.build_image != self.go_sdk.image or not runner.go_modules_enabled):
            raise ProviderTestError("Ambiente SDK Go provider non attestato")
        native_contract = None
        if self.native_runtime is not None or self.profile.native_dependency or self.go_auxiliary_files:
            native_contract = self.native_deployment_contract()
            if runner.runtime_image != native_contract["image_id"]:
                raise ProviderTestError("Native Go runtime differs from validated image")
        return {
            "status": "completed", "type": "provider_go_sdk",
            "code_sha256": execution.code_sha256, "test_sha256": suite.test_sha256,
            "build_image": runner.build_image, "build_image_id": self.go_sdk.image_id,
            "go_image": runner.runtime_image, "go_modules_enabled": True,
            "go_cgo_enabled": runner.go_cgo_enabled,
            "helper_sha256": self.go_sdk.helper_sha256,
            "sdk_module": self.go_sdk.sdk_module,
            **({"native_deployment": native_contract} if native_contract is not None else {}),
        }

    def _verify_reuse_identity(self, previous: dict, local: dict, *, code_sha256: str) -> str:
        """Check stable validation inputs, not machine-specific Docker IDs or random names.

        The old report is an attestation, not a substitute for local execution.
        Every non-volatile provenance field must match; legacy S3 reports used
        go_sdk_s3_module instead of the service-neutral field.
        """
        old = previous.get("provider_validation")
        if not isinstance(old, dict):
            raise ProviderTestError("Attestazione provider originale assente")
        original = dict(old)
        original.setdefault("go_sdk_module", original.get("go_sdk_s3_module"))
        for key in ("emulator_image_id", "reference_image_id", "go_sdk_image_id"):
            if not isinstance(original.get(key), str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", original[key]):
                raise ProviderTestError("Identita immagine originale assente: " + key)
        if original.get("state_reset_between_candidates") is not True:
            raise ProviderTestError("Ripristino originale non attestato")
        env = (previous.get("environment") or {}).get("go") or {}
        expected = {"status": "completed", "type": "provider_go_sdk",
                    "code_sha256": code_sha256, "test_sha256": self.suite.test_sha256,
                    "build_image_id": original["go_sdk_image_id"],
                    "helper_sha256": original.get("go_sdk_helper_sha256"),
                    "sdk_module": original["go_sdk_module"], "go_modules_enabled": True}
        if any(env.get(k) != v for k, v in expected.items()):
            raise ProviderTestError("Ambiente Go originale non corrispondente alla revisione validata")
        # UUIDs, physical resource names, and per-machine image/build identities
        # are recorded separately. Native binary may be rebuilt from the same
        # attested source and libraries; its new hash is retained in local.
        volatile = {"emulator_image_id", "reference_image_id", "go_sdk_image_id",
                    "case_event_sha256", "nosql_plan_sha256", "nosql_tables",
                    "nosql_seed_plan", "video_go_image_id", "torch_go_image_id",
                    "torch_native_binary_sha256", "s3_storage_mode"}
        helper_compatibility = self.go_sdk.reuse_helper_compatibility(original.get("go_sdk_helper_sha256"))
        if helper_compatibility == "audited_additive_s3_listing":
            original["go_sdk_helper_sha256"] = local["go_sdk_helper_sha256"]
        for key in sorted((set(local) | set(original)) - volatile):
            if key not in local or key not in original or local[key] != original[key]:
                raise ProviderTestError("Identita provider non corrispondente: " + key)
        return helper_compatibility

    def revalidate_reuse(self, source, suite, go_path: Path, entry: str,
                         previous: dict) -> tuple[dict, dict, dict]:
        """Re-execute the exact validated Go revision with the original SeBS oracle.

        Caller owns the active provider session; no agents or LLM preparation.
        Both languages receive the same newly generated local event and reset state.
        """
        from app.validation.DockerGoRunner import DockerGoRunner

        if not self.session or suite != self.suite or entry != suite.entry_point:
            raise ProviderTestError("Sessione/suite provider non coerente per reuse")
        raw = go_path.read_bytes()
        code_sha256 = hashlib.sha256(raw).hexdigest()
        runner = DockerGoRunner(enabled=True, provider_runtime=self, docker_executable=self.docker)
        problem = runner.preflight()
        if problem:
            raise ProviderTestError("Docker/SDK per la rivalidazione non disponibile: " + problem)
        local = self.provenance()
        helper_compatibility = self._verify_reuse_identity(previous, local, code_sha256=code_sha256)
        reference = self.verify(source, suite)
        if (not reference.passed or reference.checked_cases != len(suite.cases)
                or reference.candidate_id != suite.candidate_id
                or reference.source_sha256 != suite.source_sha256
                or reference.test_sha256 != suite.test_sha256):
            raise ProviderTestError("La baseline Python provider non supera la suite originale: "
                                    + str(reference.error_message or reference.status))
        # DockerGoRunner resets provider state immediately before execution.
        execution = runner.run(raw.decode("utf-8"), entry_point=entry, suite=suite)
        if (not execution.completed or execution.code_sha256 != code_sha256
                or execution.test_sha256 != suite.test_sha256
                or execution.candidate_id != suite.candidate_id):
            raise ProviderTestError("Rivalidazione Go provider incompleta: "
                                    + str(execution.error_message or execution.status))
        comparison = self.validate_go(suite, execution)
        if not comparison.passed or comparison.passed_cases != len(suite.cases):
            raise ProviderTestError("La traduzione provider riutilizzata non supera il validatore originale: "
                                    + str(comparison.error_message or comparison.status))
        go_environment = self.validated_go_environment(execution, comparison, runner=runner)
        if hashlib.sha256(go_path.read_bytes()).hexdigest() != code_sha256:
            raise ProviderTestError("Codice Go modificato durante la rivalidazione")
        return ({"status": "passed", "python_cases": reference.checked_cases,
                 "go_cases": comparison.passed_cases, "test_sha256": suite.test_sha256,
                 "go_sha256": code_sha256, "method": "original_provider_oracle",
                 "llm_calls": 0, "helper_compatibility": helper_compatibility},
                self.provenance(), go_environment)

    def provenance(self) -> dict:
        return {"provider": self.provider, "service": self.service,
                **({"s3_storage_mode": "persistent"} if self.persistent_s3 else {}), "emulator_image_id":
                self.session.image_id if self.session else None,
                "reference_image_id": self._image_id,
                "wrapper_sha256": self.wrapper_sha256,
                "go_sdk_image_id": self.go_sdk.image_id,
                "go_sdk_helper_sha256": self.go_sdk.helper_sha256,
                "go_sdk_module": self.go_sdk.sdk_module,
                **({"go_sdk_s3_module": self.go_sdk.sdk_module} if self.service == "s3" else
                   {"go_sdk_dynamodb_module": self.go_sdk.sdk_module,
                    "go_sdk_attributevalue_module": self.go_sdk.ATTRIBUTEVALUE_MODULE+"@"+self.go_sdk.ATTRIBUTEVALUE_VERSION}),
                "case_event_sha256": hashlib.sha256(json.dumps(
                    self.suite.cases[0].args[0], sort_keys=True,
                    separators=(",", ":"), allow_nan=False
                ).encode("utf-8")).hexdigest(),
                "fixture_sha256": self.fixture_sha256,
                "fixture_md5": self.fixture_md5,
                "fixture_transport": "verified_https_local_proxy_not_timing_equivalent"
                if self.fixture else "none",
                "state_reset_between_candidates": True,
                "profiling_equivalent": False,
                **self.profile.source_provenance(self._library_source),
                **(self.native_runtime.provenance() if self.native_runtime is not None else {}),
                **self.state_setup.provenance()}
