"""Runtime provider della validazione Python -> Go, indipendente dal task ID.

Supporta i servizi AWS/S3 e DynamoDB con i wrapper originali SeBS.
Le altre categorie non sono implicitamente dichiarate supportate.
Nessun sorgente originale e' modificato.
"""
from __future__ import annotations

import ast
from dataclasses import replace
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
from app.providers.ProviderRuntimeProfile import ProviderTestError, STANDARD
from app.providers.ProviderHttpFixture import (ProviderHttpFixture, fixture_metadata,
                                                  verified_fixture)
from app.validation.HumanevalCases import UnsupportedTestFormat, PreparedCase, PreparedSuite
from app.validation.SeBSCases import SeBSCaseExtractor
from app.validation.ProviderPythonReference import ProviderPythonReferenceRunner
from app.validation.PythonReference import ReferenceRunResult
from app.validation.OutputComparator import ComparisonResult, OutputComparator


def ensure_provider_reference_image(*, docker, reference_image, profile, native_runtime=None) -> str:
    checked = subprocess.run([docker, "image", "inspect", "--format", "{{.Id}}",
                              reference_image], capture_output=True, text=True,
                             timeout=20, check=False)
    if checked.returncode == 0:
        return checked.stdout.strip()
    dockerfile = profile.reference_dockerfile(native_runtime)
    result = subprocess.run([docker, "build", "--pull=false", "--tag",
                             reference_image, "-"], input=dockerfile,
                            capture_output=True, text=True, timeout=profile.build_timeout_seconds, check=False)
    if result.returncode:
        raise ProviderTestError("Build immagine reference provider fallita: "
                                + (result.stderr or result.stdout)[-600:])
    inspected = subprocess.run([docker, "image", "inspect", "--format", "{{.Id}}",
                                reference_image], capture_output=True, text=True,
                               timeout=20, check=False)
    if inspected.returncode:
        raise ProviderTestError("Immagine reference non disponibile dopo il build")
    return inspected.stdout.strip()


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
    GENERATED_DYNAMO_COMPARATOR = "sebs_generated_dynamodb"
    GENERATED_S3_COMPARATOR = "sebs_generated_s3_read_only"
    GENERATED_S3_APPEND_COMPARATOR = "sebs_generated_s3_append"
    REFERENCE_IMAGE = "spec2faas-sebs-aws-python-reference:py311-boto3-1.44.11"

    def __init__(self, *, repository, source, provider: str = "aws",
                 fixture_path: Path | None = None, docker: str = "docker",
                 generated_s3_draft: Path | None = None, generated_s3_timeout: float = 30,
                 allow_append_draft: bool = False, generated_dynamo_draft: Path | None = None) -> None:
        self.repository = repository
        self.source = source
        self.provider = provider
        self.docker = docker
        self.fixture_path = fixture_path
        self.bucket = "spec2faas-provider-" + uuid.uuid4().hex[:24]
        if provider != "aws":
            raise UnsupportedTestFormat("provider_sdk_not_yet_implemented")
        self.generated_s3_draft = None
        self.generated_dynamo_draft = None
        self.generated_dynamo_published = False
        self.generated_s3_published = False
        self.generated_s3_append = False
        self.generated_s3_timeout = generated_s3_timeout
        from app.validation.GeneratedTestSuite import read_existing
        from app.providers.GeneratedS3Inputs import PUBLISHED_PROVENANCES, APPEND_PUBLISHED_PROVENANCE
        existing = read_existing(source)
        from app.providers.GeneratedDynamoInputs import PUBLISHED
        self.generated_dynamo_published = existing is not None and existing.get('provenance') == PUBLISHED
        if generated_dynamo_draft is not None or self.generated_dynamo_published:
            if generated_s3_draft is not None or fixture_path is not None or (generated_dynamo_draft is not None and source.tests):
                raise ValueError('Generated DynamoDB cannot replace existing tests or use other fixtures')
            self._init_generated_dynamo(generated_dynamo_draft)
            return
        self.generated_s3_published = existing is not None and existing.get('provenance') in PUBLISHED_PROVENANCES
        self.generated_s3_append = self.generated_s3_published and existing['provenance'] == APPEND_PUBLISHED_PROVENANCE
        if generated_s3_draft is not None or self.generated_s3_published:
            if generated_s3_draft is not None and self.generated_s3_published:
                raise ValueError('An external draft cannot replace a published S3 suite')
            if fixture_path is not None:
                raise ValueError('Original fixture and generated S3 draft are mutually exclusive')
            self._init_generated_s3(generated_s3_draft, allow_append_draft=allow_append_draft)
            return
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

    def _init_generated_dynamo(self,path):
        from app.providers.GeneratedDynamoInputs import original_wrapper,source_supported,load_draft,validate_document
        from app.validation.GeneratedTestSuite import read_existing
        from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
        dependency=ProviderDependencyResolver(self.repository).resolve(self.source)
        if not source_supported(self.source,dependency,published=self.generated_dynamo_published):
            raise UnsupportedTestFormat('generated_dynamodb_source_not_supported')
        self.wrapper=original_wrapper(self.repository,self.source)
        self.wrapper_sha256=hashlib.sha256(self.wrapper).hexdigest()
        if self.generated_dynamo_published:
            self.generated_dynamo_draft=validate_document(self.source,read_existing(self.source),wrapper=self.wrapper)
            test=self.source.tests[0]
            test_path=test.path
            test_hash=hashlib.sha256(test.content.encode('utf-8')).hexdigest()
        else:
            self.generated_dynamo_draft,test_hash=load_draft(self.source,self.wrapper,path)
            test_path=str(Path(path).resolve())
        self.generated_dynamo_output_contract=self.generated_dynamo_draft.get('output_equivalence')
        self.COMPARATOR=self.GENERATED_DYNAMO_COMPARATOR
        self.state_setup=None
        self.service = 'dynamodb'
        self.profile = STANDARD
        self.go_sdk = ProviderGoSdk(docker=self.docker,service=self.service,generated_dynamodb=True)
        self.native_runtime = None
        self._library_source = None
        self.persistent_s3 = False
        self.deployment_http_audit = False
        self.session = None
        self.http_proxy = None
        self.generated_reference = None
        self._draft_python_verified = False
        self._image_id = self.generated_dynamo_draft['reference_environment']['image_id']
        from app.agents.EnvironmentPreparation import EnvironmentPreparation
        self._ordinary_image_id = EnvironmentPreparation.validate_provider_prepared(
            self.source, self.generated_dynamo_draft['reference_environment'])
        self.reference_image = self._image_id
        self.comparator = ProviderAwareComparator(self)
        self.files = {"function/__init__.py": b"", "function/function.py": self.source.code.encode("utf-8"),
                      "function/nosql.py": self.wrapper,
                      "aws_config.ini": b"[default]\ns3 =\n    addressing_style = path\n"}
        self.reference_runner = ProviderPythonReferenceRunner(docker=self.docker, profile=self.profile)
        self.fixture_url = self.fixture_md5 = self.fixture = self.fixture_sha256 = None
        self._draft_cases = {c['case_id']:c for c in self.generated_dynamo_draft['cases']}
        c = self.source.candidate
        self.suite = PreparedSuite(c.candidate_id,c.source_task_id,c.source_sha256,
            test_path,test_hash,self.COMPARATOR,
            tuple(PreparedCase(k,tuple(v['args']),v['expected'],0.0) for k,v in self._draft_cases.items()),
            entry_point=c.entry_point)


    def _enter_generated_dynamo(self):
        from app.providers.GeneratedDynamoInputs import GeneratedDynamoReference
        if self.session is not None or self.persistent_s3:
            raise ProviderTestError('Generated DynamoDB requires a new isolated validation session')
        self._draft_python_verified=False
        try:
            self.session=ProviderEnvironment(provider=self.provider,docker=self.docker)
            self.session.start()
            if self.session.image_id!=self.generated_dynamo_draft['reference_environment']['emulator_image_id']:
                raise ProviderTestError('Generated DynamoDB Floci image differs')
            self.generated_reference=GeneratedDynamoReference(self.session,self._image_id,self.wrapper,
                docker=self.docker,timeout_seconds=self.generated_s3_timeout,
                output_contract=self.generated_dynamo_output_contract)
            self.generated_reference.reference.provider_dependencies = bool(self._ordinary_image_id)
            if self.generated_reference.preflight()['image_id']!=self._image_id:
                raise ProviderTestError('Generated DynamoDB reference image differs')
            return self
        except BaseException as exc:
            self.__exit__(type(exc),exc,exc.__traceback__)
            raise

    def _verify_generated_dynamo(self,source,suite,*,check_coverage=True):
        from app.validation.PythonReferenceWorker import equivalent_generated_json
        from app.validation.TestDesignerRunner import _coverage
        self._draft_python_verified=False
        evidence=[]
        for case in suite.cases:
            oracle=self._draft_cases[case.case_id]
            first,second=[self.generated_reference.execute(source,list(case.args),oracle['dynamodb']) for _ in range(2)]
            if getattr(self,'generated_dynamo_output_contract',None) and first.get('status')==second.get('status')=='returned':
                from app.providers.GeneratedDynamoInputs import UUID4
                a,b=(r.get('dynamo_observation',{}).get('trip_id') for r in (first,second))
                if not all(type(v) is str and UUID4.fullmatch(v) for v in (a,b)) or a==b:
                    return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,suite.test_sha256,
                        'failed',len(suite.cases),len(evidence),case.case_id,'generated_dynamodb_identifier_reuse',
                        'Independent Python UUIDs did not demonstrate fresh identifiers')
                first,second=({k:v for k,v in r.items() if k!='dynamo_observation'} for r in (first,second))
            if (first.get('status')!='returned' or first!=second
                    or not equivalent_generated_json(first.get('expected'),case.expected)
                    or any(first.get(k)!=oracle[k] for k in ('dynamo_audit','dynamo_final'))):
                return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,suite.test_sha256,
                    'failed',len(suite.cases),len(evidence),case.case_id,'generated_dynamodb_reference_mismatch',
                    'Python output, operation trace or final table state differs from draft')
            evidence.append(first)
        if check_coverage and _coverage(evidence,self.generated_dynamo_draft['quality']['min_line_coverage'],source)!=self.generated_dynamo_draft['quality']:
            return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,suite.test_sha256,
                'failed',len(suite.cases),len(evidence),error_type='generated_dynamodb_coverage_mismatch',
                error_message='Python replay coverage differs from draft')
        self._draft_python_verified=True
        return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,suite.test_sha256,
            'passed',len(suite.cases),len(evidence))

    def publish_generated_dynamo(self):
        from app.providers.GeneratedDynamoInputs import PUBLISHED
        from app.validation.GeneratedTestSuite import publish
        if self.generated_dynamo_draft is None or self.generated_dynamo_published:
            raise ProviderTestError('Only an unpublished DynamoDB draft can be published')
        checked=self.verify(self.source,self.suite)
        if not checked.passed:
            raise ProviderTestError('DynamoDB publication rejected: '+str(checked.error_message))
        doc={**self.generated_dynamo_draft,'provenance':PUBLISHED,'draft_sha256':self.suite.test_sha256}
        return publish(self.repository,self.source,doc),doc,checked

    def generated_dynamo_case(self,case):
        from contextlib import contextmanager
        from app.providers.GeneratedDynamoInputs import verified_audit
        if not self._draft_python_verified or not self.session or case not in self.suite.cases:
            raise ProviderTestError('Generated DynamoDB Python baseline not verified')
        oracle=self._draft_cases[case.case_id]
        state=self.generated_reference.state
        @contextmanager
        def scoped():
            state.reset_fixture(oracle['dynamodb'])
            with self.session.dynamodb_audit(image=getattr(self,"_ordinary_image_id",None) or self._image_id,physical=state.physical_schema()) as records:
                def finish():
                    try:
                        return {'dynamo_audit':verified_audit(records(),oracle['dynamodb']),'dynamo_final':state.snapshot()}
                    except ValueError as exc:
                        return {'error':str(exc)}
                yield finish
        return scoped()

    def _validate_generated_dynamo_go(self,suite,execution):
        from app.validation.PythonReferenceWorker import equivalent_generated_json
        if not self._draft_python_verified:
            raise ProviderTestError('Generated DynamoDB Python baseline not verified')
        if (execution.language!='go' or suite.candidate_id!=self.suite.candidate_id
                or suite.test_sha256!=self.suite.test_sha256 or suite.source_sha256!=self.suite.source_sha256
                or any(c not in self.suite.cases for c in suite.cases)):
            raise ValueError('Generated DynamoDB suite mismatch')
        if not execution.completed or len(execution.cases)!=len(suite.cases):
            return ComparisonResult(suite.candidate_id,'not_executed',len(suite.cases),0,
                error_message='Go execution not completed: '+execution.status)
        for i,(case,actual) in enumerate(zip(suite.cases,execution.cases)):
            if actual.case_id!=case.case_id: raise ValueError('Generated DynamoDB case order mismatch')
            oracle=self._draft_cases[case.case_id]
            ev=actual.provider_evidence or {}
            error=ev.get('error')
            if actual.status!='returned': error=actual.error_message or 'Go invocation failed'
            elif getattr(self,'generated_dynamo_output_contract',None):
                from app.providers.GeneratedDynamoInputs import normalize_hotel
                try:
                    replay=ev.get('independent_replay',{})
                    second_ev=replay.get('provider_evidence') or {}
                    if replay.get('status')!='returned' or second_ev.get('error'):
                        raise ValueError('Missing successful independent Go UUID replay')
                    first=normalize_hotel(list(case.args),oracle['dynamodb'],actual.value,
                                          ev['dynamo_audit'],ev['dynamo_final'])
                    second=normalize_hotel(list(case.args),oracle['dynamodb'],replay['value'],
                                           second_ev['dynamo_audit'],second_ev['dynamo_final'])
                    if actual.value['trip_id']==replay['value']['trip_id']:
                        raise ValueError('Independent Go invocations reused the same trip_id')
                    if first!=second or first!={k:oracle[k] for k in ('expected','dynamo_audit','dynamo_final')}:
                        raise ValueError('DynamoDB UUID-bound output or effects differ from original Python')
                except (KeyError,ValueError,TypeError) as exc:
                    error=error or str(exc)
            elif not equivalent_generated_json(actual.value,case.expected): error='Output differs from original Python'
            elif ev.get('dynamo_audit')!=oracle['dynamo_audit']: error=error or 'DynamoDB operation trace differs from original Python'
            elif ev.get('dynamo_final')!=oracle['dynamo_final']: error=error or 'DynamoDB final table state differs from original Python'
            if error: return ComparisonResult(suite.candidate_id,'failed',len(suite.cases),i,case.case_id,error)
        return ComparisonResult(suite.candidate_id,'passed',len(suite.cases),len(suite.cases))

    def _init_generated_s3(self, path, *, allow_append_draft=False):
        from app.providers.GeneratedS3Inputs import (original_wrapper, source_supported, load_draft,
                                                     validate_s3_document, APPEND_DRAFT_PROVENANCE, APPEND_PUBLISHED_PROVENANCE)
        from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
        dependency = ProviderDependencyResolver(self.repository).resolve(self.source)
        if not (source_supported(self.source, dependency, published=self.generated_s3_published,
                                 append_only=self.generated_s3_append)
                or (allow_append_draft and path is not None
                    and source_supported(self.source, dependency, append_only=True))):
            raise UnsupportedTestFormat('generated_s3_draft_source_not_supported')
        self.wrapper = original_wrapper(self.repository,self.source)
        self.wrapper_sha256 = hashlib.sha256(self.wrapper).hexdigest()
        if self.generated_s3_published:
            from app.validation.GeneratedTestSuite import read_existing
            self.generated_s3_draft = validate_s3_document(self.source, read_existing(self.source), wrapper=self.wrapper)
            test = self.source.tests[0]
            test_hash = hashlib.sha256(test.content.encode('utf-8')).hexdigest()
            test_path = test.path
        else:
            self.generated_s3_draft, test_hash = load_draft(self.source,self.wrapper,path,allow_append=allow_append_draft)
            test_path = str(Path(path).resolve())
        self.generated_s3_append = self.generated_s3_draft['provenance'] in (APPEND_DRAFT_PROVENANCE, APPEND_PUBLISHED_PROVENANCE)
        self.generated_s3_output_contract = self.generated_s3_draft.get('output_equivalence')
        from app.providers.S3SpecializedOutputs import VIDEO_ANALYSE, EXCAMERA_CONTRACTS, fixture_kind
        self.generated_s3_excamera=fixture_kind(self.source) in EXCAMERA_CONTRACTS
        self.generated_s3_model_assets=fixture_kind(self.source)==VIDEO_ANALYSE
        if not source_supported(self.source, dependency, published=self.generated_s3_published,
                                append_only=self.generated_s3_append):
            raise UnsupportedTestFormat('Generated S3 draft contract does not match source capability')
        self.COMPARATOR = self.GENERATED_S3_APPEND_COMPARATOR if self.generated_s3_append else self.GENERATED_S3_COMPARATOR
        self.service = 's3'
        self.profile = (replace(STANDARD,name="video-analyse-assets",memory_mib=3072,tmpfs_mib=256,
                                pids_limit=256,go_timeout_seconds=180,python_timeout_seconds=180)
                        if self.generated_s3_model_assets else replace(STANDARD,name="excamera-native-assets",memory_mib=2048,tmpfs_mib=256,
                            pids_limit=256,go_timeout_seconds=300,python_timeout_seconds=300) if self.generated_s3_excamera else STANDARD)
        from app.providers.GeneratedS3Inputs import GENOME_INDIVIDUALS
        self.go_sdk = ProviderGoSdk(docker=self.docker,service=self.service,
            generated_s3_range=self.generated_s3_output_contract==GENOME_INDIVIDUALS)
        self.native_runtime = None
        self._library_source = None
        self.persistent_s3 = False
        self.deployment_http_audit = False
        self.session = None
        self.http_proxy = None
        self.generated_reference = None
        self._draft_python_verified = False
        self._image_id = self.generated_s3_draft['reference_environment']['image_id']
        from app.agents.EnvironmentPreparation import EnvironmentPreparation
        self._ordinary_image_id = EnvironmentPreparation.validate_provider_prepared(
            self.source, self.generated_s3_draft['reference_environment'])
        self.reference_image = self._image_id
        self.comparator = ProviderAwareComparator(self)
        self.files = {"function/__init__.py": b"", "function/function.py": self.source.code.encode("utf-8"),
                      "function/storage.py": self.wrapper,
                      "aws_config.ini": b"[default]\ns3 =\n    addressing_style = path\n"}
        self.reference_runner = ProviderPythonReferenceRunner(docker=self.docker, profile=self.profile)
        self.fixture_url = self.fixture_md5 = self.fixture = self.fixture_sha256 = None
        self._draft_cases = {c['case_id']:c for c in self.generated_s3_draft['cases']}
        c = self.source.candidate
        self.suite = PreparedSuite(c.candidate_id,c.source_task_id,c.source_sha256,
            test_path,test_hash,self.COMPARATOR,
            tuple(PreparedCase(k,tuple(v['args']),v['expected'],0.0) for k,v in self._draft_cases.items()),
            entry_point=c.entry_point)

    def _enter_generated_s3(self):
        from app.providers.GeneratedS3Inputs import GeneratedS3Reference
        if self.session is not None:
            raise ProviderTestError('Generated S3 runtime already active')
        if self.generated_s3_append and self.persistent_s3 and not self.generated_s3_published:
            raise ProviderTestError('Persistent append profiling requires a published suite')
        self._draft_python_verified = False
        try:
            self.session = ProviderEnvironment(provider=self.provider,docker=self.docker,persistent_s3=self.persistent_s3 or self.generated_s3_model_assets or self.generated_s3_excamera)
            self.session.start()
            if self.session.image_id != self.generated_s3_draft['reference_environment']['emulator_image_id']:
                raise ProviderTestError('Generated S3 Floci image differs; the original image is required')
            self.generated_reference = GeneratedS3Reference(self.session,self._image_id,self.wrapper,docker=self.docker,
                timeout_seconds=max(self.generated_s3_timeout,300) if self.generated_s3_excamera else self.generated_s3_timeout,append_only=self.generated_s3_append,
                output_contract=self.generated_s3_output_contract,
                **({"model_repository":self.repository} if self.generated_s3_model_assets else
                   {"excamera_repository":self.repository} if self.generated_s3_excamera else {}))
            self.generated_reference.reference.provider_dependencies = bool(self._ordinary_image_id)
            identity = self.generated_reference.preflight()
            if identity['image_id'] != self._image_id:
                raise ProviderTestError('Draft Python reference image differs')
            return self
        except BaseException as exc:
            self.__exit__(type(exc),exc,exc.__traceback__)
            raise

    def _verify_generated_s3(self, source, suite, *, check_coverage=True):
        from app.providers.GeneratedS3Inputs import equivalent_reads, verify_output_freshness
        from app.validation.PythonReferenceWorker import equivalent_generated_json
        from app.validation.TestDesignerRunner import _coverage
        self._draft_python_verified = False
        checked = 0
        evidence = []
        for case in suite.cases:
            oracle = self._draft_cases[case.case_id]
            first, second = [self.generated_reference.execute(source,list(case.args),oracle['s3'])
                             for _ in range(2)]
            # Raw randomized keys are evidence, not the repeatable oracle.
            if getattr(self,'generated_s3_output_contract',None) and first.get('status') == second.get('status') == 'returned':
                try:
                    verify_output_freshness(self.generated_s3_output_contract,list(case.args),first['s3_observation']['returned_value'],
                                           second['s3_observation']['returned_value'])
                except (KeyError,ValueError) as exc:
                    return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,
                        suite.test_sha256,'failed',len(suite.cases),checked,case.case_id,
                        'generated_s3_reference_identifier_reuse',str(exc))
            if self.generated_s3_append:
                first = {k:v for k,v in first.items() if k != 's3_observation'}
                second = {k:v for k,v in second.items() if k != 's3_observation'}
                fields = ('s3_writes','s3_initial_state_sha256','s3_effects_sha256')
                if 's3_seed' in oracle: fields += ('s3_seed',)
            else:
                fields = ('s3_state_sha256',)
            if (first.get('status') != 'returned' or second != first
                    or not equivalent_generated_json(first.get('expected'),case.expected)
                    or any(first.get(k) != oracle[k] for k in fields)
                    or not equivalent_reads(first.get('s3_reads',[]),oracle['s3_reads'])):
                return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,
                    suite.test_sha256,'failed',len(suite.cases),checked,case.case_id,
                    'generated_s3_reference_mismatch',
                    'Original Python output, state or provider effects differ from draft' if self.generated_s3_append
                    else 'Original Python output, state or read evidence differs from draft')
            evidence.append(first)
            checked += 1
        if check_coverage and _coverage(evidence,self.generated_s3_draft['quality']['min_line_coverage'],source) != self.generated_s3_draft['quality']:
            return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,
                suite.test_sha256,'failed',len(suite.cases),checked,
                error_type='generated_s3_coverage_mismatch',error_message='Python replay coverage differs from draft')
        self._draft_python_verified = True
        return ReferenceRunResult(suite.candidate_id,suite.task_id,suite.source_sha256,
            suite.test_sha256,'passed',len(suite.cases),checked)

    def publish_generated_s3(self):
        """Replay a draft before invoking the shared atomic ReDataset publisher."""
        from app.providers.GeneratedS3Inputs import PUBLISHED_PROVENANCE, APPEND_PUBLISHED_PROVENANCE
        from app.validation.GeneratedTestSuite import publish
        if self.generated_s3_draft is None or self.generated_s3_published:
            raise ProviderTestError('Only an unpublished S3 draft can be published')
        checked = self.verify(self.source, self.suite)
        if not checked.passed:
            raise ProviderTestError('S3 publication rejected: ' + str(checked.error_message))
        document = {**self.generated_s3_draft, 'provenance': (APPEND_PUBLISHED_PROVENANCE if self.generated_s3_append
                                                            else PUBLISHED_PROVENANCE),
                    'draft_sha256': self.suite.test_sha256}
        return publish(self.repository, self.source, document), document, checked

    def generated_s3_case(self, case):
        """Context manager for one Go invocation; record external audit before reset."""
        from contextlib import contextmanager
        from app.providers.GeneratedS3Inputs import verified_reads, inventory_digest, append_effect_evidence, archive_output, GENOME_INDIVIDUALS, ML_GENERATE, fixture_sizes, verify_model_reads, excamera_effect_evidence, EXCAMERA_CONTRACTS, EXCAMERA_DOWNSTREAM, excamera_stage_spec, excamera_seed_evidence
        if not self._draft_python_verified or not self.session or case not in self.suite.cases:
            raise ProviderTestError('Generated S3 Python baseline not verified')
        oracle = self._draft_cases[case.case_id]
        state = self.generated_reference.state
        contract=getattr(self,'generated_s3_output_contract',None)
        @contextmanager
        def scoped():
            seed=None
            if contract in EXCAMERA_DOWNSTREAM:
                inventory,seed=self.generated_reference.prepare_case(list(case.args),oracle['s3'])
                if seed!=oracle['s3_seed']:
                    raise ValueError('ExCamera independently derived seed differs from oracle')
            else:
                inventory=state.reset(oracle['s3'])
            fixed=contract in EXCAMERA_CONTRACTS
            fixed_options=({'large_read_objects':excamera_seed_evidence(list(case.args),contract,seed)[1] if seed is not None else fixture_sizes(oracle['s3']),
                            'fixed_write_keys':{case.args[0]['benchmark_bucket']:excamera_stage_spec(list(case.args),contract)[2]}} if fixed else {})
            with self.session.s3_read_audit(image=getattr(self,"_ordinary_image_id",None) or self._image_id,
                    **fixed_options,
                    **({'append_fixture':oracle['s3']} if self.generated_s3_append and not fixed else {}),
                    **({'allow_ranges':True} if contract==GENOME_INDIVIDUALS else {}),
                    **({'write_only':True} if contract==ML_GENERATE else {}),
                    **({"large_read_objects":fixture_sizes(oracle["s3"])} if getattr(self,"generated_s3_model_assets",False) else {})) as records:
                def finish():
                    audit = records()
                    try:
                        actual = state.snapshot(archive_seed=inventory) if archive_output(contract) else state.snapshot(npy_seed=inventory) if contract==ML_GENERATE else state.snapshot()
                    except ValueError as exc:
                        return {'s3_audit':audit,'error':str(exc)}
                    if self.generated_s3_append:
                        evidence = {'s3_audit':audit,'s3_final_inventory':actual}
                        try:
                            if fixed:
                                evidence.update(excamera_effect_evidence(list(case.args),case.expected,audit,inventory,actual,contract=contract,seed=seed))
                                if seed is not None: evidence['s3_seed']=seed
                            else:
                                evidence.update(append_effect_evidence(audit,inventory,actual,
                                    **({'write_only':True} if contract==ML_GENERATE else {})))
                        except ValueError as exc:
                            evidence['error'] = str(exc)
                        return evidence
                    evidence = {'s3_audit':audit,'s3_state_sha256':inventory_digest(actual) if actual is not None else None}
                    if actual != inventory:
                        evidence['error'] = 'S3 state changed; read-only contract violated'
                    else:
                        try:
                            evidence['s3_reads'] = (verify_model_reads(audit,oracle['s3']) if getattr(self,'generated_s3_model_assets',False) else verified_reads(audit,inventory))
                        except ValueError as exc:
                            evidence['error'] = str(exc)
                    return evidence
                yield finish
        return scoped()

    def _validate_generated_go(self, suite, execution):
        from app.providers.GeneratedS3Inputs import equivalent_reads, verified_reads, fixture_inventory, observed_append_output, verify_output_freshness, verify_model_reads, excamera_seed_evidence
        from app.validation.PythonReferenceWorker import equivalent_generated_json
        if not self._draft_python_verified:
            raise ProviderTestError('Generated S3 Python baseline not verified')
        if (execution.language != "go" or suite.candidate_id != self.suite.candidate_id or suite.test_sha256 != self.suite.test_sha256
                or suite.source_sha256 != self.suite.source_sha256
                or any(c not in self.suite.cases for c in suite.cases)):
            raise ValueError('Generated S3 suite mismatch')
        if not execution.completed or len(execution.cases) != len(suite.cases):
            return ComparisonResult(suite.candidate_id,'not_executed',len(suite.cases),0,
                error_message='Go execution not completed: '+execution.status)
        for i,(case,actual) in enumerate(zip(suite.cases,execution.cases)):
            if actual.case_id != case.case_id:
                raise ValueError('Generated S3 case order mismatch')
            oracle = self._draft_cases[case.case_id]
            evidence = actual.provider_evidence or {}
            error = evidence.get('error')
            if actual.status != 'returned':
                error = (error if self.generated_s3_append and error else
                         actual.error_message or 'Go invocation failed')
            elif not getattr(self,'generated_s3_output_contract',None) and not equivalent_generated_json(actual.value,case.expected):
                error = 'Output differs from original Python'
            elif self.generated_s3_append and not error:
                try:
                    seed=oracle.get('s3_seed')
                    if seed is not None and evidence.get('s3_seed')!=seed:
                        raise ValueError('Go seed differs from original Python')
                    initial=excamera_seed_evidence(list(case.args),self.generated_s3_output_contract,seed)[0] if seed is not None else fixture_inventory(oracle['s3'])
                    normalized, effects = observed_append_output(
                        getattr(self,'generated_s3_output_contract',None), list(case.args), actual.value,
                        evidence.get('s3_audit'),initial,evidence.get('s3_final_inventory'),seed=seed)
                    if not equivalent_generated_json(normalized,case.expected):
                        error = 'Returned chunk structure or identifier relationships differ from original Python'
                    elif not equivalent_reads(effects['s3_reads'],oracle['s3_reads']):
                        error = 'S3 read effects differ: expected '+json.dumps(oracle['s3_reads'])+'; observed '+json.dumps(effects['s3_reads'])
                    elif effects['s3_writes'] != oracle['s3_writes']:
                        error = 'S3 append effects differ (logical keys and content SHA-256): expected '+json.dumps(oracle['s3_writes'])+'; observed '+json.dumps(effects['s3_writes'])
                    elif any(effects[k] != oracle[k] for k in ('s3_initial_state_sha256','s3_effects_sha256')):
                        error = 'S3 append state identity differs'
                    if not error and getattr(self,'generated_s3_output_contract',None):
                        replay = evidence.get('independent_replay')
                        if (type(replay) is not dict or replay.get('status') != 'returned'
                                or type(replay.get('provider_evidence')) is not dict
                                or replay['provider_evidence'].get('error')):
                            error = 'Missing or failed independent Go invocation for returned chunk identifiers'
                        else:
                            replay_evidence = replay['provider_evidence']
                            if seed is not None and replay_evidence.get('s3_seed')!=seed:
                                raise ValueError('Independent Go seed differs from original Python')
                            again, replay_effects = observed_append_output(
                                self.generated_s3_output_contract,list(case.args),replay.get('value'),
                                replay_evidence.get('s3_audit'),initial,
                                replay_evidence.get('s3_final_inventory'),seed=seed)
                            if (not equivalent_generated_json(again,case.expected)
                                    or not equivalent_reads(replay_effects['s3_reads'],oracle['s3_reads'])
                                    or any(replay_effects[k] != oracle[k] for k in
                                           ('s3_writes','s3_initial_state_sha256','s3_effects_sha256'))):
                                error = 'Independent Go invocation output or S3 effects differ from original Python'
                            else:
                                verify_output_freshness(self.generated_s3_output_contract,list(case.args),actual.value,replay['value'])
                except ValueError as exc:
                    error = str(exc)
            elif not self.generated_s3_append and evidence.get('s3_state_sha256') != oracle['s3_state_sha256']:
                error = error or 'S3 state evidence missing or differs'
            elif not error:
                try:
                    reads = (verify_model_reads(evidence.get('s3_audit'),oracle['s3']) if getattr(self,'generated_s3_model_assets',False) else verified_reads(evidence.get('s3_audit'),fixture_inventory(oracle['s3'])))
                    if not equivalent_reads(reads,oracle['s3_reads']):
                        error = 'S3 read effects differ: expected '+json.dumps(oracle['s3_reads'])+'; observed '+json.dumps(reads)
                except ValueError as exc:
                    error = str(exc)
            if error:
                return ComparisonResult(suite.candidate_id,'failed',len(suite.cases),i,case.case_id,error[:1600])
        return ComparisonResult(suite.candidate_id,'passed',len(suite.cases),len(suite.cases))

    @property
    def reference_execution_image(self) -> str:
        # The library context and the actual reference must come from the same
        # immutable image, even if a local image tag is subsequently changed.
        ordinary = getattr(self, "_ordinary_image_id", None)
        if ordinary is not None:
            return ordinary
        if self.profile.immutable_reference and self._image_id is not None:
            return self._image_id
        return self.reference_image

    def go_prompt_context(self) -> str:
        if getattr(self,"generated_dynamo_draft",None) is not None:
            context=self.go_sdk.prompt_context(original_wrapper=self.wrapper.decode("utf-8"))
            if getattr(self,'generated_dynamo_output_contract',None):
                context+=("RETURNED TRIP UUID CONTRACT: generate a fresh UUID4 with crypto/rand, set version and variant bits, "
                          "encode 32 lowercase hexadecimal characters without separators. Insert the actual trip_id in the "
                          "hotel_booking item and return that same value together with booking_id and all original event fields. "
                          "@trip_id is a comparison-only label; never emit it. "
                          "Validation checks fresh identifiers across independent invocations, exact inserted attributes and unchanged seed.\n")
            return context
        if getattr(self,"generated_s3_draft",None) is not None:
            if getattr(self,'generated_s3_excamera',False):
                return ("AWS/S3 EXCAMERA EXACT-KEY CONTRACT: use the existing compiled helpers "
                    "providerS3GetFile(bucket,key,localPath string) error and "
                    "providerS3PutFile(bucket,key,localPath string) error. Download the original executable bytes "
                    "and original Y4M segments and any required preceding-stage IVF/state files using real S3 reads. chmod the downloaded binaries executable; "
                    "invoke them using os/exec with the original argument list and actual input files. "
                    "Preserve the exact commands, filenames and quality, including the first-segment naming distinction. "
                    "Upload computed IVF and state files at the exact original fixed S3 keys (unique_name=False), never UUID-suffixed keys. "
                    "All reads precede writes. Return the original event, not an invented result. "
                    "Do not replace, simulate or hardcode the native computation, and do not execute Python. Check every error; use isolated /tmp paths. "
                    "The native binaries execute in the same immutable Debian runtime as the Python baseline. "
                    "No func main or SDK helper redeclarations.\n<python_storage_wrapper>\n"
                    +self.wrapper.decode('utf-8')+"\n</python_storage_wrapper>\n")
            context = self.go_sdk.prompt_context(original_wrapper=self.wrapper.decode('utf-8'),
                **({'append_only':True} if self.generated_s3_append else {'read_only':True}))
            from app.providers.GeneratedS3Inputs import RETURNED_CHUNK_KEYS, GENOME_CONTRACTS, GENOME_INDIVIDUALS, archive_output, VIDEO_DECODE, ML_GENERATE
            contract=getattr(self,'generated_s3_output_contract',None)
            if contract==RETURNED_CHUNK_KEYS:
                context += (
                    "RETURNED CHUNK IDENTIFIER CONTRACT: preserve the original ordered list of chunk descriptors. "
                    "The initial file download can use providerS3GetBytes, or providerS3GetFile if needed. "
                    "Generate the original random UUID8 chunk name, use providerS3UniqueKey to add the independent "
                    "wrapper suffix, upload the computed bytes, and return the actual uploaded blob name without "
                    "the output directory. Return the same independently generated UUID8 prefix on every descriptor. "
                    "Validation binds each blob to the newly persisted object, checks content and list position, "
                    "and compares modulo the two random components and shared prefix. Two independently reset Go "
                    "invocations per case must also demonstrate fresh identifiers. "
                    "Labels such as @chunk_000001 and @shared_prefix in diagnostics are comparison-only: "
                    "NEVER return these labels or upload objects named with them.\n")
            elif contract==ML_GENERATE:
                context = context.replace(
                    "Read the actual inputs, implement the original application logic and upload every computed object. Check every error; no hardcoded results or skipped reads/writes. All reads precede writes.",
                    "Compute the original dataset from the event, upload both arrays, and check every error. No S3 reads are allowed for this source; no hardcoded arrays.")
                context += ("ML DATASET CONTRACT: the original seeded algorithm produces two numeric NPY arrays. "
                            "Preserve exact dtype, shape and numeric payload, not necessarily NPY header serialization. "
                            "Upload both files using the actual unique names; return their basenames (without prefix) in each schedule. "
                            "Preserve all classifier fields and schedule order. Do not return comparison-only logical keys. ")
            elif contract==VIDEO_DECODE:
                context += ("VIDEO FRAME CONTRACT: decode actual video data and encode the original JPEG frames. "
                            "Use providerS3UniqueKey for each frame and return the actual full uploaded keys in original order "
                            "and original batch grouping. Preserve all event fields as in the source. "
                            "Validation checks exact JPEG bytes and fresh keys; never emit canonical comparison keys. ")
            elif contract in GENOME_CONTRACTS:
                context += ("GENOMIC RETURNED FILE CONTRACT: implement the original parsing and computation. "
                            "Use providerS3UniqueKey to add a fresh UUID8 before the extension of the exact logical output key, "
                            "upload computed content and return the actual uploaded basename, without the output directory. "
                            "Do not return the canonical logical name shown in diagnostics. ")
                if contract==GENOME_INDIVIDUALS:
                    context += "Use providerS3GetRange(bucket, key string, start, end int64) ([]byte, error) for the actual inclusive byte-range read. "
                if archive_output(contract):
                    context += "Produce a real TAR.GZ containing the same relative directory tree and exact regular file contents. Archive ordering, timestamps, owners and modes are not compared. No symlinks or special files. "
            if getattr(self,'generated_s3_model_assets',False):
                context += ("MODEL ASSET CONTRACT: download the real original TensorFlow graph and configuration "
                            "through the S3 SDK, e.g. providerS3GetFile, and execute actual OpenCV inference. "
                            "Preserve the exact source preprocessing, class-index lookup, detection order and score threshold. "
                            "Return actual computed predictions, not fixture-specific constants. Full byte reads are audited; "
                            "multipart and full GET are equivalent. Python uses OpenCV 4.11.0.86; preserve compatible DNN semantics. ")
            return context
        contract = self.go_sdk.prompt_context(original_wrapper=self.wrapper.decode("utf-8"),
                                               **self.state_setup.prompt_options())
        assets = self.state_setup.asset_setup
        return contract + self.profile.prompt_suffix(native_runtime=self.native_runtime,
            assets=assets.assets if assets is not None else None, library_source=self._library_source)

    @property
    def go_runtime_image(self):
        if getattr(self,"generated_s3_excamera",False):
            return self._ordinary_image_id
        return self.native_runtime.image_id if self.native_runtime is not None else None

    @property
    def go_auxiliary_files(self):
        if getattr(self,"generated_dynamo_draft",None) is not None or getattr(self,"generated_s3_draft",None) is not None: return {}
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
                or source.candidate.source_sha256 != self.suite.source_sha256
                or ((getattr(self, 'generated_s3_draft', None) is not None or getattr(self,'generated_dynamo_draft',None) is not None) and source != self.source)):
            raise ProviderTestError("Suite provider riferita ad altro sorgente")
        return self.suite

    def _ensure_image(self) -> str:
        return ensure_provider_reference_image(docker=self.docker, reference_image=self.reference_image,
                                               profile=self.profile, native_runtime=self.native_runtime)

    def __enter__(self) -> 'ProviderTestRuntime':
        if getattr(self,'generated_dynamo_draft',None) is not None: return self._enter_generated_dynamo()
        if getattr(self,"generated_s3_draft",None) is not None:
            return self._enter_generated_s3()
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
            if getattr(self,"generated_s3_draft",None) is not None or getattr(self,"generated_dynamo_draft",None) is not None:
                if self.generated_reference is not None:
                    self.generated_reference.close()
                    self.generated_reference = None
                self._draft_python_verified = False
            elif self.persistent_s3:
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
        if getattr(self,"generated_s3_draft",None) is not None or getattr(self,"generated_dynamo_draft",None) is not None:
            raise ProviderTestError("Generated S3 state requires a specific test case")
        self.state_setup.clear()

    def reset_inputs(self) -> None:
        if getattr(self,"generated_s3_draft",None) is not None or getattr(self,"generated_dynamo_draft",None) is not None:
            raise ProviderTestError("Generated S3 state requires a specific test case")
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

    def _verify_generated_with_base(self, source, suite, verify):
        """Replay the same oracle in both immutable images, without coverage in the ordinary one."""
        checked = verify(source, suite)
        ordinary_image = getattr(self, '_ordinary_image_id', None)
        if not checked.passed or ordinary_image is None:
            return checked
        self._draft_python_verified = False
        from app.validation.TestDesignerRunner import DockerTestDesignerReference
        reference = DockerTestDesignerReference(
            ordinary_image, max(self.generated_s3_timeout,300) if getattr(self,"generated_s3_excamera",False) else self.generated_s3_timeout, self.docker, provider_session=self.session,
            wrapper=self.wrapper, wrapper_module='nosql' if self.service == 'dynamodb' else 'storage',
            measure_coverage=False, provider_dependencies=True,
            **({'model_asset_inference':True} if getattr(self,'generated_s3_model_assets',False) else
               {'native_asset_execution':True} if getattr(self,'generated_s3_excamera',False) else {}))
        if reference.preflight()['image_id'] != ordinary_image:
            raise ProviderTestError('Prepared provider Python image identity differs')
        instrumented = self.generated_reference.reference
        self.generated_reference.reference = reference
        try:
            checked = verify(source, suite, check_coverage=False)
        except BaseException:
            self._draft_python_verified = False
            raise
        finally:
            self.generated_reference.reference = instrumented
        self._draft_python_verified = checked.passed
        return checked

    def verify(self, source, suite, *, python_environment=None) -> ReferenceRunResult:
        if source.candidate.candidate_id != self.source.candidate.candidate_id or suite != self.suite:
            raise ProviderTestError("Suite provider non coerente")
        if not self.session:
            raise ProviderTestError("Sessione provider non avviata")
        if getattr(self,'generated_dynamo_draft',None) is not None:
            if source != self.source: raise ProviderTestError('Generated DynamoDB source identity changed')
            if self.generated_dynamo_published:
                if (len(source.tests)!=1 or source.candidate.test_path!=suite.test_path
                        or hashlib.sha256(source.tests[0].content.encode()).hexdigest()!=suite.test_sha256):
                    raise ProviderTestError('Published DynamoDB suite identity changed')
            elif source.tests or source.candidate.test_path:
                raise ProviderTestError('Source now has tests')
            return self._verify_generated_with_base(source,suite,self._verify_generated_dynamo)
        if getattr(self,"generated_s3_draft",None) is not None:
            if source != self.source or source.candidate.source_sha256 != self.suite.source_sha256:
                raise ProviderTestError("Source or tests changed since loading generated S3 suite")
            if self.generated_s3_published:
                if (len(source.tests) != 1 or source.candidate.test_path != suite.test_path
                        or hashlib.sha256(source.tests[0].content.encode('utf-8')).hexdigest() != suite.test_sha256):
                    raise ProviderTestError("Published S3 suite identity changed")
            elif source.tests or source.candidate.test_path:
                raise ProviderTestError("Source or original tests changed since loading generated S3 draft")
            return self._verify_generated_with_base(source,suite,self._verify_generated_s3)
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
        if getattr(self,"generated_s3_draft",None) is not None or getattr(self,"generated_dynamo_draft",None) is not None:
            raise ProviderTestError('Generated S3 requires individual case execution')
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
        if getattr(self,"generated_dynamo_draft",None) is not None: return self._validate_generated_dynamo_go(suite,execution)
        if getattr(self,"generated_s3_draft",None) is not None:
            return self._validate_generated_go(suite,execution)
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
        if getattr(self,"generated_s3_excamera",False) and runner.runtime_image!=self._ordinary_image_id:
            raise ProviderTestError("ExCamera Go runtime differs from original native reference image")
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
        generated = getattr(self, "generated_s3_draft", None) is not None or getattr(self,"generated_dynamo_draft",None) is not None
        if generated:
            if not (getattr(self,"generated_s3_published",False) or getattr(self,"generated_dynamo_published",False)) or any(original.get(k) is not True for k in
                    ("python_replay_verified", "state_reset_between_cases", "publication_enabled")):
                raise ProviderTestError("Generated S3 replay/publication not attested")
        elif original.get("state_reset_between_candidates") is not True:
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
        if generated:
            # Generated fixtures retain the reference and emulator images exactly;
            # verify Python independently after comparison, not via a previous Boolean.
            volatile -= {"emulator_image_id", "reference_image_id"}
            volatile.add("python_replay_verified")
        helper_compatibility = self.go_sdk.reuse_helper_compatibility(original.get("go_sdk_helper_sha256"))
        if helper_compatibility == "audited_additive_s3_listing":
            original["go_sdk_helper_sha256"] = local["go_sdk_helper_sha256"]
        # Exact additive audit revision: old generated cases had no Range
        # capability. Reuse still performs independent local Python and Go
        # validation below, using the current trusted proxy. Do not accept
        # arbitrary worker hashes or downgrade the new genomic contracts.
        from app.providers.GeneratedS3Inputs import GENOME_CONTRACTS, ML_GENERATE, EXCAMERA_CONTRACTS
        draft=getattr(self,'generated_s3_draft',None)
        if (isinstance(draft,dict) and draft.get('output_equivalence') not in (ML_GENERATE,*EXCAMERA_CONTRACTS,*GENOME_CONTRACTS)
                and all('Range' not in read for case in draft.get('cases',[]) for read in case.get('s3_reads',[]))):
            previous_read='9167c6319a3f571a8acb35ac0b9d8e38167be4cbc92d29830f28d4e18ea46080'
            current_read='6bf26e9f8c9f65dc627be3b4d418e981fb891ee43a5e8c1cda7a005327841100'
            previous_append='d177f7471d0d36014e9d3ced84d14641f045318a7be49df94a29f3e1c333c73f'
            current_append='7453a9b077ef6151730a1c0100cc15d05516240686e1fc35f8918d0760d56288'
            revisions = ({'audit_worker_sha256':(previous_append,current_append),
                          'read_audit_worker_sha256':(previous_read,current_read)}
                         if getattr(self,'generated_s3_append',False) else
                         {'audit_worker_sha256':(previous_read,current_read)})
            for field,(before,after) in revisions.items():
                if original.get(field)==before and local.get(field)==after:
                    original[field]=after
        if (isinstance(draft,dict) and draft.get('output_equivalence') not in (ML_GENERATE,*EXCAMERA_CONTRACTS)
                and getattr(self,'generated_s3_append',False)
                and original.get('audit_worker_sha256')=='0cb044a138b693d62bb954a106209661dbe78e802948d53d141f581424a013cc'
                and local.get('audit_worker_sha256')=='7453a9b077ef6151730a1c0100cc15d05516240686e1fc35f8918d0760d56288'):
            original['audit_worker_sha256']=local['audit_worker_sha256']
        # Exact additive revision: the independent fixed-key contract is
        # unchanged; continuous profiling adds a separate policy/mode.
        if (isinstance(draft,dict) and draft.get('output_equivalence') in EXCAMERA_CONTRACTS
                and original.get('audit_worker_sha256')=='d44182a17ec8d5d22ce56e2f78702671220fc5d0f6293dda66fd8c7688240643'
                and local.get('audit_worker_sha256')=='7fb417211029f940442265ba783710472838f3344a89ae350b1d4f1749874736'):
            original['audit_worker_sha256']=local['audit_worker_sha256']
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
                 "go_sha256": code_sha256, "method": ("generated_dynamodb_oracle" if getattr(self,"generated_dynamo_draft",None) is not None else "generated_s3_append_oracle" if getattr(self,"generated_s3_append",False) else
                              "generated_s3_read_only_oracle" if getattr(self,"generated_s3_draft",None) is not None else "original_provider_oracle"),
                 "llm_calls": 0, "helper_compatibility": helper_compatibility},
                self.provenance(), go_environment)

    def provenance(self) -> dict:
        if getattr(self,"generated_dynamo_draft",None) is not None:
            from app.providers.GeneratedDynamoInputs import audit_sha256,AUDIT
            doc=self.generated_dynamo_draft
            return {"provider":self.provider,"service":self.service,"contract":doc["provider_contract"],
                    "fixture_provenance":"generated_by_llm_not_original_benchmark",
                    "draft_sha256":doc.get("draft_sha256",self.suite.test_sha256),"test_sha256":self.suite.test_sha256,
                    "cases_sha256":doc["cases_sha256"],"wrapper_sha256":self.wrapper_sha256,
                    "reference_image_id":getattr(self,"_ordinary_image_id",None) or self._image_id,
                    **({"coverage_reference_image_id":self._image_id,"provider_dependency_environment":doc["reference_environment"]["prepared_base"]}
                       if getattr(self,"_ordinary_image_id",None) else {}),
                    "emulator_image_id":self.session.image_id if self.session else None,
                    "go_sdk_image_id":self.go_sdk.image_id,"go_sdk_helper_sha256":self.go_sdk.helper_sha256,
                    "go_sdk_module":self.go_sdk.sdk_module,"python_replay_verified":self._draft_python_verified,
                    "state_reset_between_cases":True,"audit":AUDIT,"audit_worker_sha256":audit_sha256(),
                    "publication_enabled":self.generated_dynamo_published,"profiling_equivalent":False,
                    **({"output_equivalence":self.generated_dynamo_output_contract,"go_independent_runs_required_per_case":2}
                       if getattr(self,'generated_dynamo_output_contract',None) else {})}
        if getattr(self,"generated_s3_draft",None) is not None:
            return {"provider":self.provider,"service":self.service,
                    "contract":self.generated_s3_draft["provider_contract"],
                    "fixture_provenance":"generated_by_llm_not_original_benchmark",
                    "draft_sha256":self.generated_s3_draft.get("draft_sha256",self.suite.test_sha256),
                    "test_sha256":self.suite.test_sha256,"cases_sha256":self.generated_s3_draft["cases_sha256"],
                    "wrapper_sha256":self.wrapper_sha256,"reference_image_id":getattr(self,"_ordinary_image_id",None) or self._image_id,
                    **({"coverage_reference_image_id":self._image_id,"provider_dependency_environment":self.generated_s3_draft["reference_environment"]["prepared_base"]}
                       if getattr(self,"_ordinary_image_id",None) else {}),
                    "emulator_image_id":self.session.image_id if self.session else None,
                    "go_sdk_image_id":self.go_sdk.image_id,"go_sdk_helper_sha256":self.go_sdk.helper_sha256,
                    "go_sdk_module":self.go_sdk.sdk_module,"python_replay_verified":self._draft_python_verified,
                    "state_reset_between_cases":True,
                    "audit":("isolated_http_excamera_fixed_write_v1" if getattr(self,"generated_s3_excamera",False) else
                             "isolated_http_large_read_audit_v1" if getattr(self,"generated_s3_model_assets",False) else
                             "isolated_http_append_audit_v1" if self.generated_s3_append else "isolated_http_read_audit_v1"),
                    "audit_worker_sha256":hashlib.sha256(Path(__file__).with_name(
                        ("ProviderS3FixedWriteAuditWorker.py" if getattr(self,"generated_s3_excamera",False) else
                         "ProviderS3LargeReadAuditWorker.py" if getattr(self,"generated_s3_model_assets",False) else
                         "ProviderS3AppendAuditWorker.py" if self.generated_s3_append else "ProviderS3ReadAuditWorker.py")).read_bytes()).hexdigest(),
                    **({"read_audit_worker_sha256":hashlib.sha256(Path(__file__).with_name("ProviderS3ReadAuditWorker.py").read_bytes()).hexdigest()}
                       if self.generated_s3_append or getattr(self,"generated_s3_model_assets",False) else {}),
                    **({"large_read_audit_worker_sha256":hashlib.sha256(Path(__file__).with_name("ProviderS3LargeReadAuditWorker.py").read_bytes()).hexdigest(),
                        "write_key_equivalence":"excamera_exact_keys_v1"} if getattr(self,"generated_s3_excamera",False) else {}),
                    **({"output_equivalence":self.generated_s3_output_contract,"go_independent_runs_required_per_case":2}
                       if getattr(self,"generated_s3_output_contract",None) else {}),
                    **({k:self.generated_s3_draft["reference_environment"][k] for k in ("archive_comparison","range_audit","write_only","numpy_comparison","model_asset_contract")
                        if k in self.generated_s3_draft["reference_environment"]}),
                    "publication_enabled":self.generated_s3_published,"profiling_equivalent":False}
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
