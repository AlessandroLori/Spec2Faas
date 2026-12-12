"""Preparation of profiling workloads, separate from measurement and calibration.

Provider workloads borrow a live, locally revalidated ProviderTestRuntime.
The caller owns that session. No LLM, provider-specific algorithms or resource
sampling belong here. Repeated provider workloads are explicitly admitted;
resource guards are owned by the runner; S3 payloads use ephemeral disk storage.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path


@dataclass(frozen=True)
class ExecutionConfiguration:
    image: str
    flags: tuple[str, ...]
    program: tuple[str, ...]
    scratch_storage: dict | None = None


class ProfilingWorkload:
    """Common staging and execution contract; implementations own no sensors."""

    def stage(self, folders, *, python_harness: Path) -> None:
        raise NotImplementedError

    def execution_configuration(self, language: str, directory: Path) -> ExecutionConfiguration:
        raise NotImplementedError

    def compile_go(self, directory: Path) -> None:
        raise NotImplementedError

    @property
    def disk_backed_tmp(self) -> bool:
        return False

    def before_measurement(self, language: str) -> None:
        pass

    def after_measurement(self, language: str) -> None:
        pass


class StandaloneWorkload(ProfilingWorkload):
    """Preserve the existing standalone layout byte for byte."""

    def __init__(self, *, python_code: str, go_code: str, go_harness: str, entry: str,
                 python_image: str = "python:3.11-alpine", go_image: str = "alpine:3.22",
                 go_gomaxprocs: int | None = 2, compiler=None):
        self.python_code = python_code
        self.go_code = go_code
        self.go_harness = go_harness
        self.entry = entry
        self.images = {"python": python_image, "go": go_image}
        self.go_gomaxprocs = go_gomaxprocs
        self.compiler = compiler

    def stage(self, folders, *, python_harness: Path) -> None:
        (folders["python"] / "function.py").write_text(self.python_code, encoding="utf-8")
        (folders["python"] / "PythonEnergyHarness.py").write_bytes(python_harness.read_bytes())
        (folders["go"] / "function.go").write_text(self.go_code, encoding="utf-8")
        (folders["go"] / "harness.go").write_text(
            self.go_harness.replace("__REDATASET_ENTRY_POINT__", self.entry), encoding="utf-8")

    @staticmethod
    def container_flags(directory: Path, *, writable: bool) -> list[str]:
        """Existing standalone sandbox defaults; no provider dependencies."""
        mount = f"type=bind,src={directory},dst=/work" + ("" if writable else ",readonly")
        return ["--network=none", "--read-only", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "--pids-limit=64",
                "--memory=1g", "--memory-swap=1g", "--cpus=1",
                "--user", f"{os.getuid()}:{os.getgid()}", "--mount", mount,
                "--workdir", "/work", "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m"]

    @staticmethod
    def program(language: str, entry: str) -> tuple[str, ...]:
        if language == "python":
            return ("python", "-I", "/work/PythonEnergyHarness.py", "/work/function.py", entry)
        if language == "go":
            return ("/work/runner",)
        raise ValueError("Invalid language")

    def execution_configuration(self, language: str, directory: Path) -> ExecutionConfiguration:
        flags = self.container_flags(directory, writable=False)
        if language == "go" and self.go_gomaxprocs is not None:
            flags += ["--env", f"GOMAXPROCS={self.go_gomaxprocs}"]
        return ExecutionConfiguration(self.images[language], tuple(flags), self.program(language, self.entry))

    def compile_go(self, directory: Path) -> None:
        if self.compiler is None:
            raise ValueError("Standalone compiler not configured")
        self.compiler(directory)


class ProviderWorkload(ProfilingWorkload):
    """Adapt a supported live provider runtime, with the original event and oracle."""

    # Explicit admission of the seven already revalidated original workloads.
    # New tasks/translated revisions require review before repeated invocations.
    PROFILE_IDENTITIES = {
        'SeBS/master/120.uploader': ('ed3e75e6f8172771201fdff35701fca8357351dd3b3baf229a7d894625e735ea', 'abe808ce1c832b7e04dc878b33823d6a744b8477b233e58a6aff743373f5c037', '2e0cd6bff565d4a28536da697874e4754fbe07ded0c82253ff62f114621f418e'),
        'SeBS/master/130.crud-api': ('1b8899e7290f580232cb02efef13f4c85096e67f9a8088bd653ee46652d8ebe8', '4d785e3be82375e30f9ad4239d833c58b5a1e965b42b139b59dbb61118341ab0', 'ce09719973fd3a17e2c3166154ae7c4477d2f03fbb87d3d0be13f12bf26d332c'),
        'SeBS/master/210.thumbnailer': ('8f168b405b52f3e946a36cbe0701490f279fcecc4a98fc02f097d32b73d40130', 'db31a6387828ca322910e6743d1b2ef8d25f3477ea427a02149c1373af928630', 'bf6b8373c62a074dce260d30032a66ffebb3add2a050c711bd2dce9a02df70d8'),
        'SeBS/master/220.video-processing': ('1cccc4b74535c6fa1367b186f469368cdd0005d50d41be975cb13e9fcabfb426', 'c6aa0ffb993a27921e56c22f6f33ce672d4cbf8fc17a604057f6261f7d87f0dc', '8235c2954090ad2b9e2e167ab90306434f753b9833374f25830032412b8602c6'),
        'SeBS/master/311.compression': ('a126140fc1743f4833678f3685fd668afce516c26c0b6f1f163a4ae93ab88b09', 'a281de6b850f4e9f1f517d120c6d421ec1a536ef4f7c7d8beb886263923fa615', '82b08d47eb2dadcd3e333853fc218a5c975ec437881465922f237da00bf5298e'),
        'SeBS/master/411.image-recognition': ('892d4d1cf1cb93e6769ab990241ea5080686862c2c7bc485168c1f4307040470', 'f5f9a7f5e3e5c0181dd0863d52cd603c5b2536b3fb4ba9cfd5719a1c9d2e6444', '98abd88e7febdeb400a389d401eca5ae9fc645b7dd44ae297bbc0544c3e191a0'),
        'SeBS/master/504.dna-visualisation': ('b9eb53e0f2aac1ead764cc25dc36bc3194a5e2f74a19672c890d544ba9c7dd26', 'a92ddb652949cf2c5759d3dbb28857faa984731414c0a240cb51c3dc2a5624b9', '792ac0fb166386b498563ece52d43a30e45558d0b4922373c2f4609499bb4ba5'),
    }

    # Compression retains a new download directory and ZIP per invocation.
    # Keep validation and the six other workloads on their existing tmpfs.
    DISK_TMP_TASKS = frozenset({"SeBS/master/311.compression"})

    @property
    def disk_backed_tmp(self) -> bool:
        return (self.suite.task_id in self.DISK_TMP_TASKS
                and self.runtime.service == "s3"
                and getattr(self.runtime.session, "persistent_s3", False) is True)

    @classmethod
    def check_profile_configuration(cls, task_id, *, calibration_mode, invocations,
                                    max_invocations, repetitions):
        if (calibration_mode != "timer" or task_id not in cls.PROFILE_IDENTITIES
                or not 2 <= invocations <= max_invocations <= 10_000_000
                or not 1 <= repetitions <= 20):
            raise ValueError("Provider profiling: timer, original attested workload, "
                             "2..10000000 calls, 1..20 replicas required")

    def admit_continuous(self, *, calibration_mode, invocations, max_invocations, repetitions):
        self.check_profile_configuration(self.suite.task_id, calibration_mode=calibration_mode,
            invocations=invocations, max_invocations=max_invocations, repetitions=repetitions)
        if self.PROFILE_IDENTITIES[self.suite.task_id] != (
                self.suite.source_sha256, self.suite.test_sha256, self.go_sha256):
            raise ValueError("Provider timer: identita' del workload non attestata")
        if self.runtime.http_proxy is not None and (not self.runtime.fixture or len(self.runtime.fixture)>2_000_000):
            raise ValueError("Provider timer: fixture HTTP non ammessa")
        session = self.runtime.session
        if self.runtime.service == "s3" and not getattr(session, "persistent_s3", False):
            raise ValueError("Continuous S3 profiling requires isolated persistent disk storage")
        p = self.runtime.profile
        return {"protocol": "provider_continuous_timer_v1",
                "emergency_fraction": p.profiling_emergency_fraction,
                "host_reserve_fraction": 1 - p.profiling_emergency_fraction,
                "disk_backed_s3": self.runtime.service == "s3",
                "disk_backed_tmp": self.disk_backed_tmp,
                "application_memory_limit_bytes": self.memory_limit_bytes,
                "max_invocations": max_invocations}

    def storage_inventory(self):
        return self.runtime.state_setup.profiling_inventory()

    def verify_storage_backend(self):
        """Infrastructure attestation, not an additional application oracle."""
        session = self.runtime.session
        if getattr(session, "persistent_s3", False):
            return session.verify_s3_files(self.storage_inventory())
        return None

    def __init__(self, *, runtime, go_path: Path, revalidation: dict, go_gomaxprocs: int = 2):
        from app.validation.DockerGoRunner import DockerGoRunner
        if not runtime.session or not runtime.session.host_endpoint:
            raise ValueError("Provider workload requires an active session")
        self.runtime = runtime
        self.docker = runtime.docker
        self.suite = runtime.suite
        self.entry = self.suite.entry_point
        self.go_code = go_path.read_bytes()
        self.go_sha256 = hashlib.sha256(self.go_code).hexdigest()
        if (len(self.suite.cases) != 1 or revalidation.get("status") != "passed"
                or revalidation.get("python_cases") != 1 or revalidation.get("go_cases") != 1
                or revalidation.get("test_sha256") != self.suite.test_sha256
                or revalidation.get("go_sha256") != self.go_sha256
                or revalidation.get("method") != "original_provider_oracle"
                or revalidation.get("llm_calls") != 0):
            raise ValueError("Provider workload requires a matching local original-oracle revalidation")
        if hashlib.sha256(runtime.files["function/function.py"]).hexdigest() != self.suite.source_sha256:
            raise ValueError("Provider Python source identity mismatch")
        if type(go_gomaxprocs) is not int or not 1 <= go_gomaxprocs <= 256:
            raise ValueError("Invalid GOMAXPROCS")
        self.go_gomaxprocs = go_gomaxprocs
        self.go_runner = DockerGoRunner(enabled=True, provider_runtime=runtime,
                                         docker_executable=runtime.docker)
        self._images = {}

    @property
    def memory_limit_bytes(self):
        return self.runtime.profile.profiling_memory_limit_mib * 1024**2

    @property
    def cases(self):
        return [list(case.args) for case in self.suite.cases]

    @property
    def auxiliary_containers(self):
        containers = {"provider": self.runtime.session.container_name}
        if self.runtime.http_proxy is not None:
            containers["http_fixture"] = self.runtime.http_proxy.container
        return containers

    def stage(self, folders, *, python_harness: Path) -> None:
        runtime = self.runtime
        problem = self.go_runner.preflight()
        if problem:
            raise RuntimeError(problem)
        # Freeze the images used by this preflight, including the SDK builder.
        self.go_runner.build_image = runtime.go_sdk.image_id
        self._images = {"python": runtime.provenance()["reference_image_id"],
                        "go": self.go_runner.image_identity(runtime.go_runtime_image or self.go_runner.runtime_image)}
        if not self._images["python"] or not self.go_runner.build_image:
            raise RuntimeError("Missing attested provider image")
        runtime.reference_runner.stage_files(folders["python"], runtime.files,
            asset_mode=runtime.state_setup.asset_setup is not None)
        (folders["python"] / "PythonEnergyHarness.py").write_bytes(python_harness.read_bytes())
        self.go_runner.stage_candidate(folders["go"], self.go_code.decode("utf-8"), self.entry)
        if hashlib.sha256((folders["go"] / "function.go").read_bytes()).hexdigest() != self.go_sha256:
            raise RuntimeError("Staged Go identity mismatch")

    def compile_go(self, directory: Path) -> None:
        status, rc, stdout, stderr = self.go_runner.compile_staged(directory, binary="runner")
        if status != "ok" or rc != 0 or not (directory / "runner").is_file():
            raise RuntimeError(f"Profiling Go compilation: {status}, {rc}: "
                               + (stderr or stdout).decode("utf-8", "replace")[-1000:])

    def execution_configuration(self, language: str, directory: Path, *,
                                scratch_volume: str | None = None) -> ExecutionConfiguration:
        if bool(scratch_volume) != self.disk_backed_tmp:
            raise ValueError("Profiling temporary storage does not match workload policy")
        if language not in ("python", "go") or language not in self._images:
            raise ValueError("Workload not staged or invalid language")
        p = self.runtime.profile
        # Same resource profile for both languages. Go SDK and native runtime
        # selection are delegated to the already prepared provider runtime.
        flags = [*self.runtime.runtime_docker_args(), "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", f"--pids-limit={p.pids_limit}",
                 f"--memory={p.profiling_docker_memory}", f"--memory-swap={p.profiling_docker_memory}", "--cpus=1",
                 "--user", f"{os.getuid()}:{os.getgid()}", "--mount",
                 f"type=bind,src={directory},dst=/work,readonly", "--workdir", "/work"]
        if scratch_volume:
            flags += ["--mount", f"type=volume,source={scratch_volume},target=/tmp,volume-nocopy"]
        else:
            flags += ["--tmpfs", f"/tmp:rw,nosuid,nodev,size={p.tmpfs_mib}m"]
        flags += ["--env=" + env for env in p.environment]
        if language == "python":
            flags += ["--env", "AWS_CONFIG_FILE=/work/aws_config.ini"]
            program = ("python", "-I", "/work/PythonEnergyHarness.py", "package:function.function", self.entry)
        else:
            flags += ["--env", f"GOMAXPROCS={self.go_gomaxprocs}",
                      "--env", "SPEC2FAAS_PROFILE_STRICT_STREAM=1"]
            program = ("/work/runner",)
        return ExecutionConfiguration(self._images[language], tuple(flags), program)

    def before_measurement(self, language: str) -> None:
        self.runtime.reset_inputs()

    def validate_preflight(self, language: str, output: dict) -> None:
        answer = self.runtime.validate_output(output)
        if answer["status"] != "passed":
            raise RuntimeError(f"Profiling workload {language}: original oracle failed: "
                               + str(answer.get("error_message") or answer.get("error_type")))

    def after_measurement(self, language: str) -> None:
        self.runtime.reset_inputs()

    def provenance(self) -> dict:
        return {"provider": self.runtime.provenance(), "source_sha256": self.suite.source_sha256,
                "go_sha256": self.go_sha256, "test_sha256": self.suite.test_sha256,
                "images": dict(self._images), "build_image": self.go_runner.build_image,
                "go_gomaxprocs": self.go_gomaxprocs,
                "http_transport": "shared_local_https_proxy" if self.runtime.http_proxy else "none",
                "auxiliary_containers": self.auxiliary_containers,
                "storage_backend": {"service": getattr(self.runtime, "service", None),
                    "mode": "persistent" if getattr(self.runtime.session, "persistent_s3", False) else "memory",
                    "owned_volume": getattr(self.runtime.session, "volume_name", None)},
                "application_tmp": {"mode": "persistent_private_volume" if self.disk_backed_tmp else "tmpfs",
                                    "tmpfs_mib": None if self.disk_backed_tmp else self.runtime.profile.tmpfs_mib},
                "profiling_enabled": False}


class HttpFixtureWorkload(StandaloneWorkload):
    """Standalone HTTPS dependency; use the shared auxiliary-container timer.

    Admit reviewed, fully revalidated GET workloads, not arbitrary URLs or
    unaudited stateful translations. No cloud session or SDK is needed.
    """

    # Same explicit continuous-workload admission policy as ProviderWorkload.
    # The reviewed f09 reference and final LLM revision perform one GET each.
    PROFILE_IDENTITIES = {
        "ReFaaS/f09": (
            "6e8c68409f5e39155b1d6a2e18e423b6f74e60549d1814cf51d7c13d425d9a93",
            "81da411e4500abe6de8b1da27c32eb3eaaec7cb253ac56c12a182d663fc2b568",
            "c510a2b836623d519d83f98f8505cfe0f78abea67f1012eb83ece49cd87791a4",
        ),
    }
    preflight_method = "original_test_oracle"

    @classmethod
    def check_profile_configuration(cls, task_id, *, calibration_mode, invocations,
                                    max_invocations, repetitions):
        if (calibration_mode != "timer" or task_id not in cls.PROFILE_IDENTITIES
                or not 2 <= invocations <= max_invocations <= 10_000_000
                or not 1 <= repetitions <= 20):
            raise ValueError("HTTP profiling requires timer, reviewed workload, 2..10000000 calls, 1..20 replicas")

    @classmethod
    def verify_identity(cls, suite, go_sha256):
        if cls.PROFILE_IDENTITIES.get(suite.task_id) != (
                suite.source_sha256, suite.test_sha256, go_sha256):
            raise ValueError("HTTP timer: identita' del workload non attestata")

    @staticmethod
    def capture_case_id(fixture):
        return Path(fixture.validation_identity()["test_path"]).name

    def __init__(self, *, fixture, suite, python_path: Path, go_path: Path,
                 revalidation: dict, environment: dict, case_id: str,
                 go_gomaxprocs: int = 1):
        from app.validation.DockerGoRunner import DockerGoRunner
        fixture.verify_suite(suite)
        if not fixture.profile_audit:
            raise ValueError("HTTP workload requires an audited fixture session")
        fixture.workload_docker_args()  # require live, isolated fixture
        self.fixture = fixture
        self.docker = fixture.docker
        self.suite = suite
        self.case_id = case_id
        matches = [c for c in suite.cases if c.case_id == case_id]
        if len(matches) != 1 or case_id != self.capture_case_id(fixture):
            raise ValueError("HTTP profiling requires the original captured successful request")
        self.case = matches[0]
        py_bytes, go_bytes = python_path.read_bytes(), go_path.read_bytes()
        self.go_sha256 = hashlib.sha256(go_bytes).hexdigest()
        self.verify_identity(suite, self.go_sha256)
        if (hashlib.sha256(py_bytes).hexdigest() != suite.source_sha256
                or revalidation.get("status") != "passed"
                or revalidation.get("python_cases") != len(suite.cases)
                or revalidation.get("go_cases") != len(suite.cases)
                or revalidation.get("test_sha256") != suite.test_sha256
                or revalidation.get("go_sha256") != self.go_sha256):
            raise ValueError("HTTP workload requires full matching original-suite revalidation")
        py, go = environment.get("python") or {}, environment.get("go") or {}
        for info, digest in ((py, suite.source_sha256), (go, self.go_sha256)):
            if info.get("status") != "completed" or info.get("code_sha256") != digest:
                raise ValueError("HTTP workload environment identity mismatch")
        if (not py.get("python_image") or not go.get("build_image") or not go.get("go_image")
                or not py.get("runtime_image_digest") or not go.get("runtime_image_digest")
                or not go.get("image_digest")):
            raise ValueError("Missing prepared HTTP environment images/digests")
        if type(go_gomaxprocs) is not int or not 1 <= go_gomaxprocs <= 256:
            raise ValueError("Invalid GOMAXPROCS")
        self.image_digests = {"python": py["runtime_image_digest"], "go": go["runtime_image_digest"],
                              "build": go["image_digest"]}
        self.go_runner = DockerGoRunner(enabled=True, docker_executable=self.docker,
            build_image=go["build_image"], runtime_image=go["go_image"],
            go_modules_enabled=go.get("go_modules_enabled", False),
            go_cgo_enabled=go.get("go_cgo_enabled", False), http_fixture=fixture)
        super().__init__(python_code=py_bytes.decode("utf-8"), go_code=go_bytes.decode("utf-8"),
            go_harness=Path(__file__).parents[1].joinpath("validation", "GoHarness.go").read_text(),
            entry=suite.entry_point, python_image=py["python_image"], go_image=go["go_image"],
            go_gomaxprocs=go_gomaxprocs)

    @property
    def cases(self):
        return [list(self.case.args)]

    @property
    def memory_limit_bytes(self):
        return 1024**3

    @property
    def auxiliary_containers(self):
        return {"http_fixture": self.fixture.container}

    def admit_continuous(self, **configuration):
        self.check_profile_configuration(self.suite.task_id, **configuration)
        self.verify_identity(self.suite, self.go_sha256)
        self.fixture.verify_suite(self.suite)
        return {"protocol": "http_fixture_continuous_timer_v1", "emergency_fraction": .8,
                "host_reserve_fraction": .2, "disk_backed_s3": False, "disk_backed_tmp": False,
                "application_memory_limit_bytes": self.memory_limit_bytes,
                "max_invocations": configuration["max_invocations"]}

    def stage(self, folders, *, python_harness: Path) -> None:
        problem = self.go_runner.preflight()
        if problem:
            raise RuntimeError(problem)
        image_identity = self.go_runner.image_identity
        for key, name in (("python", self.images["python"]), ("go", self.images["go"]),
                          ("build", self.go_runner.build_image)):
            if image_identity(name) != self.image_digests[key]:
                raise RuntimeError("Prepared HTTP image changed: " + key)
        self.images = {lang: self.image_digests[lang] for lang in ("python", "go")}
        self.go_runner.build_image = self.image_digests["build"]
        # Record the actual proxy image and staged server, not a mutable tag.
        self.proxy_provenance = self.fixture.profile_provenance()
        super().stage(folders, python_harness=python_harness)
        if (hashlib.sha256((folders["python"] / "function.py").read_bytes()).hexdigest() != self.suite.source_sha256
                or hashlib.sha256((folders["go"] / "function.go").read_bytes()).hexdigest() != self.go_sha256):
            raise RuntimeError("Staged HTTP workload source identity mismatch")

    def compile_go(self, directory: Path) -> None:
        status, rc, stdout, stderr = self.go_runner.compile_staged(directory, binary="runner")
        if status != "ok" or rc != 0 or not (directory / "runner").is_file():
            raise RuntimeError(f"Profiling Go compilation: {status}, {rc}: "
                               + (stderr or stdout).decode("utf-8", "replace")[-1000:])

    def execution_configuration(self, language: str, directory: Path) -> ExecutionConfiguration:
        config = super().execution_configuration(language, directory)
        flags = [flag for flag in config.flags if flag != "--network=none"]
        flags += self.fixture.workload_docker_args()
        if language == "go":
            flags += ["--env", "SPEC2FAAS_PROFILE_STRICT_STREAM=1"]
        return ExecutionConfiguration(config.image, tuple(flags), config.program)

    def before_measurement(self, language: str) -> None:
        self.fixture.workload_docker_args()

    def begin_response_audit(self) -> int:
        return self.fixture.successful_responses()

    def end_response_audit(self, before: int, invocations: int) -> dict:
        after = self.fixture.successful_responses()
        if after - before != invocations:
            raise RuntimeError(f"HTTP profiling: {after-before} successful responses for {invocations} invocations")
        return {"status": "passed", "before": before, "after": after,
                "successful_responses": after-before, "expected_invocations": invocations}

    def storage_inventory(self):
        return {}  # read-only capture, no mutable cloud storage

    def verify_storage_backend(self):
        return None

    def validate_preflight(self, language: str, output) -> None:
        from dataclasses import replace
        from app.validation.ExecutionModels import CaseExecution, ExecutionResult
        from app.validation.OutputComparator import OutputComparator
        tested = replace(self.suite, cases=(self.case,))
        execution = ExecutionResult(candidate_id=tested.candidate_id, test_sha256=tested.test_sha256,
            language=language, code_sha256=self.suite.source_sha256 if language == "python" else self.go_sha256,
            status="completed", cases=(CaseExecution(self.case_id, "returned", output),),
            compile_seconds=0., execution_seconds=0.)
        checked = OutputComparator().compare(tested, execution, json_transport=True)
        if not checked.passed:
            raise RuntimeError(f"HTTP profiling {language}: original oracle failed: " + str(checked.error_message or checked.status))

    def provenance(self):
        return {"http_fixture": self.fixture.validation_identity(), "source_sha256": self.suite.source_sha256,
                "go_sha256": self.go_sha256, "test_sha256": self.suite.test_sha256,
                "case_id": self.case_id, "response_audit": "one_successful_proxy_response_per_invocation",
                "proxy": self.proxy_provenance,
                "images": dict(self.images), "build_image": self.go_runner.build_image,
                "go_gomaxprocs": self.go_gomaxprocs, "auxiliary_containers": self.auxiliary_containers,
                "profiling_enabled": False}
