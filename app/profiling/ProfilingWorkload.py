"""Preparation of profiling workloads, separate from measurement and calibration.

Provider workloads borrow a live, locally revalidated ProviderTestRuntime.
The caller owns that session. No LLM, provider-specific algorithms or resource
sampling belong here. Repeated provider workloads are explicitly admitted;
resource guards are owned by the runner; S3 payloads use ephemeral disk storage.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from collections import Counter
import json
import hashlib
import os
import posixpath
from pathlib import Path

from app.providers.ProviderHttpFixture import ProviderHttpFixture
from app.providers.ProviderRuntimeProfile import THREAD_ENV
from app.validation.LocalAssets import stage_assets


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
                 go_gomaxprocs: int | None = 2, compiler=None, local_assets=()):
        self.python_code = python_code
        self.go_code = go_code
        self.go_harness = go_harness
        self.entry = entry
        self.images = {"python": python_image, "go": go_image}
        self.go_gomaxprocs = go_gomaxprocs
        self.compiler = compiler
        self.local_assets = tuple(local_assets)

    def stage(self, folders, *, python_harness: Path) -> None:
        (folders["python"] / "function.py").write_text(self.python_code, encoding="utf-8")
        (folders["python"] / "PythonEnergyHarness.py").write_bytes(python_harness.read_bytes())
        (folders["go"] / "function.go").write_text(self.go_code, encoding="utf-8")
        (folders["go"] / "harness.go").write_text(
            self.go_harness.replace("__REDATASET_ENTRY_POINT__", self.entry), encoding="utf-8")
        for folder in folders.values():
            stage_assets(folder, self.local_assets)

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
        if language == "python":
            flags += ["--env=" + env for env in THREAD_ENV]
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
        from app.providers.GeneratedS3Inputs import GENOME_CONTRACTS, VIDEO_DECODE, ML_GENERATE
        from app.providers.S3SpecializedOutputs import ML_TRAIN, fixture_kind
        contract=getattr(self.runtime,"generated_s3_output_contract",None)
        source=getattr(self.runtime,"source",None)
        # Original handlers retain per-invocation local files. Apply equivalent
        # isolated disk scratch to both languages rather than grow tmpfs RSS.
        retained_files=(contract in (*GENOME_CONTRACTS,VIDEO_DECODE,ML_GENERATE)
                        or getattr(self,"model_assets",False)
                        or (getattr(self,"generated_s3",False) and source is not None
                            and fixture_kind(source)==ML_TRAIN))
        return ((self.suite.task_id in self.DISK_TMP_TASKS or retained_files)
                and self.runtime.service == "s3"
                and getattr(self.runtime.session, "persistent_s3", False) is True)

    @classmethod
    def check_profile_configuration(cls, task_id, *, calibration_mode, invocations,
                                    max_invocations, repetitions, generated_s3=False, generated_dynamo=False):
        if (calibration_mode != "timer" or (not (generated_s3 or generated_dynamo) and task_id not in cls.PROFILE_IDENTITIES)
                or not 2 <= invocations <= max_invocations <= 10_000_000
                or not 1 <= repetitions <= 20):
            raise ValueError("Provider profiling: timer, original attested workload, "
                             "2..10000000 calls, 1..20 replicas required")

    def admit_continuous(self, *, calibration_mode, invocations, max_invocations, repetitions):
        self.check_profile_configuration(self.suite.task_id, calibration_mode=calibration_mode,
            invocations=invocations, max_invocations=max_invocations, repetitions=repetitions,
            generated_s3=getattr(self,"generated_s3",False),generated_dynamo=getattr(self,"generated_dynamo",False))
        if not (getattr(self, "generated_s3", False) or getattr(self,"generated_dynamo",False)) and self.PROFILE_IDENTITIES[self.suite.task_id] != (
                self.suite.source_sha256, self.suite.test_sha256, self.go_sha256):
            raise ValueError("Provider timer: identita' del workload non attestata")
        if self.runtime.http_proxy is not None and (not self.runtime.fixture or len(self.runtime.fixture)>2_000_000):
            raise ValueError("Provider timer: fixture HTTP non ammessa")
        session = self.runtime.session
        if self.runtime.service == "s3" and not getattr(session, "persistent_s3", False):
            raise ValueError("Continuous S3 profiling requires isolated persistent disk storage")
        if (getattr(self, "generated_s3", False) or getattr(self,"generated_dynamo",False)) and self._profile_counters is None:
            raise ValueError("Generated provider profiling requires a continuous audit")
        p = self.runtime.profile
        append_policy = {}
        if getattr(self,"fixed_assets",False):
            append_policy={"storage_policy":"fresh_seed_per_point_exact_key_overwrites",
                           "expected_writes_per_invocation":len(self.oracle["s3_writes"]),
                           "executable_cache":"cold_first_then_optional_verified_full_read"}
        elif getattr(self,"generated_s3_append",False):
            from app.providers.ProviderS3AppendAuditWorker import MAX_OBJECT_BYTES
            from app.providers.ProviderProfileAuditWorker import MAX_PROFILE_OBJECTS, MAX_PROFILE_BYTES
            seed = self._append_seed_summary()
            writes = len(self.oracle["s3_writes"])
            if writes:
                limit = min((MAX_PROFILE_OBJECTS-seed["objects"])//writes,
                            (MAX_PROFILE_BYTES-seed["bytes"])//(writes*MAX_OBJECT_BYTES))
                if max_invocations > limit:
                    raise ValueError(f"Append profiling --max-invocations must be at most {limit} for the selected case")
            append_policy = {"storage_policy":"fresh_seed_per_point_growing_append_only",
                             "max_objects_per_point":MAX_PROFILE_OBJECTS,"max_payload_bytes_per_point":MAX_PROFILE_BYTES,
                             "expected_writes_per_invocation":writes}
        if getattr(self,"generated_dynamo",False):
            if max_invocations>self.dynamo_profile.limit:
                raise ValueError(f"DynamoDB profiling --max-invocations must be at most {self.dynamo_profile.limit} for this case")
            append_policy={"storage_policy":("fresh_seed_per_point_growing_uuid_items" if self.dynamo_profile.random
                                           else "fresh_seed_per_point_absolute_crud_fixed_point"),
                           "expected_operations_per_invocation":len(self.dynamo_profile.trace),
                           "max_new_uuid_items":self.dynamo_profile.max_ids}
        return {"protocol": ("excamera_fixed_write_audited_timer_v1" if getattr(self,"fixed_assets",False) else "generated_dynamodb_audited_timer_v1" if getattr(self,"generated_dynamo",False) else "generated_s3_append_audited_timer_v1" if getattr(self,"generated_s3_append",False)
                             else "generated_s3_audited_timer_v1" if getattr(self, "generated_s3", False) else "provider_continuous_timer_v1"),
                **append_policy,
                "emergency_fraction": p.profiling_emergency_fraction,
                "host_reserve_fraction": 1 - p.profiling_emergency_fraction,
                "disk_backed_s3": self.runtime.service == "s3",
                "disk_backed_tmp": self.disk_backed_tmp,
                "application_memory_limit_bytes": self.memory_limit_bytes,
                "max_invocations": max_invocations}

    def _append_seed_summary(self):
        from app.providers.GeneratedS3Inputs import fixture_inventory, inventory_digest,object_bytes
        objects = [o for b in self.oracle["s3"]["buckets"] for o in b["objects"]]
        return {"objects":len(objects),"bytes":sum(len(object_bytes(o)) for o in objects),
                "state_sha256":inventory_digest(fixture_inventory(self.oracle["s3"]))}

    def storage_inventory(self):
        if getattr(self,"generated_dynamo",False):
            if self._dynamo_final is not None: return dict(self._dynamo_final)
            if self.runtime.generated_reference.state.snapshot()!=self.dynamo_profile.seed:
                raise RuntimeError("DynamoDB profiling did not start from the exact seed")
            return self.dynamo_profile.summary(self.dynamo_profile.seed)
        if getattr(self,"fixed_assets",False):
            if self._append_final is not None: return dict(self._append_final)
            if self.runtime.generated_reference.state.snapshot()!=self._fixed_inventory:
                raise RuntimeError("ExCamera profiling did not start from the exact derived seed")
            return self._fixed_summary(self._fixed_inventory)
        if getattr(self,"generated_s3_append",False):
            if self._append_final is not None:
                return dict(self._append_final)
            from app.providers.GeneratedS3Inputs import fixture_inventory
            if self.runtime.generated_reference.state.snapshot() != fixture_inventory(self.oracle["s3"]):
                raise RuntimeError("Append profiling did not start from the exact seed")
            return self._append_seed_summary()
        if getattr(self, "generated_s3", False):
            from app.providers.GeneratedS3Inputs import fixture_inventory, inventory_digest,object_bytes
            actual = self.runtime.generated_reference.state.snapshot()
            if actual != fixture_inventory(self.oracle["s3"]):
                raise RuntimeError("Generated S3 profiling changed the seeded state")
            objects = [o for b in self.oracle["s3"]["buckets"] for o in b["objects"]]
            from app.providers.GeneratedS3Inputs import fixture_sizes
            return {"objects": len(objects), "bytes": sum(sum(v.values()) for v in fixture_sizes(self.oracle["s3"]).values()),
                    "state_sha256": inventory_digest(actual)}
        return self.runtime.state_setup.profiling_inventory()

    def verify_storage_backend(self):
        """Infrastructure attestation, not an additional application oracle."""
        session = self.runtime.session
        if getattr(session, "persistent_s3", False):
            return session.verify_s3_files(self.storage_inventory())
        return None

    def __init__(self, *, runtime, go_path: Path, revalidation: dict, go_gomaxprocs: int = 2, case_id=None):
        from app.validation.DockerGoRunner import DockerGoRunner
        if not runtime.session or not runtime.session.host_endpoint:
            raise ValueError("Provider workload requires an active session")
        self.runtime = runtime
        self.docker = runtime.docker
        self.suite = runtime.suite
        self.entry = self.suite.entry_point
        self.generated_s3 = getattr(runtime, "generated_s3_draft", None) is not None
        self.generated_dynamo=getattr(runtime,"generated_dynamo_draft",None) is not None
        self._dynamo_final=None
        self.generated_s3_append = bool(getattr(runtime,"generated_s3_append",False))
        self.model_assets=bool(getattr(runtime,"generated_s3_model_assets",False))
        self.fixed_assets=bool(getattr(runtime,"generated_s3_excamera",False))
        from app.providers.GeneratedS3Inputs import RETURNED_CHUNK_KEYS, GENOME_CONTRACTS, GENOME_INDIVIDUALS, VIDEO_DECODE, ML_GENERATE
        self.output_contract=getattr(runtime,"generated_s3_output_contract",None)
        self.chunk_output=self.output_contract==RETURNED_CHUNK_KEYS
        self.specialized_output=self.output_contract in (*GENOME_CONTRACTS,VIDEO_DECODE,ML_GENERATE)
        self.write_only=self.output_contract==ML_GENERATE
        self.allow_ranges=self.output_contract==GENOME_INDIVIDUALS
        self._append_inventory = None
        if self.output_contract and not (self.chunk_output or self.specialized_output or self.fixed_assets):
            raise ValueError("Unknown continuous output equivalence contract")
        self._append_final = None
        self._profile_counters = self._profile_proxy = self._preflight_start = None
        expected_method = self.preflight_method
        if self.generated_dynamo:
            from app.providers.DynamoProfiling import DynamoProfileOracle
            selected=[case for case in self.suite.cases if case.case_id==case_id]
            if not runtime.generated_dynamo_published or len(selected)!=1:
                raise ValueError("Select exactly one published DynamoDB case with --profile-case-id")
            self.selected_case=selected[0]
            self.oracle=runtime._draft_cases[case_id]
            self.dynamo_profile=DynamoProfileOracle(self.oracle,random=bool(getattr(runtime,"generated_dynamo_output_contract",None)))
        elif getattr(self, "generated_s3", False):
            selected = [case for case in self.suite.cases if case.case_id == case_id]
            if not runtime.generated_s3_published or len(selected) != 1:
                raise ValueError("Select exactly one published S3 case with --profile-case-id")
            self.selected_case = selected[0]
            self.oracle = runtime._draft_cases[case_id]
            if not self.write_only and not any(b["objects"] for b in self.oracle["s3"]["buckets"]):
                raise ValueError("Persistent S3 profiling requires at least one seeded object")
            if self.specialized_output and not self.generated_s3_append:
                raise ValueError("Specialized output profiling requires an append oracle")
            if self.write_only and (self.oracle["s3_reads"] or len(self.oracle["s3"]["buckets"])!=1
                                    or self.oracle["s3"]["buckets"][0]["objects"]):
                raise ValueError("Write-only profiling requires one empty bucket and no reads")
            if self.generated_s3_append:
                self._append_prefixes = {}
                for read in self.oracle["s3_reads"]:
                    if read["operation"] == "ListObjectsV2":
                        self._append_prefixes.setdefault(read["Bucket"],[]).append(read.get("Prefix",""))
                # The physical key has a random suffix before its extension.
                # Conservatively disallow any possible overlap with a listing.
                for write in self.oracle["s3_writes"]:
                    if self.chunk_output:
                        from app.providers.GeneratedS3Inputs import chunk_profile_expected_key
                        fixed = chunk_profile_expected_key(list(self.selected_case.args),write["Bucket"],write["Key"]).removesuffix("@chunk")
                    else:
                        stem, _ = posixpath.splitext(write["Key"])
                        fixed = stem + "."
                    if any(fixed.startswith(p) or p.startswith(fixed)
                           for p in self._append_prefixes.get(write["Bucket"],())):
                        raise ValueError("Append profiling requires writes disjoint from all input listing prefixes")
        elif case_id is not None:
            raise ValueError("Original provider profiling uses its attested single case")
        self.go_code = go_path.read_bytes()
        self.go_sha256 = hashlib.sha256(self.go_code).hexdigest()
        if ((not (self.generated_s3 or self.generated_dynamo) and len(self.suite.cases) != 1) or revalidation.get("status") != "passed"
                or revalidation.get("python_cases") != len(self.suite.cases) or revalidation.get("go_cases") != len(self.suite.cases)
                or revalidation.get("test_sha256") != self.suite.test_sha256
                or revalidation.get("go_sha256") != self.go_sha256
                or revalidation.get("method") != expected_method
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
        return [list(self.selected_case.args)] if (getattr(self, "generated_s3", False) or getattr(self,"generated_dynamo",False)) else [list(case.args) for case in self.suite.cases]

    @property
    def auxiliary_containers(self):
        containers = {"provider": self.runtime.session.container_name}
        if self.runtime.http_proxy is not None:
            containers["http_fixture"] = self.runtime.http_proxy.container
        if getattr(self,"_profile_proxy",None) is not None:
            containers[self.audit_role] = self._profile_proxy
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
            asset_mode=(not (self.generated_s3 or self.generated_dynamo) and runtime.state_setup.asset_setup is not None))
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
            flags += ["--tmpfs", f"/tmp:rw,nosuid,nodev,{'exec,' if getattr(self,'fixed_assets',False) else ''}size={p.tmpfs_mib}m"]
        flags += ["--env=" + env for env in (p.python_runtime_environment if language == "python" else p.environment)]
        if language == "python":
            flags += ["--env", "AWS_CONFIG_FILE=/work/aws_config.ini"]
            program = ("python", "-I", "/work/PythonEnergyHarness.py", "package:function.function", self.entry)
        else:
            flags += ["--env", f"GOMAXPROCS={self.go_gomaxprocs}",
                      "--env", "SPEC2FAAS_PROFILE_STRICT_STREAM=1"]
            program = ("/work/runner",)
        return ExecutionConfiguration(self._images[language], tuple(flags), program)

    @property
    def audit_role(self):
        if getattr(self,"generated_dynamo",False): return "dynamodb_audit"
        if getattr(self,"fixed_assets",False): return "s3_fixed_audit"
        if getattr(self,"generated_s3",False):
            return "s3_append_audit" if getattr(self,"generated_s3_append",False) else "s3_read_audit"
        return None

    @property
    def preflight_invocations(self):
        return 2 if getattr(self,"generated_dynamo",False) or getattr(self,"fixed_assets",False) else 1

    def _fixed_summary(self, inventory):
        from app.providers.GeneratedS3Inputs import inventory_digest
        state=self.runtime.generated_reference.state
        sizes={b:{o['Key']:o['Size'] for o in state._objects(b)} for b in inventory}
        if any(set(sizes[b])!=set(rows) for b,rows in inventory.items()):
            raise RuntimeError("ExCamera profile storage size inventory mismatch")
        return {"objects":sum(map(len,inventory.values())),
                "bytes":sum(sum(rows.values()) for rows in sizes.values()),
                "state_sha256":inventory_digest(inventory)}

    def _capture_fixed_seed(self):
        """One verified prerequisite execution outside the proxy and measurement."""
        from app.providers.GeneratedS3Inputs import fixture_sizes,excamera_seed_evidence,inventory_digest
        reference=self.runtime.generated_reference
        args=list(self.selected_case.args)
        inventory,seed=reference.prepare_case(args,self.oracle['s3'])
        if seed!=self.oracle.get('s3_seed') or inventory_digest(inventory)!=self.oracle['s3_initial_state_sha256']:
            raise RuntimeError("ExCamera profile seed differs from the published oracle")
        sizes=(excamera_seed_evidence(args,self.output_contract,seed)[1] if seed is not None
               else fixture_sizes(self.oracle['s3']))
        payloads={}
        for b,objects in inventory.items():
            payloads[b]={}
            for k,sha in objects.items():
                size=sizes[b][k]
                body=reference.state.client.get_object(Bucket=b,Key=k)['Body']
                try:data=body.read(size+1)
                finally:body.close()
                if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:
                    raise RuntimeError("ExCamera profile seed bytes differ from oracle")
                payloads[b][k]=data
        self._fixed_inventory=inventory;self._fixed_payloads=payloads;self._fixed_sizes=sizes
        self._fixed_outputs={b:{} for b in inventory}
        for row in self.oracle['s3_writes']:
            self._fixed_outputs[row['Bucket']][row['Key']]=row['sha256']
        event=args[0]
        self._fixed_cached={b:[k for k in objects if k in
            {event['input_bucket']+'/'+n for n in ('vpxenc','xc-dump','xc-terminate-chunk','xc-enc')}]
            for b,objects in inventory.items()}

    def _reset_fixed_seed(self):
        state=self.runtime.generated_reference.state
        for b in state._buckets():
            for o in state._objects(b):state.client.delete_object(Bucket=b,Key=o['Key'])
            state.client.delete_bucket(Bucket=b)
        for b,rows in self._fixed_payloads.items():
            state.client.create_bucket(Bucket=b)
            for k,payload in rows.items():state.client.put_object(Bucket=b,Key=k,Body=payload)
        if state.snapshot()!=self._fixed_inventory:
            raise RuntimeError("ExCamera profile seed reset failed")
        self._append_final=None

    @contextmanager
    def profile_audit(self):
        if getattr(self,"generated_dynamo",False):
            state=self.runtime.generated_reference.state
            state.reset_fixture(self.oracle["dynamodb"])
            policy=self.dynamo_profile.policy()
            if len(json.dumps(policy,ensure_ascii=True).encode())>100000:
                raise ValueError("DynamoDB profile trace exceeds proxy configuration budget")
            with self.runtime.session.dynamodb_audit(image=self.runtime.reference_execution_image,
                    physical=state.physical_schema(),profile_policy=policy) as (name,counters):
                self._profile_proxy,self._profile_counters=name,counters
                try: yield
                finally: self._profile_proxy=self._profile_counters=None
            return
        if not getattr(self, "generated_s3", False):
            yield
            return
        if getattr(self,"fixed_assets",False):
            self._capture_fixed_seed()
            try:
                with self.runtime.session.s3_read_audit(image=self.runtime.reference_execution_image,
                        continuous=True,large_read_objects=self._fixed_sizes,
                        fixed_write_keys={b:sorted(rows) for b,rows in self._fixed_outputs.items()},
                        fixed_profile={'cached':self._fixed_cached,'hashes':self._fixed_outputs}) as (name,counters):
                    self._profile_proxy,self._profile_counters=name,counters
                    try:yield
                    finally:self._profile_proxy=self._profile_counters=None
            finally:self._fixed_payloads=None
            return
        options = ({"append_fixture":self.oracle["s3"],"append_read_prefixes":self._append_prefixes}
                   if getattr(self,"generated_s3_append",False) else {})
        if getattr(self,"model_assets",False):
            from app.providers.GeneratedS3Inputs import fixture_sizes
            options["large_read_objects"]=fixture_sizes(self.oracle["s3"])
        if getattr(self,"write_only",False): options["write_only"]=True
        if getattr(self,"allow_ranges",False): options["allow_ranges"]=True
        with self.runtime.session.s3_read_audit(image=self.runtime.reference_execution_image,
                                                continuous=True,**options) as (name, counters):
            self._profile_proxy, self._profile_counters = name, counters
            try:
                yield
            finally:
                self._profile_proxy = self._profile_counters = None

    def begin_response_audit(self):
        return self._profile_counters()

    def end_response_audit(self, before, invocations):
        if getattr(self,"generated_dynamo",False):
            from app.providers.ProviderProfileAuditWorker import MAX_IDS,MAX_BYTES
            after=self._profile_counters()
            state=self.runtime.generated_reference.state
            actual=(state.snapshot(max_items=MAX_IDS,max_bytes=MAX_BYTES) if self.dynamo_profile.random
                    else state.snapshot())
            result=self.dynamo_profile.verify_window(before,after,invocations,actual)
            self._dynamo_final=self.dynamo_profile.summary(actual)
            return result
        from app.providers.GeneratedS3Inputs import fixture_inventory, verified_reads
        after = self._profile_counters()
        if getattr(self,"fixed_assets",False):
            from app.providers.ProviderS3FixedWriteAuditWorker import verify_profile_window
            result=verify_profile_window(before,after,invocations,len(self.oracle['s3_writes']))
            actual=self.runtime.generated_reference.state.snapshot()
            expected={b:{**objects,**self._fixed_outputs[b]} for b,objects in self._fixed_inventory.items()}
            if actual!=expected:
                raise RuntimeError("ExCamera profiling fixed outputs or immutable seed differ from oracle")
            self._append_final=self._fixed_summary(actual)
            result['storage_backend_proof']=self.verify_storage_backend()
            return result
        if getattr(self,"model_assets",False):
            from app.providers.ProviderS3LargeReadAuditWorker import verify_profile_window
            from app.providers.GeneratedS3Inputs import fixture_sizes
            try:
                result=verify_profile_window(before,after,invocations,fixture_sizes(self.oracle["s3"]))
            except ValueError as exc:
                raise RuntimeError("Continuous large S3 audit: "+str(exc)) from exc
            if result["logical_reads"]!=self.oracle["s3_reads"]:
                raise RuntimeError("Continuous large S3 audit differs from validated logical reads")
            self.storage_inventory()
            return result
        append_mode = getattr(self,"generated_s3_append",False)
        if append_mode:
            self._append_final = None
            self._check_append_start(before)
            append_after = after
            before, after = before["counts"], after["counts"]
        observed = Counter()
        distinct = []
        heads = puts = 0
        if type(invocations) is not int or invocations <= 0 or any(after.get(k, 0) < v for k, v in before.items()):
            raise RuntimeError("S3 aggregate audit counter regressed")
        def key(record):
            record = dict(record)
            if record["operation"] == "ListObjectsV2":
                record.setdefault("Prefix", "")
            return json.dumps(record, sort_keys=True)
        for k, total in after.items():
            n = total - before.get(k, 0)
            if n:
                r = json.loads(k)
                if append_mode and r.get("operation") == "PutObject":
                    if (set(r) != {"operation","status"} or type(r["status"]) is not int
                            or not 200 <= r["status"] < 300):
                        raise RuntimeError("Append profiling observed failed PutObject")
                    puts += n
                    continue
                distinct.append(r)
                if r.get("operation") == "HeadObject":
                    heads += n
                else:
                    observed[key(r)] += n
        try:
            if getattr(self,"write_only",False):
                if distinct: raise ValueError("Write-only profiling observed non-PutObject requests")
            else:
                verified_reads(distinct, fixture_inventory(self.oracle["s3"]))
                if not getattr(self,"allow_ranges",False) and any("Range" in r for r in distinct):
                    raise ValueError("Unexpected range evidence")
        except ValueError as exc:
            raise RuntimeError("Continuous S3 audit: " + str(exc)) from exc
        expected = Counter(key(r) for r in self.oracle["s3_reads"])
        if observed != Counter({k: n * invocations for k, n in expected.items()}):
            raise RuntimeError("Continuous S3 audit: read counts differ from validated case")
        result = {"status": "passed", "invocations": invocations,
                  "verified_reads": sum(observed.values()), "head_requests": heads,
                  "counts": dict(observed), "protocol": "aggregate_read_counts_v1"}
        if append_mode:
            result.update(self._verify_append_inventory(append_after, invocations, puts))
        return result

    def _check_append_start(self, counters):
        from app.providers.GeneratedS3Inputs import fixture_inventory
        from app.providers.ProviderProfileAuditWorker import keys_digest
        seed = self._append_seed_summary()
        if (counters["counts"] or counters.get("overflow") is not False
                or counters["keys_sha256"] != keys_digest(fixture_inventory(self.oracle["s3"]))
                or any(counters[k] != seed[k] for k in ("objects","bytes"))):
            raise RuntimeError("Append audit was not reset to the exact seed")

    def _verify_append_inventory(self, counters, invocations, puts):
        from app.providers.GeneratedS3Inputs import (fixture_inventory, inventory_digest, logical_upload_key,
                                                     chunk_profile_key, chunk_profile_expected_key)
        from app.providers.ProviderProfileAuditWorker import keys_digest
        if counters.get("overflow") is not False or puts != len(self.oracle["s3_writes"])*invocations:
            raise RuntimeError("Append profiling write counts differ from validated case")
        from app.providers.GeneratedS3Inputs import archive_output, ML_GENERATE
        initial=fixture_inventory(self.oracle["s3"])
        contract=getattr(self,"output_contract",None)
        try:
            actual = self.runtime.generated_reference.state.profiling_snapshot(
                **({"archive_seed":initial} if archive_output(contract) else
                   {"npy_seed":initial} if contract==ML_GENERATE else {}))
        except ValueError as exc:
            raise RuntimeError("Append profiling invalid stored content: "+str(exc)) from exc
        final=actual["inventory"]
        if (set(initial) != set(final) or counters["keys_sha256"] != keys_digest(final)
                or any(counters[k] != actual[k] for k in ("objects","bytes"))):
            raise RuntimeError("Append profiling physical keys or bytes differ from successful requests")
        writes = Counter()
        for bucket, seed in initial.items():
            if any(final[bucket].get(k) != h for k,h in seed.items()):
                raise RuntimeError("Append profiling changed seeded storage")
            for key, sha in final[bucket].items():
                if key not in seed:
                    try:
                        logical = (chunk_profile_key(list(self.selected_case.args),bucket,key)
                                   if getattr(self,"chunk_output",False) else logical_upload_key(key))
                    except ValueError as exc:
                        raise RuntimeError("Append profiling invalid physical write: "+str(exc)) from exc
                    writes[(bucket,logical,sha)] += 1
        expected = Counter((w["Bucket"],
                            chunk_profile_expected_key(list(self.selected_case.args),w["Bucket"],w["Key"])
                            if getattr(self,"chunk_output",False) else w["Key"],w["sha256"])
                           for w in self.oracle["s3_writes"])
        if writes != Counter({k:v*invocations for k,v in expected.items()}):
            raise RuntimeError("Append profiling logical writes or stored contents differ from validated case")
        self._append_final = {"objects":actual["objects"],"bytes":actual["bytes"],
                              "state_sha256":inventory_digest(final)}
        self._append_inventory = final
        return {"protocol":("aggregate_returned_chunk_effects_v1" if getattr(self,"chunk_output",False)
                            else "aggregate_specialized_append_effects_v1" if getattr(self,"specialized_output",False)
                            else "aggregate_append_effects_v1"),"verified_writes":puts,
                "physical_keys_sha256":counters["keys_sha256"],
                "logical_writes":[{"Bucket":b,"Key":k,"sha256":h,"count":n}
                                  for (b,k,h),n in sorted(writes.items())],
                "storage_backend_proof":self.verify_storage_backend()}

    @property
    def preflight_method(self):
        if getattr(self,"generated_dynamo",False): return "generated_dynamodb_oracle"
        if getattr(self,"generated_s3_append",False):
            return "generated_s3_append_oracle"
        return "generated_s3_read_only_oracle" if getattr(self, "generated_s3", False) else "original_provider_oracle"

    def before_measurement(self, language: str) -> None:
        if getattr(self,"generated_dynamo",False):
            self._dynamo_final=None
            self.runtime.generated_reference.state.reset_profile(self.oracle["dynamodb"])
            self._preflight_start=self._profile_counters(reset=True)
            if self._preflight_start!={"matched":0,"bad":False,"ids":[]}:
                raise RuntimeError("DynamoDB audit was not reset")
            return
        if getattr(self, "generated_s3", False):
            if getattr(self,"fixed_assets",False):
                self._reset_fixed_seed()
                if self._profile_counters(reset=True)!={}:
                    raise RuntimeError("ExCamera profile audit reset failed")
            elif getattr(self,"generated_s3_append",False):
                self._append_final = self._append_inventory = None
                self.runtime.generated_reference.state.reset(self.oracle["s3"],profiling=True)
                self._check_append_start(self._profile_counters(reset=True))
            else:
                self.runtime.generated_reference.state.reset(self.oracle["s3"])
            self._preflight_start = self.begin_response_audit()
        else:
            self.runtime.reset_inputs()

    def validate_preflight(self, language: str, output: dict) -> None:
        if getattr(self,"generated_dynamo",False):
            before=self._preflight_start
            self.end_response_audit(before,1)
            after=self._profile_counters()
            self.dynamo_profile.verify_output(output,before,after)
            self._preflight_start=after
            return
        if getattr(self, "generated_s3", False):
            from app.validation.PythonReferenceWorker import equivalent_generated_json
            if getattr(self,"fixed_assets",False):
                if not equivalent_generated_json(output,self.selected_case.expected):
                    raise RuntimeError("ExCamera profiling return differs from the original event")
                self.end_response_audit(self._preflight_start,1)
                self._preflight_start=self._profile_counters()
            elif getattr(self,"chunk_output",False):
                from app.providers.GeneratedS3Inputs import bind_chunk_output, fixture_inventory
                # Audit successful physical keys and bytes first; then bind the
                # actual returned descriptors to those keys in this single call.
                self.end_response_audit(self._preflight_start,1)
                initial = fixture_inventory(self.oracle["s3"])
                final = self._append_inventory
                puts = {(bucket,key) for bucket,items in final.items() for key in items.keys()-initial[bucket].keys()}
                try:
                    normalized,writes = bind_chunk_output(list(self.selected_case.args),output,initial,final,puts)
                except ValueError as exc:
                    raise RuntimeError("Chunk profiling preflight identifier binding: "+str(exc)) from exc
                if (not equivalent_generated_json(normalized,self.selected_case.expected)
                        or writes != self.oracle["s3_writes"]):
                    raise RuntimeError("Chunk profiling preflight order or content differs from validated case")
            elif getattr(self,"specialized_output",False):
                from app.providers.GeneratedS3Inputs import observed_append_output, fixture_inventory
                # A single preflight invocation, with an empty audit window.
                # Actual successful key set and read counts are independently
                # checked by end_response_audit before binding its return value.
                self.end_response_audit(self._preflight_start,1)
                initial=fixture_inventory(self.oracle["s3"])
                final=self._append_inventory
                puts=[{"operation":"PutObject","status":200,"Bucket":b,"Key":k}
                      for b,objects in final.items() for k in sorted(objects.keys()-initial[b].keys())]
                try:
                    normalized,effects=observed_append_output(self.output_contract,list(self.selected_case.args),
                        output,self.oracle["s3_reads"]+puts,initial,final)
                except ValueError as exc:
                    raise RuntimeError("Specialized profiling preflight identifier binding: "+str(exc)) from exc
                if (not equivalent_generated_json(normalized,self.selected_case.expected)
                        or any(effects[k]!=self.oracle[k] for k in ("s3_writes","s3_initial_state_sha256","s3_effects_sha256"))):
                    raise RuntimeError("Specialized profiling preflight differs from validated case")
            else:
                if not equivalent_generated_json(output, self.selected_case.expected):
                    raise RuntimeError("Generated S3 profiling output differs from validated case")
                self.end_response_audit(self._preflight_start, 1)
            self.storage_inventory()
        else:
            answer = self.runtime.validate_output(output)
            if answer["status"] != "passed":
                raise RuntimeError(f"Profiling workload {language}: original oracle failed: "
                                   + str(answer.get("error_message") or answer.get("error_type")))

    def after_measurement(self, language: str) -> None:
        if getattr(self,"generated_dynamo",False): return
        if getattr(self,"generated_s3_append",False):
            # validate_preflight/end_response_audit already inspected the state.
            # Do not mask an audit failure during cleanup; the next point seeds
            # again, and the owned volume is removed when the session closes.
            return
        if getattr(self, "generated_s3", False):
            self.storage_inventory()
        else:
            self.runtime.reset_inputs()

    def provenance(self) -> dict:
        return {"provider": self.runtime.provenance(), "source_sha256": self.suite.source_sha256,
                "go_sha256": self.go_sha256, "test_sha256": self.suite.test_sha256,
                "images": dict(self._images), "build_image": self.go_runner.build_image,
                "go_gomaxprocs": self.go_gomaxprocs,
                "http_transport": ("shared_excamera_fixed_write_proxy" if getattr(self,"fixed_assets",False) else "shared_dynamodb_audit_proxy" if getattr(self,"generated_dynamo",False) else "shared_append_s3_proxy" if getattr(self,"generated_s3_append",False) else
                                   "shared_read_only_s3_proxy" if getattr(self,"generated_s3",False) else
                                   "shared_local_https_proxy" if self.runtime.http_proxy else "none"),
                "auxiliary_containers": self.auxiliary_containers,
                "storage_backend": {"service": getattr(self.runtime, "service", None),
                    "mode": "persistent" if getattr(self.runtime.session, "persistent_s3", False) else "memory",
                    "owned_volume": getattr(self.runtime.session, "volume_name", None)},
                "application_tmp": {"mode": "persistent_private_volume" if self.disk_backed_tmp else "tmpfs",
                                    "tmpfs_mib": None if self.disk_backed_tmp else self.runtime.profile.tmpfs_mib},
                "profiling_enabled": False,
                **({"generated_dynamodb_profile":{"case_id":self.selected_case.case_id,
                    "fixture_provenance":"generated_by_llm_not_original_benchmark",
                    "initial_state":self.dynamo_profile.summary(self.dynamo_profile.seed),
                    "storage_policy":"growing_uuid_items" if self.dynamo_profile.random else "absolute_crud_fixed_point",
                    "max_invocations":self.dynamo_profile.limit,
                    "audit_scope":"exact ordered successful request cycles and actual final table inventory; two preflight outputs",
                    "audit_worker_sha256":hashlib.sha256((Path(__file__).parents[1]/"providers"/"ProviderProfileAuditWorker.py").read_bytes()).hexdigest()}}
                    if getattr(self,"generated_dynamo",False) else {}),
                **({"generated_s3_profile": {"case_id": self.selected_case.case_id,
                    "fixture_provenance": "generated_by_llm_not_original_benchmark",
                    "state_sha256": self.oracle["s3_initial_state_sha256" if getattr(self,"generated_s3_append",False) else "s3_state_sha256"],
                    "transport": ("shared_excamera_fixed_write_proxy" if getattr(self,"fixed_assets",False) else "shared_large_read_audit_proxy" if getattr(self,"model_assets",False) else
                                  "shared_append_audit_proxy" if getattr(self,"generated_s3_append",False) else "shared_read_only_audit_proxy"),
                    "audit_worker_sha256": hashlib.sha256(
                        (Path(__file__).parents[1] / "providers" /
                         ("ProviderS3FixedWriteAuditWorker.py" if getattr(self,"fixed_assets",False) else "ProviderS3LargeReadAuditWorker.py" if getattr(self,"model_assets",False) else
                          "ProviderProfileAuditWorker.py")).read_bytes()).hexdigest(),
                    **({"storage_policy":"fresh_seed_per_point_growing_append_only",
                        "protected_listing_prefixes":self._append_prefixes,
                        "effects_sha256":self.oracle["s3_effects_sha256"]}
                       if getattr(self,"generated_s3_append",False) and not getattr(self,"fixed_assets",False) else {}),
                    **({"storage_policy":"fresh_seed_per_point_exact_key_overwrites",
                        "effects_sha256":self.oracle["s3_effects_sha256"],
                        "output_equivalence":self.output_contract,
                        "executable_cache":"cold-first, full-read-or-cached thereafter",
                        "audit_scope":"exact ordered successful read/write cycles and output digests; two preflight outputs"}
                       if getattr(self,"fixed_assets",False) else {}),
                    **({"output_equivalence":"s3-returned-chunk-keys-v1",
                        "chunk_audit_scope":"ordered return binding at preflight; per-point physical key shape and byte-digest multiset"}
                       if getattr(self,"chunk_output",False) else {}),
                    **({"output_equivalence":self.output_contract,
                        "specialized_audit_scope":"returned identifiers bound at one-call preflight; per-point logical keys, multiplicity and semantic content hashes",
                        "write_only":self.write_only,"range_audit":self.allow_ranges}
                       if getattr(self,"specialized_output",False) else {}),
                    **({"model_asset_contract":"video-analyse-assets-v1",
                        "large_read_audit_scope":"complete stable interval partition per aggregate invocation count; verified immutable seed"}
                       if getattr(self,"model_assets",False) else {}),
                    "audit_scope": ("exact successful read/write cycles and output digests; return checked at two preflight calls" if getattr(self,"fixed_assets",False) else "aggregate per measurement point; no per-invocation output comparison")}}
                    if getattr(self, "generated_s3", False) else {})}


class HttpFixtureWorkload(StandaloneWorkload):
    """Standalone HTTPS dependency; use the shared auxiliary-container timer.

    Admit reviewed, fully revalidated GET workloads, not arbitrary URLs or
    unaudited stateful translations. No cloud session or SDK is needed.
    """

    # Same explicit continuous-workload admission policy as ProviderWorkload.
    # The reviewed f09 reference and final LLM revision perform one GET each.
    PROFILE_IDENTITIES = ProviderHttpFixture.REVIEWED_GET_IDENTITIES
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
