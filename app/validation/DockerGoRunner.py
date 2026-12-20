import hashlib
import json
import math
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path, PurePosixPath

from app.providers.ProviderGoSdk import ProviderGoSdk
from app.providers.ProviderRuntimeProfile import ProviderRuntimeProfile, STANDARD
from .ExecutionModels import CaseExecution, ExecutionResult, DYNAMIC_OUTPUT_BYTES
from .HumanevalCases import HumanEvalCaseExtractor, PreparedSuite
from app.redataset.Models import auxiliary_files_sha256
from .LocalAssets import stage_assets


class DockerGoRunner:
    """Compila Go offline; il runtime accede solo alle dipendenze isolate autorizzate."""

    _IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z", re.ASCII)
    _ENTRY_MARKER = "__REDATASET_ENTRY_POINT__"

    def __init__(
        self,
        *,
        enabled: bool = False,
        build_image: str = "golang:1.25-alpine",
        runtime_image: str = "alpine:3.22",
        docker_executable: str = "docker",
        compile_timeout_seconds: float = 180.0,
        execution_timeout_seconds: float = 60.0,
        max_output_bytes: int = 32 * 1024 * 1024,
        max_dynamic_output_bytes: int = DYNAMIC_OUTPUT_BYTES,
        go_modules_enabled: bool = False, go_cgo_enabled: bool = False,
        provider_runtime=None, http_fixture=None, local_assets=(),
    ) -> None:
        if any(not math.isfinite(t) or t <= 0 for t in (
            compile_timeout_seconds, execution_timeout_seconds,
        )):
            raise ValueError("I timeout devono essere positivi e finiti")
        if type(max_output_bytes) is not int or max_output_bytes <= 0:
            raise ValueError("Il limite di output deve essere positivo")
        if type(max_dynamic_output_bytes) is not int or max_dynamic_output_bytes <= 0:
            raise ValueError("Il limite di output dinamico deve essere positivo")
        if not build_image or not runtime_image or not docker_executable:
            raise ValueError("Immagini e comando Docker devono essere specificati")
        self.enabled = enabled
        self.build_image = build_image
        self.runtime_image = runtime_image
        self.docker_executable = docker_executable
        self.compile_timeout_seconds = compile_timeout_seconds
        self.execution_timeout_seconds = execution_timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.max_dynamic_output_bytes = max_dynamic_output_bytes
        self.go_modules_enabled = go_modules_enabled
        self.go_cgo_enabled = go_cgo_enabled
        if provider_runtime is not None and http_fixture is not None:
            raise ValueError("Cloud runtime and standalone HTTP fixture are mutually exclusive")
        self.provider_runtime = provider_runtime
        self.http_fixture = http_fixture
        self.local_assets = tuple(local_assets)
        if self.local_assets and (provider_runtime is not None or http_fixture is not None):
            raise ValueError("Local data assets and provider/HTTP fixture paths must be staged separately")
        profile = getattr(provider_runtime, "profile", STANDARD)
        self.profile = profile if isinstance(profile, ProviderRuntimeProfile) else STANDARD
        image = getattr(provider_runtime, "go_runtime_image", None)
        if isinstance(image, str) and image:
            self.runtime_image = image
        if self.profile is not STANDARD and self.profile.go_timeout_seconds != STANDARD.go_timeout_seconds:
            self.execution_timeout_seconds = max(self.execution_timeout_seconds, self.profile.go_timeout_seconds)
        self._harness_path = Path(__file__).with_name("GoHarness.go")

    def _container_command(
        self, *, name: str, directory: Path, image: str,
        writable: bool, program: list[str],
    ) -> list[str]:
        """Applica gli stessi limiti alla compilazione e all'esecuzione."""
        mount = f"type=bind,src={directory},dst=/work"
        if not writable:
            mount += ",readonly"
        profile = STANDARD if writable else self.profile
        command = [
            self.docker_executable, "run", "--rm", "--pull=never",
            "--name", name,
            *(["--network=none"] if writable else
              self.http_fixture.workload_docker_args() if self.http_fixture is not None else
              self.provider_runtime.runtime_docker_args() if self.provider_runtime is not None else
              ["--network=none"]),
            "--read-only",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            f"--pids-limit={profile.pids_limit}", f"--memory={profile.docker_memory}",
            f"--memory-swap={profile.docker_memory}",
            "--cpus=1", "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", mount, "--workdir", "/work", "--interactive",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m" if writable
            else f"/tmp:rw,nosuid,nodev,exec,size={profile.tmpfs_mib}m" if profile.name=="excamera-native-assets"
            else f"/tmp:rw,nosuid,nodev,size={profile.tmpfs_mib}m",
        ]
        if not writable:
            command += ["--env=" + env for env in profile.environment]
        if writable:
            command += [
                "--env", "GOCACHE=/tmp/gocache",
                "--env", "GOPATH=/tmp/gopath", "--env", "HOME=/tmp",
                "--env", "GOTOOLCHAIN=local", "--env", "GOWORK=off",
                "--env", "GO111MODULE=on" if self.go_modules_enabled else "GO111MODULE=off",
                "--env", "GOPROXY=off", "--env", "GOSUMDB=off",
                "--env", "CGO_ENABLED=1" if self.go_cgo_enabled else "CGO_ENABLED=0",
            ]
        return command + [image, *program]

    def _cleanup(self, name: str, process: subprocess.Popen) -> None:
        """Ferma anche il container quando scade il timeout del client Docker."""
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
        try:
            subprocess.run(
                [self.docker_executable, "rm", "-f", name],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _call_container(
        self, command: list[str], *, name: str, timeout: float,
        payload: bytes = b"", output_file=None,
    ) -> tuple[str, int | None, bytes, bytes]:
        """Legge output limitato; non permette stdout illimitato sul processo host."""
        with tempfile.TemporaryFile() as input_file:
            input_file.write(payload)
            input_file.seek(0)
            try:
                process = subprocess.Popen(
                    command, stdin=input_file, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except OSError:
                return "tool_unavailable", None, b"", b""

            out, err = bytearray(), bytearray()
            output_count = 0
            deadline = time.monotonic() + timeout
            with selectors.DefaultSelector() as selector:
                assert process.stdout is not None and process.stderr is not None
                selector.register(process.stdout, selectors.EVENT_READ, out)
                selector.register(process.stderr, selectors.EVENT_READ, err)
                status = "ok"
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = "timeout"
                        break
                    for key, _ in selector.select(timeout=min(remaining, 0.2)):
                        data = os.read(key.fileobj.fileno(), 65536)
                        if not data:
                            selector.unregister(key.fileobj)
                            continue
                        target = key.data
                        if output_file is not None and target is out:
                            output_count += len(data)
                            if output_count + len(err) > self.max_dynamic_output_bytes:
                                status = "output_limit"
                                break
                            try:
                                output_file.write(data)
                            except OSError:
                                status = "sandbox_error"
                                break
                        else:
                            target.extend(data)
                        limit = self.max_dynamic_output_bytes if output_file is not None else self.max_output_bytes
                        if output_count + len(out) + len(err) > limit or len(err) > self.max_output_bytes:
                            status = "output_limit"
                            break
                    if status != "ok":
                        break

            if status == "ok" and output_file is not None:
                try:
                    output_file.flush()
                except OSError:
                    status = "sandbox_error"
            if status != "ok":
                self._cleanup(name, process)
                process.stdout.close()
                process.stderr.close()
                return status, None, bytes(out[:1600]), bytes(err[:1600])
            try:
                return "ok", process.wait(timeout=max(0.1, deadline - time.monotonic())), bytes(out), bytes(err)
            except subprocess.TimeoutExpired:
                self._cleanup(name, process)
                return "timeout", None, bytes(out[:1600]), bytes(err[:1600])
            finally:
                if process.stdout:
                    process.stdout.close()
                if process.stderr:
                    process.stderr.close()

    def preflight(self) -> str | None:
        """Controlla Docker e le immagini locali prima di spendere token LLM."""
        if not self.enabled:
            return "DockerGoRunner non è stato abilitato"
        if os.getuid() == 0:
            return "È richiesto un utente host non root"
        if shutil.which(self.docker_executable) is None:
            return "Docker non è installato o non è nel PATH"
        sdk = getattr(self.provider_runtime, "go_sdk", None)
        if not isinstance(sdk, ProviderGoSdk):
            sdk = None
        if sdk is not None:
            try:
                sdk.ensure_image()
            except Exception as exc:
                return f"Preparazione SDK provider Go fallita: {exc}"
            self.build_image = sdk.image
            self.go_modules_enabled = True
        for image in (self.build_image, self.runtime_image):
            try:
                checked = subprocess.run(
                    [self.docker_executable, "image", "inspect", image],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=10, check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                return "Impossibile contattare Docker"
            if checked.returncode != 0:
                return f"Immagine Docker non disponibile localmente: {image}"
        return None

    def stage_candidate(self, directory: Path, code: str, entry_point: str) -> None:
        """Shared immutable source, harness, SDK helper and auxiliary staging."""
        if not self._IDENTIFIER.fullmatch(entry_point) or entry_point == "main":
            raise ValueError("Entry point Go non valido")
        sdk = getattr(self.provider_runtime, "go_sdk", None)
        if not isinstance(sdk, ProviderGoSdk):
            sdk = None
        harness = self._harness_path.read_text(encoding="utf-8")
        if harness.count(self._ENTRY_MARKER) != 1:
            raise RuntimeError("Marker GoHarness inatteso")
        harness = harness.replace(self._ENTRY_MARKER, entry_point)
        (directory / "function.go").write_text(code, encoding="utf-8")
        (directory / "harness.go").write_text(harness, encoding="utf-8")
        stage_assets(directory, self.local_assets)
        if sdk is not None:
            (directory / ("provider_s3.go" if sdk.service == "s3" else "provider_dynamodb.go")).write_bytes(sdk.helper.read_bytes())
            if getattr(sdk,'extra_helper',None):
                (directory / ("provider_s3_range.go" if sdk.service=="s3" else "provider_dynamodb_mutation.go")).write_bytes(sdk.extra_helper.read_bytes())
        auxiliary = getattr(self.provider_runtime, 'go_auxiliary_files', {})
        for name, data in (auxiliary.items() if isinstance(auxiliary, dict) else ()):
            if type(name) is not str or '\x00' in name:
                raise ValueError('Invalid auxiliary path')
            relative = PurePosixPath(name)
            if (relative.is_absolute() or not relative.parts or relative.as_posix() != name
                    or any(p.startswith('.') for p in relative.parts) or '\\' in name):
                raise ValueError('Invalid auxiliary path')
            target = directory / relative
            if target.exists() or type(data) is not bytes:
                raise ValueError('Invalid auxiliary file')
            target.parent.mkdir(parents=True, mode=0o755, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o644)

    def compile_command(self, directory: Path, *, name: str, binary: str = "function_runner") -> list[str]:
        """Same offline compiler contract for validation and profiling."""
        if not self._IDENTIFIER.fullmatch(binary):
            raise ValueError("Invalid binary name")
        sdk = getattr(self.provider_runtime, "go_sdk", None)
        if not isinstance(sdk, ProviderGoSdk):
            sdk = None
        return self._container_command(
            name=name, directory=directory, image=self.build_image,
            writable=True, program=(
                ["go", "-C", "/opt/spec2faas", "build", "-mod=vendor", "-trimpath",
                 "-o", f"/work/{binary}", "/work/function.go", "/work/harness.go",
                 *(["/work/" + ("provider_s3.go" if sdk.service == "s3" else "provider_dynamodb.go")] if sdk is not None else []),
                 *(["/work/provider_s3_range.go" if sdk.service=="s3" else "/work/provider_dynamodb_mutation.go"] if sdk is not None and getattr(sdk,"extra_helper",None) else [])]
                if self.go_modules_enabled else
                ["go", "build", "-trimpath", "-o", f"/work/{binary}",
                 "function.go", "harness.go"]),
        )

    def image_identity(self, image: str) -> str:
        """Resolve an already prepared local image without downloading it."""
        result = subprocess.run([self.docker_executable, "image", "inspect", "--format", "{{.Id}}", image],
                                capture_output=True, timeout=20, check=False)
        identity = result.stdout.decode("utf-8", "replace").strip()
        if result.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
            raise RuntimeError("Invalid local Docker image identity: " + image)
        return identity

    def compile_staged(self, directory: Path, *, binary: str = "function_runner"):
        """Compile an already staged candidate; retain validation diagnostics."""
        name = "redataset-build-" + uuid.uuid4().hex
        command = self.compile_command(directory, name=name, binary=binary)
        return self._call_container(command, name=name, timeout=self.compile_timeout_seconds)

    def run(self, code: str, *, entry_point: str, suite: PreparedSuite) -> ExecutionResult:
        """Compila una volta, poi verifica tutti i casi nel container runtime."""
        if not self.enabled:
            raise RuntimeError("DockerGoRunner disabilitato: abilitarlo esplicitamente")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Il codice Go non può essere vuoto")
        if not isinstance(entry_point, str) or not self._IDENTIFIER.fullmatch(entry_point) or entry_point == "main":
            raise ValueError("Entry point Go non valido")
        if not suite.cases or len({c.case_id for c in suite.cases}) != len(suite.cases):
            raise ValueError("La suite è vuota o contiene ID duplicati")

        generated_dynamo = suite.comparator == "sebs_generated_dynamodb"
        generated_s3 = suite.comparator in ("sebs_generated_s3_read_only", "sebs_generated_s3_append")
        if (generated_s3 or generated_dynamo) and (
                self.provider_runtime is None or suite != getattr(self.provider_runtime,"suite",None)):
            raise ValueError("Generated S3 suite requires its matching provider runtime")
        if suite.comparator == "sebs_generated_explicit_json":
            digest = auxiliary_files_sha256(self.local_assets) if self.local_assets else None
            if digest != suite.auxiliary_sha256:
                raise ValueError("Generated Go suite local data assets identity mismatch")
        if self.http_fixture is not None:
            self.http_fixture.verify_suite(suite)
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()

        def outcome(status, *, cases=(), compile_seconds=0.0, execution_seconds=0.0, error_message=None):
            return ExecutionResult(
                candidate_id=suite.candidate_id, test_sha256=suite.test_sha256,
                language="go", code_sha256=code_hash, status=status,
                cases=cases, compile_seconds=compile_seconds,
                execution_seconds=execution_seconds, error_message=error_message,
            )

        if os.getuid() == 0:
            raise RuntimeError("Eseguire DockerGoRunner da un utente host non root")
        if shutil.which(self.docker_executable) is None:
            return outcome("tool_unavailable", error_message="Docker non trovato")
        try:
            requests = "".join(
                json.dumps({"index": i, "args": c.args}, ensure_ascii=False, allow_nan=False) + "\n"
                for i, c in enumerate(suite.cases)
            ).encode("utf-8")
        except (ValueError, TypeError) as exc:
            raise ValueError("Input dei test non rappresentabili in JSON") from exc

        sdk = getattr(self.provider_runtime, "go_sdk", None)
        if not isinstance(sdk, ProviderGoSdk):
            sdk = None
        if sdk is not None and (not self.go_modules_enabled or self.build_image != sdk.image):
            problem = self.preflight()
            if problem is not None:
                return outcome("tool_unavailable", error_message=problem)
        with tempfile.TemporaryDirectory(prefix="redataset_go_docker_") as workdir:
            directory = Path(workdir)
            self.stage_candidate(directory, code, entry_point)
            start = time.perf_counter()
            status, exit_code, stdout, stderr = self.compile_staged(directory)
            compile_seconds = time.perf_counter() - start
            if status != "ok":
                mapping = {"timeout": "compile_timeout", "output_limit": "protocol_error"}
                return outcome(mapping.get(status, status), compile_seconds=compile_seconds,
                               error_message="Limite output del container superato" if status == "output_limit" else None)
            if exit_code != 0:
                return outcome(
                    "sandbox_error" if exit_code == 125 else "compile_error",
                    compile_seconds=compile_seconds,
                    error_message=(stderr or stdout).decode("utf-8", "replace")[:1600],
                )
            if not (directory / "function_runner").is_file():
                return outcome("sandbox_error", compile_seconds=compile_seconds,
                               error_message="Il binario non è stato prodotto")

            if generated_s3 or generated_dynamo:
                if self.provider_runtime is None:
                    raise ValueError("Generated S3 suite requires its provider runtime")
                # Compile once. Only the reviewed returned-identifier contract
                # needs a second fresh process and independent seed per case.
                cases = []
                elapsed = 0.0
                repeat = 2 if (getattr(self.provider_runtime,"generated_s3_output_contract",None)
                               or getattr(self.provider_runtime,"generated_dynamo_output_contract",None)) else 1
                for case in suite.cases:
                    observations = []
                    for _ in range(repeat):
                        # Each fresh harness starts its request index at zero.
                        payload = (json.dumps({"index":0,"args":case.args},ensure_ascii=False,allow_nan=False)+"\n").encode()
                        scoped = (self.provider_runtime.generated_dynamo_case if generated_dynamo
                                  else self.provider_runtime.generated_s3_case)
                        with scoped(case) as finish:
                            name = "redataset-run-" + uuid.uuid4().hex
                            command = self._container_command(name=name,directory=directory,image=self.runtime_image,
                                writable=False,program=["/work/function_runner"])
                            started = time.perf_counter()
                            status, exit_code, stdout, stderr = self._call_container(command,name=name,
                                timeout=self.execution_timeout_seconds,payload=payload)
                            elapsed += time.perf_counter()-started
                            evidence = finish()
                        if status != "ok" or exit_code != 0:
                            mapping = {"timeout":"execution_timeout","output_limit":"protocol_error"}
                            if status == "ok" and exit_code == 125:
                                return outcome("sandbox_error",cases=tuple(cases),compile_seconds=compile_seconds,
                                    execution_seconds=elapsed,error_message=stderr.decode("utf-8","replace")[:600])
                            if status not in ("ok","timeout","output_limit"):
                                return outcome(mapping.get(status,status),cases=tuple(cases),compile_seconds=compile_seconds,
                                    execution_seconds=elapsed,error_message=stderr.decode("utf-8","replace")[:600])
                            observations.append(CaseExecution(case.case_id,"error",error_message=(
                                mapping.get(status,status) if status != "ok" else f"Exit code {exit_code}: "+stderr.decode("utf-8","replace")[:600]),
                                provider_evidence=evidence))
                            continue
                        try:
                            rows = [json.loads(line) for line in stdout.decode("utf-8").splitlines()]
                            if len(rows) != 1:
                                raise ValueError("Expected one Go output record")
                            row = rows[0]
                            if (not isinstance(row,dict) or type(row.get("index")) is not int or row["index"] != 0
                                    or "value" not in row or not isinstance(row.get("error",""),str)):
                                raise ValueError("Invalid Go case output record")
                        except (UnicodeError,ValueError,RecursionError) as exc:
                            observations.append(CaseExecution(case.case_id,"error",error_message=str(exc)[:400],provider_evidence=evidence))
                            continue
                        observations.append(CaseExecution(case.case_id,"error" if row.get("error") else "returned",
                            value=row["value"],error_message=row.get("error") or None,provider_evidence=evidence))
                    first = observations[0]
                    if repeat == 2:
                        second = observations[1]
                        first = replace(first,provider_evidence={**(first.provider_evidence or {}),
                            "independent_replay":{"status":second.status,"value":second.value,
                                "error_message":second.error_message,"provider_evidence":second.provider_evidence}})
                    cases.append(first)
                return outcome("completed",cases=tuple(cases),compile_seconds=compile_seconds,execution_seconds=elapsed)

            # Ogni nuova proposta del Debugger deve vedere identico stato S3,
            # non quello lasciato da Python o dal precedente candidato Go.
            if self.provider_runtime is not None:
                self.provider_runtime.before_go_execution()
            run_name = "redataset-run-" + uuid.uuid4().hex
            execute_cmd = self._container_command(
                name=run_name, directory=directory, image=self.runtime_image,
                writable=False, program=["/work/function_runner"],
            )
            start = time.perf_counter()
            if suite.comparator == HumanEvalCaseExtractor.DYNAMIC_COMPARATOR:
                spool = tempfile.TemporaryFile()
                keep = False
                try:
                    status, exit_code, _, stderr = self._call_container(
                        execute_cmd, name=run_name, timeout=self.execution_timeout_seconds,
                        payload=requests, output_file=spool)
                    elapsed = time.perf_counter() - start
                    if status != "ok":
                        mapping = {"timeout": "execution_timeout"}
                        return outcome(mapping.get(status, status), compile_seconds=compile_seconds,
                            execution_seconds=elapsed, error_message="Limite output dinamico superato" if status == "output_limit" else None)
                    if exit_code != 0:
                        return outcome("sandbox_error" if exit_code == 125 else "runtime_error",
                            compile_seconds=compile_seconds, execution_seconds=elapsed,
                            error_message=f"Exit code {exit_code}: {stderr.decode('utf-8', 'replace')[:600]}")
                    try:
                        cases = CaseExecution.decode_dynamic_records(spool, suite, max_record_bytes=self.max_output_bytes)
                    except OSError as exc:
                        return outcome("sandbox_error", compile_seconds=compile_seconds,
                                       execution_seconds=elapsed, error_message=str(exc)[:400])
                    except OverflowError as exc:
                        return outcome("output_limit", compile_seconds=compile_seconds,
                                       execution_seconds=elapsed, error_message=str(exc)[:400])
                    except (ValueError, UnicodeError, RecursionError) as exc:
                        return outcome("protocol_error", compile_seconds=compile_seconds,
                            execution_seconds=elapsed, error_message=str(exc)[:400])
                    keep = any(c.raw_output is not None for c in cases)
                    return outcome("completed", cases=cases, compile_seconds=compile_seconds,
                                   execution_seconds=elapsed)
                finally:
                    if not keep:
                        spool.close()
            status, exit_code, stdout, stderr = self._call_container(
                execute_cmd, name=run_name, timeout=self.execution_timeout_seconds,
                payload=requests,
            )
            execution_seconds = time.perf_counter() - start
            if status != "ok":
                mapping = {"timeout": "execution_timeout", "output_limit": "protocol_error"}
                return outcome(mapping.get(status, status), compile_seconds=compile_seconds,
                               execution_seconds=execution_seconds,
                               error_message="Limite output del container superato" if status == "output_limit" else None)
            if exit_code != 0:
                return outcome(
                    "sandbox_error" if exit_code == 125 else "runtime_error",
                    compile_seconds=compile_seconds, execution_seconds=execution_seconds,
                    error_message=f"Exit code {exit_code}: {stderr.decode('utf-8', 'replace')[:600]}",
                )
            try:
                rows = [json.loads(line) for line in stdout.decode("utf-8").splitlines()]
            except (UnicodeError, ValueError):
                return outcome("protocol_error", compile_seconds=compile_seconds,
                               execution_seconds=execution_seconds,
                               error_message="Output non in formato JSON lines")
            if len(rows) != len(suite.cases) or any(
                not isinstance(row, dict) or type(row.get("index")) is not int
                or row["index"] != idx or "value" not in row
                or not isinstance(row.get("error", ""), str)
                for idx, row in enumerate(rows)
            ):
                return outcome("protocol_error", compile_seconds=compile_seconds,
                               execution_seconds=execution_seconds,
                               error_message="Numero, ordine o struttura degli output non valido")
            cases = tuple(
                CaseExecution(case_id=case.case_id,
                              status="error" if row.get("error") else "returned",
                              value=row["value"], error_message=row.get("error") or None)
                for case, row in zip(suite.cases, rows)
            )
            return outcome("completed", cases=cases, compile_seconds=compile_seconds,
                           execution_seconds=execution_seconds)
