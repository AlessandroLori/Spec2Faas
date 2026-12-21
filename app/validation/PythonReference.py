import hashlib
import json
import math
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from app.redataset.Models import FunctionSource, auxiliary_files_sha256
from app.providers.ProviderRuntimeProfile import THREAD_ENV

from .HumanevalCases import HumanEvalCaseExtractor, PreparedSuite
from .ReFaaSCases import ReFaaSCaseExtractor
from .SeBSCases import SeBSCaseExtractor
from .LocalAssets import stage_assets


@dataclass(frozen=True, slots=True)
class ReferenceRunResult:
    """Esito della verifica dei casi sulla funzione Python originale."""

    candidate_id: str
    task_id: str
    source_sha256: str
    test_sha256: str
    status: str
    total_cases: int
    checked_cases: int
    failed_case_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None

    @property
    def passed(self) -> bool:
        """Indica che tutti i casi previsti sono stati verificati."""
        return self.status == "passed" and self.checked_cases == self.total_cases


class PythonReferenceRunner:
    """Verifica i casi HumanEval+ in un processo Python separato."""

    SOURCE_ID = "spec2faas-humanevalplus-164"
    COMPARATOR = "humaneval_plus_assertion"

    def __init__(self, *, timeout_seconds: float = 60.0, docker: str = "docker",
                 http_fixture=None) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Il timeout deve essere positivo e finito")
        if not docker:
            raise ValueError("Eseguibile Docker non valido")
        self.timeout_seconds = timeout_seconds
        self.docker = docker
        self.http_fixture = http_fixture
        self._worker_path = Path(__file__).with_name("PythonReferenceWorker.py")

    def verify(self, source: FunctionSource, suite: PreparedSuite,
               *, python_environment: dict | None = None) -> ReferenceRunResult:
        """Verifica la reference sull'host o nel Docker Python gia' preparato.

        Il Docker usa la stessa immagine risolta per la profilazione. L'immagine
        e' scelta dal manifest del preparatore, mai dal sorgente della funzione.
        """
        if self.http_fixture is not None:
            if python_environment is None:
                raise ValueError("HTTP fixture requires a prepared Python Docker image")
            self.http_fixture.verify_suite(suite)
        candidate = source.candidate
        is_refaas = (suite.comparator == ReFaaSCaseExtractor.COMPARATOR
                     and candidate.source_id == ReFaaSCaseExtractor.SOURCE_ID)
        is_sebs = (suite.comparator == SeBSCaseExtractor.COMPARATOR
                   and candidate.source_id in SeBSCaseExtractor.SOURCE_IDS)
        is_sebs_derived = (suite.comparator == SeBSCaseExtractor.DERIVED_COMPARATOR
                           and candidate.source_id in SeBSCaseExtractor.SOURCE_IDS)
        is_sebs_generated = (suite.comparator == SeBSCaseExtractor.GENERATED_COMPARATOR
                             and candidate.source_id in SeBSCaseExtractor.SOURCE_IDS)
        if not (is_refaas or is_sebs or is_sebs_derived or is_sebs_generated) and (candidate.source_id != self.SOURCE_ID
                                           or suite.comparator not in (self.COMPARATOR, HumanEvalCaseExtractor.DYNAMIC_COMPARATOR)):
            raise ValueError("Comparatore o origine dei test non supportati")
        entry = suite.entry_point or candidate.entry_point
        if not entry:
            raise ValueError("Entry point della funzione non disponibile")
        if (suite.candidate_id != candidate.candidate_id
                or (candidate.source_task_id and suite.task_id != candidate.source_task_id)
                or suite.source_sha256 != candidate.source_sha256):
            raise ValueError("I casi non appartengono alla funzione selezionata")
        if not suite.cases:
            raise ValueError("La suite non contiene casi")

        source_hash = hashlib.sha256(source.code.encode("utf-8")).hexdigest()
        if source_hash != candidate.source_sha256:
            raise ValueError("Il codice non corrisponde all'hash registrato")

        paths = suite.test_paths or (suite.test_path,)
        tests = [test for path in paths for test in source.tests if test.path == path]
        if len(tests) != len(paths) or len(set(paths)) != len(paths):
            raise ValueError("I test della suite non sono disponibili")
        test_hash = (ReFaaSCaseExtractor.tests_sha256(tests) if is_refaas
                     else hashlib.sha256(tests[0].content.encode("utf-8")).hexdigest())
        if test_hash != suite.test_sha256:
            raise ValueError("I test non corrispondono all'hash della suite")
        if suite.comparator == HumanEvalCaseExtractor.DYNAMIC_COMPARATOR:
            if suite.validator_code != tests[0].content:
                raise ValueError("Codice dell'oracolo dinamico diverso dai test originali")
            HumanEvalCaseExtractor.verify_dynamic_cases(suite)
            original = HumanEvalCaseExtractor().prepare(source)
            if original != suite:
                raise ValueError("Suite dinamica diversa dai casi originali")
        if is_sebs_generated:
            from app.agents.EnvironmentPreparation import EnvironmentPreparation
            if (python_environment is None and (source.auxiliary_files or EnvironmentPreparation.python_requires_environment(
                    source.code, source.python_requirements_text))):
                raise ValueError("Generated suite with external dependencies or local assets requires --prepare-environment")
            # Hash del file != garanzia che i casi in memoria siano gli stessi.
            # Il confronto JSON distingue anche bool e int, diversamente da == Python.
            original = SeBSCaseExtractor().prepare(source)
            if (original != suite or json.dumps(asdict(original), sort_keys=True, allow_nan=False)
                    != json.dumps(asdict(suite), sort_keys=True, allow_nan=False)):
                raise ValueError("Suite generata diversa dai casi registrati")
        if (suite.auxiliary_sha256 is not None
                and auxiliary_files_sha256(source.auxiliary_files) != suite.auxiliary_sha256):
            raise ValueError("Hash degli asset locali SeBS non coerente")

        payload = {
            "code": source.code,
            "tests": tests[0].content if not is_refaas else None,
            "comparator": suite.comparator,
            "entry_point": entry,
            "cases": [
                {"case_id": case.case_id, "args": case.args,
                 "expected": case.expected, "atol": case.atol,
                 **({"expected_tuple_paths": paths} if (paths := case.expected_tuple_paths) else {})}
                for case in suite.cases
            ],
        }
        # Codice e test arrivano via stdin. Una copia temporanea della sorgente
        # e dei soli piccoli asset locali fornisce il percorso __file__; ReDataset
        # non viene modificato. Docker resta senza privilegi, con rete disattivata
        # salvo la fixture HTTP esplicita nella propria rete interna.
        with tempfile.TemporaryDirectory(prefix="redataset_reference_") as workdir:
            # Isoliamo una copia esatta della sorgente e degli asset affiancati.
            # L'originale ReDataset non viene modificato.
            source_dir = Path(workdir) / "reference"
            source_dir.mkdir(mode=0o755)
            (source_dir / "function.py").write_text(source.code, encoding="utf-8")
            (source_dir / "function.py").chmod(0o644)
            stage_assets(source_dir, source.auxiliary_files)
            command = [sys.executable, "-I", str(self._worker_path)]
            container_name = None
            if python_environment is not None:
                if (not isinstance(python_environment, dict)
                        or python_environment.get("status") != "completed"
                        or python_environment.get("language") != "python"
                        or python_environment.get("code_sha256") != source_hash
                        or not isinstance(python_environment.get("python_image"), str)
                        or not python_environment["python_image"]):
                    raise ValueError("Manifest Python non coerente con la reference")
                network_args = ["--network=none"]
                if self.http_fixture is not None:
                    container_name = "redataset-reference-http-" + uuid.uuid4().hex
                    network_args = ["--name", container_name, *self.http_fixture.workload_docker_args()]
                command = [
                    self.docker, "run", "--rm", "--pull=never", *network_args,
                    "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                    "--cpus=1", *["--env=" + env for env in THREAD_ENV], "--memory=1g", "--pids-limit=64", "--user=65534:65534",
                    "--tmpfs=/tmp:rw,nosuid,noexec,size=64m", "-i",
                    "--mount", f"type=bind,src={self._worker_path.resolve()},dst=/opt/spec2faas-reference-worker.py,readonly",
                    "--mount", f"type=bind,src={source_dir.resolve()},dst=/opt/spec2faas-source,readonly",
                    "--workdir", "/opt/spec2faas-source",
                    python_environment["python_image"], "python", "-I",
                    "/opt/spec2faas-reference-worker.py",
                ]
            try:
                completed = subprocess.run(
                    command, input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    capture_output=True, text=True, cwd=source_dir,
                    timeout=self.timeout_seconds, check=False,
                )
            except subprocess.TimeoutExpired:
                if container_name is not None:
                    # Remove the workload before its isolated network is closed.
                    subprocess.run([self.docker, "rm", "-f", container_name],
                                   capture_output=True, timeout=15, check=False)
                return self._result(suite, "timeout", 0, error_type="TimeoutExpired")
            except OSError as exc:
                return self._result(suite, "worker_error", 0,
                                    error_type=type(exc).__name__, error_message=str(exc)[:400])

        if completed.returncode != 0:
            return self._result(
                suite, "worker_error", 0, error_type="WorkerExited",
                error_message=(f"Codice di uscita {completed.returncode}: "
                               + (completed.stderr or "")[-800:]),
            )
        try:
            reply = json.loads(completed.stdout)
        except (TypeError, ValueError):
            return self._result(
                suite, "worker_error", 0, error_type="InvalidWorkerResponse"
            )
        if not isinstance(reply, dict):
            return self._result(
                suite, "worker_error", 0, error_type="InvalidWorkerResponse"
            )
        status = reply.get("status")
        count = reply.get("checked_cases")
        if (status not in ("passed", "failed", "setup_error")
                or type(count) is not int or not 0 <= count <= len(suite.cases)
                or (status == "passed" and count != len(suite.cases))):
            return self._result(
                suite, "worker_error", 0, error_type="InvalidWorkerResponse"
            )
        return self._result(
            suite, status, count,
            failed_case_id=reply.get("failed_case_id"),
            error_type=reply.get("error_type"),
            error_message=reply.get("error_message"),
        )

    @staticmethod
    def _result(
        suite: PreparedSuite, status: str, checked_cases: int,
        *, failed_case_id: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> ReferenceRunResult:
        return ReferenceRunResult(
            candidate_id=suite.candidate_id,
            task_id=suite.task_id,
            source_sha256=suite.source_sha256,
            test_sha256=suite.test_sha256,
            status=status,
            total_cases=len(suite.cases),
            checked_cases=checked_cases,
            failed_case_id=failed_case_id,
            error_type=error_type,
            error_message=error_message,
        )
