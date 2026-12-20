from dataclasses import dataclass
from typing import Any
import json
import os
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .ExecutionModels import ExecutionResult
from .PythonReferenceWorker import equivalent_generated_json
from .HumanevalCases import HumanEvalCaseExtractor, PreparedCase, PreparedSuite
from .ReFaaSCases import ReFaaSCaseExtractor
from .SeBSCases import SeBSCaseExtractor


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Risultato del confronto tra gli output eseguiti e quelli attesi."""

    candidate_id: str
    status: str
    total_cases: int
    passed_cases: int
    failed_case_id: str | None = None
    error_message: str | None = None

    @property
    def passed(self) -> bool:
        return self.status == "passed" and self.passed_cases == self.total_cases


class OutputComparator:
    """Applica le regole originali HumanEval+ agli output serializzati."""

    COMPARATOR = "humaneval_plus_assertion"

    def compare(self, suite: PreparedSuite, result: ExecutionResult, *,
                json_transport: bool = False) -> ComparisonResult:
        """Confronta gli output; json_transport indica valori passati per JSON.

        Solo per HumanEval+ il trasporto JSON rende tuple e liste indistinguibili.
        La baseline Python nativa conserva il contratto originale.
        """
        is_dynamic = suite.comparator == HumanEvalCaseExtractor.DYNAMIC_COMPARATOR
        is_refaas = suite.comparator == ReFaaSCaseExtractor.COMPARATOR
        is_sebs = suite.comparator == SeBSCaseExtractor.COMPARATOR
        is_sebs_derived = suite.comparator == SeBSCaseExtractor.DERIVED_COMPARATOR
        is_sebs_generated = suite.comparator == SeBSCaseExtractor.GENERATED_COMPARATOR
        if not (is_dynamic or is_refaas or is_sebs or is_sebs_derived or is_sebs_generated
                or suite.comparator == self.COMPARATOR):
            raise ValueError("Comparatore non supportato")
        if suite.candidate_id != result.candidate_id or suite.test_sha256 != result.test_sha256:
            raise ValueError("I risultati non appartengono alla suite selezionata")
        if not result.completed:
            return ComparisonResult(
                candidate_id=suite.candidate_id, status="not_executed",
                total_cases=len(suite.cases), passed_cases=0,
                error_message=f"Esecuzione non completata: {result.status}",
            )
        if len(result.cases) != len(suite.cases):
            raise ValueError("Numero di risultati diverso dal numero di casi")

        if is_dynamic:
            verdicts = self.dynamic_case_verdicts(suite, result, json_transport=True) if json_transport else self.dynamic_case_verdicts(suite, result)
            for index, (case, actual) in enumerate(zip(suite.cases, result.cases)):
                if actual.status != "returned":
                    return ComparisonResult(suite.candidate_id, "execution_error", len(suite.cases),
                                            index, case.case_id, actual.error_message or "Errore nella funzione eseguita")
                valid, message = verdicts[case.case_id]
                if not valid:
                    return ComparisonResult(suite.candidate_id, "failed", len(suite.cases),
                                            index, case.case_id, message)
            return ComparisonResult(suite.candidate_id, "passed", len(suite.cases), len(suite.cases))

        for index, (case, actual) in enumerate(zip(suite.cases, result.cases)):
            if case.case_id != actual.case_id:
                raise ValueError("Ordine o identificativo dei casi non coerente")
            if actual.status != "returned":
                return ComparisonResult(
                    candidate_id=suite.candidate_id,
                    status="execution_error", total_cases=len(suite.cases),
                    passed_cases=index, failed_case_id=case.case_id,
                    error_message=actual.error_message or "Errore nella funzione eseguita",
                )
            validator_reason = None
            if is_sebs:
                equivalent, validator_reason = self._validate_sebs_with_reason(
                    suite, case, actual.value, result.language)
            else:
                equivalent = (self._equivalent_refaas(actual.value, case.expected) if is_refaas
                              else equivalent_generated_json(actual.value, case.expected) if is_sebs_generated
                              else self._equivalent_derived(actual.value, case.expected)
                              if is_sebs_derived else self._equivalent(actual.value, case, language=result.language,
                                                    json_transport=json_transport))
            if not equivalent:
                return ComparisonResult(
                    candidate_id=suite.candidate_id,
                    status="failed", total_cases=len(suite.cases),
                    passed_cases=index, failed_case_id=case.case_id,
                    error_message=(("Validatore originale SeBS: " if isinstance(actual.value, dict)
                                    else "Contratto output SeBS: ") + validator_reason
                                   if validator_reason else "Output diverso dall'atteso"),
                )
        return ComparisonResult(suite.candidate_id, "passed", len(suite.cases),
                                len(suite.cases))

    def dynamic_case_verdicts(self, suite: PreparedSuite, result: ExecutionResult, *,
                              json_transport: bool = False) -> dict:
        """Esegue l'oracolo originale in un worker per batch, non uno per caso.

        Errori del worker/oracolo non sono errori funzionali della traduzione.
        I soli test originali fidati sono eseguiti sul modello di isolamento
        PythonReference; il codice Go non viene mai eseguito qui.
        """
        HumanEvalCaseExtractor.verify_dynamic_cases(suite)
        if (not result.completed or result.candidate_id != suite.candidate_id
                or result.test_sha256 != suite.test_sha256 or result.language not in ("python", "go")
                or len(suite.cases) != len(result.cases)
                or any(c.case_id != a.case_id for c, a in zip(suite.cases, result.cases))
                or len({c.case_id for c in suite.cases}) != len(suite.cases)):
            raise ValueError("Esiti non coerenti con la suite dinamica")
        verdicts = {}
        cases = []
        for case, actual in zip(suite.cases, result.cases):
            if actual.status == "returned":
                cases.append((case, actual))
            else:
                verdicts[case.case_id] = (False, actual.error_message)
        worker = Path(__file__).with_name("PythonReferenceWorker.py")
        # Raggruppamento per dimensione del JSON, non per funzione o tipo di input.
        # Un singolo caso oltre il budget di batch resta intero: mai troncato.
        def batches():
            batch, encoded, size = [], [], 0
            for case, actual in cases:
                fields = {"case_id": case.case_id, "args": case.args, "atol": case.atol}
                if actual.raw_output is None:
                    fields["actual"] = actual.value
                    row = json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                else:
                    if actual.value is not None:
                        raise ValueError("Ambiguous inline and deferred output")
                    # No decimal conversion, normalization, or truncation of the
                    # result: forward the validated original JSON record verbatim.
                    row = (json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":"))[:-1]
                           + ',"execution":' + actual.read_record().decode("utf-8").strip() + "}")
                row_size = len(row.encode("utf-8")) + 1
                if batch and size + row_size > 16 * 1024 * 1024:
                    yield batch, encoded
                    batch, encoded, size = [], [], 0
                batch.append(fields)
                encoded.append(row)
                size += row_size
            if batch:
                yield batch, encoded
        header = json.dumps({"mode": "compare_dynamic_outputs", "tests": suite.validator_code,
                             "language": result.language, "json_transport": json_transport}, ensure_ascii=False)
        for batch, encoded in batches():
            payload = header[:-1] + ',"cases":[' + ",".join(encoded) + "]}"
            with tempfile.TemporaryDirectory(prefix="redataset_oracle_") as workdir:
                try:
                    completed = subprocess.run([sys.executable, "-I", str(worker)],
                        input=payload, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                        capture_output=True, text=True, cwd=workdir, timeout=60, check=False)
                    reply = json.loads(completed.stdout)
                except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    raise RuntimeError("Oracolo dinamico non eseguibile") from exc
            if (completed.returncode != 0 or not isinstance(reply, dict)
                    or reply.get("status") != "compared" or not isinstance(reply.get("results"), list)):
                raise RuntimeError("Errore dell'oracolo dinamico: " + str(reply.get("error_message", "risposta non valida") if isinstance(reply, dict) else "risposta non valida")[:400])
            rows = reply["results"]
            if len(rows) != len(batch) or any(not isinstance(row, dict)
                    or row.get("case_id") != case["case_id"] or type(row.get("valid")) is not bool
                    for row, case in zip(rows, batch)):
                raise RuntimeError("Risposta dell'oracolo dinamico non coerente")
            for row in rows:
                verdicts[row["case_id"]] = (row["valid"], row.get("message"))
        return verdicts

    @staticmethod
    def _equivalent_derived(actual: Any, expected: Any) -> bool:
        """Uguaglianza strutturale JSON esatta, senza coercizioni bool/int Python."""
        try:
            return json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False) == (
                json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _validate_sebs(suite: PreparedSuite, case: PreparedCase, actual: Any,
                       language: str) -> bool:
        """Compatibilita' API: usa il validatore originale e restituisce un bool."""
        return OutputComparator._validate_sebs_with_reason(
            suite, case, actual, language)[0]

    @staticmethod
    def _validate_sebs_with_reason(suite: PreparedSuite, case: PreparedCase,
                                   actual: Any, language: str) -> tuple[bool, str | None]:
        """Chiama validate_output ORIGINALE in processo separato, non una sua replica."""
        if (suite.validator_code is None or
                hashlib.sha256(suite.validator_code.encode("utf-8")).hexdigest() != suite.test_sha256):
            raise ValueError("Hash del validatore SeBS originale non coerente")
        payload = {"test_code": suite.validator_code, "event": case.args[0],
                   "output": actual, "language": suite.validator_reference_language or language}
        worker = Path(__file__).with_name("SeBSValidatorWorker.py")
        if not worker.is_file():
            raise RuntimeError("Validatore SeBS non disponibile: SeBSValidatorWorker.py mancante")
        # I validatori SeBS ricevono un oggetto JSON (dict). Un candidato che
        # restituisce uno scalare, una lista o null viola il contratto di output:
        # e' un errore della traduzione, non un guasto del processo validatore.
        # Manteniamo distinti gli errori dei metadati e non trasformiamo l'output.
        if (not isinstance(payload["event"], dict)
                or payload["language"] not in ("python", "go")):
            raise RuntimeError("Validatore SeBS non eseguibile: metadati del payload non validi")
        if not isinstance(actual, dict):
            return False, ("Expected a JSON object (dict) as the function return value, "
                           f"got {type(actual).__name__}. Preserve the original Python "
                           "handler return structure.")
        with tempfile.TemporaryDirectory(prefix="sebs_validation_") as workdir:
            try:
                finished = subprocess.run(
                    [sys.executable, "-I", str(worker)],
                    input=json.dumps(payload, allow_nan=False), capture_output=True,
                    text=True, cwd=workdir, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("Impossibile eseguire il validatore originale SeBS") from exc
        if finished.returncode != 0:
            raise RuntimeError(f"Processo validatore SeBS terminato con codice {finished.returncode}")
        try:
            reply = json.loads(finished.stdout)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Risposta non JSON del validatore originale SeBS") from exc
        if not isinstance(reply, dict) or type(reply.get("valid")) is not bool:
            description = reply.get("error_message", "risposta non valida") if isinstance(reply, dict) else "risposta non valida"
            raise RuntimeError(f"Validatore SeBS non eseguibile: {description}")
        message = reply.get("message")
        if type(message) is not str or not message.strip():
            message = None
        return reply["valid"], message

    @staticmethod
    def _equivalent_refaas(actual: Any, expected: Any) -> bool:
        """Il campo body di Lambda è una stringa JSON: confrontiamone la struttura."""
        if not isinstance(actual, dict) or not isinstance(expected, dict):
            return actual == expected
        actual, expected = actual.copy(), expected.copy()
        if isinstance(actual.get("body"), str) and isinstance(expected.get("body"), str):
            try:
                actual["body"] = json.loads(actual["body"])
                expected["body"] = json.loads(expected["body"])
            except ValueError:
                pass
        return actual == expected

    @staticmethod
    def _is_floats(value: Any) -> bool:
        """Riproduce la regola is_floats dei test originali per valori JSON."""
        if type(value) is float:
            return True
        if isinstance(value, (list, tuple)):
            return all(type(item) is float for item in value)
        return False

    @classmethod
    def _equivalent(cls, actual: Any, case: PreparedCase, *, language: str = "go",
                    json_transport: bool = False) -> bool:
        """Usa uguaglianza Python e, quando previsto, np.allclose."""
        expected = case.expected
        # Go e il preflight serializzato trasportano le tuple come array JSON,
        # anche annidate. La baseline Python nativa non cambia.
        # L'atteso originale rimane tipizzato in PreparedCase.
        if (language == "go" or json_transport) and case.expected_tuple_paths:
            expected = json.loads(json.dumps(expected, allow_nan=False))
        exact = actual == expected
        if exact:
            return True
        tolerance = case.atol
        if tolerance == 0 and cls._is_floats(expected):
            tolerance = 1e-6
        if tolerance == 0:
            return False
        try:
            return bool(np.allclose(actual, expected, rtol=1e-7, atol=tolerance))
        except (ValueError, TypeError):
            return False
