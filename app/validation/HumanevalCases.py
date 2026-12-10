import ast
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

from app.redataset.Models import FunctionSource


class UnsupportedTestFormat(ValueError):
    """Indica che i test richiedono una preparazione non ancora supportata."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class PreparedCase:
    """Input posizionali, output atteso e tolleranza del test originale."""

    case_id: str
    args: tuple[Any, ...]
    expected: Any
    atol: float

    @property
    def expected_tuple_paths(self) -> tuple[tuple[int | str, ...], ...]:
        """Percorsi delle tuple nel risultato originale (anche annidate).

        Gli array JSON non distinguono tuple e liste. I percorsi sono metadata
        del solo oracolo Python, non sono input del candidato Go.
        """
        paths = []

        def visit(value, path):
            if isinstance(value, tuple):
                paths.append(path)
            if isinstance(value, (tuple, list)):
                for index, item in enumerate(value):
                    visit(item, (*path, index))
            elif isinstance(value, dict):
                for key, item in value.items():
                    visit(item, (*path, key))

        visit(self.expected, ())
        return tuple(paths)


@dataclass(frozen=True, slots=True)
class PreparedSuite:
    """Casi estratti, con gli hash necessari per risalire agli originali."""

    candidate_id: str
    task_id: str
    source_sha256: str
    test_path: str
    test_sha256: str
    comparator: str
    cases: tuple[PreparedCase, ...]
    # HumanEval usa un file test; ReFaaS usa più coppie JSON per funzione.
    test_paths: tuple[str, ...] = ()
    entry_point: str | None = None
    # Codice dell'oracolo originale attestato dall'hash (SeBS / HumanEval dinamico).
    validator_code: str | None = None
    # Per un porting Python->Go si usano le aspettative dell'origine Python.
    validator_reference_language: str | None = None
    auxiliary_sha256: str | None = None


def original_python_test_source(source: FunctionSource, suite: PreparedSuite) -> str | None:
    """Seleziona codice dei test Python originali usati dalla suite, senza eseguirlo.

    Serve solo per scoprire dipendenze statiche della baseline Docker; i test
    rimangono invariati in ReDataset e continuano a essere verificati per hash.
    """
    paths = set(getattr(suite, "test_paths", ()) or (getattr(suite, "test_path", None),))
    blocks = [test.content for test in getattr(source, "tests", ())
              if test.path in paths and test.path.endswith(".py")]
    return "\n\n".join(blocks) if blocks else None


class HumanEvalCaseExtractor:
    """Estrae casi HumanEval+ letterali o con oracolo originale, senza eseguirli."""

    SOURCE_ID = "spec2faas-humanevalplus-164"
    COMPARATOR = "humaneval_plus_assertion"
    DYNAMIC_COMPARATOR = "humaneval_plus_reference_oracle"

    def prepare(self, source: FunctionSource) -> PreparedSuite:
        """Accetta i formati originali riconosciuti, senza eseguire Python."""
        candidate = source.candidate
        if candidate.source_id != self.SOURCE_ID:
            raise ValueError("L'estrattore accetta soltanto sorgenti HumanEval+")
        if len(source.tests) != 1 or not source.tests[0].path.endswith("/tests.py"):
            raise UnsupportedTestFormat("missing_test_file")

        test_file = source.tests[0]
        tree = ast.parse(test_file.content, filename=test_file.path)
        checks = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "check"
        ]
        if len(checks) != 1:
            raise UnsupportedTestFormat("unsupported_check_function")

        check = checks[0]
        assignments: dict[str, Any] = {}
        for statement in check.body:
            if not isinstance(statement, ast.Assign):
                continue
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in ("inputs", "results"):
                    try:
                        assignments[target.id] = ast.literal_eval(statement.value)
                    except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
                        raise UnsupportedTestFormat("nonliteral_test_data") from exc

        if "results" not in assignments:
            return self._prepare_dynamic(source, tree, check, assignments)
        if "inputs" not in assignments:
            raise UnsupportedTestFormat("missing_inputs")

        inputs, results = assignments["inputs"], assignments["results"]
        if not isinstance(inputs, list) or not isinstance(results, list):
            raise UnsupportedTestFormat("unsupported_test_data_type")
        if len(inputs) != len(results) or not inputs:
            raise UnsupportedTestFormat("invalid_test_data_length")

        atol = self._read_comparator(check)
        if not self._json_value(inputs) or not self._json_value(results, allow_tuples=True):
            raise UnsupportedTestFormat("non_json_value")
        if any(not isinstance(args, list) for args in inputs):
            raise UnsupportedTestFormat("unsupported_argument_structure")

        cases = tuple(
            PreparedCase(
                case_id=f"case_{index:06d}",
                args=tuple(args),
                expected=expected,
                atol=atol,
            )
            for index, (args, expected) in enumerate(zip(inputs, results), start=1)
        )
        return PreparedSuite(
            candidate_id=candidate.candidate_id,
            task_id=candidate.source_task_id,
            source_sha256=candidate.source_sha256,
            test_path=test_file.path,
            test_sha256=hashlib.sha256(test_file.content.encode("utf-8")).hexdigest(),
            comparator=self.COMPARATOR,
            cases=cases,
        )

    def _prepare_dynamic(self, source, tree, check, assignments) -> PreparedSuite:
        cases = self._dynamic_cases(tree, check, assignments.get("inputs"))
        candidate, test = source.candidate, source.tests[0]
        return PreparedSuite(
            candidate_id=candidate.candidate_id, task_id=candidate.source_task_id,
            source_sha256=candidate.source_sha256, test_path=test.path,
            test_sha256=hashlib.sha256(test.content.encode("utf-8")).hexdigest(),
            comparator=self.DYNAMIC_COMPARATOR, cases=cases, validator_code=test.content,
        )

    @classmethod
    def _dynamic_cases(cls, tree, check, inputs) -> tuple[PreparedCase, ...]:
        """Formato ref_func originale con casi indipendenti e input immutabili.

        Non e' un interprete Python generale: l'assegnazione letterale e il ciclo
        devono corrispondere al contratto riconosciuto. La suite non contiene gli
        output attesi: essi sono calcolati dal worker in fase di verifica.
        """
        template = ast.parse("def check(candidate):\n    inputs = []\n    pass\n").body[0]
        if (len(check.body) != 2 or not isinstance(check.body[0], ast.Assign)
                or ast.dump(check.args) != ast.dump(template.args)
                or len(check.body[0].targets) != 1
                or ast.dump(check.body[0].targets[0]) != ast.dump(template.body[0].targets[0])
                or not isinstance(check.body[1], ast.For) or check.decorator_list):
            raise UnsupportedTestFormat("unsupported_dynamic_assertion")
        atol = cls._read_comparator(check, dynamic=True)
        for name in ("ref_func", "assertion"):
            if sum(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body) != 1:
                raise UnsupportedTestFormat("reference_generated_expected")
        if not isinstance(inputs, list) or not inputs or not cls._json_value(inputs):
            raise UnsupportedTestFormat("non_json_value")
        if any(not isinstance(args, list) or any(type(arg) not in
                (str, int, float, bool, type(None)) for arg in args) for args in inputs):
            raise UnsupportedTestFormat("unsupported_dynamic_argument_structure")
        return tuple(PreparedCase(f"case_{i:06d}", tuple(args), None, atol)
                     for i, args in enumerate(inputs, 1))

    @classmethod
    def verify_dynamic_cases(cls, suite: PreparedSuite) -> None:
        """Attesta anche le sottosuite (profiling/deploy), senza eseguire test."""
        if (suite.comparator != cls.DYNAMIC_COMPARATOR or suite.validator_code is None
                or hashlib.sha256(suite.validator_code.encode("utf-8")).hexdigest() != suite.test_sha256):
            raise ValueError("Hash dell'oracolo dinamico originale non coerente")
        tree = ast.parse(suite.validator_code)
        checks = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "check"]
        if len(checks) != 1 or not checks[0].body or not isinstance(checks[0].body[0], ast.Assign):
            raise UnsupportedTestFormat("unsupported_check_function")
        inputs = ast.literal_eval(checks[0].body[0].value)
        original = cls._dynamic_cases(tree, checks[0], inputs)
        by_id = {case.case_id: case for case in original}
        # JSON encoding distinguishes e.g. true and 1, unlike Python equality.
        if (not suite.cases or len({c.case_id for c in suite.cases}) != len(suite.cases)
                or any(c.case_id not in by_id or c.expected is not None
                       or c.atol != by_id[c.case_id].atol
                       or json.dumps(c.args, allow_nan=False) != json.dumps(by_id[c.case_id].args, allow_nan=False)
                       for c in suite.cases)):
            raise ValueError("Casi dell'oracolo dinamico diversi dai test originali")

    @staticmethod
    def _read_comparator(check: ast.FunctionDef, *, dynamic: bool = False) -> float:
        """Verifica che il ciclo usi esattamente assertion(candidate(*inp), exp, atol)."""
        loops = [node for node in check.body if isinstance(node, ast.For)]
        if len(loops) != 1:
            raise UnsupportedTestFormat("unsupported_assertion")

        loop = loops[0]
        if len(loop.body) != 1 or not isinstance(loop.body[0], ast.Expr):
            raise UnsupportedTestFormat("unsupported_assertion")
        expression = loop.body[0].value
        if not isinstance(expression, ast.Call) or len(expression.args) != 3:
            raise UnsupportedTestFormat("unsupported_assertion")
        if not isinstance(expression.args[2], ast.Constant):
            raise UnsupportedTestFormat("unsupported_assertion")
        atol = expression.args[2].value
        if type(atol) not in (int, float) or atol < 0 or not math.isfinite(atol):
            raise UnsupportedTestFormat("unsupported_assertion")

        # Il confronto strutturale evita di interpretare cicli di test arbitrari.
        template = ast.parse(
            "for i, inp in enumerate(inputs):\n"
            "    assertion(candidate(*inp), ref_func(*inp), 0)\n" if dynamic else
            "for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
            "    assertion(candidate(*inp), exp, 0)\n"
        ).body[0]
        template.body[0].value.args[2].value = atol
        if ast.dump(loop) != ast.dump(template):
            raise UnsupportedTestFormat("unsupported_assertion")
        return float(atol)

    @classmethod
    def _json_value(cls, value: Any, *, allow_tuples: bool = False) -> bool:
        """Ammette tuple solo quando il chiamante ne conserva i tipi originali."""
        if value is None or type(value) in (str, int, bool):
            return True
        if type(value) is float:
            return math.isfinite(value)
        if type(value) is list or (allow_tuples and type(value) is tuple):
            return all(cls._json_value(item, allow_tuples=allow_tuples) for item in value)
        if type(value) is dict:
            return all(
                type(key) is str and cls._json_value(item, allow_tuples=allow_tuples)
                for key, item in value.items()
            )
        return False
