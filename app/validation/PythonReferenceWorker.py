import contextlib
import copy
import json
import math
import os
import sys
import types


# JSON numbers retain exact mathematical value. Do not disable the process-wide
# CPython decimal conversion guard: parse only bounded integer tokens, in small
# pieces and combine them with a balanced tree (rather than a quadratic loop).
MAX_INTEGER_DIGITS = 2_000_000


def parse_json_integer(token: str) -> int:
    negative = token.startswith("-")
    digits = token[1:] if negative else token
    if len(digits) > MAX_INTEGER_DIGITS:
        raise OverflowError("JSON integer exceeds the supported digit budget")
    if len(digits) <= 512:
        return int(token)

    def parse(start, end):
        if end - start <= 512:
            return int(digits[start:end])
        middle = (start + end) // 2
        return parse(start, middle) * 10 ** (end - middle) + parse(middle, end)
    value = parse(0, len(digits))
    return -value if negative else value


def parse_json_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("JSON float exceeds finite range")
    return value


def reject_json_constant(token):
    raise ValueError("Non-finite JSON constant: " + token)


def _error(exc: BaseException) -> dict:
    """Restituisce un errore sintetico senza includere il codice eseguito."""
    return {
        "error_type": type(exc).__name__,
        "error_message": str(exc)[:400],
    }


def _equivalent_refaas(actual, expected) -> bool:
    """Confronta il body come JSON, non come ordine lessicale delle chiavi."""
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return actual == expected
    actual = actual.copy()
    expected = expected.copy()
    if isinstance(actual.get("body"), str) and isinstance(expected.get("body"), str):
        try:
            actual["body"] = json.loads(actual["body"])
            expected["body"] = json.loads(expected["body"])
        except ValueError:
            pass
    return actual == expected


def equivalent_generated_json(actual, expected):
    """Match native JSON structure and values, without Python bool/int coercions."""
    def native_json(item, depth=0):
        if depth > 32:
            return False
        if item is None or type(item) in (str, bool, int):
            return True
        if type(item) is float:
            return math.isfinite(item)
        if type(item) is list:
            return all(native_json(child, depth + 1) for child in item)
        if type(item) is dict:
            return all(type(k) is str and native_json(v, depth + 1) for k, v in item.items())
        return False

    try:
        return (native_json(actual) and native_json(expected)
                and json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False)
                == json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError):
        return False


def _restore_expected_tuples(value, paths):
    """Ripristina solo i tipi dell'atteso, mai quelli restituiti dal candidato."""
    tuple_paths = {tuple(path) for path in paths}
    restored = set()

    def visit(item, path):
        if isinstance(item, list):
            children = [visit(child, (*path, index)) for index, child in enumerate(item)]
            if path in tuple_paths:
                restored.add(path)
                return tuple(children)
            return children
        if isinstance(item, dict):
            return {key: visit(child, (*path, key)) for key, child in item.items()}
        return item

    result = visit(value, ())
    if restored != tuple_paths:
        raise ValueError("Metadati tuple dell'atteso non coerenti con il payload")
    return result


def _dynamic_oracle(test_code):
    # Solo test originali fidati, attestati dal chiamante. Il codice Go non
    # entra mai nel namespace dell'oracolo: riceviamo soltanto i suoi valori.
    namespace = {"__name__": "__redataset_original_oracle__"}
    exec(compile(test_code, "<tests.py>", "exec"), namespace)
    reference, assertion = namespace["ref_func"], namespace["assertion"]
    if not callable(reference) or not callable(assertion):
        raise TypeError("Oracolo dinamico non richiamabile")
    return reference, assertion


def _json_expected(value):
    """Stesso mapping cross-language delle tuple statiche, senza serializzare int enormi."""
    if isinstance(value, (tuple, list)):
        return [_json_expected(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_expected(item) for key, item in value.items()}
    return value


def _describe(value):
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1024:
        return f"integer ({value.bit_length()} bits)"
    if isinstance(value, (str, list, tuple, dict)) and len(value) > 40:
        return f"{type(value).__name__} (length {len(value)})"
    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)[:160]
    return type(value).__name__


def _compare_dynamic_outputs(payload):
    """Calcola e verifica un atteso alla volta; restituisce solo i verdetti."""
    results = []
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            reference, assertion = _dynamic_oracle(payload["tests"])
            for case in payload["cases"]:
                expected = reference(*copy.deepcopy(case["args"]))
                if payload["language"] == "go" or payload.get("json_transport", False):
                    expected = _json_expected(expected)
                try:
                    assertion(case["execution"]["value"] if "execution" in case else case["actual"],
                              expected, case["atol"])
                except (AssertionError, TypeError, ValueError, OverflowError) as exc:
                    results.append({"case_id": case["case_id"], "valid": False,
                                    "message": "Original ref_func assertion rejected output; expected "
                                    + _describe(expected) + "; " + type(exc).__name__})
                else:
                    results.append({"case_id": case["case_id"], "valid": True})
    return {"status": "compared", "results": results}


def _run(payload: dict) -> dict:
    """Esegue i casi utilizzando l'asserzione originale HumanEval+."""
    if payload.get("mode") == "compare_dynamic_outputs":
        return _compare_dynamic_outputs(payload)
    dynamic = payload.get("comparator") == "humaneval_plus_reference_oracle"
    namespace = {"__name__": "__redataset_reference__",
                 "__file__": os.path.join(os.getcwd(), "function.py")}
    if payload.get("comparator") == "sebs_generated_explicit_json":
        module = types.ModuleType(namespace["__name__"])
        module.__file__ = namespace["__file__"]
        sys.modules[module.__name__] = module
        namespace = module.__dict__
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                exec(compile(payload["code"], "<reference.py>", "exec"), namespace)
                if dynamic:
                    reference, assertion = _dynamic_oracle(payload["tests"])
                elif payload.get("comparator") not in ("refaas_expected_json", "sebs_original_validate_output", "sebs_derived_explicit_json", "sebs_generated_explicit_json"):
                    exec(compile(payload["tests"], "<tests.py>", "exec"), namespace)
        function = namespace[payload["entry_point"]]
        if not dynamic:
            assertion = namespace.get("assertion")
        if not callable(function) or (payload.get("comparator") == "humaneval_plus_assertion"
                                      and not callable(assertion)):
            raise TypeError("Entry point o comparatore non richiamabile")
        if payload.get("comparator") == "sebs_original_validate_output":
            tests_namespace = {"__name__": "__sebs_original_validator__"}
            exec(compile(payload["tests"], "<sebs_input.py>", "exec"), tests_namespace)
            if not callable(tests_namespace.get("validate_output")):
                raise TypeError("Validatore SeBS originale mancante")
    except BaseException as exc:
        return {"status": "setup_error", "checked_cases": 0, **_error(exc)}

    checked = 0
    for case in payload["cases"]:
        try:
            # Ogni invocazione riceve una copia indipendente degli argomenti.
            args = copy.deepcopy(case["args"])
            expected = copy.deepcopy(case["expected"])
            if case.get("expected_tuple_paths"):
                expected = _restore_expected_tuples(expected, case["expected_tuple_paths"])
            with open(os.devnull, "w", encoding="utf-8") as sink:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    value = function(*args)
                    if payload.get("comparator") == "sebs_original_validate_output":
                        feedback = tests_namespace["validate_output"](
                            None, args[0], value, "python")
                        if feedback is not None:
                            raise AssertionError(str(feedback))
                    elif payload.get("comparator") == "refaas_expected_json":
                        if not _equivalent_refaas(value, expected):
                            raise AssertionError("Output ReFaaS diverso dall'atteso")
                    elif payload.get("comparator") == "sebs_derived_explicit_json":
                        if (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
                                != json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False)):
                            raise AssertionError("Output SeBS diverso dai test DERIVATI (non originali)")
                    elif payload.get("comparator") == "sebs_generated_explicit_json":
                        if not equivalent_generated_json(value, expected):
                            raise AssertionError("Output SeBS diverso dalla suite GENERATA TestDesigner")
                    elif dynamic:
                        assertion(value, reference(*args), case["atol"])
                    else:
                        assertion(value, expected, case["atol"])
        except BaseException as exc:
            return {
                "status": "failed",
                "checked_cases": checked,
                "failed_case_id": case["case_id"],
                **_error(exc),
            }
        checked += 1

    return {"status": "passed", "checked_cases": checked}


if __name__ == "__main__":
    try:
        result = _run(json.load(sys.stdin, parse_int=parse_json_integer,
                                parse_float=parse_json_float, parse_constant=reject_json_constant))
    except BaseException as exc:
        result = {"status": "setup_error", "checked_cases": 0, **_error(exc)}
    json.dump(result, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
