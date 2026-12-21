"""One reference invocation in an isolated container. No generated code is executed."""
import contextlib
import importlib.util
import json
import linecache
import math
from pathlib import Path
import sys
import tempfile


MAX_OUTPUT_BYTES = 262_144


def json_value(value, depth=0):
    if depth > 32:
        raise ValueError("JSON nesting exceeds 32")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            json_value(item, depth + 1)
        return
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            json_value(item, depth + 1)
        return
    raise ValueError("Result is not a finite, type-preserving JSON value")


def s3_audit():
    """Observe actual SDK responses; no monkeypatch of the source or wrapper."""
    import boto3
    boto3.setup_default_session()
    events = boto3.DEFAULT_SESSION.events
    records = []

    def parameters(params, model, context, **kwargs):
        context['spec2faas_s3_request'] = {
            k: params[k] for k in ('Bucket', 'Key', 'Prefix', 'Range')
            if k in params and isinstance(params[k], str)
        }

    def response(http_response, parsed, model, context, **kwargs):
        if len(records) <= 128:
            records.append({
                'operation': model.name,
                'status': http_response.status_code,
                **context.get('spec2faas_s3_request', {}),
            })

    events.register('before-parameter-build.s3', parameters)
    events.register('after-call.s3', response)
    return records


def _source_error_location(exc, path):
    """Report only the deepest frame in the original source, not library internals."""
    tb = exc.__traceback__
    original = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == str(path):
            original = tb
        tb = tb.tb_next
    if original is None:
        return {}
    line = original.tb_lineno
    return {"source_error_location": {
        "line": line,
        "statement": linecache.getline(str(path), line).rstrip("\r\n")[:300],
        "exception_origin_in_source": original.tb_next is None,
    }}


def run(source_path, entry, args, *, provider_s3=False, provider_dynamodb=False, measure_coverage=True):
    path = Path(source_path).resolve()
    cov = None
    if measure_coverage:
        import coverage
        cov = coverage.Coverage(data_file=None, branch=True, include=[str(path)], config_file=False)
    reads = s3_audit() if provider_s3 else None
    provider_package = provider_s3 or provider_dynamodb
    if not provider_package:
        spec = importlib.util.spec_from_file_location("__redataset_reference__", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
    # Import/setup errors are infrastructure/source failures, not invalid input.
    with open('/dev/null', 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        if provider_package:
            sys.path.insert(0, str(path.parent.parent))
            module = importlib.import_module("function.function")
            if Path(module.__file__).resolve() != path:
                raise RuntimeError("Unexpected provider package identity")
        else:
            spec.loader.exec_module(module)
        target = getattr(module, entry)
        if cov is not None:
            cov.start()
        try:
            try:
                value = target(*args)
                json_value(value)
                encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
                if len(encoded.encode()) > MAX_OUTPUT_BYTES:
                    raise ValueError("Result exceeds output budget")
            except Exception as exc:
                return {"status": "rejected", "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                        **_source_error_location(exc, path),
                        **({"s3_audit": reads} if provider_s3 else {})}
        finally:
            if cov is not None:
                cov.stop()
    if cov is None:
        return {"status": "returned", "expected": value, **({"s3_audit": reads} if provider_s3 else {})}
    # The only measured file is the original source, not the harness.
    with tempfile.TemporaryDirectory(prefix='designer-coverage-') as directory:
        report_path = Path(directory) / 'coverage.json'
        cov.json_report(outfile=str(report_path))
        report = json.loads(report_path.read_text())
    files = report['files']
    if len(files) != 1:
        raise RuntimeError("Unexpected coverage file set")
    data = next(iter(files.values()))
    return {"status": "returned", "expected": value,
            **({"s3_audit": reads} if provider_s3 else {}),
            "executed_lines": data['executed_lines'], "missing_lines": data['missing_lines'],
            "executed_branches": data['executed_branches'], "missing_branches": data['missing_branches']}


if __name__ == '__main__':
    payload = json.load(sys.stdin)
    result = run(sys.argv[1], payload['entry_point'], payload['args'],
                 provider_s3=payload.get('provider_s3') is True, provider_dynamodb=payload.get('provider_dynamodb') is True,
                 measure_coverage=payload.get('measure_coverage', True) is True)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(',', ':')))
