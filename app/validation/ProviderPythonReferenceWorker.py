"""Worker isolato per reference Python con storage provider reale.

Esegue il generatore e validatore ORIGINALI, senza alterare i sorgenti SeBS.
Una fixture verificata puo' sostituire esclusivamente un URL di download:
non intercetta ne' modifica le richieste boto3 al provider emulato.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import urllib.request
from pathlib import Path, PurePosixPath
from unittest.mock import patch


SOURCE_ROOT = Path("/opt/spec2faas-source")


def _error(exc: BaseException) -> dict:
    return {"status": "setup_error", "checked_cases": 0,
            "error_type": type(exc).__name__, "error_message": str(exc)[:500]}


def _asset_plan(generator, payload):
    """Invoke the original generator on read-only original assets, record intent only."""
    data_dir = (SOURCE_ROOT / payload['asset_data_dir']).resolve()
    if not data_dir.is_relative_to(SOURCE_ROOT.resolve()) or not data_dir.is_dir():
        raise ValueError('Invalid asset directory')
    manifest = payload['asset_manifest']
    bindings = payload['asset_bindings']
    if generator.buckets_count() != (len(bindings['input_buckets']), len(bindings['output_buckets'])):
        raise ValueError('Unexpected original bucket count')
    uploads = []
    seen = set()
    def record(index, key, filepath):
        path = Path(filepath).resolve()
        if not path.is_relative_to(data_dir):
            raise ValueError('Generator requested asset outside original directory')
        relative = path.relative_to(data_dir).as_posix()
        kp = PurePosixPath(key)
        if (type(index) is not int or not 0 <= index < len(bindings['input_buckets'])
                or not kp.parts or kp.is_absolute() or kp.as_posix() != key
                or any(part.startswith('.') for part in kp.parts)
                or relative not in manifest or (index,key) in seen or len(uploads) >= 128):
            raise ValueError('Unexpected asset upload request')
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[relative]:
            raise ValueError('Staged asset hash mismatch')
        seen.add((index,key))
        uploads.append({'bucket_index': index, 'key': key, 'asset': relative})
    def reject(*args, **kwargs):
        raise ValueError('NoSQL not supported by S3 setup')
    event = generator.generate_input(str(data_dir), 'test', bindings['benchmarks_bucket'],
                                     bindings['input_buckets'], bindings['output_buckets'], record, reject)
    if not isinstance(event, dict):
        raise ValueError('Original generator returned invalid event')
    return event, sorted(uploads, key=lambda item:(item['bucket_index'],item['key'],item['asset']))


def _nosql_plan(generator, payload):
    schema = generator.allocate_nosql()
    items = []
    def record(benchmark, table, data, primary, secondary):
        if (benchmark != payload['nosql_benchmark'] or table not in schema
                or len(items) >= 128 or type(data) is not dict
                or primary[0] != schema[table]['primary_key']
                or secondary[0] != schema[table]['secondary_key']):
            raise ValueError('Unexpected original NoSQL upload')
        item = dict(data)
        item[primary[0]], item[secondary[0]] = primary[1], secondary[1]
        items.append({'table':table,'item':item})
    def reject(*args, **kwargs):
        raise ValueError('S3 not supported by NoSQL planner')
    event = generator.generate_input(None, 'test', None, [], [], reject, record)
    return {'status':'planned','checked_cases':0,'schema':schema,'items':items,'event':event}


def _run(payload: dict) -> dict:
    if not isinstance(payload, dict) or payload.get("protocol") != "sebs_provider_reference_v1":
        raise ValueError("Protocollo della reference provider non supportato")
    importlib.invalidate_caches()
    sys.path.insert(0, str(SOURCE_ROOT))
    # Configurazione SDK standard, senza modificare il wrapper AWS originale:
    # forziamo indirizzamento S3 path-style per il DNS della rete Docker.
    sdk_config = SOURCE_ROOT / "aws_config.ini"
    if sdk_config.is_file():
        os.environ["AWS_CONFIG_FILE"] = str(sdk_config)
    generator = importlib.import_module("benchmark_input")
    mode = payload.get("mode", "reference")
    data_dir = None
    if payload.get("nosql_plan"):
        if mode == "plan":
            with open(os.devnull, "w", encoding="utf-8") as sink:
                with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                    return _nosql_plan(generator, payload)
        # UUIDs are generated exactly once, in the original isolated planner.
        event = payload["expected_event"]
    elif "asset_manifest" in payload:
        data_dir = str(SOURCE_ROOT / payload["asset_data_dir"])
        with open(os.devnull, "w", encoding="utf-8") as sink:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                event, uploads = _asset_plan(generator, payload)
        if mode == "plan":
            return {"status": "planned", "checked_cases": 0, "event": event, "uploads": uploads}
        if uploads != payload.get("expected_uploads"):
            raise ValueError("Original generator asset plan changed")
    else:
        args = payload.get("generator_args")
        if not isinstance(args, list):
            raise ValueError("Argomenti del generatore SeBS mancanti")
        event = generator.generate_input(*args)
    if not isinstance(event, dict):
        raise TypeError("Il generatore originale non ha restituito un evento JSON")
    if "expected_event" in payload and event != payload["expected_event"]:
        raise ValueError("Input del generatore originale diverso dalla suite provider attestata")
    if mode not in ("reference", "validate"):
        raise ValueError("Modalita' worker provider non supportata")
    if mode == "reference":
        handler_module = importlib.import_module(payload["handler_module"])
        handler = getattr(handler_module, payload["entry_point"])
    storage_module = importlib.import_module(payload["storage_module"])
    nosql_mode = payload.get("nosql_plan", False)
    storage = getattr(storage_module, "nosql" if nosql_mode else "storage").get_instance()
    if nosql_mode:
        local = os.environ.get("AWS_ENDPOINT_URL_DYNAMODB")
        actual = storage.client.meta.client.meta.endpoint_url
        if not local or actual.rstrip("/") != local.rstrip("/"):
            raise ValueError("Endpoint DynamoDB del wrapper non emulato")
    # Fallire esplicitamente se un wrapper boto3 non viene indirizzato a Floci.
    # L'isolamento di rete impedirebbe comunque l'accesso ad AWS, ma il
    # controllo rende diagnosticabile una configurazione SDK errata.
    local_s3 = None if nosql_mode else os.environ.get("AWS_ENDPOINT_URL_S3")
    client = getattr(storage, "client", None)
    if local_s3 and client is not None and hasattr(client, "meta"):
        actual_endpoint = getattr(client.meta, "endpoint_url", "")
        if actual_endpoint.rstrip("/") != local_s3.rstrip("/"):
            raise ValueError(
                f"Endpoint S3 del wrapper non emulato: {actual_endpoint!r}"
            )

    fixture_name = payload.get("fixture_file")
    if fixture_name is not None:
        fixture_file = SOURCE_ROOT / fixture_name
        if fixture_file.resolve().parent != SOURCE_ROOT.resolve():
            raise ValueError("File fixture non valido")
        fixture_bytes = fixture_file.read_bytes()
        if hashlib.sha256(fixture_bytes).hexdigest() != payload["fixture_sha256"]:
            raise ValueError("Hash della fixture HTTP diverso dall'atteso")
        url = payload["fixture_url"]
        # L'evento deve mantenere esattamente l'URL generato da input.py.
        if event.get("object", {}).get("url") != url:
            raise ValueError("La fixture non corrisponde all'URL del generatore originale")

        def offline_urlopen(request, *args, **kwargs):
            actual = request.full_url if isinstance(request, urllib.request.Request) else request
            if actual != url:
                raise RuntimeError("Download HTTP non previsto nella reference isolata")
            return io.BytesIO(fixture_bytes)

        request_context = patch("urllib.request.urlopen", side_effect=offline_urlopen)
    else:
        # Niente rete pubblica disponibile nel container: download non consentiti.
        request_context = contextlib.nullcontext()

    with open(os.devnull, "w", encoding="utf-8") as sink:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            if mode == "reference":
                with request_context:
                    output = handler(event)
            else:
                output = payload.get("output")
                if not isinstance(output, dict):
                    raise TypeError("Output Go da validare non valido")
            # Il validatore usa il client storage ORIGINALE, non None.
            # Il parametro language riproduce l'oracolo Python originale.
            key = None
            if data_dir is not None and payload["asset_bindings"]["output_buckets"]:
                # Do not let a pre-seeded input masquerade as the output.
                result = output.get("result") if isinstance(output, dict) else None
                key = result.get("key") if isinstance(result, dict) else None
                prefix = event["bucket"]["output"] + "/"
                if (not isinstance(key, str) or not key.startswith(prefix) or key == prefix
                        or result.get("bucket") != event["bucket"]["bucket"]):
                    return {"status": "failed", "checked_cases": 0,
                            "error_type": "ProviderOutputContract",
                            "error_message": (
                                "Expected a real output object in the allocated S3 output prefix: "
                                f"expected bucket={event['bucket']['bucket']!r}, prefix={prefix!r}; "
                                f"returned bucket={repr(result.get('bucket') if isinstance(result, dict) else None)[:100]}, "
                                f"key={repr(key)[:200]}.")[:500]}
            try:
                feedback = generator.validate_output(data_dir, event, output, "python", storage)
            except Exception as exc:
                # Un oggetto assente e' un errore del risultato Go, non
                # un guasto di Floci. Errori di connessione/configurazione
                # restano setup_error e non consumano tentativi LLM.
                response = getattr(exc, "response", None)
                error = response.get("Error", {}) if isinstance(response, dict) else {}
                code = error.get("Code") if isinstance(error, dict) else None
                if mode == "validate" and code in ("NoSuchKey", "404", "NotFound"):
                    message = "Oggetto richiesto dal Go assente nello storage S3"
                    if key is not None:
                        message += (
                            f": bucket={event['bucket']['bucket']!r}, key={key!r}. "
                            "The returned key must be the exact key used for a successful upload."
                        )
                    return {"status": "failed", "checked_cases": 0,
                            "error_type": type(exc).__name__, "error_message": message[:500]}
                raise
    if feedback is not None:
        return {"status": "failed", "checked_cases": 0,
                "error_type": "OriginalSeBSValidator", "error_message": str(feedback)[:500]}
    if nosql_mode:
        return {"status":"passed","checked_cases":1,"storage_checked":True}
    if not isinstance(output, dict) or not isinstance(output.get("result"), dict):
        raise TypeError("Output della reference non JSON")
    result = output["result"]
    return {"status": "passed", "checked_cases": 1,
            "result_key": result.get("key"), "result_bucket": result.get("bucket"),
            "result_url": result.get("url"), "storage_checked": True}


def main() -> None:
    try:
        answer = _run(json.load(sys.stdin))
    except BaseException as exc:
        answer = _error(exc)
    json.dump(answer, sys.stdout, ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
