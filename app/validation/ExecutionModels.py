import json
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from .PythonReferenceWorker import parse_json_integer, parse_json_float, reject_json_constant

# Small records preserve the existing CaseExecution.value interface. Larger
# records are retained verbatim in a private, anonymous temporary file.
INLINE_OUTPUT_BYTES = 4096
DYNAMIC_OUTPUT_BYTES = 256 * 1024 * 1024


class _OutputSpool:
    """Lifetime of the shared anonymous file, independent of result copies."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.lock = threading.Lock()

    def read(self, offset: int, size: int) -> bytes:
        with self.lock:
            self.stream.seek(offset)
            return self.stream.read(size)

    def __del__(self):
        self.stream.close()


@dataclass(frozen=True, slots=True)
class CaseExecution:
    """Output restituito da un singolo caso nel linguaggio eseguito."""

    case_id: str
    status: str
    value: Any = None
    error_message: str | None = None
    # The shared file stays alive while any CaseExecution references it.
    raw_output: tuple[_OutputSpool, int, int] | None = field(default=None, repr=False)
    output_type: str | None = None
    provider_evidence: dict | None = field(default=None, repr=False)

    def read_record(self, limit: int | None = None) -> bytes:
        if self.raw_output is None:
            raise ValueError("No deferred JSON record")
        stream, offset, length = self.raw_output
        size = length if limit is None else min(length, limit)
        data = stream.read(offset, size)
        if len(data) != size:
            raise RuntimeError("Incomplete temporary JSON record")
        return data

    def output_excerpt(self, json_short, max_chars: int = 2400) -> str:
        if self.raw_output is None:
            return json_short(self.value, max_chars)
        preview = self.read_record(max_chars).decode("utf-8", "replace")[:max_chars]
        return "JSON record: " + preview + ("... [troncato]" if self.raw_output[2] > max_chars else "")

    @classmethod
    def decode_dynamic_records(cls, stream: BinaryIO, suite, *, max_record_bytes: int):
        """Validate complete JSON-lines in order, retaining only big records on disk.

        Ownership of stream transfers to the returned cases when needed. The
        caller closes it on failure or when there are no deferred records.
        """
        stream.seek(0)
        cases = []
        owner = None
        inline_limit = min(INLINE_OUTPUT_BYTES, sys.get_int_max_str_digits() or INLINE_OUTPUT_BYTES)
        for index, case in enumerate(suite.cases):
            offset = stream.tell()
            line = stream.readline(max_record_bytes + 1)
            if len(line) > max_record_bytes:
                raise OverflowError("JSON output record exceeds the configured byte budget")
            if not line:
                raise ValueError("Missing JSON output record")
            row = json.loads(line.decode("utf-8"), parse_int=parse_json_integer, parse_float=parse_json_float,
                             parse_constant=reject_json_constant)
            if (not isinstance(row, dict) or type(row.get("index")) is not int
                    or row["index"] != index or "value" not in row
                    or not isinstance(row.get("error", ""), str)):
                raise ValueError("Invalid JSON output record")
            error = (row.get("error") or "")[:1600] or None
            deferred = len(line) > inline_limit
            if deferred and owner is None:
                owner = _OutputSpool(stream)
            cases.append(cls(case.case_id, "error" if error else "returned",
                             None if deferred else row["value"], error,
                             (owner, offset, len(line)) if deferred else None,
                             type(row["value"]).__name__ if deferred else None))
            del row, line
        if stream.read(1):
            raise ValueError("Unexpected extra JSON output")
        return tuple(cases)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Risultati di esecuzione, separati dagli output attesi dei test."""

    candidate_id: str
    test_sha256: str
    language: str
    code_sha256: str
    status: str
    cases: tuple[CaseExecution, ...]
    compile_seconds: float
    execution_seconds: float
    error_message: str | None = None

    @property
    def completed(self) -> bool:
        """Indica che l'esecutore ha restituito un esito per ogni caso."""
        return self.status == "completed"
