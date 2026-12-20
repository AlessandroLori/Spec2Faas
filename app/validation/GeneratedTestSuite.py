"""Persistence of approved TestDesigner suites alongside ReDataset sources."""
import ast
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import tempfile

from app.redataset.Repository import ReDatasetRepository
from app.redataset.Models import auxiliary_files_sha256
from .LocalAssets import asset_paths
from .TestDesignerWorker import json_value

PROVENANCE = 'generated_by_spec2faas_test_designer'
MAX_CASES = 64
MIN_CASES = 3


def encode(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


SUPPORTED_ROLES = ('workflow_handler_source', 'benchmark_handler_source')
COVERAGE_SCOPE = 'source_callable_bodies_v1'


def source_contract(source, *, allow_s3_wrapper=False, allow_nosql_wrapper=False):
    """Ordinary Python SeBS sources, including imports and auxiliary functions.

    The transport still invokes the entry point with a fixed positional array.
    Original local data assets are read-only; relative imports require a module/provider runtime.
    """
    c = source.candidate
    if (c.language != 'python' or c.source_id not in ('sebs-master', 'sebs-feature-workflows')
            or c.role not in SUPPORTED_ROLES):
        raise ValueError('TestDesigner requires a supported SeBS Python source')
    suite_path(c)
    list(asset_paths(source.auxiliary_files))
    tree = ast.parse(source.code)
    relative = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level]
    wrapper = 'storage' if allow_s3_wrapper else 'nosql' if allow_nosql_wrapper else None
    if allow_s3_wrapper and allow_nosql_wrapper:
        raise ValueError('Select exactly one provider wrapper')
    if relative and (wrapper is None or any(
            n.level != 1 or n.module is not None or len(n.names) != 1
            or n.names[0].name != wrapper or n.names[0].asname is not None
            for n in relative)):
        raise ValueError('Relative imports require the local-module/provider fixture runtime')
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == c.entry_point]
    if len(entries) != 1:
        raise ValueError('TestDesigner requires one synchronous top-level entry point')
    fn = entries[0]
    a = fn.args
    if (fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs
            or any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(tree))):
        raise ValueError('Unsupported reference signature or shared mutable state contract')
    # Defaults and annotations are allowed; all positional arguments are
    # supplied explicitly, just as in the existing Go harness.
    args = a.posonlyargs + a.args
    return f'def {fn.name}({", ".join(x.arg for x in args)}):', len(args), fn.lineno


def callable_body_lines(source):
    """Static denominator scope: all callable bodies in the source file.

    Includes uncalled functions, nested definitions and class methods. Module
    initialization and imports outside callable bodies cannot inflate coverage.
    Coverage.py determines which of these physical lines are executable.
    """
    lines = set()
    for node in ast.walk(ast.parse(source.code)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                first = min([stmt.lineno] + [d.lineno for d in getattr(stmt, 'decorator_list', [])])
                lines.update(range(first, stmt.end_lineno + 1))
    return lines


def suite_path(candidate):
    p = PurePosixPath(candidate.corpus_path)
    if p.is_absolute() or '..' in p.parts or p.parent.name != 'python' or p.suffix != '.py' or p.parts[0] != 'functions':
        raise ValueError('Unsupported source layout for generated tests')
    return (p.parent.parent / 'tests' / (p.stem + '_generated_cases.json')).as_posix()


def validate_document(source, doc):
    from app.providers.GeneratedS3Inputs import PUBLISHED_PROVENANCES, validate_s3_document
    if isinstance(doc, dict) and doc.get('provenance') in PUBLISHED_PROVENANCES:
        return validate_s3_document(source, doc)
    from app.providers.GeneratedDynamoInputs import PUBLISHED as DYNAMO_PUBLISHED, validate_document as validate_dynamo
    if isinstance(doc,dict) and doc.get('provenance') == DYNAMO_PUBLISHED:
        return validate_dynamo(source,doc)
    c = source.candidate
    if (not isinstance(doc, dict) or doc.get('schema_version') != 1 or doc.get('provenance') != PROVENANCE
            or doc.get('function_candidate_id') != c.candidate_id or doc.get('source_task_id') != c.source_task_id
            or doc.get('source_sha256') != c.source_sha256 or doc.get('entry_point') != c.entry_point):
        raise ValueError('Generated suite identity mismatch')
    _, arity, _ = source_contract(source)
    expected_assets = auxiliary_files_sha256(source.auxiliary_files) if source.auxiliary_files else None
    if doc.get('auxiliary_sha256') != expected_assets:
        raise ValueError('Generated suite local data assets identity mismatch')
    cases = doc.get('cases')
    if not isinstance(cases, list) or not MIN_CASES <= len(cases) <= MAX_CASES or doc.get('cases_sha256') != digest(cases):
        raise ValueError('Generated suite integrity mismatch')
    seen = set()
    for i, case in enumerate(cases, 1):
        if (not isinstance(case, dict) or set(case) != {'case_id', 'args', 'expected'}
                or case['case_id'] != f'case_{i:06d}' or type(case['args']) is not list or len(case['args']) != arity):
            raise ValueError('Invalid generated case')
        json_value(case['args']); json_value(case['expected'])
        key = encode(case['args'])
        if key in seen:
            raise ValueError('Duplicate generated case')
        seen.add(key)
    validate_quality(source, doc)
    return doc


def validate_quality(source, doc):
    q = doc.get('quality', {})
    if not isinstance(q, dict):
        raise ValueError('Invalid coverage evidence')
    lines = q.get('executed_lines'); missing = q.get('missing_lines')
    if (not isinstance(lines, list) or not isinstance(missing, list) or not lines
            or any(type(n) is not int or n <= 0 for n in lines + missing)
            or len(set(lines + missing)) != len(lines + missing)):
        raise ValueError('Invalid coverage evidence')
    if 'coverage_scope' in q:
        if q['coverage_scope'] != COVERAGE_SCOPE or not set(lines + missing) <= callable_body_lines(source):
            raise ValueError('Invalid generated coverage scope')
        if doc.get('python_requirements_sha256') != source.python_requirements_sha256:
            raise ValueError('Generated suite requirements identity mismatch')
    threshold = q.get('min_line_coverage'); percentage = q.get('line_coverage')
    actual = 100 * len(lines) / (len(lines) + len(missing))
    if (type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 100
            or type(percentage) not in (int, float) or not math.isclose(percentage, actual, abs_tol=1e-8)
            or actual < threshold or q.get('independent_runs_per_case') != 2):
        raise ValueError('Generated suite has not met the quality gate')
    return doc


def read_existing(source):
    if not source.tests:
        return None
    if (source.candidate.role in SUPPORTED_ROLES
            and source.candidate.test_path.endswith('_generated_cases.json')):
        if source.candidate.test_path != suite_path(source.candidate):
            raise ValueError('Unexpected generated suite path')
        if len(source.tests) != 1 or source.tests[0].path != source.candidate.test_path:
            raise ValueError('Ambiguous generated suite or mismatching test path')
        from .TestDesignerRunner import _unique_object
        raw = source.tests[0].content
        if len(raw.encode('utf-8')) > 16 * 1024 * 1024:
            raise ValueError('Generated suite exceeds byte bound')
        return validate_document(source, json.loads(raw, object_pairs_hook=_unique_object))
    return None


def publish(repository, source, document):
    """Never overwrite tests. Serialize writers; commit catalog last via atomic replace."""
    validate_document(source, document)
    root = repository.root
    catalog = root / ReDatasetRepository._CATALOG_PATH
    relative = suite_path(source.candidate)
    target = root / relative
    # Directory flock survives catalog inode replacement and leaves no lock file.
    lock_fd = os.open(catalog.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        fresh = ReDatasetRepository(root).load_source(source.candidate.candidate_id)
        if fresh != source or fresh.tests:
            raise ValueError('Catalog/source changed or tests already exist; refusing publication')
        from app.providers.GeneratedS3Inputs import PUBLISHED_PROVENANCES, APPEND_PUBLISHED_PROVENANCE, original_wrapper, validate_s3_document
        if document.get('provenance') in PUBLISHED_PROVENANCES:
            from app.providers.GeneratedS3Inputs import source_supported
            from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
            dependency = ProviderDependencyResolver(repository).resolve(fresh)
            append_only = document['provenance'] == APPEND_PUBLISHED_PROVENANCE
            if not source_supported(fresh, dependency, append_only=append_only):
                raise ValueError('Source no longer satisfies generated S3 contract')
            validate_s3_document(fresh, document, wrapper=original_wrapper(repository, fresh))
        from app.providers.GeneratedDynamoInputs import (PUBLISHED as DYNAMO_PUBLISHED,
            source_supported as dynamo_supported, original_wrapper as dynamo_wrapper, validate_document as validate_dynamo)
        if document.get('provenance') == DYNAMO_PUBLISHED:
            from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
            dependency = ProviderDependencyResolver(repository).resolve(fresh)
            if not dynamo_supported(fresh,dependency):
                raise ValueError('Source no longer satisfies generated DynamoDB contract')
            validate_dynamo(fresh,document,wrapper=dynamo_wrapper(repository,fresh))
        if target.resolve() != target or not target.resolve().is_relative_to(root):
            raise ValueError('Invalid publication path')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            raise FileExistsError('Generated suite file already exists; inspect before retry')
        raw = catalog.read_bytes()
        reader = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))
        rows = list(reader)
        matches = [r for r in rows if r['function_candidate_id'] == source.candidate.candidate_id]
        if len(matches) != 1 or matches[0]['test_path']:
            raise ValueError('Catalog association changed')
        matches[0]['test_path'] = relative
        out = io.StringIO(newline='')
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator='\r\n' if b'\r\n' in raw else '\n')
        writer.writeheader(); writer.writerows(rows)
        data = (json.dumps(document, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()
        temp_suite = temp_catalog = None
        linked = committed = False
        try:
            for path, content, mode in ((target, data, 0o644), (catalog, out.getvalue().encode(), catalog.stat().st_mode & 0o777)):
                fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
                if path == target: temp_suite = name
                else: temp_catalog = name
                with os.fdopen(fd, 'wb') as f:
                    os.fchmod(f.fileno(), mode); f.write(content); f.flush(); os.fsync(f.fileno())
            os.link(temp_suite, target)  # Atomic no-overwrite publication.
            linked = True
            os.replace(temp_catalog, catalog)
            committed = True
        finally:
            for name in (temp_suite, temp_catalog):
                if name and os.path.exists(name): os.unlink(name)
            if linked and not committed: target.unlink()
        return relative
    finally:
        os.close(lock_fd)
