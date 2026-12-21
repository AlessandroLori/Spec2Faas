"""Bounded iterative input generation and isolated reference coverage."""
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

from .GeneratedTestSuite import MAX_CASES, MIN_CASES, PROVENANCE, COVERAGE_SCOPE, callable_body_lines, digest, encode, source_contract, validate_document
from .TestDesignerWorker import json_value
from app.redataset.Models import auxiliary_files_sha256
from app.providers.ProviderRuntimeProfile import THREAD_ENV
from .LocalAssets import stage_assets, asset_context

MAX_RESPONSE_BYTES = 131_072
MAX_INPUT_BYTES = 8_192
MAX_BATCH = 32


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'Duplicate JSON key: {key}')
        obj[key] = value
    return obj


def parse_response(raw):
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > MAX_RESPONSE_BYTES:
        raise ValueError('Missing text or response exceeds budget')
    fenced = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', raw, re.DOTALL | re.IGNORECASE)
    obj = json.loads(fenced.group(1) if fenced else raw, object_pairs_hook=_unique_object)
    if not isinstance(obj, dict) or set(obj) != {'cases'} or type(obj['cases']) is not list or not 1 <= len(obj['cases']) <= MAX_BATCH:
        raise ValueError('Expected JSON object with 1 to 32 cases')
    return obj['cases']


def describe_json_error(exc, *, structural_feedback=False):
    """Explain a strict parser failure without editing the model's response."""
    token = re.match(r'(?:None|True|False)\b', exc.doc[exc.pos:exc.pos + 8])
    context = exc.doc[max(0, exc.pos - 35):exc.pos + 35]
    message = f'Invalid response: JSON syntax error at line {exc.lineno}, column {exc.colno}: {exc.msg}. '
    if token:
        value = token.group()
        correct = {'None': 'null', 'True': 'true', 'False': 'false'}[value]
        message += f'Unexpected Python literal {value}; use JSON {correct}. '
    if structural_feedback and not token:
        unexpected = exc.doc[exc.pos:exc.pos + 1]
        if exc.msg == "Extra data":
            message += 'The JSON document ended before the remaining text. Return exactly one root object with one cases array. '
        elif exc.msg == "Expecting ',' delimiter" and unexpected in ('}', ']'):
            message += ('Unexpected closing ' + repr(unexpected) +
                        ' at this position; check for an extra closing bracket/brace and use commas BETWEEN case objects inside the cases array. ')
        elif exc.msg == "Expecting ',' delimiter":
            message += 'Check commas and matching brackets/braces between members of the JSON document. '
        elif exc.msg == "Expecting property name enclosed in double quotes":
            message += 'Object keys must be double-quoted and there must be no trailing commas. '
    message += 'Use strict JSON values (null, true, false). No cases from this response were executed.'
    return {'error': message, 'response_excerpt': context}


def _rejection_summary(rejection):
    """Keep the cause visible even when the candidate contains large fixture data."""
    parts = ['Error: ' + str(rejection['error'])[:700]]
    location = rejection.get('source_error_location')
    if location:
        label = ('Exception in original Python source' if location['exception_origin_in_source']
                 else 'Last original Python call site (exception propagated from elsewhere)')
        parts.append(f"{label}, line {location['line']}: {location['statement'][:300]}")
    if rejection.get('s3_failed_requests'):
        parts.append('Observed failed S3 requests: ' + encode(rejection['s3_failed_requests'])[:900])
    if 'args' in rejection:
        parts.append('Arguments: ' + encode(rejection['args'])[:400])
    fixture = rejection.get('s3')
    if isinstance(fixture, dict):
        inventory = []
        for bucket in fixture.get('buckets', []):
            for obj in bucket.get('objects', []):
                inventory.append({'bucket': bucket['name'], 'key': obj['key'],
                                  'stored_representation': ','.join(k for k in obj if k != 'key'),
                                  **({'text_preview': obj['text'][:80]} if 'text' in obj else {})})
            if not bucket.get('objects'):
                inventory.append({'bucket': bucket['name'], 'objects': []})
        parts.append('Canonical initial S3 inventory: ' + encode(inventory)[:600])
    if 'dynamodb' in rejection:
        parts.append('Initial DynamoDB fixture (bounded): ' + encode(rejection['dynamodb'])[:400])
    if 'input' in rejection:
        parts.append('Rejected input: ' + str(rejection['input'])[:300])
    if 'response_excerpt' in rejection:
        parts.append('Response excerpt: ' + str(rejection['response_excerpt'])[:100])
    return '\n'.join(parts)


def feedback(quality, rejected, cases):
    # Full cases and diagnostics remain on disk; bound the model-facing summary.
    accepted = '\n'.join(encode(c['args'])[:400] for c in cases[-8:]) or '(none)'
    errors = '\n'.join(_rejection_summary(r) for r in rejected[-6:]) or '(none)'
    return (f'<PREVIOUS GENERATION FEEDBACK>\nAccepted input cases: {len(cases)}\n'
            f'Rejection diagnostics in previous generation: {len(rejected)}\n'
            f'Current line coverage: {format(quality["line_coverage"], ".2f") + "%" if cases else "not measured (no accepted cases)"}\n'
            f'Required minimum line coverage: {quality["min_line_coverage"]}%\n'
            f'Minimum distinct accepted cases: {MIN_CASES}\n'
            f'Uncovered source lines:\n{chr(10).join(quality["missing_line_text"][:40])[:2400] or "(none measured)"}\n'
            f'Rejected input cases and execution errors:\n{errors}\n'
            f'Previously accepted input cases (bounded summary):\n{accepted}\n'
            '</PREVIOUS GENERATION FEEDBACK>\n\n<ADDITIONAL INSTRUCTIONS>\n'
            '- Generate 3 to 6 additional distinct valid input cases to improve line coverage.\n'
            '- Focus on the uncovered execution paths.\n'
            '- Correct response format errors before generating more inputs. Use strict JSON literals null, true, false.\n'
            '- Use the execution errors to avoid repeating invalid inputs.\n'
            '- Do not repeat, modify or reproduce previously accepted test cases.\n'
            '- Do not generate expected outputs.\n'
            '- Return only additional input cases in the specified JSON format.\n'
            '</ADDITIONAL INSTRUCTIONS>\n\nPlease generate additional test inputs:')


class DockerTestDesignerReference:
    """Use an existing, locally verified coverage-enabled Python 3.11 image."""
    def __init__(self, image, timeout_seconds=30, docker='docker', *, provider_session=None, wrapper=None, wrapper_module='storage', measure_coverage=True, provider_dependencies=False, model_asset_inference=False, native_asset_execution=False):
        self.image = image
        self.timeout = timeout_seconds
        self.docker = docker
        self.image_id = None
        self.identity = None
        self.provider_session = provider_session
        self.wrapper = wrapper
        self.wrapper_module = wrapper_module
        self.measure_coverage = measure_coverage
        self.provider_dependencies = provider_dependencies
        self.model_asset_inference = model_asset_inference
        self.native_asset_execution = native_asset_execution
        if native_asset_execution and (provider_session is None or not provider_dependencies or model_asset_inference):
            raise ValueError("Native asset execution requires its dedicated provider runtime")
        if model_asset_inference and (provider_session is None or not provider_dependencies):
            raise ValueError("Model inference requires an isolated provider dependency environment")
        if (not measure_coverage or provider_dependencies) and provider_session is None:
            raise ValueError("Extended reference requires a provider session")
        if wrapper_module not in ('storage','nosql'): raise ValueError('Unsupported provider wrapper')
        if (provider_session is None) != (wrapper is None) or (wrapper is not None and type(wrapper) is not bytes):
            raise ValueError('S3 reference requires its owned session and original wrapper')

    def _invoke(self, tail, payload=None):
        name = 'spec2faas-designer-' + uuid.uuid4().hex
        command = [self.docker, 'run', '--rm', '--name', name, '--pull=never', '-i',
                   *(self.provider_session.workload_docker_args() if self.provider_session is not None
                     else ['--network=none']), '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                   *(['--memory=3g', '--memory-swap=3g'] if self.model_asset_inference else
                     ['--memory=2g', '--memory-swap=2g'] if self.native_asset_execution else
                     ['--memory=1g', '--memory-swap=1g'] if self.provider_dependencies else ['--memory=512m', '--memory-swap=512m']),
                   '--cpus=1', *['--env=' + env for env in THREAD_ENV], '--pids-limit=256' if self.model_asset_inference or self.native_asset_execution else '--pids-limit=64', '--user', f'{os.getuid()}:{os.getgid()}', '--tmpfs',
                   ('/tmp:rw,nosuid,nodev,size=256m,mode=1777' if self.model_asset_inference else
                    '/tmp:rw,nosuid,nodev,exec,size=256m,mode=1777' if self.native_asset_execution else
                    '/tmp:rw,nosuid,nodev,size=64m,mode=1777' if self.provider_dependencies else '/tmp:rw,nosuid,nodev,size=32m,mode=1777'),
                   *tail]
        try:
            result = subprocess.run(command, input=payload, text=True, capture_output=True, timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            # Never leave a timed-out reference executing. Cleanup targets only our unique name.
            clean = subprocess.run([self.docker, 'rm', '-f', name], capture_output=True, text=True, timeout=15)
            if clean.returncode and 'No such container' not in clean.stderr:
                raise RuntimeError('Reference timeout; Docker cleanup unconfirmed') from exc
            raise RuntimeError('Reference timeout; campaign stopped (not classified as invalid input)') from exc
        if result.returncode:
            raise RuntimeError(f'Reference Docker failure {result.returncode}: {result.stderr[-1000:]}')
        if len(result.stdout.encode()) > 1_000_000:
            raise RuntimeError('Reference protocol output exceeded budget')
        return json.loads(result.stdout)

    def preflight(self):
        result = subprocess.run([self.docker, 'image', 'inspect', '--format', '{{.Id}}', self.image],
                                capture_output=True, text=True, timeout=15, check=True)
        image_id = result.stdout.strip()
        if not re.fullmatch(r'sha256:[a-f0-9]{64}', image_id):
            raise RuntimeError('Unexpected Docker image identity')
        self.image_id = image_id
        if self.measure_coverage:
            program = 'import sys,json,coverage; print(json.dumps({"python":sys.version,"minor":list(sys.version_info[:2]),"coverage":coverage.__version__}))'
        else:
            program = 'import sys,json,importlib.metadata as m; print(json.dumps({"python":sys.version,"minor":list(sys.version_info[:2]),"boto3":m.version("boto3")}))'
        info = self._invoke(['--entrypoint', 'python', image_id, '-I', '-c', program])
        if info['minor'] != [3, 11] or (self.measure_coverage and info.get('coverage') != '7.13.3'):
            raise RuntimeError('Requires Python 3.11 and coverage 7.13.3 for measured replay')
        if not self.measure_coverage and info.get('boto3') != '1.44.11':
            raise RuntimeError('Ordinary provider reference SDK version mismatch')
        self.identity = {'image': self.image, 'image_id': image_id, **info}
        return self.identity

    def execute(self, source, args):
        if self.native_asset_execution:
            from app.providers.S3SpecializedOutputs import EXCAMERA_NATIVE_SHA256
            if (source.candidate.source_sha256 not in EXCAMERA_NATIVE_SHA256 or
                    hashlib.sha256(source.code.encode()).hexdigest()!=source.candidate.source_sha256):
                raise ValueError('Native asset resource profile requires reviewed ExCamera source')
        if self.model_asset_inference and (source.candidate.source_sha256!='fc3a14593d691bc31449cb7883eff2b8ab6d235528e1775551f5ae3ec4881a48'
                or hashlib.sha256(source.code.encode()).hexdigest()!=source.candidate.source_sha256):
            raise ValueError('Large model reference resource profile requires reviewed original analyse source')
        if not self.image_id:
            raise RuntimeError('Reference preflight required')
        worker = Path(__file__).with_name('TestDesignerWorker.py')
        with tempfile.TemporaryDirectory(prefix='spec2faas-designer-') as directory:
            root = Path(directory)
            root.chmod(0o755)
            package = root
            if self.provider_session is not None:
                package = root/'function'
                package.mkdir(mode=0o755)
                (package/'__init__.py').write_bytes(b'')
                (package/(self.wrapper_module+'.py')).write_bytes(self.wrapper)
                (package/(self.wrapper_module+'.py')).chmod(0o444)
                (root/'aws_config.ini').write_text('[default]\ns3 =\n    addressing_style = path\n')
            (package/'function.py').write_bytes(source.code.encode('utf-8'))
            (package/'function.py').chmod(0o444)
            (root/'worker.py').write_bytes(worker.read_bytes())
            (root/'worker.py').chmod(0o444)
            stage_assets(package, source.auxiliary_files)
            return self._invoke(['--mount', f'type=bind,source={root},target=/work,readonly',
                                 '--workdir', '/work',
                                 *(['--env', 'AWS_CONFIG_FILE=/work/aws_config.ini'] if self.provider_session is not None else []),
                                 '--entrypoint', 'python', self.image_id, '-I', '-B', '/work/worker.py',
                                 '/work/function/function.py' if self.provider_session is not None else '/work/function.py'],
                                encode({'entry_point': source.candidate.entry_point, 'args': args,
                                        **({'measure_coverage': False} if not self.measure_coverage else {}),
                                        **(({ 'provider_s3': True} if self.wrapper_module=='storage' else {'provider_dynamodb': True})
                                           if self.provider_session is not None else {})}))


def _coverage(results, minimum, source):
    scope = callable_body_lines(source)
    covered = set(); universe = None; branches = set(); all_branches = None
    for result in results:
        hit = set(result['executed_lines']) & scope
        full = hit | (set(result['missing_lines']) & scope)
        branch_hit = {tuple(p) for p in result['executed_branches'] if p[0] in scope}
        branch_full = branch_hit | {tuple(p) for p in result['missing_branches'] if p[0] in scope}
        if universe is not None and (full != universe or branch_full != all_branches):
            raise RuntimeError('Coverage topology changed across independent runs')
        universe, all_branches = full, branch_full
        covered |= hit; branches |= branch_hit
    missing = sorted((universe or set()) - covered)
    return {'coverage_scope': COVERAGE_SCOPE, 'min_line_coverage': minimum, 'line_coverage': 100 * len(covered) / len(universe) if universe else 0.0,
            'executed_lines': sorted(covered), 'missing_lines': missing,
            'missing_line_text': [f'{n}: {source.code.splitlines()[n-1]}' for n in missing],
            'branch_coverage': 100 * len(branches) / len(all_branches) if all_branches else None,
            'executed_branches': sorted([list(p) for p in branches]),
            'missing_branches': sorted([list(p) for p in (all_branches or set()) - branches]),
            'independent_runs_per_case': 2}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + '\n', encoding='utf-8')


async def generate_suite(source, designer, reference, run_dir, *, model, minimum=80.0, corrections=5, options=None, environment_evidence=None, s3_inputs=False, s3_append_inputs=False, dynamodb_inputs=False):
    if type(corrections) is not int or not 0 <= corrections <= 30 or not math.isfinite(minimum) or not 0 < minimum <= 100:
        raise ValueError("Invalid generation budget or coverage threshold")
    if s3_inputs and dynamodb_inputs: raise ValueError('Select only one provider fixture')
    fixture_name = 's3' if s3_inputs else 'dynamodb' if dynamodb_inputs else None
    provider_inputs = fixture_name is not None
    signature, arity, _ = source_contract(source, allow_s3_wrapper=s3_inputs,allow_nosql_wrapper=dynamodb_inputs)
    if source.tests:
        raise ValueError('Existing tests must not be replaced')
    if (s3_append_inputs != bool(getattr(reference, 'append_only', False))
            or (s3_append_inputs and not s3_inputs)):
        raise ValueError('Append input generation requires the explicit append reference contract')
    if s3_inputs:
        from app.providers.GeneratedS3Inputs import output_equivalence
        if getattr(reference,'output_contract',None) != output_equivalence(source):
            raise ValueError('Generated S3 output contract does not match verified source')
    provider_fields = (('s3_reads', 's3_writes', 's3_initial_state_sha256', 's3_effects_sha256')
                       if s3_append_inputs else ('s3_reads', 's3_state_sha256'))
    dynamo_contract=None
    if s3_append_inputs:
        from app.providers.S3SpecializedOutputs import EXCAMERA_DOWNSTREAM
        if getattr(reference,'output_contract',None) in EXCAMERA_DOWNSTREAM:
            provider_fields += ('s3_seed',)
    if dynamodb_inputs:
        from app.providers.GeneratedDynamoInputs import output_equivalence
        dynamo_contract=output_equivalence(source)
        if getattr(reference,'dynamo_output_contract',None)!=dynamo_contract:
            raise ValueError('Generated DynamoDB output contract does not match verified source')
        provider_fields=('dynamo_audit','dynamo_final')
    options = options or {}
    identity = await asyncio.to_thread(reference.preflight)
    if environment_evidence is not None:
        identity = {**identity, "prepared_base": environment_evidence}
    if provider_inputs:
        from app.agents.EnvironmentPreparation import EnvironmentPreparation
        EnvironmentPreparation.validate_provider_prepared(source, identity)
    cases = []; evidence = []; seen = set(); rejected = []; format_failed = False
    q = _coverage([], minimum, source)
    specification = 'Not available; use the original implementation.'
    if provider_inputs:
        specification += '\n' + reference.input_context()
        if s3_inputs:
            from app.providers.S3SpecializedOutputs import ML_TRAIN, fixture_kind
            if fixture_kind(source)==ML_TRAIN:
                specification += '\nFor this source the NPY data-only recipes defined in the system prompt are also supported; use them for features and labels.'
    context = asset_context(source.auxiliary_files)
    if context:
        specification += '\n<local_data_assets>\n' + context + '\n</local_data_assets>'
    (run_dir/'system-prompt.txt').write_text(designer.INPUT_SYSTEM_PROMPT, encoding='utf-8')
    for attempt in range(corrections + 1):
        previous = feedback(q, rejected, cases) if attempt else None
        if previous is not None and provider_inputs:
            previous += f'\nEach additional case must contain args AND its complete {fixture_name} fixture. '
            previous += 'Accepted case identities include both arguments and fixtures: ' + encode(
                [{'args': c['args'], fixture_name: c[fixture_name]} for c in cases[-4:]])[:1500]
            if s3_append_inputs and not any(c['s3_writes'] for c in cases):
                from app.providers.S3SpecializedOutputs import VIDEO_DECODE, ML_GENERATE
                method = 'upload' if getattr(reference,'output_contract',None)in (VIDEO_DECODE,ML_GENERATE) else 'upload_stream'
                previous += '\nNo accepted input has produced a new S3 object yet. Include valid inputs exercising '+method+'.'
            if format_failed:
                previous += ('\nThe previous response was rejected as a whole BEFORE any case execution. '
                             'Regenerate a fresh complete response using the indented multi-case example in the system prompt. '
                             f'Return 3 to 6 cases, each with args and {fixture_name}, within ONE cases array. '
                             'Check all closing braces and commas between cases. No automatic repair is performed.')

        user = designer.build_input_prompt(specification, signature, source.code, previous)
        folder = run_dir/f'attempt_{attempt:02d}'
        folder.mkdir()
        (folder/'user-prompt.txt').write_text(user, encoding='utf-8')
        print(f'[TestDesigner] {"Initial generation" if not attempt else f"Correction {attempt}/{corrections}"}', flush=True)
        response = await designer.generate_inputs(user, **options)
        raw = response['raw_response']
        (folder/'response.txt').write_text(raw or '', encoding='utf-8')
        rejected = []
        format_failed = False
        try:
            batch = parse_response(raw)
        except json.JSONDecodeError as exc:
            batch = []; format_failed = True
            rejected.append(describe_json_error(exc, structural_feedback=provider_inputs))
        except (ValueError, RecursionError, UnicodeError) as exc:
            batch = []; format_failed = True
            rejected.append({'error': f'Invalid response: {str(exc)[:300]}'})
        if provider_inputs and format_failed:
            print('[TestDesigner] Batch rejected before execution: ' + rejected[0]['error'], flush=True)
        new = []
        write_observations = []
        for item in batch:
            try:
                if type(item) is not dict or set(item) != ({'args', fixture_name} if provider_inputs else {'args'}) or type(item['args']) is not list or len(item['args']) != arity:
                    raise ValueError(f'Expected an args array of exactly {arity} positional argument(s), ' + (f'a {fixture_name} fixture, ' if provider_inputs else '') + 'and no expected output')
                args = item['args']; json_value(args)
                key = encode(args)
                if provider_inputs:
                    fixture = reference.validate_fixture(item[fixture_name])
                    key = json.dumps({'args': args, fixture_name: fixture}, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(',', ':'))
                if len(encode(args).encode()) > MAX_INPUT_BYTES:
                    raise ValueError('Input exceeds size budget')
                if key in seen:
                    raise ValueError('Duplicate accepted input')
                if len(cases) >= MAX_CASES:
                    raise ValueError('Suite case budget reached')
            except (ValueError, RecursionError, UnicodeError) as exc:
                rejected.append({'input': str(item)[:500], 'error': str(exc)[:300]}); continue
            case_input = {'args': args, **({fixture_name: fixture} if provider_inputs else {})}
            execute_args = (source, args, fixture) if provider_inputs else (source, args)
            first = await asyncio.to_thread(reference.execute, *execute_args)
            if first['status'] != 'returned':
                if first['status'] != 'rejected': raise RuntimeError('Invalid reference status')
                rejected.append({**case_input, 'error': first['error'],
                                 **({'source_error_location': first['source_error_location']} if first.get('source_error_location') else {}),
                                 **({'s3_failed_requests': first['s3_failed_requests']} if s3_inputs and first.get('s3_failed_requests') else {})}); continue
            second = await asyncio.to_thread(reference.execute, *execute_args)
            if second['status'] != 'returned' or encode(first['expected']) != encode(second['expected']):
                rejected.append({**case_input, 'error': 'Second independent invocation rejected: ' + second['error'] if second['status'] == 'rejected' else 'Independent reference invocations disagree',
                                 **({'source_error_location': second['source_error_location']} if second.get('source_error_location') else {}),
                                 **({'s3_failed_requests': second['s3_failed_requests']} if s3_inputs and second.get('s3_failed_requests') else {})}); continue
            # Use only repeatable executed paths; do not let failed cases inflate coverage.
            if any(first[k] != second[k] for k in ('executed_lines','missing_lines','executed_branches','missing_branches')):
                rejected.append({**case_input, 'error': 'Independent coverage paths disagree'}); continue
            if provider_inputs and any(first[k] != second[k] for k in provider_fields):
                rejected.append({**case_input, 'error': ('Independent DynamoDB operation traces or state disagree' if dynamodb_inputs
                    else 'Independent S3 read/write effects disagree' if s3_append_inputs else 'Independent S3 read traces disagree')}); continue
            if dynamo_contract:
                from app.providers.GeneratedDynamoInputs import UUID4
                a,b=(r.get('dynamo_observation',{}).get('trip_id') for r in (first,second))
                if not all(type(v) is str and UUID4.fullmatch(v) for v in (a,b)) or a==b:
                    rejected.append({**case_input,'error':'Independent DynamoDB UUIDs did not demonstrate fresh identifiers'});continue
            if getattr(reference,'output_contract',None):
                from app.providers.GeneratedS3Inputs import verify_output_freshness
                try:
                    verify_output_freshness(reference.output_contract,args,first['s3_observation']['returned_value'],
                                           second['s3_observation']['returned_value'])
                except (KeyError,ValueError) as exc:
                    rejected.append({**case_input,'error':str(exc)[:300]}); continue
            case = {'case_id': f'case_{len(cases)+1:06d}', **case_input, 'expected': first['expected']}
            if provider_inputs:
                case.update({k: first[k] for k in provider_fields})
            if dynamo_contract:
                write_observations.append({'case_id':case['case_id'],'first':first['dynamo_observation'],
                                           'second':second['dynamo_observation']})
            if s3_append_inputs:
                # Preserve raw observed keys and state without treating them as stable oracles.
                write_observations.append({'case_id': case['case_id'],
                                           'first': first['s3_observation'],
                                           'second': second['s3_observation']})
            seen.add(key); cases.append(case); new.append(case); evidence.append(first)
        q = _coverage(evidence, minimum, source)
        write_json(folder/'evaluation.json', {'generation': {k:v for k,v in response.items() if k != 'raw_response'},
                   **({'response_status': 'parse_rejected' if format_failed else 'parsed',
                       'proposed_cases': len(batch)} if provider_inputs else {}),
                   **({'write_observations': write_observations} if s3_append_inputs or dynamo_contract else {}),
                   'accepted_new': new, 'rejected': rejected, 'coverage': q})
        line_display = f'{q["line_coverage"]:.2f}%' if cases else 'not measured'
        branch_display = ('not measured' if not cases else 'N/A (no branches)' if q['branch_coverage'] is None
                          else f'{q["branch_coverage"]:.2f}%')
        print(f'[TestDesigner] accepted={len(cases)} rejected={len(rejected)} line={line_display} branch={branch_display}', flush=True)
        if (len(cases) >= MIN_CASES and q['line_coverage'] >= minimum
                and (not s3_append_inputs or any(c['s3_writes'] for c in cases))): break
        if len(cases) >= MAX_CASES: break
    c = source.candidate
    approved = (len(cases) >= MIN_CASES and q['line_coverage'] >= minimum
                and (not s3_append_inputs or any(c['s3_writes'] for c in cases)))
    doc = {'schema_version': 1, 'provenance': PROVENANCE, 'function_candidate_id': c.candidate_id,
           'source_task_id': c.source_task_id, 'source_sha256': c.source_sha256, 'entry_point': c.entry_point,
           'model': model, 'prompt_version': designer.INPUT_PROMPT_VERSION, 'model_options': options,
           'reference_environment': identity, 'python_requirements_sha256': source.python_requirements_sha256, 'quality': q, 'cases_sha256': digest(cases), 'cases': cases}
    if s3_inputs:
        # A provider draft is not an ordinary publishable deterministic suite.
        # Downstream validation must replay the fixtures and verify read effects.
        if s3_append_inputs:
            from app.providers.GeneratedS3Inputs import APPEND_CONTRACT, APPEND_DRAFT_PROVENANCE, FIXED_ASSET_CONTRACT, EXCAMERA_CONTRACTS
            doc['provenance'] = APPEND_DRAFT_PROVENANCE
            doc['provider_contract'] = FIXED_ASSET_CONTRACT if getattr(reference,'output_contract',None) in EXCAMERA_CONTRACTS else APPEND_CONTRACT
            if getattr(reference,'output_contract',None):
                doc['output_equivalence'] = reference.output_contract
        else:
            doc['provenance'] = 'generated_by_spec2faas_test_designer_s3_draft'
            doc['provider_contract'] = 'aws-s3-read-only-v1'
    if dynamodb_inputs:
        from app.providers.GeneratedDynamoInputs import DRAFT, CONTRACT
        doc.update(provenance=DRAFT,provider_contract=CONTRACT)
        if dynamo_contract: doc['output_equivalence']=dynamo_contract
    if source.auxiliary_files:
        doc['auxiliary_sha256'] = auxiliary_files_sha256(source.auxiliary_files)
        doc['asset_context_version'] = 'local-data-assets-v1'
    write_json(run_dir/'tests.json', doc)
    write_json(run_dir/'coverage.json', q)
    if approved and not provider_inputs: validate_document(source, doc)
    if approved and dynamodb_inputs:
        from app.providers.GeneratedDynamoInputs import validate_document as validate_dynamo
        validate_dynamo(source,doc,wrapper=reference.wrapper,published=False)
    if approved and s3_inputs and (s3_append_inputs or (environment_evidence or {}).get("provider_dependency_environment")):
        from app.providers.GeneratedS3Inputs import validate_s3_document
        validate_s3_document(source, doc, wrapper=reference.wrapper, published=False, append_only=s3_append_inputs)
    return approved, doc, attempt + 1
