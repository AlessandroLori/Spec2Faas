"""Generate and publish reusable test inputs for unsupported-test-free Python functions."""
import argparse
import asyncio
from datetime import datetime, timezone
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import uuid

from app.redataset import ReDatasetRepository
from app.agents.EnvironmentPreparation import EnvironmentPreparation
from app.redataset.Models import auxiliary_files_sha256
from app.validation.LocalAssets import asset_manifest
from app.validation.GeneratedTestSuite import publish, read_existing, source_contract, suite_path
from app.validation.TestDesignerRunner import DockerTestDesignerReference, generate_suite, write_json


DEFAULT_PYTHON_IMAGE = 'spec2faas-test-designer:py311-coverage7.13.3'


async def _prepare_provider_reference(source, folder, report, *, model, client, ollama_host,
                                      environment_model=None, environment_max_repairs=10,
                                      ollama_num_ctx=None, ollama_think=None,
                                      designer_num_predict=None, model_timeout=300.0):
    """Reuse the deployer dependency preparation; retain the old image for simple sources."""
    from app.providers.ProviderRuntimeProfile import STANDARD
    from app.providers.ProviderTestRuntime import ProviderTestRuntime, ensure_provider_reference_image
    from app.providers.S3SpecializedOutputs import EXCAMERA_CONTRACTS, fixture_kind
    if fixture_kind(source) in EXCAMERA_CONTRACTS:
        # Original binaries are supplied via the verified S3 seed at invocation time.
        # Prepare a glibc runtime rather than assuming Alpine/musl compatibility.
        manager=EnvironmentPreparation.provider_python_manager(directory=folder/'environment')
        ordinary=await asyncio.to_thread(manager.build,language='python',source=source.code,
            entry=source.candidate.entry_point,pip=manager.resolved_python_packages(source.code,source.python_requirements_text),
            apt=['libstdc++6','libgcc-s1'])
        ordinary.update(provider_dependency_environment='provider-python-dependencies-v1',
                        declared_requirements_sha256=source.python_requirements_sha256)
    elif EnvironmentPreparation.provider_python_requires_environment(source):
        from app.agents.FaaSDeployer import FaasDeployer
        from app.RunTranslation import check_ollama, _close_client
        from agent_framework.ollama import OllamaChatClient
        manager = EnvironmentPreparation.provider_python_manager(directory=folder/'environment')
        env_model = environment_model or model
        env_client = client
        if env_model != model:
            await asyncio.to_thread(check_ollama, ollama_host, env_model)
            env_client = OllamaChatClient(model=env_model, host=ollama_host)
        try:
            print('[TestDesigner] Preparing provider Python dependencies via FaaSDeployer', flush=True)
            ordinary = await FaasDeployer(
                llm=env_model, model_client=env_client,
                environment_num_ctx=ollama_num_ctx, environment_ollama_think=ollama_think,
                environment_num_predict=designer_num_predict,
                environment_timeout_seconds=model_timeout).prepare_environment(
                manager=manager, language='python', source=source.code, entry=source.candidate.entry_point,
                pip_requirements=source.python_requirements_text, max_repairs=environment_max_repairs)
        finally:
            if env_client is not client:
                await _close_client(env_client)
        ordinary = {**ordinary, 'provider_dependency_environment': 'provider-python-dependencies-v1'}
        report['environment_model'] = env_model
        EnvironmentPreparation.validate_provider_prepared(source, {'prepared_base': ordinary})
    else:
        image = await asyncio.to_thread(ensure_provider_reference_image, docker='docker',
                                   reference_image=ProviderTestRuntime.REFERENCE_IMAGE, profile=STANDARD)
        manager = EnvironmentPreparation(directory=folder/'environment')
        ordinary = {'language': 'python', 'status': 'completed', 'runtime_image_digest': image,
                    'code_sha256': source.candidate.source_sha256, 'pip': ['boto3==1.44.11']}
    report['python_environment'] = ordinary
    instrumentation = await asyncio.to_thread(manager.coverage_variant, ordinary, folder/'coverage-image')
    report['coverage_environment'] = instrumentation
    EnvironmentPreparation.validate_provider_prepared(source, {
        'prepared_base': ordinary, 'image_id': instrumentation['image_id']})
    # Diagnostic build history remains in the run folder, not in the dataset suite.
    if ordinary.get('provider_dependency_environment'):
        ordinary = {k:ordinary[k] for k in ('language','status','code_sha256','declared_requirements_sha256',
            'runtime_image_digest','python_base','system_package_manager','pip','apt','sdk_version',
            'executables_checked','provider_dependency_environment')}
    return ordinary, instrumentation


async def _design_s3_draft(repository, source, folder, report, *, model,
                           ollama_host, ollama_num_ctx, ollama_think, designer_num_predict,
                           model_timeout, timeout_docker, minimum, corrections, append_only=False,
                           environment_model=None, environment_max_repairs=10):
    """Generate bounded S3 drafts with real Python execution."""
    from app.providers.GeneratedS3Inputs import (GeneratedS3Reference, original_wrapper,
                                                 APPEND_CONTRACT, APPEND_WRAPPER_HASHES, output_equivalence, FIXED_ASSET_CONTRACT)
    from app.providers.ProviderEnvironment import ProviderEnvironment
    from app.RunTranslation import check_ollama, _close_client
    from agent_framework.ollama import OllamaChatClient
    from app.agents.coding_agents.TestDesigner import S3TestDesigner

    wrapper = original_wrapper(repository, source)
    output_contract = output_equivalence(source)
    from app.providers.S3SpecializedOutputs import VIDEO_ANALYSE, fixture_kind, MODEL_ASSETS, model_asset_content
    model_assets=fixture_kind(source)==VIDEO_ANALYSE
    from app.providers.S3SpecializedOutputs import EXCAMERA_ENCODE, EXCAMERA_CONTRACTS, EXCAMERA_ASSETS, excamera_asset_content
    excamera_assets=output_contract in EXCAMERA_CONTRACTS
    if excamera_assets:
        for alias in EXCAMERA_ASSETS:
            if alias!='excamera_00000006' and (alias!='excamera_xc-enc' or output_contract!=EXCAMERA_ENCODE):
                excamera_asset_content(repository,alias)
    if model_assets:
        for alias in MODEL_ASSETS:
            model_asset_content(repository,alias)
    if append_only and hashlib.sha256(wrapper).hexdigest() not in APPEND_WRAPPER_HASHES:
        raise ValueError('Unreviewed S3 append wrapper naming contract')
    await asyncio.to_thread(check_ollama, ollama_host, model)
    report['provider'] = {'provider': 'aws', 'service': 's3',
                          'contract': (FIXED_ASSET_CONTRACT if excamera_assets else APPEND_CONTRACT) if append_only else 'aws-s3-read-only-v1',
                          'wrapper_sha256': hashlib.sha256(wrapper).hexdigest(),
                          'fixture_provenance': 'generated_by_llm_not_original_benchmark',
                          'publication_enabled': False,
                          **({'output_equivalence': output_contract} if output_contract else {}),
                          'reason': ('Append-only draft must pass independent reference replay before publication; profiling disabled'
                                     if append_only else 'Draft must pass independent reference replay before publication')}
    client = OllamaChatClient(model=model, host=ollama_host)
    try:
        ordinary, instrumentation = await _prepare_provider_reference(
            source, folder, report, model=model, client=client, ollama_host=ollama_host,
            environment_model=environment_model, environment_max_repairs=environment_max_repairs,
            ollama_num_ctx=ollama_num_ctx, ollama_think=ollama_think,
            designer_num_predict=designer_num_predict, model_timeout=model_timeout)
        print('[TestDesigner] Starting isolated Floci S3 fixture runtime', flush=True)
        # Keep the emulator alive until all independent workload containers have stopped.
        # Its context removes only its own container/networks even after failure.
        with ProviderEnvironment(provider='aws',**({'persistent_s3':True} if model_assets or excamera_assets else {})) as session:
            report['provider']['emulator_image_id'] = session.image_id
            ref = GeneratedS3Reference(session, instrumentation['image_id'], wrapper,
                                       timeout_seconds=timeout_docker, append_only=append_only, output_contract=output_contract,
                                       **({"model_repository":repository} if model_assets else {"excamera_repository":repository} if excamera_assets else {}))
            ref.reference.provider_dependencies = bool(ordinary.get("provider_dependency_environment"))
            try:
                from app.providers.GeneratedS3Inputs import GENOME_CONTRACTS, RETURNED_CHUNK_KEYS, fixture_kind
                designer = S3TestDesigner(model, model_client=client, append_only=append_only,
                                          returned_chunk_keys=output_contract==RETURNED_CHUNK_KEYS,
                                          binary_format=fixture_kind(source),
                                          **({"genome_output":True} if output_contract in GENOME_CONTRACTS else {}))
                approved, doc, calls = await generate_suite(
                    source, designer, ref, folder, model=model, minimum=minimum,
                    corrections=corrections, s3_inputs=True, s3_append_inputs=append_only, environment_evidence=ordinary,
                    options={'timeout_seconds': None if model_timeout == -1 else model_timeout,
                             'num_ctx': ollama_num_ctx, 'ollama_think': ollama_think,
                             'num_predict': designer_num_predict})
            finally:
                ref.close()
        report.update(status=('provider_append_draft_validated' if append_only else 'provider_draft_validated')
                             if approved else 'quality_gate_not_met',
                      quality=doc['quality'], llm_calls=calls, accepted_cases=len(doc['cases']),
                      draft_path=str(folder/'tests.json'), published=False)
        if append_only:
            report['accepted_write_cases'] = sum(bool(c['s3_writes']) for c in doc['cases'])
    finally:
        await _close_client(client)


async def _design_dynamo_draft(repository, source, folder, report, *, model,
                               ollama_host, ollama_num_ctx, ollama_think, designer_num_predict,
                               model_timeout, timeout_docker, minimum, corrections,
                               environment_model=None, environment_max_repairs=10):
    from app.providers.GeneratedDynamoInputs import GeneratedDynamoReference, original_wrapper, CONTRACT
    from app.providers.ProviderEnvironment import ProviderEnvironment
    from app.RunTranslation import check_ollama, _close_client
    from agent_framework.ollama import OllamaChatClient
    from app.agents.coding_agents.TestDesigner import DynamoTestDesigner
    wrapper=original_wrapper(repository,source)
    await asyncio.to_thread(check_ollama,ollama_host,model)
    report['provider']={'provider':'aws','service':'dynamodb','contract':CONTRACT,
         'wrapper_sha256':hashlib.sha256(wrapper).hexdigest(),
         'fixture_provenance':'generated_by_llm_not_original_benchmark','publication_enabled':False}
    client=OllamaChatClient(model=model,host=ollama_host)
    try:
        ordinary, instrumentation = await _prepare_provider_reference(
            source, folder, report, model=model, client=client, ollama_host=ollama_host,
            environment_model=environment_model, environment_max_repairs=environment_max_repairs,
            ollama_num_ctx=ollama_num_ctx, ollama_think=ollama_think,
            designer_num_predict=designer_num_predict, model_timeout=model_timeout)
        with ProviderEnvironment(provider='aws') as session:
            report['provider']['emulator_image_id']=session.image_id
            from app.providers.GeneratedDynamoInputs import output_equivalence
            ref=GeneratedDynamoReference(session,instrumentation['image_id'],wrapper,timeout_seconds=timeout_docker,
                                         output_contract=output_equivalence(source))
            ref.reference.provider_dependencies = bool(ordinary.get("provider_dependency_environment"))
            try:
                approved,doc,calls=await generate_suite(source,DynamoTestDesigner(model,model_client=client,returned_uuid=bool(ref.dynamo_output_contract)),ref,
                    folder,model=model,minimum=minimum,corrections=corrections,dynamodb_inputs=True,
                    environment_evidence=ordinary,options={'timeout_seconds':None if model_timeout==-1 else model_timeout,
                    'num_ctx':ollama_num_ctx,'ollama_think':ollama_think,'num_predict':designer_num_predict})
            finally:
                ref.close()
        report.update(status='provider_dynamodb_draft_validated' if approved else 'quality_gate_not_met',
                      quality=doc['quality'],llm_calls=calls,accepted_cases=len(doc['cases']),
                      draft_path=str(folder/'tests.json'),published=False)
    finally:
        await _close_client(client)


async def _publish_s3_draft(repository, source, draft_path, report, *, timeout_docker, dynamodb=False):
    """Shared generation-draft publication report; provider runtime owns replay."""
    from app.providers.ProviderTestRuntime import ProviderTestRuntime
    def validate_and_publish():
        with ProviderTestRuntime(repository=repository, source=source,
                                 **({"generated_dynamo_draft":draft_path} if dynamodb else {"generated_s3_draft":draft_path}),
                                 generated_s3_timeout=timeout_docker, allow_append_draft=True) as runtime:
            path, doc, checked = (runtime.publish_generated_dynamo() if dynamodb else runtime.publish_generated_s3())
            return path, doc, checked, runtime.provenance()
    relative, doc, checked, evidence = await asyncio.to_thread(validate_and_publish)
    encoded = (json.dumps(doc, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()
    published_sha = hashlib.sha256(encoded).hexdigest()
    report.update(status='published', published=True, test_path=relative,
                  test_sha256=published_sha,
                  draft_sha256=doc['draft_sha256'], quality=doc['quality'],
                  suite_model=doc.get('model'), min_line_coverage=doc['quality']['min_line_coverage'],
                  accepted_cases=len(doc['cases']),
                  publication_reference_validation=asdict(checked),
                  go_validation_performed=False,
                  provider={**evidence, 'test_sha256': published_sha, 'publication_enabled': True})


async def design_tests(repository, source, *, output_dir, model, min_line_coverage=80.0,
                       designer_attempts=5, ollama_host='http://127.0.0.1:11434',
                       ollama_num_ctx=None, ollama_think=None, designer_num_predict=None,
                       model_timeout=300.0, timeout_docker=30.0,
                       python_image=DEFAULT_PYTHON_IMAGE, environment_model=None, environment_max_repairs=10,
                       publish_s3_draft=None, s3_draft_only=False, publish_dynamodb_draft=None, dynamodb_draft_only=False):
    """Shared generation/publication stage, also used by the orchestrator.

    The caller selects the source. Never replace its existing tests. The
    returned report and its path identify exactly one generation run.
    """
    output = output_dir.expanduser().resolve()
    if output.is_relative_to(repository.root):
        raise ValueError('Execution artifacts must be outside ReDataset')
    output.mkdir(parents=True, exist_ok=True)
    folder = output / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8])
    folder.mkdir(mode=0o700)
    report = {'task_id': source.candidate.source_task_id,
              'candidate_id': source.candidate.candidate_id,
              'source_sha256': source.candidate.source_sha256, 'status': 'failed', 'model': model,
              'min_line_coverage': min_line_coverage, 'designer_attempts': designer_attempts}
    try:
        if source.auxiliary_files:
            report['auxiliary_sha256'] = auxiliary_files_sha256(source.auxiliary_files)
            report['local_assets'] = asset_manifest(source.auxiliary_files)
        if sum(bool(x) for x in (publish_s3_draft,s3_draft_only,publish_dynamodb_draft,dynamodb_draft_only))>1:
            raise ValueError('Select only one draft option')
        if publish_dynamodb_draft is not None:
            if source.tests or source.candidate.test_path:
                raise ValueError('Existing tests cannot be replaced by a DynamoDB draft')
            report['llm_calls']=0
            report['draft_path']=str(publish_dynamodb_draft)
            await _publish_s3_draft(repository,source,publish_dynamodb_draft,report,timeout_docker=timeout_docker,dynamodb=True)
        elif publish_s3_draft is not None:
            if source.tests or source.candidate.test_path:
                raise ValueError('Existing tests cannot be replaced by an S3 draft')
            if s3_draft_only:
                raise ValueError('Cannot publish and request draft-only mode')
            report['llm_calls'] = 0
            report['draft_path'] = str(publish_s3_draft)
            await _publish_s3_draft(repository, source, publish_s3_draft, report, timeout_docker=timeout_docker)
        elif source.tests:
            existing = read_existing(source)
            report.update(status='reused_generated_suite' if existing is not None else 'existing_tests_preserved',
                          test_paths=[t.path for t in source.tests], llm_calls=0)
            if existing is not None:
                report['quality'] = existing['quality']
                report['test_sha256'] = hashlib.sha256(source.tests[0].content.encode('utf-8')).hexdigest()
        else:
            if not model:
                raise ValueError('A model is required for generating tests')
            if type(environment_max_repairs) is not int or environment_max_repairs < -1:
                raise ValueError('Invalid environment repair budget')
            from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
            dependency = ProviderDependencyResolver(repository).resolve(source)
            if dependency.status != 'none':
                from app.providers.GeneratedDynamoInputs import source_supported as dynamo_supported
                if dynamo_supported(source,dependency):
                    if s3_draft_only or python_image != DEFAULT_PYTHON_IMAGE:
                        raise ValueError('DynamoDB generation uses its own draft option and standard provider reference image')
                    await _design_dynamo_draft(repository,source,folder,report,model=model,
                        ollama_host=ollama_host,ollama_num_ctx=ollama_num_ctx,ollama_think=ollama_think,
                        designer_num_predict=designer_num_predict,model_timeout=model_timeout,timeout_docker=timeout_docker,
                        minimum=min_line_coverage,corrections=designer_attempts,
                        environment_model=environment_model, environment_max_repairs=environment_max_repairs)
                    if report['status']=='provider_dynamodb_draft_validated' and not dynamodb_draft_only:
                        await _publish_s3_draft(repository,source,folder/'tests.json',report,timeout_docker=timeout_docker,dynamodb=True)
                    return report,folder/'report.json'
                if dynamodb_draft_only:
                    raise ValueError('DynamoDB draft option requires a supported DynamoDB source')
                from app.providers.GeneratedS3Inputs import source_supported, unsupported_output_reason
                unsupported=unsupported_output_reason(source)
                if unsupported:
                    report.update(status='unsupported',reason=unsupported,llm_calls=0)
                    return report,folder/'report.json'
                read_only = source_supported(source, dependency)
                append_only = not read_only and source_supported(source, dependency, append_only=True)
                if not (read_only or append_only):
                    raise ValueError('Provider-dependent test generation requires state/fixture support: ' + dependency.detection)
                if python_image != DEFAULT_PYTHON_IMAGE:
                    raise ValueError('Generated S3 inputs use the existing provider reference image')
                await _design_s3_draft(
                    repository, source, folder, report, model=model,
                    ollama_host=ollama_host, ollama_num_ctx=ollama_num_ctx, ollama_think=ollama_think,
                    designer_num_predict=designer_num_predict, model_timeout=model_timeout,
                    timeout_docker=timeout_docker, minimum=min_line_coverage, corrections=designer_attempts,
                    append_only=append_only, environment_model=environment_model,
                    environment_max_repairs=environment_max_repairs)
                if report['status'] in ('provider_draft_validated', 'provider_append_draft_validated') and not s3_draft_only:
                    await _publish_s3_draft(repository, source, folder/'tests.json', report,
                                            timeout_docker=timeout_docker)
                return report, folder/'report.json'
            if s3_draft_only or dynamodb_draft_only:
                raise ValueError('Provider draft option requires a matching supported provider source')
            source_contract(source)
            needs_environment = bool(source.auxiliary_files) or EnvironmentPreparation.python_requires_environment(
                source.code, source.python_requirements_text)
            if needs_environment and python_image != DEFAULT_PYTHON_IMAGE:
                raise ValueError('Dependency preparation uses the standard Python runtime; --python-image is for sources without external packages or local assets')
            from app.RunTranslation import check_ollama, _close_client
            await asyncio.to_thread(check_ollama, ollama_host, model)
            from agent_framework.ollama import OllamaChatClient
            from app.agents.coding_agents.TestDesigner import TestDesigner
            client = OllamaChatClient(model=model, host=ollama_host)
            try:
                image = python_image
                if needs_environment:
                    from app.agents.FaaSDeployer import FaasDeployer
                    env_model = environment_model or model
                    env_client = client
                    if env_model != model:
                        await asyncio.to_thread(check_ollama, ollama_host, env_model)
                        env_client = OllamaChatClient(model=env_model, host=ollama_host)
                    try:
                        print('[TestDesigner] Preparing Python dependencies via FaaSDeployer', flush=True)
                        manager = EnvironmentPreparation(directory=folder/'environment')
                        deployer = FaasDeployer(
                            llm=env_model, model_client=env_client,
                            environment_num_ctx=ollama_num_ctx, environment_ollama_think=ollama_think,
                            environment_num_predict=designer_num_predict,
                            environment_timeout_seconds=model_timeout)
                        prepared = await deployer.prepare_environment(
                            manager=manager, language='python', source=source.code,
                            entry=source.candidate.entry_point, max_repairs=environment_max_repairs,
                            pip_requirements=source.python_requirements_text)
                        if (prepared.get('status') != 'completed'
                                or prepared.get('code_sha256') != source.candidate.source_sha256
                                or prepared.get('declared_requirements_sha256') != source.python_requirements_sha256):
                            raise RuntimeError('Prepared Python environment does not match the source')
                        # Use the immutable ordinary runtime again for validation
                        # and profiling; coverage has a separate image.
                        report['python_environment'] = {**prepared, 'python_image': prepared['runtime_image_digest']}
                        report['environment_model'] = env_model
                        instrumentation = await asyncio.to_thread(manager.coverage_variant, prepared, folder/'coverage-image')
                        report['coverage_environment'] = instrumentation
                        image = instrumentation['image_id']
                    finally:
                        if env_client is not client:
                            await _close_client(env_client)
                designer = TestDesigner(model, model_client=client)
                ref = DockerTestDesignerReference(image, timeout_docker)
                evidence = None
                if needs_environment:
                    evidence = {k: prepared.get(k) for k in ('runtime_image_digest', 'pip', 'apk', 'declared_requirements_sha256')}
                approved, doc, calls = await generate_suite(source, designer, ref, folder, model=model,
                    minimum=min_line_coverage, corrections=designer_attempts,
                    options={'timeout_seconds': None if model_timeout == -1 else model_timeout,
                             'num_ctx': ollama_num_ctx, 'ollama_think': ollama_think,
                             'num_predict': designer_num_predict}, environment_evidence=evidence)
            finally:
                await _close_client(client)
            report.update(quality=doc['quality'], llm_calls=calls, accepted_cases=len(doc['cases']))
            if not approved:
                report['status'] = 'quality_gate_not_met'
            elif needs_environment:
                # The coverage layer must not alter the oracle. Verify the
                # approved candidate document with the ordinary runtime before
                # committing anything to ReDataset.
                from app.redataset.Models import TestSource
                from app.validation.SeBSCases import SeBSCaseExtractor
                from app.validation.PythonReference import PythonReferenceRunner
                relative = suite_path(source.candidate)
                provisional = replace(source, candidate=replace(source.candidate, test_path=relative),
                                      tests=(TestSource(relative, json.dumps(doc, indent=2, ensure_ascii=True, allow_nan=False) + "\n"),))
                suite = SeBSCaseExtractor().prepare(provisional)
                checked = await asyncio.to_thread(PythonReferenceRunner().verify, provisional, suite,
                                                  python_environment=report['python_environment'])
                report['ordinary_reference_validation'] = asdict(checked)
                if not checked.passed:
                    approved = False
                    report['status'] = 'ordinary_reference_not_passed'
            if approved:
                report['test_path'] = publish(repository, source, doc)
                # Bind the report to the exact document just published.
                encoded = (json.dumps(doc, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()
                report['test_sha256'] = hashlib.sha256(encoded).hexdigest()
                report['status'] = 'published'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {str(exc)[:1500]}'
    finally:
        write_json(folder/'report.json', report)
    return report, folder/'report.json'


async def run(args):
    # Share existing task selection, not translation execution.
    from app.RunTranslation import select_candidate
    repository = ReDatasetRepository()
    source = repository.load_source(select_candidate(repository, args.task_id))
    options = vars(args).copy()
    options.pop('task_id')
    report, path = await design_tests(repository, source, **options)
    if 'error' in report:
        print('ERRORE:', report['error'], file=sys.stderr)
    print(f"Esito: {report['status']}\nReport: {path}", flush=True)
    return 0 if report['status'] in ('published', 'reused_generated_suite', 'existing_tests_preserved',
                                    'provider_draft_validated', 'provider_append_draft_validated', 'provider_dynamodb_draft_validated') else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task-id', required=True)
    p.add_argument('--model', help='Required when generating test inputs')
    g_s3 = p.add_mutually_exclusive_group()
    g_s3.add_argument('--publish-s3-draft', type=Path, help='Replay and publish an existing validated S3 draft without LLM calls')
    g_s3.add_argument('--s3-draft-only', action='store_true', help='Experimental S3 generation without modifying ReDataset')
    g_s3.add_argument('--publish-dynamodb-draft',type=Path,help='Replay and publish a validated DynamoDB draft')
    g_s3.add_argument('--dynamodb-draft-only',action='store_true',help='Generate without modifying ReDataset')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--min-line-coverage', type=float, default=80.0)
    p.add_argument('--designer-attempts', type=int, choices=range(31), default=5, help='Additional corrections after initial inference')
    p.add_argument('--ollama-host', default='http://127.0.0.1:11434')
    p.add_argument('--ollama-num-ctx', type=int, default=None)
    p.add_argument('--designer-num-predict', type=int, default=None)
    p.add_argument('--model-timeout', type=float, default=300)
    p.add_argument('--timeout-docker', type=float, default=30)
    p.add_argument('--python-image', default=DEFAULT_PYTHON_IMAGE,
                   help='Coverage image for sources without external packages')
    p.add_argument('--environment-model', help='FaaSDeployer model for Python dependencies; default: TestDesigner model')
    p.add_argument('--environment-max-repairs', type=int, default=10)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--ollama-think', dest='ollama_think', action='store_true', default=None)
    g.add_argument('--ollama-no-think', dest='ollama_think', action='store_false')
    args = p.parse_args(argv)
    if args.publish_s3_draft is None and args.publish_dynamodb_draft is None and not args.model:
        p.error('--model is required unless a publication draft is provided')
    if args.environment_max_repairs < -1: p.error('invalid environment repair budget')
    if not math.isfinite(args.min_line_coverage) or not 0 < args.min_line_coverage <= 100:
        p.error('--min-line-coverage must be in (0,100]')
    if args.ollama_num_ctx is not None and args.ollama_num_ctx <= 0: p.error('invalid context')
    if args.designer_num_predict is not None and (args.designer_num_predict == 0 or args.designer_num_predict < -1): p.error('invalid prediction budget')
    if not math.isfinite(args.model_timeout) or (args.model_timeout != -1 and args.model_timeout <= 0): p.error('invalid model timeout')
    if not math.isfinite(args.timeout_docker) or args.timeout_docker <= 0: p.error('invalid Docker timeout')
    try:
        return asyncio.run(run(args))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f'ERRORE: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
