"""Read-only inventory of TestDesigner eligibility; no Docker, LLM or dataset writes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from app.redataset import ReDatasetRepository
from app.validation.GeneratedTestSuite import source_contract, read_existing
from app.providers.ProviderDependencyResolver import ProviderDependencyResolver
from app.providers.GeneratedS3Inputs import source_supported as s3_supported, unsupported_output_reason
from app.providers.GeneratedDynamoInputs import source_supported as dynamo_supported
from app.RunTranslationBatch import _TASK_PATTERN, _save


def audit(repository):
    resolver=ProviderDependencyResolver(repository)
    candidates=repository.list_candidates(language='python')
    sebs_ids=('sebs-master','sebs-feature-workflows')
    task_counts=Counter(c.source_task_id for c in candidates if c.source_id in sebs_ids)
    rows=[]
    for c in sorted(candidates,key=lambda x:(x.source_task_id,x.candidate_id)):
        row={'task_id':c.source_task_id,'candidate_id':c.candidate_id,'source_sha256':c.source_sha256,
             'source_id':c.source_id,'test_path':c.test_path,'status':'unsupported','reason':None}
        try:
            source=repository.load_source(c.candidate_id)
            if source.tests:
                generated=read_existing(source)
                row['status']='generated_tests' if generated is not None else 'existing_tests'
            elif c.source_id not in sebs_ids:
                row['reason']='outside_test_designer_source_contract'
            elif not _TASK_PATTERN.fullmatch(c.source_task_id) or task_counts[c.source_task_id]!=1:
                row['reason']='ambiguous_or_unlaunchable_task_id'
            else:
                dependency=resolver.resolve(source)
                row['provider']=dependency.provider
                reason=unsupported_output_reason(source)
                if reason:
                    row['reason']=reason
                elif dependency.status=='none':
                    try:source_contract(source)
                    except ValueError as exc:row['reason']=str(exc)
                    else:row.update(status='eligible',contract='ordinary')
                elif dynamo_supported(source,dependency):
                    row.update(status='eligible',contract='dynamodb')
                elif s3_supported(source,dependency):
                    row.update(status='eligible',contract='s3_read')
                elif s3_supported(source,dependency,append_only=True):
                    row.update(status='eligible',contract='s3_append')
                else:
                    row['reason']=dependency.detection
        except (ValueError,RuntimeError,KeyError,OSError) as exc:
            row.update(status='inspection_error',reason=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    tasks=[r['task_id'] for r in rows if r['status']=='eligible']
    return {'counts':dict(sorted(Counter(r['status'] for r in rows).items())),
            'eligible_by_contract':dict(sorted(Counter(r['contract'] for r in rows if r['status']=='eligible').items())),
            'rows':rows}, {'tasks':tasks}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--dataset',type=Path)
    args=p.parse_args(argv)
    repo=ReDatasetRepository(args.dataset)
    out=args.output_dir.expanduser().resolve()
    if out.is_relative_to(repo.root):
        p.error('Audit output must be outside ReDataset')
    out.mkdir(parents=True,exist_ok=True)
    report,manifest=audit(repo)
    _save(out/'audit.json',report)
    _save(out/'manifest.json',manifest)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
    print('Audit:',out/'audit.json')
    print('Manifest:',out/'manifest.json')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
