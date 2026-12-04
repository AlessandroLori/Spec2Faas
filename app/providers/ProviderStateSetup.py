"""Replay original SeBS NoSQL generator plans against isolated AWS DynamoDB.
No benchmark-specific records or application logic are defined here.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import PurePosixPath

from app.validation.HumanevalCases import UnsupportedTestFormat
from app.providers.ProviderEnvironment import ProviderEnvironmentError
from app.providers.ProviderRuntimeProfile import ProviderTestError, ProviderRuntimeProfile, NOSQL
from app.providers.ProviderAssetSetup import ProviderAssetSetup


class ProviderStateSetup:
    """Shared lifecycle: each service owns its reset and replay operations."""

    @staticmethod
    def create(repository, source, *, namespace):
        if NoSqlStateSetup.capability(source):
            return NoSqlStateSetup(source, namespace=namespace)
        return S3StateSetup(repository, source, bucket=namespace)

    def reset(self):
        self.clear()
        self.seed()

    def prepare_suite(self, *, source, extractor, runner, image, files):
        if self.requires_plan:
            answer = runner.plan(image=image, files=files,
                payload={"protocol": "sebs_provider_reference_v1", "mode": "plan", **self.payload()})
            self.accept_plan(answer)
            return extractor.prepare_from_provider_event(source, self.event)
        return extractor.prepare(source)

    def validation_payload(self):
        return self.payload()

    def prompt_options(self):
        return {"asset_workload": False}

    def profiling_inventory(self):
        # NoSQL uses the original read-only test in the admitted campaign;
        # cgroup observations remain mandatory, without invented item sizes.
        return None



class NoSqlStateSetup(ProviderStateSetup):
    service = 'dynamodb'
    wrapper_module = 'nosql'
    profile = NOSQL
    requires_plan = True
    files = {}
    asset_setup = None
    allows_fixture = False
    MAX_ITEMS = 128
    MAX_TABLES = 8
    NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}')

    @classmethod
    def capability(cls, source):
        if (source.candidate.source_id != 'sebs-master' or source.candidate.language != 'python'
                or source.candidate.role != 'benchmark_handler_source' or len(source.tests) != 1
                or any(line.split('#', 1)[0].strip() for line in (source.python_requirements_text or '').splitlines())):
            return False
        try:
            code, oracle = ast.parse(source.code), ast.parse(source.tests[0].content)
            functions = {n.name: n for n in oracle.body if isinstance(n, ast.FunctionDef)}
            signatures = {'allocate_nosql': [], 'generate_input': ['data_dir', 'size', 'benchmarks_bucket',
                'input_buckets', 'output_buckets', 'upload_func', 'nosql_upload'],
                'validate_output': ['data_dir','input_config','output','language','storage']}
            for name, args in signatures.items():
                a = functions[name].args
                if [x.arg for x in a.args] != args or a.vararg or a.kwarg or a.posonlyargs or a.kwonlyargs:
                    return False
            # Only support the original simple string-key wrapper operations.
            for node in ast.walk(code):
                if isinstance(node, ast.ImportFrom):
                    if node.level and (node.level != 1 or node.module is not None or any(a.name != 'nosql' for a in node.names)):
                        return False
                    if not node.level and (node.module or '').split('.')[0] not in sys.stdlib_module_names:
                        return False
                if isinstance(node, ast.Import) and any(a.name.split('.')[0] not in sys.stdlib_module_names for a in node.names):
                    return False
            if not any(isinstance(n, ast.ImportFrom) and n.level == 1 and any(a.name == 'nosql' for a in n.names) for n in ast.walk(code)):
                return False
            clients = set()
            for n in ast.walk(code):
                if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                        and ast.unparse(n.value.func) == 'nosql.nosql.get_instance'):
                    clients.update(t.id for t in n.targets if isinstance(t, ast.Name))
            if not clients:
                return False
            operations = {'get', 'insert', 'query'}
            for n in ast.walk(code):
                if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                        and n.value.id in clients and n.attr not in operations):
                    return False
            gen = functions['generate_input']
            return (any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'nosql_upload' for n in ast.walk(gen))
                    and not any(isinstance(n, ast.Name) and n.id == 'upload_func' for n in ast.walk(gen)))
        except (KeyError, SyntaxError, AttributeError):
            return False

    def __init__(self, source, *, namespace):
        if not self.capability(source):
            raise UnsupportedTestFormat('provider_nosql_generator_unsupported')
        self.benchmark = PurePosixPath(source.candidate.corpus_path).parent.parent.name
        self.namespace = namespace
        self.bindings = {"benchmarks_bucket": namespace, "input_buckets": [], "output_buckets": ["output"]}
        self.event = None
        self.schema = {}
        self.items = []
        self.tables = {}
        self.resource = None

    def payload(self):
        return {'nosql_plan': True, 'nosql_benchmark': self.benchmark}

    def accept_plan(self, answer):
        if answer.get('status') != 'planned':
            raise RuntimeError('NoSQL original generator failed: ' + str(answer.get('error_message')))
        schema, items, event = (answer.get(k) for k in ('schema','items','event'))
        if (type(schema) is not dict or not 1 <= len(schema) <= self.MAX_TABLES
                or type(items) is not list or not 1 <= len(items) <= self.MAX_ITEMS or type(event) is not dict):
            raise ValueError('Invalid NoSQL plan')
        for name, keys in schema.items():
            if (not self.NAME.fullmatch(name) or type(keys) is not dict or set(keys) != {'primary_key','secondary_key'}
                    or not all(isinstance(k, str) and self.NAME.fullmatch(k) for k in keys.values())
                    or keys['primary_key'] == keys['secondary_key']):
                raise ValueError('Invalid NoSQL table schema')
        seen = set()
        for row in items:
            if type(row) is not dict or set(row) != {'table','item'} or row['table'] not in schema or type(row['item']) is not dict:
                raise ValueError('Invalid NoSQL item')
            keys = schema[row['table']]
            pair = tuple(row['item'].get(keys[k]) for k in ('primary_key','secondary_key'))
            if not all(isinstance(v,str) and v for v in pair) or (row['table'],pair) in seen:
                raise ValueError('Invalid or duplicate NoSQL key')
            seen.add((row['table'],pair))
        serialized = json.dumps({'schema':schema,'items':items,'event':event}, sort_keys=True, allow_nan=False, separators=(',',':'))
        if len(serialized.encode()) > 1_000_000:
            raise ValueError('NoSQL plan too large')
        self.schema, self.items, self.event = schema, items, event
        self.plan_sha256 = hashlib.sha256(serialized.encode()).hexdigest()
        self.tables = {name: self.namespace+'-'+name for name in schema}

    def start(self, endpoint):
        self.resource = aws_client(endpoint, service='dynamodb')
        for name, schema in self.schema.items():
            pk, sk = schema['primary_key'], schema['secondary_key']
            table = self.resource.create_table(TableName=self.tables[name], BillingMode='PAY_PER_REQUEST',
                KeySchema=[{'AttributeName':pk,'KeyType':'HASH'},{'AttributeName':sk,'KeyType':'RANGE'}],
                AttributeDefinitions=[{'AttributeName':pk,'AttributeType':'S'},{'AttributeName':sk,'AttributeType':'S'}])
            self.resource.meta.client.get_waiter('table_exists').wait(TableName=table.name,
                WaiterConfig={'Delay':1,'MaxAttempts':20})

    def attach(self, session):
        self.start(session.host_endpoint)
        session.nosql_tables = self.tables

    def close(self):
        if self.resource is not None:
            try:
                self.resource.meta.client.close()
            except Exception:
                pass
            finally:
                self.resource = None

    def clear(self):
        if self.resource is None:
            raise RuntimeError('NoSQL environment not started')
        for name, keys in self.schema.items():
            table = self.resource.Table(self.tables[name])
            for _ in range(100):
                page = table.scan(ConsistentRead=True)
                rows = page.get('Items',[])
                if not rows:
                    if page.get('LastEvaluatedKey'):
                        raise RuntimeError('Unexpected empty truncated NoSQL scan')
                    break
                for row in rows:
                    table.delete_item(Key={k:row[k] for k in keys.values()})
            else:
                raise RuntimeError('NoSQL reset exceeded page limit')

    def seed(self):
        for row in self.items:
            # Boto3 expects Decimal for non-integer JSON numbers.
            item = json.loads(json.dumps(row['item'], allow_nan=False), parse_float=Decimal)
            self.resource.Table(self.tables[row['table']]).put_item(Item=item)

    def provenance(self):
        return {'nosql_plan_sha256':self.plan_sha256, 'nosql_schema':self.schema,
                'nosql_seed_item_count':len(self.items), 'nosql_tables':self.tables,
                'nosql_seed_plan':self.items}


def aws_client(endpoint: str, *, service: str):
    """Only construct clients/resources for the local emulator."""
    if service not in ("s3", "dynamodb"):
        raise ValueError("Unsupported AWS service")
    if not re.fullmatch(r"http://127\.0\.0\.1:\d{2,5}", endpoint):
        raise ValueError("L'endpoint di controllo AWS deve essere locale su loopback")
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise ProviderEnvironmentError(
            "boto3 non installato nella .venv locale: installarlo prima della prova AWS"
        ) from exc
    factory = boto3.client if service == "s3" else boto3.resource
    return factory(
        service, endpoint_url=endpoint, region_name="us-east-1",
        aws_access_key_id="test", aws_secret_access_key="test",
        config=Config(
            **({"s3": {"addressing_style": "path"}} if service == "s3" else {}),
            connect_timeout=3, read_timeout=10,
            retries={"max_attempts": 1},
        ),
    )


def s3_client(endpoint: str):
    return aws_client(endpoint, service='s3')


class S3StateSetup(ProviderStateSetup):
    """Bucket lifecycle and replay; asset extraction is delegated to the catalogue reader."""

    service = 's3'
    wrapper_module = 'storage'
    STORAGE_OPERATIONS = frozenset({'get_instance', 'download', 'download_stream',
                                    'download_directory', 'upload', 'upload_stream'})
    EXTRA_IMPORTS = frozenset({'PIL', 'sebs.utils'})

    @classmethod
    def asset_capability(cls, source) -> tuple[int, int] | None:
        """Conservative, static admission of the first asset-backed workload class."""
        if (source.candidate.source_id != 'sebs-master'
                or source.candidate.role != 'benchmark_handler_source'
                or len(source.tests) != 1):
            return None
        try:
            profile = ProviderRuntimeProfile.resolve(source, asset_workload=True)
            tree = ast.parse(source.tests[0].content)
            code = ast.parse(source.code)
            functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            gen, val, count = (functions[n] for n in ('generate_input', 'validate_output', 'buckets_count'))
            if [a.arg for a in gen.args.args] != ['data_dir', 'size', 'benchmarks_bucket',
                    'input_paths', 'output_paths', 'upload_func', 'nosql_func']:
                return None
            if gen.args.vararg or gen.args.kwarg or gen.args.kwonlyargs or gen.args.posonlyargs:
                return None
            if [a.arg for a in val.args.args] != ['data_dir','input_config','output','language','storage']:
                return None
            if len(count.body) != 1 or not isinstance(count.body[0], ast.Return):
                return None
            counts = ast.literal_eval(count.body[0].value)
            if (type(counts) is not tuple or len(counts) != 2 or
                    any(type(n) is not int for n in counts) or
                    counts != profile.bucket_counts):
                return None
            if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                       and n.func.id == 'upload_func' for n in ast.walk(tree)):
                return None
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == 'nosql_func' for n in ast.walk(tree)):
                return None
            if profile.bucket_counts[1] and not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and isinstance(n.func.value, ast.Name) and n.func.value.id == 'storage'
                       and n.func.attr == 'download' for n in ast.walk(val)):
                return None
            # No arbitrary libraries or provider calls are enabled by this profile.
            extra_imports = cls.EXTRA_IMPORTS | profile.extra_imports
            for module in (tree, code):
                for n in ast.walk(module):
                    names = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                             [n.module or ''] if isinstance(n, ast.ImportFrom) and not n.level else [])
                    if any(name.split('.')[0] not in sys.stdlib_module_names
                           and name not in extra_imports for name in names):
                        return None
            for n in ast.walk(code):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and isinstance(n.func.value, ast.Name) and n.func.value.id == 'client'
                        and n.func.attr not in cls.STORAGE_OPERATIONS):
                    return None
            if not profile.accepts_requirements(source):
                return None
            return counts
        except (KeyError, SyntaxError, TypeError, ValueError, AttributeError):
            return None

    def __init__(self, repository, source, *, bucket):
        self.bucket = bucket
        self.source = source
        counts = self.asset_capability(source)
        self.requires_plan = counts is not None
        self.allows_fixture = not self.requires_plan
        self.profile = ProviderRuntimeProfile.resolve(source, asset_workload=self.requires_plan)
        self.asset_setup = (ProviderAssetSetup(repository, source, profile=self.profile)
                            if self.requires_plan else None)
        self.bindings = {'benchmarks_bucket': bucket,
                         'input_buckets': [f'input-{i}' for i in range(counts[0])] if counts else [],
                         'output_buckets': [f'output-{i}' for i in range(counts[1])] if counts else ['output']}
        self.files = self.asset_setup.files if self.asset_setup is not None else {}
        self.uploads = []
        self.event = None
        self.client = None

    @property
    def assets(self):
        return self.asset_setup.assets if self.asset_setup is not None else {}

    def payload(self):
        if self.asset_setup is None:
            return {'generator_args': self._generator_args(self.source.tests[0].content, self.bindings)}
        return {'asset_data_dir': self.asset_setup.data_dir, 'asset_manifest': self.asset_setup.manifest,
                'asset_bindings': self.bindings}

    def validation_payload(self):
        payload = self.payload()
        if self.requires_plan:
            payload['expected_uploads'] = self.uploads
        return payload

    def prompt_options(self):
        options = {'asset_workload': self.requires_plan}
        if self.requires_plan and not self.bindings['output_buckets']:
            options['output_object'] = False
        return options

    @staticmethod
    def _generator_args(text: str, bindings: dict) -> list:
        tree = ast.parse(text)
        matches = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "generate_input"]
        if len(matches) != 1 or matches[0].args.kwarg or matches[0].args.vararg:
            raise UnsupportedTestFormat("provider_sebs_generator_signature_unsupported")
        available = {
            "data_dir": None, "size": "test", "benchmarks_bucket": bindings["benchmarks_bucket"],
            "input_buckets": bindings["input_buckets"],
            "output_buckets": bindings["output_buckets"],
            "upload_func": None, "nosql_func": None,
        }
        params = [arg.arg for arg in matches[0].args.args]
        if any(name not in available for name in params):
            raise UnsupportedTestFormat("provider_sebs_generator_signature_unsupported")
        return [available[name] for name in params]

    def accept_plan(self, answer: dict) -> None:
        if answer.get('status') != 'planned':
            raise ValueError('Original generator failed: ' + str(answer.get('error_message')))
        event, uploads = answer.get('event'), answer.get('uploads')
        if (type(event) is not dict or len(json.dumps(event, allow_nan=False)) > 100_000
                or type(event.get('bucket')) is not dict
                or event['bucket'].get('bucket') != self.bucket
                or event['bucket'].get('input') not in self.bindings['input_buckets']
                or (self.bindings['output_buckets'] and
                    event['bucket'].get('output') not in self.bindings['output_buckets'])
                or (not self.bindings['output_buckets'] and
                    event['bucket'].get('model') not in self.bindings['input_buckets'])
                or type(uploads) is not list or not 0 < len(uploads) <= ProviderAssetSetup.MAX_FILES):
            raise ValueError('Invalid S3 setup plan')
        seen = set()
        for item in uploads:
            if type(item) is not dict or set(item) != {'bucket_index','key','asset'}:
                raise ValueError('Invalid setup entry')
            index, key, asset = item['bucket_index'], item['key'], item['asset']
            ProviderAssetSetup._path(key)
            if (type(index) is not int or not 0 <= index < len(self.bindings['input_buckets'])
                    or type(asset) is not str or asset not in self.assets or (index,key) in seen):
                raise ValueError('Invalid/duplicate asset upload')
            seen.add((index,key))
        self.event = event
        self.uploads = sorted(uploads, key=lambda x:(x['bucket_index'],x['key'],x['asset']))

    def seed(self) -> None:
        if self.asset_setup is None:
            return
        if self.event is None:
            raise ValueError('S3 setup plan not prepared')
        for item in self.uploads:
            key = self.bindings['input_buckets'][item['bucket_index']] + '/' + item['key']
            data = self.assets[item['asset']]
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def attach(self, session):
        self.client = s3_client(session.host_endpoint)
        self.client.create_bucket(Bucket=self.bucket)
        self.persistent_s3 = getattr(session, "persistent_s3", False)

    def clear(self):
        if self.client is None:
            raise ProviderTestError("Floci non avviato")
        for _ in range(100):
            page = self.client.list_objects_v2(Bucket=self.bucket)
            contents = page.get("Contents", [])
            if not contents:
                if page.get("KeyCount", 0) or page.get("IsTruncated"):
                    raise ProviderTestError("Ripristino S3 non riuscito")
                return
            if getattr(self, "persistent_s3", False):
                # S3 DeleteObjects accepts up to 1000 keys. Inspect every error;
                # never reset by touching the emulator's on-disk files directly.
                answer = self.client.delete_objects(Bucket=self.bucket,
                    Delete={"Objects": [{"Key": item["Key"]} for item in contents], "Quiet": True})
                if answer.get("Errors"):
                    raise ProviderTestError("Ripristino S3 bulk delete fallito: " + str(answer["Errors"])[:500])
            else:
                for item in contents:
                    self.client.delete_object(Bucket=self.bucket, Key=item["Key"])
        raise ProviderTestError("Ripristino S3 non riuscito: limite pagine")

    def profiling_inventory(self):
        """Bounded listing of actual logical storage outside measured windows."""
        if self.client is None:
            raise ProviderTestError("Floci non avviato")
        count = size = 0
        token = None
        for _ in range(100):
            page = self.client.list_objects_v2(Bucket=self.bucket,
                **({"ContinuationToken": token} if token else {}))
            for item in page.get("Contents", []):
                n = item.get("Size")
                if type(n) is not int or n < 0:
                    raise ProviderTestError("Invalid storage inventory")
                count += 1
                size += n
            if not page.get("IsTruncated"):
                return {"objects": count, "bytes": size}
            next_token = page.get("NextContinuationToken")
            if not next_token or next_token == token:
                raise ProviderTestError("Invalid storage pagination")
            token = next_token
        raise ProviderTestError("Storage inventory exceeded page limit")

    def discard_session(self):
        """The owner deletes the entire private volume after stopping Floci."""
        if self.client is not None:
            try:
                self.client.close()
            finally:
                self.client = None

    def close(self):
        if self.client is not None:
            try:
                self.clear()
                self.client.delete_bucket(Bucket=self.bucket)
            except Exception:
                pass
            finally:
                self.client = None

    def provenance(self):
        return {**self.asset_setup.provenance(), "asset_uploads": self.uploads} if self.asset_setup is not None else {}
