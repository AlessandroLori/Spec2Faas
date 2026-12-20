"""Generated deterministic DynamoDB cases: data-only fixtures and real state."""
from __future__ import annotations
import ast
import copy
import hashlib
import json
import re
import uuid
from decimal import Decimal
from pathlib import Path

from app.providers.ProviderStateSetup import NoSqlStateSetup
from app.providers.ProviderDynamoAuditWorker import NAME, av, attributes, numeric, OPS
from app.validation.GeneratedTestSuite import source_contract, validate_quality, digest, encode, MIN_CASES, MAX_CASES
from app.validation.TestDesignerWorker import json_value
from app.validation.TestDesignerRunner import DockerTestDesignerReference, _unique_object

DRAFT = 'generated_by_spec2faas_test_designer_dynamodb_draft'
PUBLISHED = 'generated_by_spec2faas_test_designer_dynamodb'
CONTRACT = 'aws-dynamodb-string-keys-crud-v1'
AUDIT = 'isolated_http_dynamodb_crud_audit_v1'
MAX_TABLES, MAX_ITEMS, MAX_FINAL_ITEMS = 4, 32, 64
MAX_FIXTURE_BYTES = 65536
OPERATIONS = frozenset({'get','query','insert','update','delete'})


# Reviewed returned UUID4 binding, not generic output masking.
UUID_CONTRACT = 'dynamodb-returned-trip-uuid4-v2'
TOKEN = '@trip_id'
UUID_SOURCE_HASH = '4f85c19e7e0559ff5f6f6e19cd30340031222d1b07b279c74b6eaeb3cb25e37c'
UUID4 = re.compile(r'[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\Z')


def output_equivalence(source):
    actual = hashlib.sha256(source.code.encode()).hexdigest()
    return UUID_CONTRACT if actual == source.candidate.source_sha256 == UUID_SOURCE_HASH else None


def normalize_hotel(args, fixture, value, audit, final, *, canonical=False):
    """Bind the returned UUID to the successful insert and independently read row.

    The only permitted substitution is the reviewed trip_id field. Exact seed
    preservation and absence of any extra items/tables are checked first.
    """
    from app.validation.PythonReferenceWorker import equivalent_generated_json
    if len(args)!=1 or type(args[0]) is not dict or type(args[0].get('request-id')) is not str:
        raise ValueError('Hotel reservation requires one event with a string request-id')
    event=args[0]
    # The source returns {trip_id, booking_id, **event}. A conflicting input
    # key would hide the generated ID or booking ID and invalidate this relation.
    if {'trip_id','booking_id'} & event.keys():
        raise ValueError('Hotel event must not override returned trip_id or booking_id')
    if type(value) is not dict or type(value.get('trip_id')) is not str:
        raise ValueError('Returned hotel booking descriptor differs from the original contract')
    trip=value['trip_id']
    if not equivalent_generated_json(value,{'trip_id':trip,'booking_id':event['request-id'],**event}):
        raise ValueError('Returned hotel booking descriptor must preserve the complete original event')
    if (trip!=TOKEN if canonical else UUID4.fullmatch(trip) is None):
        raise ValueError('Expected a real lowercase hexadecimal UUID4 trip_id')
    table=next((t for t in fixture['tables'] if t['name']=='hotel_booking'),None)
    if table is None or (table['partition_key'],table['sort_key'])!=('trip_id','booking_id'):
        raise ValueError('Incorrect hotel booking table schema')
    if any(row['trip_id'] in (trip,TOKEN) for row in table['items']):
        raise ValueError('Returned trip_id must identify a newly inserted row')
    verified_audit(audit,fixture)
    if len(audit)!=1 or audit[0]['operation']!='PutItem' or audit[0]['table']!='hotel_booking':
        raise ValueError('Hotel reservation requires exactly one successful insert')
    item=audit[0]['item']
    if item.get('trip_id')!={'S':trip} or item.get('booking_id')!={'S':value['booking_id']}:
        raise ValueError('Returned trip_id does not bind to the actual insert')
    expected=typed_inventory(fixture)
    expected['hotel_booking'].append(item)
    expected['hotel_booking'].sort(key=lambda row:(row['trip_id']['S'],row['booking_id']['S']))
    if final!=expected:
        raise ValueError('Hotel insert state differs or unrelated rows changed')
    stable_item=copy.deepcopy(item)
    stable_item['trip_id']={'S':TOKEN}
    stable_final=typed_inventory(fixture)
    stable_final['hotel_booking'].append(stable_item)
    stable_final['hotel_booking'].sort(key=lambda row:(row['trip_id']['S'],row['booking_id']['S']))
    return {'expected':{**value,'trip_id':TOKEN},
            'dynamo_audit':[{**audit[0],'item':stable_item}],
            'dynamo_final':stable_final}

def source_supported(source, dependency, *, published=False):
    if ((source.tests and not published) or source.auxiliary_files
            or dependency.provider != 'aws' or dependency.services != ('dynamodb',)
            or 'sebs_original_wrapper:nosql' not in dependency.evidence):
        return False
    try:
        source_contract(source,allow_nosql_wrapper=True)
        from app.agents.EnvironmentPreparation import EnvironmentPreparation
        EnvironmentPreparation.provider_python_requires_environment(source)
        tree=ast.parse(source.code)
        clients=set()
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):
                # No arbitrary random-identifier masking in this contract.
                if any(a.name.split('.')[0] in ('uuid','random','secrets','time','datetime') and not (a.name=='uuid' and output_equivalence(source)) for a in n.names):
                    return False
            if isinstance(n,ast.ImportFrom) and not n.level:
                if (n.module or '').split('.')[0] in ('uuid','random','secrets','time','datetime'):
                    return False
            if (isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                    and ast.unparse(n.value.func)=='nosql.nosql.get_instance'):
                clients.update(t.id for t in n.targets if isinstance(t,ast.Name))
        methods=set()
        for n in ast.walk(tree):
            if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id in clients:
                methods.add(n.attr)
            if isinstance(n,ast.Call) and ast.unparse(n.func).startswith('nosql.'):
                if ast.unparse(n.func)!='nosql.nosql.get_instance': return False
        return bool(clients and methods and methods <= OPERATIONS)
    except (ValueError,SyntaxError,AttributeError):
        return False


def original_wrapper(repository,source):
    path=(repository.root/'sources'/source.candidate.source_id/'benchmarks/wrappers/aws/python/nosql.py').resolve()
    if not path.is_relative_to(repository.root) or not path.is_file():
        raise ValueError('Original AWS NoSQL wrapper unavailable')
    return path.read_bytes()


def native_av(value,depth=0):
    if depth>16: raise ValueError('DynamoDB attribute depth exceeded')
    if value is None: return {'NULL':True}
    if type(value) is bool: return {'BOOL':value}
    if type(value) in (int,float,Decimal): return av({'N':str(value)},depth)
    if type(value) is str: return av({'S':value},depth)
    if type(value) is list and len(value)<=128: return {'L':[native_av(v,depth+1) for v in value]}
    if type(value) is dict:
        return {"M":attributes({k:native_av(v,depth+1) for k,v in value.items()},depth)}
    raise ValueError('Unsupported native DynamoDB value')


def validate_fixture(fixture):
    if (type(fixture) is not dict or set(fixture)!={'tables'} or type(fixture['tables']) is not list
            or not 1<=len(fixture['tables'])<=MAX_TABLES):
        raise ValueError('dynamodb must contain 1 to 4 tables')
    names=set(); tables=[]; count=0
    for table in fixture['tables']:
        if (type(table) is not dict or set(table)!={'name','partition_key','sort_key','items'}
                or any(type(table[k]) is not str or not NAME.fullmatch(table[k])
                       for k in ('name','partition_key','sort_key'))
                or table['name'] in names or table['partition_key']==table['sort_key']
                or type(table['items']) is not list):
            raise ValueError('Invalid or duplicate DynamoDB table schema')
        names.add(table['name']); seen=set(); items=[]
        pk,sk=table['partition_key'],table['sort_key']
        for item in table['items']:
            if type(item) is not dict: raise ValueError('DynamoDB item must be an object')
            json_value(item); native_av(item)
            pair=tuple(item.get(k) for k in (pk,sk))
            if (any(type(v) is not str or not v or len(v.encode())>256 for v in pair) or pair in seen):
                raise ValueError('DynamoDB requires unique nonempty string key pairs')
            seen.add(pair); items.append(item); count+=1
        tables.append({**table,'items':sorted(items,key=lambda item:(item[pk],item[sk]))})
    canonical={'tables':sorted(tables,key=lambda t:t['name'])}
    if count>MAX_ITEMS or len(encode(canonical).encode())>MAX_FIXTURE_BYTES:
        raise ValueError('DynamoDB fixture exceeds item or byte budget')
    return canonical


def typed_inventory(fixture):
    return {t['name']:[native_av(row)['M'] for row in t['items']] for t in fixture['tables']}


def verified_audit(audit,fixture):
    schema={t['name']:(t['partition_key'],t['sort_key']) for t in fixture['tables']}
    if type(audit) is not list or not 1<=len(audit)<=128:
        raise ValueError('No bounded DynamoDB operation evidence')
    for row in audit:
        if (type(row) is not dict or row.get('operation') not in OPS or row.get('table') not in schema
                or type(row.get('status')) is not int or row['status']!=200):
            raise ValueError('Unsupported or failed DynamoDB operation')
        pk,sk=schema[row['table']]; op=row['operation']
        field='item' if op=='PutItem' else 'key'
        fields={'operation','table','status',field}|({'updates'} if op=='UpdateItem' else set())
        if set(row)!=fields or attributes(row[field])!=row[field]:
            raise ValueError('Invalid DynamoDB operation evidence')
        expected={pk} if op=='Query' else {pk,sk}
        if (not expected<=set(row[field]) or (field=='key' and set(row[field])!=expected)
                or any(set(row[field][k])!={'S'} or not row[field][k]['S'] for k in expected)):
            raise ValueError('DynamoDB operation key schema differs')
        if op=='UpdateItem' and (not row['updates'] or attributes(row['updates'])!=row['updates']
                                or expected&set(row['updates'])):
            raise ValueError('Invalid DynamoDB update evidence')
    if len(encode(audit).encode())>200000: raise ValueError('DynamoDB audit exceeds bound')
    return audit


class GeneratedDynamoState(NoSqlStateSetup):
    """Reuse the original table creation and seed operations, with fresh tables per case."""
    def __init__(self,session):
        self.session=session
        self.resource=None
        self.tables={}

    def dispose_tables(self):
        if self.resource is not None:
            try:
                for name in self.tables.values():
                    self.resource.Table(name).delete()
                    self.resource.meta.client.get_waiter('table_not_exists').wait(
                        TableName=name,WaiterConfig={'Delay':1,'MaxAttempts':20})
            finally:
                self.close()
        self.tables={}
        self.session.nosql_tables={}

    def reset_fixture(self,fixture):
        fixture=validate_fixture(fixture)
        self.dispose_tables()
        namespace='spec2faas-provider-'+uuid.uuid4().hex[:24]
        self.schema={t['name']:{'primary_key':t['partition_key'],'secondary_key':t['sort_key']} for t in fixture['tables']}
        self.items=[{'table':t['name'],'item':item} for t in fixture['tables'] for item in t['items']]
        self.tables={name:namespace+'-'+name for name in self.schema}
        self.attach(self.session)
        self.seed()
        actual=self.snapshot()
        if actual!=typed_inventory(fixture):
            raise RuntimeError('DynamoDB initial fixture verification failed')
        return actual

    def physical_schema(self):
        return {physical:[name,self.schema[name]['primary_key'],self.schema[name]['secondary_key']]
                for name,physical in self.tables.items()}

    def reset_profile(self,fixture):
        fixture=validate_fixture(fixture)
        expected_schema={t['name']:{'primary_key':t['partition_key'],'secondary_key':t['sort_key']} for t in fixture['tables']}
        if self.schema!=expected_schema or self.resource is None:
            raise RuntimeError('DynamoDB profile table identity changed')
        self.clear()
        self.seed()
        if self.snapshot()!=typed_inventory(fixture):
            raise RuntimeError('DynamoDB profiling reset did not restore the exact seed')

    def snapshot(self, *, max_items=MAX_FINAL_ITEMS, max_bytes=MAX_FIXTURE_BYTES*2):
        response=self.resource.meta.client.list_tables()
        if response.get('LastEvaluatedTableName') or set(response['TableNames'])!=set(self.tables.values()):
            raise RuntimeError('DynamoDB physical table inventory differs')
        snapshot={}; count=0
        for name,physical in sorted(self.tables.items()):
            rows=[]; cursor=None
            for _ in range(max_items+1):
                page=self.resource.Table(physical).scan(ConsistentRead=True, **({'ExclusiveStartKey':cursor} if cursor else {}))
                batch=page.get('Items',[]);rows.extend(batch);count+=len(batch)
                if count>max_items: raise ValueError('DynamoDB final inventory exceeded bound')
                next_cursor=page.get('LastEvaluatedKey')
                if not next_cursor: break
                if max_items==MAX_FINAL_ITEMS or next_cursor==cursor:
                    raise ValueError('DynamoDB inventory pagination not allowed or stalled')
                cursor=next_cursor
            else: raise ValueError('DynamoDB inventory pagination exceeded bound')
            schema=self.schema[name]
            snapshot[name]=[native_av(item)['M'] for item in sorted(rows,key=lambda x:
                (x[schema['primary_key']],x[schema['secondary_key']]))]
        if len(encode(snapshot).encode())>max_bytes:
            raise ValueError('DynamoDB final inventory exceeds byte bound')
        return snapshot


class GeneratedDynamoReference:
    def __init__(self,session,image,wrapper,*,timeout_seconds=30,docker='docker',output_contract=None):
        self.session=session; self.wrapper=wrapper
        if output_contract not in (None,UUID_CONTRACT): raise ValueError('Unknown DynamoDB output contract')
        self.dynamo_output_contract=output_contract
        self.state=GeneratedDynamoState(session)
        self.reference=DockerTestDesignerReference(image,timeout_seconds,docker,
            provider_session=session,wrapper=wrapper,wrapper_module='nosql')

    def close(self):
        # The owned emulator is removed by its context; close the control client.
        self.state.close()

    def preflight(self):
        return {**self.reference.preflight(),'provider':'aws','service':'dynamodb',
                'wrapper_sha256':hashlib.sha256(self.wrapper).hexdigest(),
                'emulator_image_id':self.session.image_id,'reset_between_independent_runs':True,
                'fixture_provenance':'generated_by_llm_not_original_benchmark',
                'audit':AUDIT,'audit_worker_sha256':audit_sha256(),
                **({'output_equivalence':self.dynamo_output_contract} if self.dynamo_output_contract else {})}

    def input_context(self):
        return ("Use the real SeBS NoSQL wrapper in private Floci. Provide ONLY inputs and complete initial "
                "DynamoDB tables with their logical names, partition_key, sort_key and items. "
                "The keys must be nonempty strings. A table may start empty. Match actual table names "
                "and key attributes from the source. Exercise the original get, query, insert, update and delete "
                "calls as applicable; use small JSON records and integers when the Python wrapper writes numbers "
                "(Boto3 cannot serialize Python floats directly). Never predict output or effects. "
                + ("The source must return JSON. The runtime binds the actual returned UUID to the recorded insert; never propose a generated UUID as an expected output. "
                   if self.dynamo_output_contract else "The source must return deterministic JSON. ")
                + "No generated code is executed.\n<original_nosql_wrapper>\n"
                +self.wrapper.decode('utf-8')+'\n</original_nosql_wrapper>')

    validate_fixture=staticmethod(validate_fixture)

    def execute(self,source,args,fixture):
        self.state.reset_fixture(fixture)
        try:
            with self.session.dynamodb_audit(image=self.reference.image_id,physical=self.state.physical_schema()) as records:
                result=self.reference.execute(source,args)
                audit=records()
                final=self.state.snapshot()
            if result['status']!='returned': return result
            result.update(dynamo_audit=verified_audit(audit,fixture),dynamo_final=final)
            if self.dynamo_output_contract:
                raw=result['expected']
                result.update(normalize_hotel(args,fixture,raw,audit,final))
                result['dynamo_observation']={'trip_id':raw['trip_id']}
            return result
        except ValueError as exc:
            return {'status':'rejected','error':str(exc)[:300]}


def audit_sha256():
    return hashlib.sha256(Path(__file__).with_name('ProviderS3ReadAuditWorker.py').read_bytes()+b'\0'+
                          Path(__file__).with_name('ProviderDynamoAuditWorker.py').read_bytes()).hexdigest()


def validate_document(source,doc,*,wrapper=None,published=True):
    c=source.candidate
    if (type(doc) is not dict or doc.get('schema_version')!=1
            or doc.get('provenance')!=(PUBLISHED if published else DRAFT)
            or doc.get('provider_contract')!=CONTRACT or doc.get('function_candidate_id')!=c.candidate_id
            or doc.get('source_task_id')!=c.source_task_id or doc.get('source_sha256')!=c.source_sha256
            or doc.get('entry_point')!=c.entry_point or doc.get('python_requirements_sha256')!=source.python_requirements_sha256
            or source.auxiliary_files or doc.get('auxiliary_sha256') is not None
            or (not published and (source.tests or c.test_path))):
        raise ValueError('Generated DynamoDB suite identity mismatch')
    if published and (type(doc.get('draft_sha256')) is not str or not re.fullmatch(r'[a-f0-9]{64}',doc['draft_sha256'])):
        raise ValueError('Missing DynamoDB draft identity')
    _,arity,_=source_contract(source,allow_nosql_wrapper=True)
    contract=output_equivalence(source)
    if doc.get('output_equivalence')!=contract: raise ValueError('DynamoDB output contract differs from reviewed source')
    ref=doc.get('reference_environment')
    if (type(ref) is not dict or ref.get('provider')!='aws' or ref.get('service')!='dynamodb'
            or ref.get('output_equivalence')!=contract
            or ref.get('audit')!=AUDIT or ref.get('audit_worker_sha256')!=audit_sha256()
            or ref.get('reset_between_independent_runs') is not True or ref.get('coverage')!='7.13.3'
            or any(type(ref.get(k)) is not str or not re.fullmatch(r'sha256:[a-f0-9]{64}',ref[k])
                   for k in ('image_id','emulator_image_id'))
            or type(ref.get('wrapper_sha256')) is not str or not re.fullmatch(r'[a-f0-9]{64}',ref['wrapper_sha256'])
            or (wrapper is not None and ref['wrapper_sha256']!=hashlib.sha256(wrapper).hexdigest())):
        raise ValueError('Generated DynamoDB reference environment differs')
    from app.agents.EnvironmentPreparation import EnvironmentPreparation
    EnvironmentPreparation.validate_provider_prepared(source, ref)
    cases=doc.get('cases')
    if type(cases) is not list or not MIN_CASES<=len(cases)<=MAX_CASES or doc.get('cases_sha256')!=digest(cases):
        raise ValueError('Invalid DynamoDB case integrity')
    seen=set()
    for i,case in enumerate(cases,1):
        if (type(case) is not dict or set(case)!={'case_id','args','expected','dynamodb','dynamo_audit','dynamo_final'}
                or case['case_id']!=f'case_{i:06d}' or type(case['args']) is not list or len(case['args'])!=arity):
            raise ValueError('Invalid DynamoDB case')
        json_value(case['args']);json_value(case['expected'])
        if len(encode(case['args']).encode())>8192: raise ValueError('DynamoDB args budget exceeded')
        fixture=validate_fixture(case['dynamodb'])
        if fixture!=case['dynamodb']: raise ValueError('Noncanonical DynamoDB fixture')
        verified_audit(case['dynamo_audit'],fixture)
        final=case['dynamo_final']
        if type(final) is not dict or set(final)!={t['name'] for t in fixture['tables']}:
            raise ValueError('Invalid DynamoDB final state tables')
        for table in fixture['tables']:
            items=final[table['name']];keys=(table['partition_key'],table['sort_key'])
            if type(items) is not list:
                raise ValueError('Invalid DynamoDB final items')
            previous=None
            for item in items:
                if attributes(item)!=item or any(k not in item or set(item[k])!={'S'} or not item[k]['S'] for k in keys):
                    raise ValueError('Invalid DynamoDB final item')
                pair=tuple(item[k]['S'] for k in keys)
                if previous is not None and previous>=pair: raise ValueError('Unsorted or duplicate final items')
                previous=pair
        if sum(map(len,final.values()))>MAX_FINAL_ITEMS or len(encode(final).encode())>MAX_FIXTURE_BYTES*2:
            raise ValueError('DynamoDB final inventory exceeds bound')
        if contract:
            normalize_hotel(case['args'],fixture,case['expected'],case['dynamo_audit'],final,canonical=True)
        identity=json.dumps({'args':case['args'],'dynamodb':fixture},sort_keys=True,allow_nan=False)
        if identity in seen: raise ValueError('Duplicate DynamoDB case')
        seen.add(identity)
    validate_quality(source,doc)
    return doc


def load_draft(source,wrapper,path):
    with open(path,'rb') as stream: raw=stream.read(16*1024*1024+1)
    if len(raw)>16*1024*1024: raise ValueError('DynamoDB draft exceeds bound')
    doc=json.loads(raw,object_pairs_hook=_unique_object)
    return validate_document(source,doc,wrapper=wrapper,published=False),hashlib.sha256(raw).hexdigest()
