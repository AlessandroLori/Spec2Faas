"""Reviewed video outputs and binary fixture checks for original SeBS handlers."""
import hashlib
import re

VIDEO_DECODE = 's3-returned-video-frames-v1'
ML_TRAIN = 'ml-train-npy-v1'
VIDEO_ANALYSE = 'video-analyse-assets-v1'
EXCAMERA_ENCODE = 'excamera-encode-fixed-assets-v1'
EXCAMERA_ENCODE_SHA = 'b2138ee36b07a09a1406b3816c82742f446fb513661f4a5957455e3a4093e303'
EXCAMERA_REENCODE = 'excamera-reencode-derived-assets-v1'
EXCAMERA_REBASE = 'excamera-rebase-derived-assets-v1'
EXCAMERA_CONTRACTS = (EXCAMERA_ENCODE, EXCAMERA_REENCODE, EXCAMERA_REBASE)
EXCAMERA_DOWNSTREAM = (EXCAMERA_REENCODE, EXCAMERA_REBASE)
EXCAMERA_NATIVE_SHA256 = frozenset({
    EXCAMERA_ENCODE_SHA,
    'f5f0b64cb9ce11d45145150be490a3e47bec13ceb0a373ee5212cd3ae1987c6b',
    '849c7d4dba40f873d14734a908580976731c65c9ccbc78703293fe7bd5f51c68',
})
ML_GENERATE = 's3-returned-ml-dataset-v1'
SOURCE_FORMATS = {
    EXCAMERA_ENCODE_SHA: EXCAMERA_ENCODE,
    'f5f0b64cb9ce11d45145150be490a3e47bec13ceb0a373ee5212cd3ae1987c6b': EXCAMERA_REENCODE,
    '849c7d4dba40f873d14734a908580976731c65c9ccbc78703293fe7bd5f51c68': EXCAMERA_REBASE,
    'fc3a14593d691bc31449cb7883eff2b8ab6d235528e1775551f5ae3ec4881a48': VIDEO_ANALYSE,
    '2f461c5c07ada25cbf05e9cfedcbd6339d89a1b22722df2e7e4da0ff6b6c9096': ML_GENERATE,
    'e3b92456f319f3a310afc09d4d203a04c2afc72fff86844504236aec5e8b046d': VIDEO_DECODE,
    '9fb4720584deb1726b1c50fa58ba9f950ef253f482b3174a7380c52e71d312a6': ML_TRAIN,
}


# Stable symbolic references, not absolute paths or LLM-generated asset bytes.
# Reviewed hashes and sizes from the original catalogue / graph preflight.
MODEL_ASSETS = {
    'model_weights': ('sebs-data-workflows','600.workflows/650.vid','frozen_inference_graph.pb',
                      120549957,'e12cca9868c73f83940adafdcb18cda429ff398454505a721f95277b728c82af'),
    'model_config': ('sebs-data-workflows','600.workflows/650.vid','faster_rcnn_resnet50_coco_2018_01_28.pbtxt',
                     90893,'2df77d1c844f1f3e740256d74151c03b9207280ed6fb49fba0e7d76af416c9b2'),
    'photo_car': ('sebs-data-master','400.inference/411.image-recognition','fake-resnet/800px-20180630_Tesla_Model_S_70D_2015_midnight_blue_left_front.jpg',
                  136091,'e0e842fc33fa4f70a982cb694b8b23ce56530ae4153e6233de6af00aeea406a4'),
    'photo_bird': ('sebs-data-master','400.inference/411.image-recognition','fake-resnet/512px-Cacatua_moluccensis_-Cincinnati_Zoo-8a.jpg',
                   54118,'7dd6355aac6c25fcb9a763beb164a4be99fb072a0ff45735d1daa067274ba999'),
    'photo_dog': ('sebs-data-master','400.inference/411.image-recognition','fake-resnet/800px-Welsh_Springer_Spaniel.jpg',
                  119013,'6eac27207aa8188c94600c14ebf45c86ad3c3945f3759e711f51e2d2b7168b69'),
}


# Original catalogue identities; the LLM cannot name executable bytes.
EXCAMERA_ASSETS = {
    'excamera_00000000': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000000.y4m', 2765038, '84f793c768f265ff008d0d251bc284f607575906ced704748fe87e3b20ddc1a2'),
    'excamera_00000001': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000001.y4m', 2765038, 'c1d582ae74e02efdd21e2aac4a84006ceb4210afe472b09146d6c5f1f2c5e12b'),
    'excamera_00000002': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000002.y4m', 2765038, '535118914ce8c5b30af7709f9cb822f51e4d4ee922623bbd3d4a29efeeea5ddd'),
    'excamera_00000003': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000003.y4m', 2765038, '50df726495b0d0b43b5d2a5487932b10d04b13ec1d17bd1ec41be5bd20bff429'),
    'excamera_00000004': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000004.y4m', 2765038, '7eb4a54d283b492d2a6cd50c3fb7a1eb49b2454e65be30c56b0c4d50d259373c'),
    'excamera_00000005': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000005.y4m', 2765038, '0044d6a192106ba4903de7d24a262a56c8b91a01fde65628c5648f6f1ca076ee'),
    'excamera_00000006': ('sebs-data-workflows', '600.workflows/680.excamera', 'vid/00000006.y4m', 184390, '8b2b94c7e4345bd3f06907eadc9c303f0b3a48b34576ece1ac74e4c7d42f5286'),
    'excamera_vpxenc': ('sebs-data-workflows', '600.workflows/680.excamera', 'vpxenc', 4333560, 'e8205d126f0c68238c785e88fddbeaab8ff4d53eb779ce1122e6ed346faa973a'),
    'excamera_xc-dump': ('sebs-data-workflows', '600.workflows/680.excamera', 'xc-dump', 2350216, 'e6bda3284e7d7a3917bdc5a44221d284a987e1c4f0096640ed8bc61ac2a64fa9'),
    'excamera_xc-enc': ('sebs-data-workflows', '600.workflows/680.excamera', 'xc-enc', 12145392, 'c68f121e764c1049057b9255d24cf4880a9b61a1c5861b3eed7ec6870a3a1aa0'),
    'excamera_xc-terminate-chunk': ('sebs-data-workflows', '600.workflows/680.excamera', 'xc-terminate-chunk', 2395272, '9d36fd6e4e8a034e170826d906ff6c4df39ab16cc2c34e35e07425086d67fe70'),
}


def model_asset_info(alias):
    if type(alias) is not str or alias not in MODEL_ASSETS:
        raise ValueError('Unknown reviewed video model asset')
    return MODEL_ASSETS[alias]


def model_asset_content(repository,alias):
    from app.providers.ProviderAssetSetup import ProviderAssetSetup
    source_id,benchmark,name,size,sha=model_asset_info(alias)
    metadata,content=ProviderAssetSetup.workflow_asset(repository,benchmark,name,source_id=source_id)
    if int(metadata['size_bytes'])!=size or metadata['sha256']!=sha:
        raise ValueError('Reviewed model asset identity mismatch: '+alias)
    return content


def excamera_asset_info(alias):
    if type(alias) is not str or alias not in EXCAMERA_ASSETS:
        raise ValueError('Unknown reviewed ExCamera asset')
    return EXCAMERA_ASSETS[alias]


def excamera_asset_content(repository,alias):
    from app.providers.ProviderAssetSetup import ProviderAssetSetup
    source_id,benchmark,name,size,sha=excamera_asset_info(alias)
    metadata,content=ProviderAssetSetup.workflow_asset(repository,benchmark,name,source_id=source_id)
    if int(metadata['size_bytes'])!=size or metadata['sha256']!=sha:
        raise ValueError('Reviewed ExCamera asset identity mismatch: '+alias)
    return content


def excamera_encode_spec(args):
    """Fixed names exactly as the original encoder creates them; no shell metacharacters."""
    e=_event(args)
    if set(e)!={'benchmark_bucket','input_bucket','output_bucket','segments','quality','prefix'}:
        raise ValueError('Expected exactly original ExCamera encode event fields')
    for key in ('benchmark_bucket','input_bucket','output_bucket','prefix'):
        if type(e[key]) is not str or not re.fullmatch(r'[A-Za-z0-9_-]{1,48}',e[key]):
            raise ValueError('Use safe simple ExCamera bucket prefixes and output prefix')
    if e['input_bucket']==e['output_bucket']:
        raise ValueError('Use distinct input and output prefixes')
    if type(e['quality']) is not int or not 0<=e['quality']<=63:
        raise ValueError('ExCamera quality must be an integer 0..63')
    segs=e['segments']
    if (type(segs) is not list or not 1<=len(segs)<=3 or
            any(type(n) is not str or not re.fullmatch(r'0000000[0-5]\.y4m',n) for n in segs)
            or len(set(segs))!=len(segs)):
        raise ValueError('Choose 1..3 distinct original full video segments 00000000.y4m..00000005.y4m')
    objects=[{'key':e['input_bucket']+'/'+n,'asset':'excamera_'+n}
             for n in ('vpxenc','xc-terminate-chunk','xc-dump')]
    objects += [{'key':e['input_bucket']+'/'+n,'asset':'excamera_'+n[:-4]} for n in segs]
    outputs=[]
    for i,seg in enumerate(segs):
        stem=seg[:-4]
        outputs.extend([e['output_bucket']+'/'+e['prefix']+stem+('' if i==0 else '-0')+'.ivf',
                        e['output_bucket']+'/'+e['prefix']+stem+'-0.state'])
    return {'buckets':[{'name':e['benchmark_bucket'],'objects':sorted(objects,key=lambda o:o['key'])}]}, sorted(outputs)


def excamera_stage_spec(args, contract):
    """Return original asset recipe, target read keys and target write keys."""
    fixture, writes = excamera_encode_spec(args)
    e = args[0]
    if contract == EXCAMERA_ENCODE:
        return fixture, [o['key'] for o in fixture['buckets'][0]['objects']], writes
    if contract not in EXCAMERA_DOWNSTREAM:
        raise ValueError('Unknown ExCamera stage')
    segs = [n[:-4] for n in e['segments']]
    if len(segs) < (3 if contract == EXCAMERA_REBASE else 2) or any(
            int(b) != int(a)+1 for a,b in zip(segs,segs[1:])):
        raise ValueError('Choose consecutive ascending segments: 2..3 for reencode, exactly 3 for rebase')
    inp = e['input_bucket']+'/'
    out = e['output_bucket']+'/'+e['prefix']
    fixture['buckets'][0]['objects'].append({'key':inp+'xc-enc','asset':'excamera_xc-enc'})
    fixture['buckets'][0]['objects'].sort(key=lambda o:o['key'])
    reads = [inp+'xc-enc']
    writes = []
    if contract == EXCAMERA_REENCODE:
        for i in range(1,len(segs)):
            reads += [inp+segs[i]+'.y4m',out+segs[i-1]+'-0.state',out+segs[i]+'-0.ivf']
            writes += [out+segs[i]+('' if i==1 else '-1')+'.ivf']
            if i==1: writes += [out+segs[i]+'-1.state']
    else:
        reads += [inp+segs[2]+'.y4m',out+segs[1]+'-1.state',out+segs[2]+'-1.ivf',out+segs[1]+'-0.state']
        writes += [out+segs[2]+'.ivf']
    return fixture, sorted(reads), sorted(writes)


def validate_excamera_fixture(args,fixture,contract=EXCAMERA_ENCODE):
    expected,_,_=excamera_stage_spec(args,contract)
    if fixture!=expected:
        raise ValueError('ExCamera requires exactly the original executable and video asset references')


def validate_excamera_oracle(case,contract=EXCAMERA_ENCODE):
    from app.validation.PythonReferenceWorker import equivalent_generated_json
    _,_,keys=excamera_stage_spec(case['args'],contract)
    bucket=case['args'][0]['benchmark_bucket']
    if (not equivalent_generated_json(case['expected'],case['args'][0])
            or sorted((w['Bucket'],w['Key']) for w in case['s3_writes'])!=[(bucket,k) for k in keys]):
        raise ValueError('ExCamera return or fixed output keys differ from the original contract')


def validate_analyse_fixture(args,fixture):
    e=_event(args)
    if set(e)!={'benchmark_bucket','frames_bucket','frames','model_bucket','model_weights','model_config'}:
        raise ValueError('Expected exactly original analyse event fields')
    for key in ('benchmark_bucket','frames_bucket','model_bucket','model_weights','model_config'):
        _path(e[key],basename=True)
    if e['frames_bucket']==e['model_bucket']:
        raise ValueError('Use distinct model and frame prefixes')
    frames=e['frames']
    if type(frames) is not list or not 1<=len(frames)<=3 or any(type(k) is not str for k in frames):
        raise ValueError('Expected 1..3 frame keys')
    if len(set(frames))!=len(frames) or len({k.split('.')[0] for k in frames})!=len(frames):
        raise ValueError('Frame keys and returned names must be distinct')
    for key in frames:
        if not key.startswith(e['frames_bucket']+'/'):
            raise ValueError('Frame key outside frame prefix')
        name=key[len(e['frames_bucket'])+1:]
        _path(name,basename=True)
        if not name.lower().endswith(('.jpg','.jpeg','.png')) or name.count('.')!=1:
            raise ValueError('Expected a simple image filename')
        if name in ('model.weights','model.config'):
            raise ValueError('Frame overlaps original local model path')
    buckets=fixture['buckets']
    if len(buckets)!=1 or buckets[0]['name']!=e['benchmark_bucket']:
        raise ValueError('Expected exactly one benchmark bucket')
    objects={o['key']:o for o in buckets[0]['objects']}
    model_keys={e['model_bucket']+'/'+e['model_weights']:'model_weights',
                e['model_bucket']+'/'+e['model_config']:'model_config'}
    if len(model_keys)!=2 or set(objects)!=set(model_keys)|set(frames):
        raise ValueError('Fixture must contain exactly the model, configuration and frames')
    for k,alias in model_keys.items():
        if objects[k]!={'key':k,'asset':alias}:
            raise ValueError('Use the original reviewed model asset references')
    for k in frames:
        obj=objects[k]
        if 'asset' in obj:
            if not obj['asset'].startswith('photo_'):
                raise ValueError('Frame must refer to an image asset')
        else:
            from app.providers.GeneratedS3Inputs import object_bytes
            content=object_bytes(obj)
            _bounded_model_png(content)


def _bounded_model_png(content):
    """Only the existing uniform RGB recipe is accepted, even after canonicalization."""
    import struct
    import zlib
    from app.providers.S3Fixtures import png_bytes
    try:
        if len(content)<57 or content[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
            raise ValueError()
        w,h=struct.unpack('>II',content[16:24])
        if not (1<=w<=128 and 1<=h<=128) or content[37:41]!=b'IDAT':
            raise ValueError()
        n=struct.unpack('>I',content[33:37])[0]
        decoder=zlib.decompressobj()
        raw=decoder.decompress(content[41:41+n],(1+3*w)*h+1)
        if not decoder.eof or len(raw)!=(1+3*w)*h or len(raw)<4:
            raise ValueError()
        if png_bytes({'width':w,'height':h,'rgb':list(raw[1:4])})!=content:
            raise ValueError()
    except (ValueError,struct.error,zlib.error) as exc:
        raise ValueError('Use a bounded PNG recipe or a reviewed photo') from exc


def validate_analyse_expected(args,value):
    import math
    e=_event(args)
    if type(value) is not dict or set(value)!={k.split('.')[0] for k in e['frames']}:
        raise ValueError('Analyse expected output must refer to every selected frame')
    for predictions in value.values():
        if type(predictions) is not list or len(predictions)>1000:
            raise ValueError('Invalid prediction list')
        for p in predictions:
            if (type(p) is not dict or set(p)!={'class','score'} or type(p['class']) is not str
                    or not p['class'] or type(p['score']) not in (int,float)
                    or not math.isfinite(p['score']) or not .5<p['score']<=1):
                raise ValueError('Invalid original prediction')


def fixture_kind(source):
    actual = hashlib.sha256(source.code.encode('utf-8')).hexdigest()
    return SOURCE_FORMATS.get(actual) if actual == source.candidate.source_sha256 else None


def _event(args):
    if type(args) is not list or len(args)!=1 or type(args[0]) is not dict:
        raise ValueError('Expected one event object')
    return args[0]


def _path(value, *, basename=False):
    if (type(value) is not str or len(value)>120 or
            not all(re.fullmatch(r'[A-Za-z0-9_.-]+',part) and part not in ('.','..')
                    for part in value.split('/')) or (basename and '/' in value)):
        expected = 'basename (no slash or directories)' if basename else 'relative key prefix'
        raise ValueError(f'Expected safe bounded file name or prefix: {expected}; got {repr(value)[:100]}')
    return value


def _video_event(args):
    event=_event(args)
    for k in ('video','frames_bucket','input_bucket','benchmark_bucket','model_config','model_weights'):
        _path(event.get(k),basename=k=='video')
    for k in ('n_frames','batch_size'):
        if type(event.get(k)) is not int or not 1<=event[k]<=15:
            raise ValueError('Video requires frame count and batch size in 1..15')
    return event


def _fixture_object(fixture,bucket,key):
    from app.providers.GeneratedS3Inputs import object_bytes
    for b in fixture['buckets']:
        if b['name']==bucket:
            for obj in b['objects']:
                if obj['key']==key:
                    return object_bytes(obj)
    raise ValueError('Missing initial object: '+key)


def validate_specialized_case(kind,args,fixture):
    if kind in EXCAMERA_CONTRACTS:
        validate_excamera_fixture(args,fixture,kind)
    elif kind==VIDEO_ANALYSE:
        validate_analyse_fixture(args,fixture)
    elif kind==VIDEO_DECODE:
        event=_video_event(args)
        _fixture_object(fixture,event['benchmark_bucket'],event['input_bucket']+'/'+event['video'])
    elif kind==ML_GENERATE:
        e=_ml_generate_event(args)
        if fixture!={'buckets':[{'name':e['benchmark_bucket'],'objects':[]}]}:
            raise ValueError('ML generation requires exactly the empty benchmark_bucket; no input objects')
    elif kind==ML_TRAIN:
        from app.providers.S3Fixtures import npy_layout
        e=_event(args)
        if e.get('name') not in ('SVC','RandomForestClassifier','AdaBoostClassifier') or 'request-id' not in e:
            raise ValueError('Expected reviewed classifier and request-id')
        bucket=_path(e.get('benchmark_bucket'),basename=True)
        prefix=_path(e.get('bucket'))
        keys=[prefix+'/'+_path(e.get(k),basename=True) for k in ('features','labels')]
        x,y=[npy_layout(_fixture_object(fixture,bucket,key)) for key in keys]
        if (len(x[1])!=2 or len(y[1])!=1 or x[1][0]!=y[1][0] or not 8<=x[1][0]<=128
                or not 1<=x[1][1]<=32 or y[0] not in ('<i8','<i4','|u1')):
            raise ValueError('Expected bounded numeric X matrix and integer y vector with matching rows')
        # Stochastic classifiers remain subject to independent actual-run checks;
        # do not change their parameters or seed them implicitly.


def _video_result(event,keys):
    step=event['batch_size']
    return {'frames':[{'frames_bucket':event['frames_bucket'],'frames':keys[i:i+step],
                       'benchmark_bucket':event['benchmark_bucket'],'model_bucket':event['input_bucket'],
                       'model_config':event['model_config'],'model_weights':event['model_weights']}
                      for i in range(0,len(keys),step)]}


def _video_keys(args,keys,*,physical):
    from app.providers.ProviderS3AppendAuditWorker import logical_upload_key
    e=_video_event(args)
    if not 1<=len(keys)<=e['n_frames'] or len(set(keys))!=len(keys):
        raise ValueError('Expected distinct nonempty bounded video frame keys')
    logical=[e['frames_bucket']+'/frame'+str(i)+'.jpg' for i in range(len(keys))]
    if ([(logical_upload_key(k) if physical else k) for k in keys] != logical):
        raise ValueError('Incorrect video frame names or order')
    return e,logical


def _returned_keys(value):
    rows=value.get('frames') if type(value) is dict else None
    if type(rows) is not list or any(type(row) is not dict or type(row.get('frames')) is not list
                                    for row in rows):
        raise ValueError('Invalid returned video frame groups')
    keys=[key for row in rows for key in row['frames']]
    if any(type(key) is not str for key in keys):
        raise ValueError('Invalid returned video key')
    return keys


def bind_video_output(args,value,audit,effects):
    from app.validation.PythonReferenceWorker import equivalent_generated_json
    keys=_returned_keys(value)
    e,logical=_video_keys(args,keys,physical=True)
    puts={(r['Bucket'],r['Key']) for r in audit if r.get('operation')=='PutObject'}
    if puts!={(e['benchmark_bucket'],k) for k in keys} or not equivalent_generated_json(value,_video_result(e,keys)):
        raise ValueError('Returned video groups must bind exactly to actual uploads and original event')
    if len(effects['s3_writes'])!=len(keys):
        raise ValueError('Unexpected video upload count')
    return _video_result(e,logical),effects


def verify_video_freshness(args,first,second):
    keys1,keys2=_returned_keys(first),_returned_keys(second)
    _video_keys(args,keys1,physical=True)
    _video_keys(args,keys2,physical=True)
    if len(keys1)!=len(keys2) or set(keys1)&set(keys2):
        raise ValueError('Independent video invocations reused identifiers or changed frame count')


def validate_video_oracle(case):
    from app.validation.PythonReferenceWorker import equivalent_generated_json
    keys=_returned_keys(case['expected'])
    e,logical=_video_keys(case['args'],keys,physical=False)
    if not equivalent_generated_json(case['expected'],_video_result(e,logical)):
        raise ValueError('Invalid canonical video groups')
    writes=case['s3_writes']
    if len(writes)!=len(logical) or {(w['Bucket'],w['Key']) for w in writes}!={(e['benchmark_bucket'],k) for k in logical}:
        raise ValueError('Video canonical output is not bound to all writes')


def _ml_generate_event(args):
    e=_event(args)
    _path(e.get('benchmark_bucket'),basename=True)
    _path(e.get('dataset_bucket'))
    # Original source int() converts its two size arguments. This bounded
    # input contract deliberately uses JSON integers only.
    for field,lo,hi in (('n_samples',8,64),('n_features',2,12)):
        if type(e.get(field)) is not int or not lo<=e[field]<=hi:
            raise ValueError(f'ML generation requires {field} in {lo}..{hi}')
    rows=e.get('classifiers')
    if type(rows) is not list or not 1<=len(rows)<=8 or any(type(c) is not dict for c in rows):
        raise ValueError('ML generation requires 1..8 classifier objects')
    return e


def _ml_result(event,features,labels):
    return {'schedules':[{**c,'features':features,'labels':labels,
                           'bucket':event['dataset_bucket'],'benchmark_bucket':event['benchmark_bucket']}
                         for c in event['classifiers']]}


def _ml_keys(args,value,*,physical):
    from app.providers.ProviderS3AppendAuditWorker import logical_upload_key
    from app.validation.PythonReferenceWorker import equivalent_generated_json
    e=_ml_generate_event(args)
    rows=value.get('schedules') if type(value) is dict else None
    if type(rows) is not list or len(rows)!=len(e['classifiers']) or type(rows[0]) is not dict:
        raise ValueError('Expected one schedule per classifier')
    keys=[_path(rows[0].get(k),basename=True) for k in ('features','labels')]
    prefix=e['dataset_bucket']+'/'
    logical=['features.npy','labels.npy']
    actual=[prefix+k for k in keys]
    if [(logical_upload_key(k) if physical else k) for k in actual]!=[prefix+k for k in logical]:
        raise ValueError('ML filenames do not match exact dataset upload names')
    if not equivalent_generated_json(value,_ml_result(e,*keys)):
        raise ValueError('ML schedules must preserve classifier fields and share actual dataset keys')
    return e,actual,logical


def bind_ml_output(args,value,audit,effects):
    e,actual,logical=_ml_keys(args,value,physical=True)
    puts={(r['Bucket'],r['Key']) for r in audit if r.get('operation')=='PutObject'}
    if puts!={(e['benchmark_bucket'],key) for key in actual} or len(effects['s3_writes'])!=2:
        raise ValueError('ML schedules must bind to exactly two newly uploaded arrays')
    return _ml_result(e,*logical),effects


def verify_ml_freshness(args,first,second):
    _,a,_=_ml_keys(args,first,physical=True)
    _,b,_=_ml_keys(args,second,physical=True)
    if set(a)&set(b):
        raise ValueError('Independent ML invocations reused dataset identifiers')


def validate_ml_oracle(case):
    e,keys,_=_ml_keys(case['args'],case['expected'],physical=False)
    writes=case['s3_writes']
    if len(writes)!=2 or {(w['Bucket'],w['Key']) for w in writes}!={(e['benchmark_bucket'],k) for k in keys}:
        raise ValueError('ML canonical output does not bind to both dataset writes')
