"""Continuous provider audit workers; contract-specific handlers and shared counters.

The independent validation worker sources remain unchanged (suite provenance
binds their hashes). The host embeds these trusted modules in a separate proxy
interpreter, which selects one profiling entry point and never changes the
validation interpreter's limits.
"""
import hashlib
import json
import re
import sys
from http.server import HTTPServer

if __package__:
    from . import ProviderS3ReadAuditWorker as validation
    from . import ProviderS3AppendAuditWorker as append
    from . import ProviderDynamoAuditWorker as dynamo
else:
    import ProviderS3ReadAuditWorker as validation
    import ProviderS3AppendAuditWorker as append
    import ProviderDynamoAuditWorker as dynamo

MAX_DISTINCT = 256
S3_CONTROL = '/__spec2faas_s3_profile_audit'
DYNAMO_CONTROL = '/__spec2faas_dynamodb_profile_audit'


def record_count(server, record):
    key = json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(',', ':'))
    counts = server.counts
    if key in counts or len(counts) < MAX_DISTINCT:
        counts[key] = counts.get(key, 0) + 1
    else:
        server.overflow = True


class S3ReadProfileHandler(validation.Handler):
    def _record(self, record):
        record_count(self.server, record)

    def _handle(self):
        if self.command == 'GET' and self.path == S3_CONTROL and self.client_address[0] == '127.0.0.1':
            self._reply(200, json.dumps({'counts': self.server.counts,
                                       'overflow': self.server.overflow}).encode())
            return
        super()._handle()

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_CONNECT = _handle


def main_read():
    validation.MAX_REQUESTS = 2_000_000_000
    with HTTPServer(('0.0.0.0', 4566), S3ReadProfileHandler) as server:
        server.backend = sys.argv[1]
        server.requests = 0
        server.counts = {}
        server.overflow = False
        server.serve_forever()


MAX_PROFILE_OBJECTS = 16384
MAX_PROFILE_BYTES = MAX_PROFILE_OBJECTS * append.MAX_OBJECT_BYTES


def keys_digest(inventory):
    return hashlib.sha256(json.dumps({b: sorted(keys) for b, keys in inventory.items()},
        sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()


def reset_point(server):
    server.keys = {bucket: set(objects) for bucket, objects in server.initial.items()}
    server.object_count = sum(map(len, server.initial.values()))
    server.total_bytes = sum(size for objects in server.initial.values() for size in objects.values())
    server.counts = {}
    server.overflow = False
    server.requests = 0
    server.read_observed = False
    server.writes_started = False


class AppendProfileHandler(append.AppendHandler):
    def _record(self, record):
        if (record.get('operation') in ('GetObject','ListObjectsV2')
                and 200 <= record.get('status',0) < 300):
            self.server.read_observed = True
        if record.get('operation') == 'PutObject':
            # Successful physical keys are kept by the existing AppendHandler,
            # not once per request in an unbounded JSON event stream.
            record = {'operation':'PutObject','status':record['status']}
        record_count(self.server, record)

    def _handle(self):
        if (self.path == S3_CONTROL and self.client_address[0] == '127.0.0.1'
                and self.command in ('GET','POST')):
            if self.command == 'POST':
                reset_point(self.server)
            self._reply(200, json.dumps({'counts':self.server.counts,
                'overflow':self.server.overflow,
                'keys_sha256':keys_digest(self.server.keys),
                'objects':self.server.object_count,'bytes':self.server.total_bytes}).encode())
            return
        try:
            if self.command == 'PUT':
                record, _ = append.classify_put(self.path, self.headers)
                if any(record['Key'].startswith(p) for p in self.server.prefixes.get(record['Bucket'], ())):
                    raise ValueError('Append would change a protected listing')
            else:
                if getattr(self.server,'write_only',False):
                    raise ValueError('Continuous write-only contract forbids reads')
                record = validation.classify(self.command, self.path, self.headers,
                                             allow_ranges=getattr(self.server,'allow_ranges',False))
                bucket = record['Bucket']
                if bucket not in self.server.initial:
                    raise ValueError('Read of non-fixture bucket')
                if record['operation'] == 'ListObjectsV2':
                    if record.get('Prefix','') not in self.server.prefixes.get(bucket, ()):
                        raise ValueError('Unattested listing prefix')
                elif record['Key'] not in self.server.initial[bucket]:
                    raise ValueError('Read of non-seeded object')
                # Continuous sequential invocations may read again after writes;
                # protected listing prefixes and seeded keys are immutable.
                self.server.writes_started = False
        except (ValueError, UnicodeError) as exc:
            self.server.requests += 1
            if self.server.requests > validation.MAX_REQUESTS:
                self.server.overflow = True
                self._reply(429)
            else:
                self._deny(str(exc)[:300])
            return
        super()._handle()

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_CONNECT = _handle


def main_append():
    initial, prefixes = json.loads(sys.argv[2]), json.loads(sys.argv[3])
    mode=sys.argv[4:]
    if mode not in ([],['write-only'],['allow-ranges']):
        raise ValueError('Unknown continuous append audit mode')
    if (type(initial) is not dict or not 1 <= len(initial) <= append.MAX_BUCKETS
            or any(type(objects) is not dict or any(type(size) is not int or
                   not 0 <= size <= append.MAX_OBJECT_BYTES for size in objects.values())
                   for objects in initial.values())
            or sum(map(len,initial.values())) > append.MAX_OBJECTS
            or sum(size for objects in initial.values() for size in objects.values()) > append.MAX_TOTAL_BYTES
            or type(prefixes) is not dict or any(b not in initial or type(p) is not list
                 or any(type(item) is not str for item in p) for b,p in prefixes.items())):
        raise ValueError('Invalid append profiling initial inventory or listing protection')
    if mode==['write-only'] and (len(initial)!=1 or any(initial.values()) or prefixes):
        raise ValueError('Continuous write-only audit requires one empty bucket and no listing prefixes')
    # This interpreter is dedicated to profiling. Do not change validation
    # constants in the host or in the per-case proxy.
    append.MAX_OBJECTS = MAX_PROFILE_OBJECTS
    append.MAX_TOTAL_BYTES = MAX_PROFILE_BYTES
    validation.MAX_REQUESTS = 2_000_000_000
    with HTTPServer(('0.0.0.0',4566), AppendProfileHandler) as server:
        server.backend = sys.argv[1]
        server.initial = initial
        server.prefixes = prefixes
        server.write_only = mode==['write-only']
        server.allow_ranges = mode==['allow-ranges']
        reset_point(server)
        server.serve_forever()


MAX_IDS=4096
MAX_BYTES=8*1024*1024
TOKEN='@trip_id'
UUID4=re.compile(r'[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\Z')


def reset_dynamo(server):
    server.requests=0
    server.matched=0
    server.bad=False
    server.ids=set()


class DynamoProfileHandler(dynamo.DynamoHandler):
    def _record(self,record):
        s=self.server
        if s.bad: return
        expected=s.expected[s.matched%len(s.expected)]
        if s.random:
            item=record.get('item',{})
            identifier=item.get('trip_id',{}).get('S')
            if (not isinstance(identifier,str) or not UUID4.fullmatch(identifier)
                    or identifier in s.seed_ids or identifier in s.ids or len(s.ids)>=s.max_ids):
                s.bad=True;return
            canonical={**record,'item':{**item,'trip_id':{'S':TOKEN}}}
            if canonical!=expected: s.bad=True;return
            s.ids.add(identifier)
        elif record!=expected:
            s.bad=True;return
        s.matched+=1

    def _handle(self):
        if self.path==DYNAMO_CONTROL and self.client_address[0]=='127.0.0.1' and self.command in ('GET','POST'):
            if self.command=='POST': reset_dynamo(self.server)
            self._reply(200,json.dumps({'matched':self.server.matched,'bad':self.server.bad,
                                       'ids':sorted(self.server.ids)}).encode())
            return
        if self.server.bad or self.server.requests>=self.server.request_limit:
            self.server.bad=True
            self._reply(429);return
        super()._handle()

    do_GET=do_HEAD=do_POST=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_CONNECT=_handle


def main_dynamodb():
    physical=json.loads(sys.argv[2]); policy=json.loads(sys.argv[3])
    expected=policy['expected']
    if not 1<=len(expected)<=128: raise ValueError('Invalid profile trace')
    dynamo.MAX_REQUESTS=2_000_000_000
    with HTTPServer(('0.0.0.0',4566),DynamoProfileHandler) as server:
        server.backend=sys.argv[1]
        server.physical=physical
        server.expected=expected
        server.random=policy['random']
        server.seed_ids=set(policy['seed_ids'])
        server.max_ids=policy['max_ids']
        server.request_limit=policy['request_limit']
        reset_dynamo(server)
        server.serve_forever()
