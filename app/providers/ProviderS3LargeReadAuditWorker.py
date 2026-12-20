"""Read-only, bounded streaming transport for externally attested S3 assets.

Only explicitly seeded keys are accessible. Unlike the small fixture proxy,
multipart downloads are admitted and their actual byte intervals are recorded.
Continuous mode keeps bounded interval counters, never full payloads or traces.
"""
import copy
import http.client
import json
import re
import sys
from collections import defaultdict
from http.server import HTTPServer

if __package__:
    from . import ProviderS3ReadAuditWorker as validation
else:
    import ProviderS3ReadAuditWorker as validation

MAX_BYTES=128*1024*1024
MAX_TOTAL=160*1024*1024
MAX_OBJECTS=16
CHUNK=256*1024


def validate_inventory(inventory):
    if (type(inventory) is not dict or not 1<=len(inventory)<=4
            or any(type(bucket) is not str or not re.fullmatch(r'[a-z0-9][a-z0-9-]{1,61}[a-z0-9]',bucket)
                   or type(objects) is not dict for bucket,objects in inventory.items())):
        raise ValueError('Invalid large read inventory')
    sizes=[]
    for objects in inventory.values():
        for key,size in objects.items():
            if (type(key) is not str or not 1<=len(key.encode())<=200
                    or any(ord(c)<32 or ord(c)==127 for c in key)
                    or type(size) is not int or not 0<size<=MAX_BYTES):
                raise ValueError('Invalid large read object')
            sizes.append(size)
    if not 1<=len(sizes)<=MAX_OBJECTS or sum(sizes)>MAX_TOTAL:
        raise ValueError('Large read inventory exceeds bound')
    return inventory


def interval(value,size):
    match=re.fullmatch(r'bytes=(0|[1-9][0-9]{0,8})-(0|[1-9][0-9]{0,8})?',value or '')
    if not match:
        raise ValueError('Invalid large object Range')
    start=int(match[1]); end=int(match[2]) if match[2] is not None else size-1
    if not 0<=start<=end<size:
        raise ValueError('Range outside attested object')
    return start,end


def verify_complete_reads(records,inventory):
    """Compare full logical read coverage, not SDK-specific chunk boundaries."""
    validate_inventory(inventory)
    if type(records) is not list or not 0<len(records)<=128:
        raise ValueError('Invalid large-read audit records')
    intervals=defaultdict(list)
    for r in records:
        if type(r) is not dict:
            raise ValueError('Invalid audit record')
        bucket,key=r.get('Bucket'),r.get('Key')
        if type(bucket) is not str or type(key) is not str:
            raise ValueError('Invalid audited bucket or key')
        size=inventory.get(bucket,{}).get(key)
        op=r.get('operation')
        if size is None or op not in ('HeadObject','GetObject'):
            raise ValueError('Unexpected operation or object')
        if op=='HeadObject':
            if set(r)!={'operation','Bucket','Key','status'} or r['status']!=200:
                raise ValueError('Invalid HEAD evidence')
            continue
        if set(r)!={'operation','Bucket','Key','status','start','end','bytes'}:
            raise ValueError('Invalid GET evidence')
        start,end,n=r['start'],r['end'],r['bytes']
        if (any(type(x) is not int for x in (start,end,n))
                or not 0<=start<=end<size or n!=end-start+1
                or r['status'] not in (200,206)
                or (r['status']==200 and (start,end)!=(0,size-1))):
            raise ValueError('Invalid GET interval evidence')
        intervals[(bucket,key)].append((start,end))
    result=[]
    for bucket,objects in sorted(inventory.items()):
        for key,size in sorted(objects.items()):
            cursor=0
            for start,end in sorted(intervals[(bucket,key)]):
                if start!=cursor:
                    raise ValueError('Incomplete, overlapping or repeated S3 read: '+key)
                cursor=end+1
            if cursor!=size:
                raise ValueError('S3 object not read completely: '+key)
            result.append({'operation':'GetObject','Bucket':bucket,'Key':key,'bytes':size})
    return result


class LargeReadHandler(validation.Handler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def _handle(self):
        self.server.requests+=1
        if self.server.requests>validation.MAX_REQUESTS:
            if self.server.requests==validation.MAX_REQUESTS+1:
                self._record({'operation':'overflow','status':429})
            self._reply(429)
            return
        try:
            headers=copy.copy(self.headers)
            del headers['Range']
            raw_range=self.headers.get('Range')
            if raw_range is not None and (self.command!='GET' or len(self.headers.get_all('Range',[]))!=1):
                raise ValueError('Ambiguous range')
            record=validation.classify(self.command,self.path,headers)
            if record['operation'] not in ('GetObject','HeadObject'):
                raise ValueError('Only object downloads are supported')
            size=self.server.inventory[record['Bucket']][record['Key']]
            start,end=interval(raw_range,size) if raw_range is not None else (0,size-1)
            if self.command=='GET':
                transferred=getattr(self.server,'reserved_bytes',0)+end-start+1
                if transferred>sum(n for objects in self.server.inventory.values() for n in objects.values())*getattr(self.server,"invocation_limit",1):
                    raise ValueError('Large read byte budget exhausted')
                self.server.reserved_bytes=transferred
        except (ValueError,KeyError,UnicodeError):
            self._record({'operation':'denied','status':403})
            self._reply(403)
            return
        connection=http.client.HTTPConnection(self.server.backend,4566,timeout=30)
        sent=False
        try:
            forwarded={k:v for k,v in self.headers.items()
                       if k.lower() not in ('connection','proxy-connection','transfer-encoding')}
            connection.request(self.command,self.path,headers=forwarded)
            response=connection.getresponse()
            n=end-start+1
            status=206 if raw_range is not None else 200
            if response.status!=status or response.getheader('Content-Length')!=str(n):
                raise ValueError('Unexpected upstream status or content length')
            if raw_range is not None and response.getheader('Content-Range')!=f'bytes {start}-{end}/{size}':
                raise ValueError('Unexpected upstream range')
            self.send_response_only(status)
            for k,v in response.getheaders():
                if k.lower() not in ('connection','transfer-encoding','content-length','server','date'):
                    self.send_header(k,v)
            self.send_header('Content-Length',str(n))
            self.send_header('Connection','close')
            self.end_headers()
            sent=True
            if self.command=='GET':
                remaining=n
                while remaining:
                    data=response.read(min(CHUNK,remaining))
                    if not data:
                        raise ValueError('Truncated upstream response')
                    self.wfile.write(data)
                    remaining-=len(data)
                record.update(start=start,end=end,bytes=n)
            record['status']=status
            self._record(record)
        except (OSError,http.client.HTTPException,ValueError):
            self._record({'operation':'upstream_error','status':502})
            if not sent:
                try: self._reply(502)
                except OSError: pass
        finally:
            connection.close()

    do_GET=do_HEAD=do_POST=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_CONNECT=_handle


def verify_profile_window(before,after,invocations,inventory):
    """A stable complete interval partition must occur once per invocation."""
    if type(invocations) is not int or invocations<=0 or type(before) is not dict or type(after) is not dict:
        raise ValueError('Invalid large read profile window')
    if any(type(n) is not int or n<0 or type(after.get(k,0)) is not int or after.get(k,0)<n for k,n in before.items()):
        raise ValueError('Large read profile counter regressed')
    records=[]; heads=0
    for key,n in after.items():
        if type(n) is not int or n<0:
            raise ValueError('Invalid large read profile count')
        delta=n-before.get(key,0)
        if not delta: continue
        row=json.loads(key)
        if type(row) is not dict:raise ValueError('Invalid large read profile record')
        if row.get('operation')=='HeadObject':heads+=delta
        elif delta!=invocations:raise ValueError('Interval multiplicity differs from invocation count')
        records.append(row)
    logical=verify_complete_reads(records,inventory)
    return {'status':'passed','protocol':'aggregate_large_read_intervals_v1',
            'invocations':invocations,'verified_reads':len(logical)*invocations,
            'verified_bytes':sum(r['bytes'] for r in logical)*invocations,
            'head_requests':heads,'logical_reads':logical}


class LargeReadProfileHandler(LargeReadHandler):
    def _record(self,record):
        key=json.dumps(record,sort_keys=True,separators=(',',':'))
        counts=self.server.counts
        if key in counts or len(counts)<128:
            counts[key]=counts.get(key,0)+1
        else:self.server.overflow=True

    def _handle(self):
        if (self.command=='GET' and self.path=='/__spec2faas_s3_profile_audit'
                and self.client_address[0]=='127.0.0.1'):
            self._reply(200,json.dumps({'counts':self.server.counts,'overflow':self.server.overflow}).encode())
            return
        super()._handle()

    do_GET=do_HEAD=do_POST=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_CONNECT=_handle


def main():
    inventory=validate_inventory(json.loads(sys.argv[2]))
    continuous=sys.argv[3:]==['--continuous']
    if sys.argv[3:] not in ([],['--continuous']):
        raise ValueError('Invalid large read audit mode')
    if continuous:
        validation.MAX_REQUESTS=2_000_000_000
    with HTTPServer(('0.0.0.0',4566),LargeReadProfileHandler if continuous else LargeReadHandler) as server:
        server.invocation_limit=10_000_000 if continuous else 1
        server.counts={};server.overflow=False
        server.backend=sys.argv[1]
        server.inventory=inventory
        server.requests=0
        server.serve_forever()
