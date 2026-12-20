"""One independently seeded ExCamera invocation: complete reads, exact new keys.

Large input reads reuse the existing streaming proxy. No overwrites, arbitrary
writes, multipart uploads or other changes are permitted.
"""
import hashlib
import http.client
import json
import re
import sys
from http.server import HTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

if __package__:
    from .ProviderS3LargeReadAuditWorker import LargeReadHandler, validate_inventory, verify_complete_reads
    from . import ProviderS3ReadAuditWorker as validation
else:
    from ProviderS3LargeReadAuditWorker import LargeReadHandler, validate_inventory, verify_complete_reads
    import ProviderS3ReadAuditWorker as validation

MAX_WRITE_BYTES=8*1024*1024-1


def validate_outputs(inventory,outputs):
    validate_inventory(inventory)
    if (type(outputs) is not dict or set(outputs)!=set(inventory) or
            any(type(keys) is not list or not 1<=len(keys)<=6
                or any(type(k) is not str or not re.fullmatch(r'[A-Za-z0-9_-]+/[A-Za-z0-9_-]+\.(?:ivf|state)',k)
                       or len(k)>200 or k in inventory[b] for k in keys)
                or len(keys)!=len(set(keys))
                for b,keys in outputs.items())):
        raise ValueError('Invalid ExCamera fixed output policy')
    return outputs


def classify_fixed_put(target,headers):
    url=urlsplit(target)
    length=headers.get('Content-Length','')
    if (url.scheme or url.netloc or url.fragment or not url.path.startswith('/')
            or headers.get('Range') or headers.get('Transfer-Encoding') or headers.get('Trailer')
            or headers.get('Content-Encoding','identity').lower()!='identity'
            or not re.fullmatch(r'[0-9]{1,8}',length) or not 0<int(length)<=MAX_WRITE_BYTES):
        raise ValueError('Unsupported ExCamera PUT framing or size')
    if hasattr(headers,'get_all') and len(headers.get_all('Content-Length',[]))!=1:
        raise ValueError('Ambiguous Content-Length')
    allowed={'x-amz-date','x-amz-content-sha256','x-amz-security-token',
             'x-amz-sdk-checksum-algorithm','x-amz-checksum-type','x-amz-checksum-crc32',
             'x-amz-checksum-crc32c','x-amz-checksum-crc64nvme','x-amz-checksum-sha1',
             'x-amz-checksum-sha256','x-amz-user-agent'}
    if any(k.lower().startswith('x-amz-') and k.lower() not in allowed for k in headers):
        raise ValueError('Unsupported ExCamera PUT metadata or copy')
    p=url.path[1:].split('/',1)
    if len(p)!=2 or parse_qsl(url.query,keep_blank_values=True,max_num_fields=12) not in ([],[('x-id','PutObject')]):
        raise ValueError('Unsupported ExCamera PUT path or query')
    return tuple(unquote(k,errors='strict') for k in p),int(length)


class FixedWriteHandler(LargeReadHandler):
    def _record(self,record):
        self.server.audit.append(record)
        super()._record(record)

    def _verify_cycle_reads(self):
        verify_complete_reads(self.server.audit,self.server.inventory)

    def _handle(self):
        if self.command!='PUT' and not self.server.writes_started:
            return super()._handle()
        self.server.requests+=1
        if self.server.requests>validation.MAX_REQUESTS:
            if self.server.requests==validation.MAX_REQUESTS+1:self._record({'operation':'overflow','status':429})
            self._reply(429)
            return
        try:
            if self.command!='PUT':raise ValueError('All reads must precede writes')
            (bucket,key),n=classify_fixed_put(self.path,self.headers)
            if key not in self.server.outputs.get(bucket,[]) or (bucket,key) in self.server.writes:
                raise ValueError('Unexpected or repeated fixed output key')
            if not self.server.writes_started:
                self._verify_cycle_reads()
            data=self.rfile.read(n)
            if len(data)!=n:raise ValueError('Incomplete PUT body')
        except (ValueError,OSError) as exc:
            self._record({'operation':'denied','status':403,'reason':str(exc)[:200]})
            self._reply(403)
            return
        self.server.writes_started=True
        conn=http.client.HTTPConnection(self.server.backend,4566,timeout=30)
        try:
            headers={k:v for k,v in self.headers.items()
                     if k.lower() not in ('connection','proxy-connection','transfer-encoding','expect')}
            conn.request('PUT',self.path,body=data,headers=headers)
            response=conn.getresponse();body=response.read(validation.MAX_RESPONSE+1)
            if len(body)>validation.MAX_RESPONSE:raise ValueError('PUT response exceeds bound')
            if response.status==200:self.server.writes.add((bucket,key))
            self._record({'operation':'PutObject','Bucket':bucket,'Key':key,'status':response.status,
                          'bytes':n,'sha256':hashlib.sha256(data).hexdigest()})
            self._reply(response.status,body,response.getheaders())
        except (OSError,http.client.HTTPException,ValueError):
            self._record({'operation':'upstream_error','status':502})
            try:self._reply(502)
            except OSError:pass
        finally:conn.close()

    do_GET=do_HEAD=do_POST=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_CONNECT=_handle



def validate_profile_policy(inventory,outputs,policy):
    validate_outputs(inventory,outputs)
    if type(policy) is not dict or set(policy)!={'cached','hashes'}:
        raise ValueError('Invalid ExCamera profile policy')
    cached,hashes=policy['cached'],policy['hashes']
    if (type(cached) is not dict or set(cached)!=set(inventory)
            or any(type(keys) is not list or len(set(keys))!=len(keys)
                   or any(k not in inventory[b] or k.rsplit('/',1)[-1] not in
                          ('vpxenc','xc-dump','xc-terminate-chunk','xc-enc') for k in keys)
                   for b,keys in cached.items())
            or type(hashes) is not dict or set(hashes)!=set(outputs)
            or any(type(rows) is not dict or set(rows)!=set(outputs[b])
                   or any(type(h) is not str or not re.fullmatch('[a-f0-9]{64}',h) for h in rows.values())
                   for b,rows in hashes.items())):
        raise ValueError('Invalid ExCamera cached executable or output digest policy')
    return policy


def reset_profile(server):
    server.audit=[];server.writes=set();server.writes_started=False
    server.counts={};server.overflow=False;server.requests=0;server.reserved_bytes=0


class FixedWriteProfileHandler(FixedWriteHandler):
    """Bounded sequential cycles; only reviewed executable reads may disappear
    on warm calls. Each actual PUT (including overwrites) must match its oracle.
    """
    def _verify_cycle_reads(self):
        observed={(r.get('Bucket'),r.get('Key')) for r in self.server.audit if r.get('operation')=='GetObject'}
        active={b:{k:n for k,n in objects.items() if not self.server.counts.get('cycles')
                    or k not in self.server.policy['cached'][b] or (b,k) in observed}
                for b,objects in self.server.inventory.items()}
        # HEAD-only checks of cached binaries are permitted; they cannot stand in for a read.
        reads=[r for r in self.server.audit if r.get('operation')!='HeadObject'
               or r.get('Key') in active.get(r.get('Bucket'),{})]
        verify_complete_reads(reads,active)

    def _record(self,record):
        server=self.server
        if len(server.audit)>=128:
            server.overflow=True
            return
        server.audit.append(record)
        op=record.get('operation')
        if op not in ('HeadObject','GetObject','PutObject') or record.get('status') not in (200,206):
            server.overflow=True
            return
        if op=='PutObject':
            if record.get('sha256')!=server.policy['hashes'].get(record['Bucket'],{}).get(record['Key']):
                server.overflow=True
            if len(server.writes)==sum(map(len,server.outputs.values())):
                if not server.overflow:
                    counts=server.counts
                    counts['cycles']=counts.get('cycles',0)+1
                    for r in server.audit:
                        if r['operation']=='GetObject':
                            counts['read_bytes']=counts.get('read_bytes',0)+r['bytes']
                        elif r['operation']=='PutObject':
                            counts['writes']=counts.get('writes',0)+1
                    for b,keys in server.policy['cached'].items():
                        for k in keys:
                            if not any(r['operation']=='GetObject' and r['Bucket']==b and r['Key']==k for r in server.audit):
                                counts['cached_hits']=counts.get('cached_hits',0)+1
                server.audit=[];server.writes=set();server.writes_started=False

    def _handle(self):
        if self.path=='/__spec2faas_s3_profile_audit' and self.client_address[0]=='127.0.0.1':
            if self.command=='POST':
                reset_profile(self.server)
            elif self.command!='GET':
                self._reply(403);return
            self._reply(200,json.dumps({'counts':self.server.counts,
                'overflow':self.server.overflow or bool(self.server.audit or self.server.writes)}).encode())
            return
        if self.server.overflow:
            self._reply(403);return
        super()._handle()

    do_GET=do_HEAD=do_POST=do_PUT=do_DELETE=do_PATCH=do_OPTIONS=do_CONNECT=_handle


def verify_profile_window(before,after,invocations,expected_writes):
    if (type(invocations) is not int or invocations<=0 or type(before) is not dict or type(after) is not dict
            or any(type(v) is not int or v<0 or v>after.get(k,0) for k,v in before.items())
            or any(k not in ('cycles','writes','read_bytes','cached_hits') or type(v) is not int or v<1 for k,v in after.items())
            or after.get('cycles',0)-before.get('cycles',0)!=invocations
            or after.get('writes',0)-before.get('writes',0)!=expected_writes*invocations
            or after.get('read_bytes',0)<=before.get('read_bytes',0)):
        raise ValueError('ExCamera profiling invocation/effect counters differ')
    return {'status':'passed','protocol':'excamera_exact_overwrite_cycles_v1','invocations':invocations,
            'verified_writes':expected_writes*invocations,
            'verified_read_bytes':after['read_bytes']-before.get('read_bytes',0),
            'executable_cache_hits':after.get('cached_hits',0)-before.get('cached_hits',0)}

def main():
    inventory=validate_inventory(json.loads(sys.argv[2]))
    outputs=validate_outputs(inventory,json.loads(sys.argv[3]))
    continuous=len(sys.argv)==5
    if len(sys.argv) not in (4,5):raise ValueError('Invalid fixed audit mode')
    policy=validate_profile_policy(inventory,outputs,json.loads(sys.argv[4])) if continuous else None
    if continuous:validation.MAX_REQUESTS=2_000_000_000
    with HTTPServer(('0.0.0.0',4566),FixedWriteProfileHandler if continuous else FixedWriteHandler) as server:
        server.backend=sys.argv[1]
        server.inventory=inventory
        server.outputs=outputs
        server.requests=0
        server.audit=[]
        server.writes=set()
        server.writes_started=False
        if continuous:
            server.policy=policy
            server.invocation_limit=10_000_000
            reset_profile(server)
        server.serve_forever()
