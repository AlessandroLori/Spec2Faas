"""Per-case, bounded append proxy using the existing trusted read transport.

Only initial buckets, new UUID-named keys and small single PutObject bodies
are allowed. The proxy never receives the expected logical write set. The
host separately snapshots actual storage and compares effects to Python.
"""
import http.client
import json
import posixpath
import re
import sys
from http.server import HTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

if __package__:
    from . import ProviderS3ReadAuditWorker as validation
else:
    import ProviderS3ReadAuditWorker as validation

MAX_BUCKETS = 4
MAX_OBJECTS = 16
MAX_OBJECT_BYTES = 8192
MAX_TOTAL_BYTES = 65536


def logical_upload_key(key):
    """Invert only the reviewed Python wrapper's filename.UUID8.ext rule."""
    if (type(key) is not str or len(key.encode('utf-8')) > 209
            or any(ord(c) < 32 or ord(c) == 127 for c in key)):
        raise ValueError('Invalid generated S3 upload key')
    candidates = set()
    for stem, extension in ((key, ''), posixpath.splitext(key)):
        base, sep, token = stem.rpartition('.')
        logical = base + extension
        if sep and re.fullmatch(r'[0-9a-f]{8}', token) and 1 <= len(logical.encode('utf-8')) <= 200:
            name, ext = posixpath.splitext(logical)
            if name + '.' + token + ext == key:
                candidates.add(logical)
    if len(candidates) != 1:
        raise ValueError('Upload key does not uniquely satisfy original UUID naming rule')
    return candidates.pop()


def classify_put(target, headers):
    url = urlsplit(target)
    length = headers.get('Content-Length', '')
    # The existing SDK helper uploads in-memory bytes; do not allow streaming,
    # copy operations, multipart uploads, or object metadata mutations.
    if (url.scheme or url.netloc or url.fragment or not url.path.startswith('/')
            or headers.get('Range') or headers.get('Transfer-Encoding')
            or headers.get('Content-Encoding', 'identity').lower() != 'identity'
            or headers.get('Trailer') or not re.fullmatch(r'[0-9]{1,5}', length)):
        raise ValueError('Unsupported PutObject framing; use bounded single PUT with Content-Length')
    if hasattr(headers, 'get_all') and len(headers.get_all('Content-Length', [])) != 1:
        raise ValueError('Ambiguous PutObject Content-Length')
    size = int(length)
    if size > MAX_OBJECT_BYTES:
        raise ValueError('PutObject body exceeds size bound')
    allowed = {'x-amz-date','x-amz-content-sha256','x-amz-security-token',
               'x-amz-sdk-checksum-algorithm','x-amz-checksum-type',
               'x-amz-checksum-crc32','x-amz-checksum-crc32c','x-amz-checksum-crc64nvme',
               'x-amz-checksum-sha1','x-amz-checksum-sha256','x-amz-user-agent'}
    if any(k.lower().startswith('x-amz-') and k.lower() not in allowed for k in headers):
        raise ValueError('Unsupported S3 PutObject header (copy, metadata or other operation)')
    parts = url.path[1:].split('/', 1)
    if len(parts) != 2:
        raise ValueError('PutObject requires a path-style bucket and key')
    bucket, key = [unquote(p, errors='strict') for p in parts]
    pairs = parse_qsl(url.query, keep_blank_values=True, max_num_fields=12)
    if not bucket or (pairs and pairs != [('x-id','PutObject')]):
        raise ValueError('Unsupported PutObject query')
    logical_upload_key(key)
    return {'operation':'PutObject','Bucket':bucket,'Key':key}, size


class AppendHandler(validation.Handler):
    def _record(self, record):
        if (record.get('operation') in ('GetObject','ListObjectsV2')
                and 200 <= record.get('status',0) < 300):
            self.server.read_observed = True
        super()._record(record)

    def _deny(self, reason):
        self._record({'operation':'denied','status':403,'reason':reason})
        self._reply(403)

    def _handle(self):
        write_only = getattr(self.server,'write_only',False)
        if self.command != 'PUT' and not self.server.writes_started and not write_only:
            return super()._handle()
        self.server.requests += 1
        if self.server.requests > validation.MAX_REQUESTS:
            if self.server.requests == validation.MAX_REQUESTS + 1:
                self._record({'operation':'overflow','status':429})
            self._reply(429)
            return
        if self.command != 'PUT':
            self._deny('S3 write-only contract forbids reads' if write_only else 'S3 append contract requires all reads to precede writes')
            return
        try:
            record, size = classify_put(self.path, self.headers)
            bucket, key = record['Bucket'], record['Key']
            if not self.server.read_observed and not write_only:
                raise ValueError('No successful input read before PutObject')
            if bucket not in self.server.keys or key in self.server.keys[bucket]:
                raise ValueError('PutObject must create a new key in an existing bucket; overwrites denied')
            if (self.server.object_count >= MAX_OBJECTS
                    or self.server.total_bytes + size > MAX_TOTAL_BYTES):
                raise ValueError('S3 append inventory budget exceeded')
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError('Incomplete PutObject body')
        except (ValueError, UnicodeError, OSError) as exc:
            self._deny(str(exc)[:300])
            return
        self.server.writes_started = True
        connection = http.client.HTTPConnection(self.server.backend,4566,timeout=8)
        try:
            headers = {k:v for k,v in self.headers.items()
                       if k.lower() not in ('connection','proxy-connection','transfer-encoding','expect')}
            connection.request('PUT',self.path,body=data,headers=headers)
            response = connection.getresponse()
            body = response.read(validation.MAX_RESPONSE + 1)
            if len(body) > validation.MAX_RESPONSE:
                raise ValueError('PutObject response exceeds bound')
            record['status'] = response.status
            if 200 <= response.status < 300:
                self.server.keys[bucket].add(key)
                self.server.object_count += 1
                self.server.total_bytes += size
            self._record(record)
            self._reply(response.status,body,response.getheaders())
        except (OSError,http.client.HTTPException,ValueError):
            self._record({'operation':'upstream_error','status':502})
            try:
                self._reply(502)
            except OSError:
                pass
        finally:
            connection.close()

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_CONNECT = _handle


def main():
    # Trusted host passes initial keys and byte lengths only, not the oracle.
    initial = json.loads(sys.argv[2])
    if (type(initial) is not dict or not 1 <= len(initial) <= MAX_BUCKETS
            or any(type(objects) is not dict or any(type(size) is not int or
                   not 0 <= size <= MAX_OBJECT_BYTES for size in objects.values())
                   for objects in initial.values())):
        raise ValueError('Invalid initial append audit inventory')
    count = sum(map(len,initial.values()))
    total = sum(size for objects in initial.values() for size in objects.values())
    if count > MAX_OBJECTS or total > MAX_TOTAL_BYTES:
        raise ValueError('Initial append inventory exceeds bound')
    with HTTPServer(('0.0.0.0',4566), AppendHandler) as server:
        server.backend = sys.argv[1]
        server.requests = 0
        if sys.argv[3:] not in ([],['allow-ranges'],['write-only']):
            raise ValueError('Unknown S3 append audit mode')
        server.allow_ranges = sys.argv[3:] == ['allow-ranges']
        server.write_only = sys.argv[3:] == ['write-only']
        if server.write_only and (len(initial)!=1 or count!=0):
            raise ValueError('Write-only audit requires one empty bucket')
        server.keys = {bucket:set(objects) for bucket,objects in initial.items()}
        server.object_count = count
        server.total_bytes = total
        server.read_observed = False
        server.writes_started = False
        server.serve_forever()
