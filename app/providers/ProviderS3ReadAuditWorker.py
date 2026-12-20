"""Trusted read-only reverse proxy, separate from the candidate container.

Only the owned Floci control-network address is reachable through this worker.
The worker observes actual HTTP responses, not messages supplied by the Go code.
"""
import http.client
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit

MAX_REQUESTS = 128
MAX_RESPONSE = 1024 * 1024


def parse_range(value):
    """Only finite inclusive byte ranges for bounded fixture objects."""
    match = re.fullmatch(r'bytes=(0|[1-9][0-9]{0,5})-(0|[1-9][0-9]{0,5})',value) if type(value) is str else None
    if not match:
        raise ValueError('Invalid bounded S3 Range')
    start,end=map(int,match.groups())
    if not 0<=start<=end<8192:
        raise ValueError('S3 Range exceeds generated object budget')
    return start,end


def classify(method, target, headers, *, allow_ranges=False):
    """Recognize the bounded path-style SDK requests supported by the fixture."""
    url = urlsplit(target)
    if (url.scheme or url.netloc or url.fragment or not url.path.startswith('/')
            or headers.get('Transfer-Encoding')
            or headers.get('Content-Length', '0') != '0'):
        raise ValueError('Unsupported request framing or partial read')
    byte_range = headers.get('Range')
    if byte_range is not None:
        if not allow_ranges or method!='GET':
            raise ValueError('Unsupported partial read')
        parse_range(byte_range)
        if hasattr(headers,'get_all') and len(headers.get_all('Range',[]))!=1:
            raise ValueError('Ambiguous S3 Range')
    parts = url.path[1:].split('/', 1)
    bucket = unquote(parts[0], errors='strict')
    key = unquote(parts[1], errors='strict') if len(parts) == 2 else ''
    pairs = parse_qsl(url.query, keep_blank_values=True, max_num_fields=12)
    query = dict(pairs)
    if len(query) != len(pairs) or not bucket:
        raise ValueError('Unsupported S3 query')
    if method == 'GET' and not key and query.get('list-type') == '2':
        if byte_range is not None or set(query) - {'list-type', 'prefix', 'encoding-type', 'x-id'}:
            raise ValueError('Unsupported S3 listing filter or pagination')
        if query.get('x-id', 'ListObjectsV2') != 'ListObjectsV2':
            raise ValueError('Unexpected listing operation')
        return {'operation':'ListObjectsV2','Bucket':bucket,'Prefix':query.get('prefix','')}
    if method not in ('GET','HEAD') or not key or set(query) - {'x-id'}:
        raise ValueError('Unsupported read-only S3 request')
    operation = 'GetObject' if method == 'GET' else 'HeadObject'
    if query.get('x-id',operation) != operation:
        raise ValueError('Unexpected object operation')
    return {'operation':operation, 'Bucket':bucket, 'Key':key, **({'Range':byte_range} if byte_range is not None else {})}


class Handler(BaseHTTPRequestHandler):
    # Close every connection; a bounded fixture needs no persistent transport.
    protocol_version = 'HTTP/1.0'

    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def log_message(self, *args):
        pass

    def _record(self, record):
        print(json.dumps(record, ensure_ascii=True), flush=True)

    def _reply(self, status, data=b'', headers=()):
        self.send_response_only(status)
        for key, value in headers:
            if key.lower() not in ('connection','transfer-encoding','content-length','server','date'):
                self.send_header(key, value)
        length = (next((value for key, value in headers if key.lower() == 'content-length'), '0')
                  if self.command == 'HEAD' else str(len(data)))
        self.send_header('Content-Length', length)
        self.send_header('Connection','close')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def _handle(self):
        self.server.requests += 1
        if self.server.requests > MAX_REQUESTS:
            if self.server.requests == MAX_REQUESTS + 1:
                self._record({'operation':'overflow','status':429})
            self._reply(429)
            return
        try:
            record = classify(self.command, self.path, self.headers, allow_ranges=getattr(self.server,'allow_ranges',False))
        except (ValueError, UnicodeError):
            self._record({'operation':'denied','status':403})
            self._reply(403)
            return
        connection = http.client.HTTPConnection(self.server.backend, 4566, timeout=8)
        try:
            headers = {k:v for k,v in self.headers.items()
                       if k.lower() not in ('connection','proxy-connection','transfer-encoding')}
            connection.request(self.command, self.path, headers=headers)
            response = connection.getresponse()
            data = response.read(MAX_RESPONSE + 1)
            if len(data) > MAX_RESPONSE:
                raise ValueError('Read response exceeds bound')
            if 'Range' in record and response.status==206:
                start,end=parse_range(record['Range'])
                cr=re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+)',response.getheader('Content-Range',''))
                if not cr:
                    raise ValueError('Missing Content-Range for partial response')
                a,b,total=map(int,cr.groups())
                if a!=start or b!=min(end,total-1) or len(data)!=b-a+1 or not 0<=a<=b<total<=8192:
                    raise ValueError('Partial response does not match Range')
            record['status'] = response.status
            self._record(record)
            self._reply(response.status, data, response.getheaders())
        except (OSError, http.client.HTTPException, ValueError):
            self._record({'operation':'upstream_error','status':502})
            try:
                self._reply(502)
            except OSError:
                pass
        finally:
            connection.close()

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_CONNECT = _handle

    def send_error(self, code, message=None, explain=None):
        # Even unknown methods/malformed requests must be visible to the audit.
        self.server.requests += 1
        if self.server.requests <= MAX_REQUESTS:
            self._record({'operation':'denied','status':code})
        elif self.server.requests == MAX_REQUESTS + 1:
            self._record({'operation':'overflow','status':429})
        super().send_error(code, message, explain)


if __name__ == '__main__':
    with HTTPServer(('0.0.0.0',4566), Handler) as server:
        server.backend = sys.argv[1]
        server.requests = 0
        server.serve_forever()
