"""Bounded DynamoDB JSON proxy. Observe actual successful SDK operations."""
import http.client
import json
import re
import sys
from decimal import Decimal
from http.server import HTTPServer
if __package__:
    from . import ProviderS3ReadAuditWorker as transport
else:
    import ProviderS3ReadAuditWorker as transport

OPS = frozenset({'GetItem','Query','PutItem','UpdateItem','DeleteItem'})
MAX_BODY = 65536
MAX_REQUESTS = 128
NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,63}\Z')


def unique(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def numeric(value):
    if type(value) is not str or len(value) > 100:
        raise ValueError('Invalid DynamoDB number')
    try:
        n = Decimal(value)
        if not n.is_finite() or len(n.as_tuple().digits) > 38 or abs(n.adjusted()) > 125:
            raise ValueError('DynamoDB number exceeds bounds')
        return '0' if n == 0 else format(n,'f').rstrip('0').rstrip('.') if n.as_tuple().exponent < 0 else format(n,'f')
    except ArithmeticError as exc:
        raise ValueError('Invalid DynamoDB number') from exc


def av(value,depth=0):
    """Canonical DynamoDB typed JSON; numeric spellings are not data changes."""
    if depth > 16 or type(value) is not dict or len(value) != 1:
        raise ValueError('Unsupported DynamoDB attribute')
    kind,data = next(iter(value.items()))
    if kind == 'N':
        data = numeric(data)
    elif kind == 'S' and type(data) is str and len(data.encode()) <= 8192:
        pass
    elif kind in ('BOOL','NULL') and type(data) is bool and (kind != 'NULL' or data):
        pass
    elif kind == 'L' and type(data) is list and len(data) <= 128:
        data = [av(x,depth+1) for x in data]
    elif kind == 'M' and type(data) is dict:
        data = attributes(data,depth+1)
    else:
        raise ValueError('Unsupported DynamoDB attribute type or size')
    return {kind:data}


def attributes(value,depth=0):
    if (type(value) is not dict or len(value) > 128
            or any(type(k) is not str or not k or len(k.encode()) > 256 for k in value)):
        raise ValueError('Invalid DynamoDB attributes')
    return {k:av(v,depth) for k,v in sorted(value.items())}


def _key(value, names):
    key = attributes(value)
    if set(key) != set(names) or any(set(v) != {'S'} or not v['S'] for v in key.values()):
        raise ValueError('DynamoDB requires both string key attributes')
    return key


def _name(token, names):
    value = names.get(token) if token.startswith('#') else token
    if not isinstance(value,str) or not NAME.fullmatch(value):
        raise ValueError('Unsupported DynamoDB expression attribute')
    return value


def classify(target,body,physical):
    """Accept only the wrapper's simple operations, canonicalize SDK aliases."""
    if target not in OPS or type(body) is not dict:
        raise ValueError('Unsupported DynamoDB operation')
    phy = body.get('TableName')
    if type(phy) is not str or phy not in physical:
        raise ValueError('DynamoDB request outside declared tables')
    table,pk,sk = physical[phy]
    body = dict(body)
    body.pop('TableName')
    # Some SDKs serialize documented defaults explicitly.
    for field,default in (('ReturnConsumedCapacity','NONE'),('ReturnItemCollectionMetrics','NONE'),
                          ('ReturnValues','NONE'),('ConsistentRead',False),('ScanIndexForward',True)):
        if field in body:
            if body[field] != default or type(body[field]) is not type(default):
                raise ValueError('Unsupported DynamoDB option '+field)
            body.pop(field)
    record = {'operation':target,'table':table}
    if target in ('GetItem','DeleteItem'):
        if set(body) != {'Key'}: raise ValueError('Unsupported key request fields')
        record['key'] = _key(body['Key'],(pk,sk))
    elif target == 'PutItem':
        if set(body) != {'Item'}: raise ValueError('Unsupported PutItem fields')
        item = attributes(body['Item'])
        _key({k:item.get(k) for k in (pk,sk)},(pk,sk))
        record['item'] = item
    else:
        names = body.pop('ExpressionAttributeNames',{})
        values = attributes(body.pop('ExpressionAttributeValues',None))
        if type(names) is not dict or any(type(k) is not str or type(v) is not str for k,v in names.items()):
            raise ValueError('Invalid expression names')
        if target == 'Query':
            if set(body) != {'KeyConditionExpression'} or type(body['KeyConditionExpression']) is not str:
                raise ValueError('Unsupported Query expression')
            match = re.fullmatch(r'\s*(#[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(:[A-Za-z0-9_]+)\s*',body['KeyConditionExpression'])
            if not match or _name(match[1],names) != pk or set(values) != {match[2]}:
                raise ValueError('Only exact partition-key Query is supported')
            record['key'] = _key({pk:values[match[2]]},(pk,))
        else:
            if set(body) != {'Key','UpdateExpression'} or type(body['UpdateExpression']) is not str:
                raise ValueError('Unsupported UpdateItem fields')
            record['key'] = _key(body['Key'],(pk,sk))
            expr = body['UpdateExpression']
            if not expr.startswith('SET '): raise ValueError('Only SET updates supported')
            updates = {}; used = set()
            for part in expr[4:].split(','):
                match = re.fullmatch(r'\s*(#[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(:[A-Za-z0-9_]+)\s*',part)
                if not match or match[2] not in values: raise ValueError('Unsupported SET assignment')
                name = _name(match[1],names)
                if name in updates or name in (pk,sk): raise ValueError('Duplicate or key update')
                updates[name] = values[match[2]]; used.add(match[2])
            if not updates or used != set(values): raise ValueError('Invalid SET values')
            record['updates'] = updates
    return record


class DynamoHandler(transport.Handler):
    def _handle(self):
        self.server.requests += 1
        if self.server.requests > MAX_REQUESTS:
            if self.server.requests == MAX_REQUESTS+1:
                self._record({'operation':'overflow','status':429})
            self._reply(429); return
        try:
            length = self.headers.get('Content-Length','')
            target = self.headers.get('X-Amz-Target','')
            if (self.command != 'POST' or self.path != '/' or not target.startswith('DynamoDB_20120810.')
                    or not re.fullmatch(r'[0-9]{1,6}',length) or not 1 <= int(length) <= MAX_BODY
                    or self.headers.get('Transfer-Encoding') or self.headers.get('Content-Encoding','identity') != 'identity'
                    or len(self.headers.get_all('Content-Length',[])) != 1
                    or len(self.headers.get_all('X-Amz-Target',[])) != 1):
                raise ValueError('Unsupported DynamoDB HTTP framing')
            data = self.rfile.read(int(length))
            if len(data) != int(length): raise ValueError('Incomplete DynamoDB body')
            body = json.loads(data,object_pairs_hook=unique)
            record = classify(target.split('.',1)[1],body,self.server.physical)
        except (ValueError,TypeError,UnicodeError,RecursionError) as exc:
            self._record({'operation':'denied','status':403,'reason':str(exc)[:300]})
            self._reply(403); return
        connection = http.client.HTTPConnection(self.server.backend,4566,timeout=8)
        try:
            headers = {k:v for k,v in self.headers.items()
                       if k.lower() not in ('connection','proxy-connection','transfer-encoding','expect')}
            connection.request('POST','/',body=data,headers=headers)
            response = connection.getresponse()
            body = response.read(transport.MAX_RESPONSE+1)
            if len(body) > transport.MAX_RESPONSE: raise ValueError('DynamoDB response exceeds bound')
            record['status'] = response.status
            self._record(record)
            self._reply(response.status,body,response.getheaders())
        except (OSError,http.client.HTTPException,ValueError):
            self._record({'operation':'upstream_error','status':502})
            self._reply(502)
        finally:
            connection.close()
    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_CONNECT = _handle


def main():
    physical = json.loads(sys.argv[2])
    if not isinstance(physical,dict) or not 1 <= len(physical) <= 4:
        raise ValueError('Invalid owned table map')
    with HTTPServer(('0.0.0.0',4566),DynamoHandler) as server:
        server.backend = sys.argv[1]
        server.physical = physical
        server.requests = 0
        server.serve_forever()
