"""Bounded data-only TAR.GZ, NPY, RGB PNG and planar YUV420 fixtures.

No executable code, external commands, host assets or pickle. The dataset
keeps canonical bytes; reproducible recipes are merely an input convenience.
"""
import ast
import base64
import gzip
import io
import tarfile
import hashlib
import json
import math
import struct
import zlib

MAX_BYTES=8192
NPY_DTYPES={'float64':('<f8','d',8),'int64':('<i8','q',8),
            'float32':('<f4','f',4),'int32':('<i4','i',4),'uint8':('|u1','B',1)}
DTYPE_BY_CODE={code:(fmt,size) for code,fmt,size in NPY_DTYPES.values()}


def _integer(value,lo,hi):
    return type(value) is int and lo<=value<=hi


def _rgb(value):
    if type(value) is not list or len(value)!=3 or not all(_integer(v,0,255) for v in value):
        raise ValueError('Expected three integer color channels 0..255')
    return bytes(value)


def png_bytes(recipe):
    if type(recipe) is not dict or set(recipe)!={'width','height','rgb'}:
        raise ValueError('PNG requires width, height, rgb')
    w,h=recipe['width'],recipe['height']
    if not _integer(w,1,128) or not _integer(h,1,128):
        raise ValueError('Invalid bounded PNG dimensions')
    color=_rgb(recipe['rgb'])
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+
            chunk(b'IDAT',zlib.compress((b'\0'+color*w)*h))+chunk(b'IEND',b''))


def y4m_bytes(recipe):
    if type(recipe) is not dict or set(recipe)!={'width','height','fps','frames'}:
        raise ValueError('Y4M requires width, height, fps and frames')
    w,h,fps,frames=(recipe[k] for k in ('width','height','fps','frames'))
    if (not _integer(w,2,64) or not _integer(h,2,64) or w%2 or h%2
            or not _integer(fps,1,30) or type(frames) is not list or not 1<=len(frames)<=8):
        raise ValueError('Invalid bounded YUV420 video dimensions, fps or frame count')
    result=bytearray(f'YUV4MPEG2 W{w} H{h} F{fps}:1 Ip A1:1 C420jpeg\n'.encode('ascii'))
    for frame in frames:
        y,u,v=_rgb(frame)
        result+=b'FRAME\n'+bytes([y])*(w*h)+bytes([u])*(w*h//4)+bytes([v])*(w*h//4)
        if len(result)>MAX_BYTES:
            raise ValueError('Y4M compressed-free fixture exceeds S3 byte budget')
    return bytes(result)


def npy_bytes(recipe):
    if type(recipe) is not dict or set(recipe)!={'dtype','values'} or type(recipe['dtype']) is not str or recipe['dtype'] not in NPY_DTYPES:
        raise ValueError('NPY requires a supported numeric dtype and values')
    dtype,fmt,size=NPY_DTYPES[recipe['dtype']]
    rows=recipe['values']
    if type(rows) is not list or not rows or len(rows)>1024:
        raise ValueError('NPY requires a bounded nonempty vector or matrix')
    if type(rows[0]) is list:
        width=len(rows[0])
        if not width or width>1024 or any(type(r) is not list or len(r)!=width for r in rows):
            raise ValueError('NPY matrix must be rectangular')
        shape=(len(rows),width)
        values=[x for r in rows for x in r]
    else:
        shape=(len(rows),)
        values=rows
    if len(values)*size>MAX_BYTES-128:
        raise ValueError('NPY array exceeds object budget')
    payload=bytearray()
    for x in values:
        try:
            if fmt in ('d','f'):
                if type(x) not in (int,float) or not math.isfinite(x):
                    raise ValueError('NPY floats must be finite JSON numbers')
            elif type(x) is not int:
                raise ValueError('NPY integers must be JSON integers')
            payload+=struct.pack('<'+fmt,x)
        except (OverflowError,struct.error) as exc:
            raise ValueError('NPY value outside declared dtype') from exc
    prefix=b'\x93NUMPY\x01\x00'
    header=repr({'descr':dtype,'fortran_order':False,'shape':shape}).encode('ascii')
    header+=b' '*(-(len(prefix)+2+len(header)+1)%64)+b'\n'
    result=prefix+struct.pack('<H',len(header))+header+payload
    npy_layout(result)
    return result


def npy_layout(data):
    """Parse only bounded little-endian numeric NPY, not arbitrary numpy objects."""
    if type(data) is not bytes or len(data)>MAX_BYTES or not data.startswith(b'\x93NUMPY'):
        raise ValueError('Invalid bounded NPY object')
    version=data[6:8]
    if version==b'\x01\x00':
        offset,length_size=10,2
    elif version in (b'\x02\x00',b'\x03\x00'):
        offset,length_size=12,4
    else:
        raise ValueError('Unsupported NPY version')
    length=int.from_bytes(data[8:8+length_size],'little')
    if not 1<=length<=1024 or offset+length>len(data):
        raise ValueError('Invalid NPY header length')
    try:
        # literal_eval permits values only, not code execution. Bound before parsing.
        header=ast.literal_eval(data[offset:offset+length].decode('ascii').strip())
    except (ValueError,SyntaxError,UnicodeError,RecursionError) as exc:
        raise ValueError('Invalid NPY header') from exc
    if (type(header) is not dict or set(header)!={'descr','fortran_order','shape'}
            or type(header['descr']) is not str or header['descr'] not in DTYPE_BY_CODE
            or header['fortran_order'] is not False):
        raise ValueError('NPY requires supported numeric little-endian C-order data (no pickle)')
    shape=header['shape']
    if type(shape) is not tuple or not 1<=len(shape)<=2 or not all(_integer(n,1,1024) for n in shape):
        raise ValueError('Invalid bounded NPY shape')
    fmt,size=DTYPE_BY_CODE[header['descr']]
    payload=data[offset+length:]
    if math.prod(shape)*size!=len(payload):
        raise ValueError('NPY payload does not match dtype and shape')
    if fmt in ('d','f') and any(not math.isfinite(v[0]) for v in struct.iter_unpack('<'+fmt,payload)):
        raise ValueError('NPY array contains a nonfinite value')
    return header['descr'],shape,payload


RECIPE_BUILDERS={'png':png_bytes,'y4m':y4m_bytes,'npy':npy_bytes}

def npy_digest(data):
    """Exact numeric dtype, shape and payload; ignore only NPY header serialization."""
    dtype,shape,payload=npy_layout(data)
    return hashlib.sha256(json.dumps([dtype,shape],separators=(',',':')).encode('ascii')+b'\0'+payload).hexdigest()


# Archive recipes and content equivalence (no extraction onto the host).
MAX_ARCHIVE_BYTES = 8192
MAX_EXPANDED_BYTES = 128 * 1024
MAX_MEMBERS = 64


def member_path(name, *, root=False):
    if type(name) is not str or len(name.encode('utf-8')) > 200 or '\\' in name:
        raise ValueError('Invalid archive member path')
    if name.startswith('/') or any(ord(c)<32 or ord(c)==127 for c in name):
        raise ValueError('Absolute or invalid archive member path')
    parts = name.split('/')
    if '..' in parts:
        raise ValueError('Archive traversal forbidden')
    canonical = '/'.join(part for part in parts if part not in ('','.'))
    if not canonical and not root:
        raise ValueError('Empty file path in archive')
    return canonical


def archive_bytes(entries):
    """JSON recipe strictly describes files, never commands, links or host paths."""
    if type(entries) is not list or not 1 <= len(entries) <= MAX_MEMBERS:
        raise ValueError('tar_gz requires a bounded nonempty file array')
    files = {}
    total = 0
    for entry in entries:
        if type(entry) is not dict or set(entry) not in ({'path','text'},{'path','base64'}):
            raise ValueError('Each tar_gz entry requires path and text or base64')
        path = member_path(entry['path'])
        if path != entry['path'] or path in files:
            raise ValueError('Archive recipe requires unique canonical relative paths')
        if 'text' in entry:
            if type(entry['text']) is not str:
                raise ValueError('Invalid archive text')
            data = entry['text'].encode('utf-8')
        else:
            value = entry['base64']
            if type(value) is not str or len(value)>4*((MAX_ARCHIVE_BYTES+2)//3):
                raise ValueError('Invalid archive entry base64')
            try:
                data = base64.b64decode(value,validate=True)
            except ValueError as exc:
                raise ValueError('Invalid archive entry base64') from exc
            if base64.b64encode(data).decode('ascii')!=value:
                raise ValueError('Noncanonical archive entry base64')
        total += len(data)
        if total > MAX_ARCHIVE_BYTES:
            raise ValueError('Archive recipe exceeds expanded file-data budget')
        files[path] = data
    for path in files:
        if any('/'.join(path.split('/')[:i]) in files for i in range(1,len(path.split('/')))):
            raise ValueError('Archive file/directory collision')
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out,mode='wb',mtime=0,filename='') as gz:
        with tarfile.open(fileobj=gz,mode='w|',format=tarfile.USTAR_FORMAT) as tar:
            for path,data in sorted(files.items()):
                info=tarfile.TarInfo(path)
                info.size=len(data)
                info.mode=0o644
                tar.addfile(info,io.BytesIO(data))
    result=out.getvalue()
    if len(result)>MAX_ARCHIVE_BYTES:
        raise ValueError('Compressed archive exceeds object budget')
    # Also enforce the exact decoder's safety and expansion rules.
    archive_digest(result)
    return result


def archive_digest(data):
    """Compare logical data tree, including empty directories, without extraction."""
    if type(data) is not bytes or len(data)>MAX_ARCHIVE_BYTES:
        raise ValueError('Invalid or over-budget archive')
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            expanded=gz.read(MAX_EXPANDED_BYTES+1)
        if len(expanded)>MAX_EXPANDED_BYTES:
            raise ValueError('Archive expansion exceeds budget')
        paths={}
        explicit=set()
        members=0
        with tarfile.open(fileobj=io.BytesIO(expanded),mode='r:') as tar:
            for info in tar:
                members+=1
                if members>MAX_MEMBERS or not (info.isdir() or info.isfile()) or info.issparse():
                    raise ValueError('Unsupported archive entry kind or count')
                name=member_path(info.name,root=info.isdir())
                if name in explicit:
                    raise ValueError('Duplicate archive path')
                explicit.add(name)
                if not name:  # root directory metadata is not data
                    continue
                if info.isdir():
                    item=('dir',)
                    if info.size:
                        raise ValueError('Directory with data')
                else:
                    if info.size>MAX_EXPANDED_BYTES:
                        raise ValueError('Archive member too large')
                    with tar.extractfile(info) as content:
                        value=content.read(MAX_EXPANDED_BYTES+1)
                    if len(value)!=info.size:
                        raise ValueError('Incomplete archive member')
                    item=('file',hashlib.sha256(value).hexdigest())
                if name in paths and paths[name]!=item:
                    raise ValueError('Archive path conflict')
                paths[name]=item
                parts=name.split('/')
                for i in range(1,len(parts)):
                    parent='/'.join(parts[:i])
                    if paths.setdefault(parent,('dir',))!=('dir',):
                        raise ValueError('Archive file/directory collision')
        return hashlib.sha256(json.dumps(sorted(paths.items()),ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
    except (OSError, EOFError, tarfile.TarError, UnicodeError, zlib.error) as exc:
        raise ValueError('Invalid TAR.GZ archive') from exc
