"""Configurable, exclusive local artifacts; no company roots or credentials."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import uuid


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def bind(path):
    p = Path(path).resolve()
    return dict(path=str(p), sha256=sha256(p), bytes=p.stat().st_size)


def check(binding):
    path = Path(binding['path'])
    if path.is_symlink() or not path.is_file() or sha256(path) != binding['sha256']:
        raise ValueError('Asset missing or SHA drift: ' + str(path))
    return path


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def rows(path):
    text=Path(path).read_text(encoding='utf-8')
    values=json.loads(text) if text.lstrip().startswith('[') else [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(values,list) or not all(isinstance(v,dict) for v in values):raise ValueError('Record list/JSONL objects required')
    return values


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', value) or '..' in value:
        raise ValueError('Safe unique sample/run identifier required')
    return value


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() for p in [path, *path.parents]): raise ValueError('No symlink output')
    if path.exists():
        if path.read_bytes() == data: return
        raise FileExistsError('Immutable artifact collision: ' + str(path))
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with temporary.open('xb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def jsonout(path, value): write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())
def jsonlout(path, values): write_bytes(path, ''.join(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n' for v in values).encode())


def npzout(path, arrays):
    import numpy as np
    buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays); write_bytes(path, buffer.getvalue())
    return bind(path)


def load_rgb(path):
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        if image.width * image.height > 25_000_000: raise ValueError('Image pixel bound exceeded')
        image.load(); return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
