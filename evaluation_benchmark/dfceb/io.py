import hashlib,json,os,tempfile
from pathlib import Path

def sha256(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def rows(path):
 with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]
def write(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists() or path.is_symlink():raise FileExistsError(path)
 fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.partial_')
 try:
  with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  os.link(tmp,path)
 finally:Path(tmp).unlink(missing_ok=True)
def jsonout(path,value):write(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def jsonlout(path,records):write(path,''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records).encode())
def bind(path):return dict(path=str(Path(path).resolve()),sha256=sha256(path),bytes=Path(path).stat().st_size)

def resolve_media(roots,root_key,relative):
    """Relative member paths must resolve under an explicitly configured root."""
    if root_key not in roots or not isinstance(relative,str):
        raise ValueError('Known dataset root and relative media path required')
    child=Path(relative)
    if child.is_absolute() or '..' in child.parts:
        raise ValueError('Media path escapes dataset root')
    root=Path(roots[root_key]).resolve();path=(root/child).resolve()
    try:path.relative_to(root)
    except ValueError:raise ValueError('Media symlink escapes dataset root')
    return path
