"""Explicit local weight identity manifest, no model load or download."""
import _bootstrap
import argparse
from pathlib import Path
from drsf_common.io import bind,jsonout
p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
root=Path(a.root).resolve()
if not root.is_dir():raise ValueError('Existing local weight directory required')
paths=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ['.onnx','.pth','.pt','.bin','.safetensors','.json','.dat','.tar'])
if not paths or any(p.is_symlink() for p in paths):raise ValueError('Nonempty standalone weight files required')
jsonout(a.output,dict(root=str(root),assets=[bind(p) for p in paths],semantics='Local weight identity; not a license grant or model loading test'))
