"""Trusted local adapter worker. stdout is bounded JSONL, model logs go to stderr."""
import sys,json,contextlib,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dfceb.io import read,sha256
from dfceb.adapters import load_adapter
import argparse
p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
with contextlib.redirect_stdout(sys.stderr):
    adapter=load_adapter(read(a.config))
print(json.dumps(dict(status='READY',metadata=getattr(adapter,'metadata',{})),allow_nan=False),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    if request['op']=='CLOSE':break
    try:
        path=Path(request['path'])
        if request.get('image_sha256') and sha256(path)!=request['image_sha256']:raise ValueError('Worker input SHA drift')
        with contextlib.redirect_stdout(sys.stderr):result=adapter.score(path,dict(frame_id=request.get('frame_id'),sha256=request.get('image_sha256')))
        response=dict(status='VALID',result=result)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        response=dict(status='ERROR',error_type=type(error).__name__)
    print(json.dumps(response,allow_nan=False),flush=True)
