"""Model imports occur only inside this explicitly invoked isolated process."""
import _bootstrap
import argparse,importlib,json
from pathlib import Path
from drsf_common.io import read,jsonout
from drsf_attacker.errors import ModuleFailure
parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);a=parser.parse_args();job=read(a.job)
names={'inswapper':'inswapper','simswap':'simswap','blendface':'blendface','liveportrait_static':'liveportrait'}
try:
    module=importlib.import_module('drsf_attacker.workers.'+names[job['tool']])
    metadata=module.generate_controlled(job,ModuleFailure,job['controls']) if job['tool']=='liveportrait_static' else module.generate(job,ModuleFailure)
    result=dict(status='SUCCESS',metadata=metadata)
except Exception as error:result=dict(status='ERROR',error_type=type(error).__name__,error_code=getattr(error,'code',None),error=str(error))
jsonout(Path(job['output']).parent/'worker_result.json',result)
raise SystemExit(0 if result['status']=='SUCCESS' else 1)
