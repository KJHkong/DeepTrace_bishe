"""Build a new eight-method candidate; model acceptance/freeze is a separate gate."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dfceb.io import read,rows,jsonout,jsonlout,bind
from dfceb.manifests import build_membership
from dfceb.extended_membership import build_method_plan
from dfceb.integrity import audit_release
from dfceb.duplicates import annotate_equivalence
from dfceb.layer_protocol import layer_for
p=argparse.ArgumentParser();p.add_argument('--roots',required=True);p.add_argument('--registry',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
roots=read(a.roots);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
cross,_=build_membership(roots);method,indices=build_method_plan(roots,read(a.registry));jsonout(out/'source_index_audit.json',indices)
jsonout(out/'build_config.json',dict(roots=roots,registry=bind(a.registry),version='DFCEB-v1.1-processed32-CANDIDATE',formal_freeze=False))
audit_release(cross+method,roots,out/'integrity',maximum=32,workers=a.workers)
units,duplicates=annotate_equivalence(rows(out/'integrity/units.jsonl'));jsonout(out/'content_equivalence.json',duplicates)
for layer in ['L1','L2','L3']:jsonlout(out/(layer+'_bound.jsonl'),[u for u in units if layer_for(u)==layer])
print('CANDIDATE_READY; real model Smoke and explicit acceptance remain required')
