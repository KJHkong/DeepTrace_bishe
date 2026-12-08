import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from dfceb.io import read,rows,jsonout,jsonlout,bind
from dfceb.duplicates import annotate_equivalence
from dfceb.manifests import build_membership
from dfceb.integrity import audit_release
p=argparse.ArgumentParser();p.add_argument('--roots',required=True);p.add_argument('--output',required=True);p.add_argument('--maximum',type=int,default=32);p.add_argument('--workers',type=int,default=1);p.add_argument('--reuse-progress');a=p.parse_args()
roots=read(a.roots);output=Path(a.output);output.mkdir(parents=True,exist_ok=False)
cross,method=build_membership(roots)
jsonlout(output/'cross_dataset_planned.jsonl',cross);jsonlout(output/'cross_method_planned.jsonl',method)
jsonout(output/'build_config.json',dict(roots=roots,root_config=bind(a.roots),maximum=a.maximum,code=bind(__file__),raw_videos_available=False,version='DFCEB-v1.0-local-processed32-CANDIDATE'))
audit_release(cross+method,roots,output/'integrity',a.maximum,a.workers,a.reuse_progress)

# Preserve all publisher members; group verified duplicate selected content for CI.
annotated,duplicates=annotate_equivalence(rows(output/'integrity/units.jsonl'))
jsonout(output/'content_equivalence.json',duplicates)
for track,is_method in [('cross_dataset',False),('cross_method',True)]:
 selected=[r for r in annotated if (r['dataset']=='df40_ff')==is_method]
 jsonlout(output/(track+'_bound.jsonl'),selected)
 jsonlout(output/(track+'_unique_content_available.jsonl'),[r for r in selected if r['status']=='VALID' and r['unique_content_representative']])
