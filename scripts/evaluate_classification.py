"""Recompute actual saved predictions; no model/RPC invocation."""
import _bootstrap
import argparse
from drsf_common.io import rows,bind,jsonout
from deeptrace.classification_metrics import binary_metrics
parser=argparse.ArgumentParser();parser.add_argument('--predictions',required=True);parser.add_argument('--planned',type=int,required=True);parser.add_argument('--output',required=True)
a=parser.parse_args();records=rows(a.predictions)
if len({r['sample_id'] for r in records})!=len(records):raise ValueError('Duplicate prediction ID')
metrics=binary_metrics([r['label'] for r in records],[r['score'] if r['status']=='VALID' else None for r in records],a.planned)
jsonout(a.output,dict(metrics=metrics,source=bind(a.predictions)))
