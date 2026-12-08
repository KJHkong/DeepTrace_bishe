"""Merge independent SHA-bound references; no model inference."""
import _bootstrap
import argparse
from drsf_common.io import rows,jsonlout
p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args();index={}
for path in a.inputs:
    for row in rows(path):
        if row['coordinate_space']!='after_original_raster' or not set(row['models'])<= {'hifinet','omnifd'}:raise ValueError('Invalid independent reference')
        existing=index.setdefault(row['after_sha256'],dict(after_sha256=row['after_sha256'],coordinate_space='after_original_raster',models={}))
        if set(existing['models'])&set(row['models']):raise ValueError('Duplicate external model/After identity')
        existing['models'].update(row['models'])
jsonlout(a.output,list(index.values()))
