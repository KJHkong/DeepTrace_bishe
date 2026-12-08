"""Convert successful official Preview worker outputs to portable BASS bindings."""
import _bootstrap
import argparse
from pathlib import Path
from drsf_common.io import rows,read,bind,check,jsonlout
parser=argparse.ArgumentParser();parser.add_argument('--pairs',required=True);parser.add_argument('--cache',required=True);parser.add_argument('--output',required=True)
a=parser.parse_args();result=[]
for key in sorted({r['after_sha256'] for r in rows(a.pairs)}):
    path=Path(a.cache)/key/'result.json'
    if not path.exists():continue
    item=read(path)
    if item['status']!='SUCCESS' or item['image_sha256']!=key:raise ValueError('DF2 cache identity mismatch')
    check(item['outputs']['probability'])
    result.append(dict(after_sha256=key,coordinate_space='after_original_raster',semantics='continuous_probability',
          model_version=item['model_version'],checkpoint_sha256=item['preprocessing_config']['checkpoint_sha256'],
          map=item['outputs']['probability'],source_result=bind(path)))
jsonlout(a.output,result)
