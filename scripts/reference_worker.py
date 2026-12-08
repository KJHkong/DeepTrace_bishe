"""Explicit single external reference inference; no training or GT loading.
Run HiFi and Omni in separate compatible environments and merge bound artifacts.
"""
import _bootstrap
import argparse,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model',choices=['hifinet','omnifd'],required=True);p.add_argument('--assets-root',required=True);p.add_argument('--pairs',required=True);p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');p.add_argument('--output',required=True);a=p.parse_args()
if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
from drsf_common.io import rows,bind,check,jsonout,jsonlout,load_rgb
from drsf_common.model_io import npy_out
from bass.reference_models import HiFiAdapter,OmniFDAdapter
if a.device=='cuda:0':
    from drsf_attacker.runtime import gpu_idle
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if not visible or ',' in visible:raise ValueError('Explicit single visible GPU required')
    gpu_idle(visible)
import cv2,numpy as np
cv2.setNumThreads(1);out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
assets=Path(a.assets_root).resolve();model=(HiFiAdapter if a.model=='hifinet' else OmniFDAdapter)(assets,a.device)
checkpoint_paths=([assets/'models/hifinet_hifi_ifdl/HRNet/750001.pth',assets/'models/hifinet_hifi_ifdl/NLCDetection/750001.pth',assets/'external/HiFi_IFDL/center/radius_center.pth'] if a.model=='hifinet' else [assets/'models/omnifd/omnifd_swin-s_50k_forgerynet.pth'])
weights=[bind(path) for path in checkpoint_paths];seen=set();records=[]
for row in rows(a.pairs):
    sha=row['after_sha256']
    if sha in seen:continue
    seen.add(sha);check(dict(path=row['after_path'],sha256=sha));shape=load_rgb(row['after_path']).shape[:2]
    result=model.infer(row['after_path'])
    if a.model=='hifinet':
        raw=cv2.resize(result['native_raw'],(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR)
        positive=cv2.resize(result['native_binary'],(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
    else:raw=result['restored_raw'];positive=result['restored_binary'].astype(bool)
    if raw.shape!=shape or not np.isfinite(raw).all():raise ValueError('External coordinate/value failure')
    entry=dict(map=npy_out(out/sha/'raw.npy',raw.astype(np.float32)),positive=npy_out(out/sha/'positive.npy',positive),semantics='raw_distance' if a.model=='hifinet' else 'logit',checkpoint_sha256=weights[0]['sha256'],all_weights=weights,raw_kind=result['raw_kind'],official_threshold=result['official_threshold'])
    records.append(dict(after_sha256=sha,coordinate_space='after_original_raster',models={a.model:entry}))
jsonlout(out/'reference_artifacts.jsonl',records);jsonout(out/'receipt.json',dict(N=len(records),model=a.model,weights=weights,strict_load=model.load_audit,GT_used=False))
