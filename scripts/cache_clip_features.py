"""Actual public local CLIP checkpoint -> SHA-bound whole-image patch cache."""
import _bootstrap
import argparse,os
from pathlib import Path
import numpy as np
from drsf_common.io import read,rows,check,bind,jsonout,jsonlout,write_bytes
parser=argparse.ArgumentParser();parser.add_argument('--dataset',required=True);parser.add_argument('--clip',required=True);parser.add_argument('--device',choices=['cpu','cuda:0'],default='cpu');parser.add_argument('--output',required=True)
a=parser.parse_args()
if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
if a.device=='cuda:0':
    from drsf_attacker.runtime import gpu_idle
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if not visible or ',' in visible:raise ValueError('Select one visible GPU')
    gpu_idle(visible)
import torch,io
from transformers import CLIPVisionModel
torch.set_num_threads(1)
model=CLIPVisionModel.from_pretrained(a.clip,local_files_only=True).eval().to(a.device)
if (model.config.hidden_size,model.config.patch_size,model.config.image_size)!=(1024,14,224):raise ValueError('Exact public ViT-L14 224 required')
for p in model.parameters():p.requires_grad_(False)
output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=False);manifest=rows(a.dataset);records=[]
mean=torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None].to(a.device)
std=torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None].to(a.device)
weights=[bind(p) for p in Path(a.clip).glob('*') if p.suffix in ['.bin','.safetensors','.json']]
jsonout(output/'run_config.json',dict(dataset=bind(a.dataset),weights=weights,geometry='whole_image_letterbox224_v1',
          encoder='public CLIPVisionModel, not company adapted CLIP',model_parameters_frozen=True))
for row in manifest:
    with np.load(check(row['spatial_map_paths']['patch16']),allow_pickle=False) as z:im=z['after_image224'].copy()
    if im.shape!=(224,224,3) or im.dtype!=np.uint8:raise ValueError('Exact uint8 joint image224 required')
    from drsf_common.io import safe_id
    safe_id(row['sample_id'])
    x=torch.from_numpy(im).permute(2,0,1)[None].float().to(a.device)/255
    with torch.no_grad():tokens=model(pixel_values=(x-mean)/std).last_hidden_state
    if tokens.shape!=(1,257,1024) or not torch.isfinite(tokens).all():raise ValueError('Invalid public CLIP tokens')
    feature=tokens[:,1:].transpose(1,2).reshape(1024,16,16).cpu().numpy().astype(np.float16)
    path=output/'features'/(row['sample_id']+'.npy');buf=io.BytesIO();np.save(buf,feature,allow_pickle=False);write_bytes(path,buf.getvalue())
    records.append(dict(sample_id=row['sample_id'],image_sha256=row['after_sha256'],geometry=row['feature_geometry'],feature=bind(path)))
jsonlout(output/'feature_manifest.jsonl',records);jsonout(output/'receipt.json',dict(status='PUBLIC_CLIP_FEATURE_CACHE_COMPLETE',N=len(records),dataset=bind(a.dataset)))
