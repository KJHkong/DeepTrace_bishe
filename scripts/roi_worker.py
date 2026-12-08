"""CPU-only unique-face BiSeNet19 priors, original crop/restore formula."""
import _bootstrap
import argparse,sys
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from drsf_common.io import read,rows,check,bind,load_rgb,jsonout,jsonlout
from drsf_common.model_io import npy_out
from bass.roi import restore_probabilities,semantic_rois
parser=argparse.ArgumentParser();parser.add_argument('--pairs',required=True);parser.add_argument('--simswap-repo',required=True);parser.add_argument('--parser',required=True);parser.add_argument('--resnet18',required=True);parser.add_argument('--haar',required=True);parser.add_argument('--hog-fallback',action='store_true');parser.add_argument('--output',required=True)
a=parser.parse_args()
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(1);cv2.setNumThreads(1)
root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,a.simswap_repo)
from parsing_model.model import BiSeNet
for path in [a.parser,a.resnet18,a.haar]:
    if not Path(path).is_file():raise FileNotFoundError(path)
def local_only(url,*args,**kwargs):
    if url!='https://download.pytorch.org/models/resnet18-5c106cde.pth':raise ValueError('Unexpected initialization source')
    return torch.load(a.resnet18,map_location='cpu')
with patch('torch.utils.model_zoo.load_url',side_effect=local_only):model=BiSeNet(n_classes=19).cpu().eval()
model.load_state_dict(torch.load(a.parser,map_location='cpu'),strict=True)
haar=cv2.CascadeClassifier(a.haar)
if haar.empty():raise ValueError('Invalid Haar resource')
seen=set();records=[];failures=[]
for row in rows(a.pairs):
    key=row['after_sha256']
    if key in seen:continue
    seen.add(key);check(dict(path=row['after_path'],sha256=key));im=load_rgb(row['after_path']);h,w=im.shape[:2]
    boxes=haar.detectMultiScale(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),scaleFactor=1.1,minNeighbors=5,minSize=(24,24))
    if len(boxes)==1:
        x,y,bw,bh=[int(v) for v in boxes[0]];box=[x,y,x+bw,y+bh]
    elif a.hog_fallback:
        import dlib
        scale=min(1,640/max(h,w));view=cv2.resize(im,(round(w*scale),round(h*scale)));detected=dlib.get_frontal_face_detector()(cv2.cvtColor(view,cv2.COLOR_RGB2GRAY),1)
        box=[detected[0].left()/scale,detected[0].top()/scale,detected[0].right()/scale,detected[0].bottom()/scale] if len(detected)==1 else None
    else:box=None
    if box is None:
        failures.append(dict(after_sha256=key,status='ROI_UNAVAILABLE',reason='NO_UNIQUE_HAAR_OR_HOG'));continue
    l,t,r,b=box;side=max(r-l,b-t)*1.35;cx=(l+r)/2;cy=(t+b)/2
    crop=[max(0,int(cx-side/2)),max(0,int(cy-side/2)),min(w,int(cx+side/2+1)),min(h,int(cy+side/2+1))];x0,y0,x1,y1=crop
    tensor=torch.from_numpy(cv2.resize(im[y0:y1,x0:x1],(512,512),interpolation=cv2.INTER_LINEAR).copy()).permute(2,0,1)[None].float()/255
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():logits=model((tensor-mean)/std)[0];prob=torch.softmax(logits,dim=1)[0].numpy().astype(np.float32)
    if logits.shape!=(1,19,512,512) or not torch.isfinite(logits).all():raise ValueError('Invalid parser output')
    priors,semantics=semantic_rois(restore_probabilities(prob,crop,(h,w)),max(2,round(.1*max(r-l,b-t))))
    records.append(dict(after_sha256=key,coordinate_space='after_original_raster',model_version='BiSeNet19',
          checkpoint_sha256=bind(a.parser)['sha256'],face=npy_out(root/key/'face.npy',priors['face']),
          boundary=npy_out(root/key/'boundary.npy',priors['boundary']),bbox=box,crop=crop,semantics=semantics))
jsonlout(root/'roi_artifacts.jsonl',records);jsonlout(root/'unavailable.jsonl',failures)
jsonout(root/'receipt.json',dict(valid=len(records),unavailable=len(failures),GPU=False,pixel_GT=False))
