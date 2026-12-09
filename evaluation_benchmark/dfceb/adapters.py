"""Only public/custom interfaces. No internal Detector model/client is included."""
from pathlib import Path
import importlib
from .io import bind


def load_adapter(config):
 kind=config['kind']
 if kind=='torchscript':return TorchScriptAdapter(config)
 if kind=='native_detector':
  from .native_detector import NativeDetectorAdapter
  return NativeDetectorAdapter(config)
 if kind=='subprocess':
  from .process_adapter import ProcessAdapter
  return ProcessAdapter(config)
 if kind=='intern_decision':
  from .intern_decision import InternDecisionAdapter
  return InternDecisionAdapter(config)
 if kind=='plugin':
  module,factory=config['factory'].split(':',1)
  return getattr(importlib.import_module(module),factory)(config)
 raise ValueError('Explicit real model adapter required; no default mock predictions')


class TorchScriptAdapter:
 """Explicit exported image model; no default public CLIP-as-detector substitution."""
 def __init__(self,config):
  import torch
  self.torch=torch;self.config=config;self.device=config.get('device','cpu')
  if self.device not in ['cpu','cuda:0']:raise ValueError('Single visible device only')
  if self.device=='cuda:0':
   import os
   if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:raise ValueError('Select explicit single idle GPU before model use')
  self.model=torch.jit.load(config['checkpoint'],map_location=self.device).eval()
  self.metadata=dict(checkpoint=bind(config['checkpoint']),config=config,output_semantics=config['output'],trained_on=config.get('training_datasets','UNDECLARED'),public_weights_included=False)
  for p in self.model.parameters():p.requires_grad_(False)
 def score(self,path,frame):
  import numpy as np
  from PIL import Image
  torch=self.torch;c=self.config;size=c['input_size'];mean=c['mean'];std=c['std']
  if any(float(v)<=0 for v in std):raise ValueError('Positive explicit channel std required')
  with Image.open(path) as im:rgb=im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR);array=np.asarray(rgb).copy()
  x=torch.from_numpy(array).permute(2,0,1)[None].float().to(self.device)/255
  x=(x-torch.tensor(mean,device=self.device)[None,:,None,None])/torch.tensor(std,device=self.device)[None,:,None,None]
  with torch.inference_mode():value=self.model(x)
  if c['output']=='two_logits':
   if tuple(value.shape)!=(1,2):raise ValueError('Expected1x2 REAL/FAKE logits')
   score=float(torch.softmax(value.float(),dim=-1)[0,c['fake_index']])
  elif c['output']=='p_fake':
   if value.numel()!=1:raise ValueError('Expected exactly one p_FAKE')
   score=float(value.reshape(-1)[0])
  else:raise ValueError('Unspecified output score semantics')
  return dict(score=score,preprocessing=dict(input_kind='existing_author_face_crop',resize=size,mean=mean,std=std,face_redetection=False),metadata=dict(model_class='TorchScript'))
