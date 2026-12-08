"""Persistent exact official segmentation forward,one idle GPU,no classification rerun."""
from pathlib import Path
import argparse,gc,hashlib,importlib.util,json,os,subprocess,sys,time
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--gpu',required=True);p.add_argument('--assets',required=True);p.add_argument('--official-source',required=True);args=p.parse_args()
import _bootstrap
ROOT=Path(__file__).resolve().parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',PYTHONDONTWRITEBYTECODE='1')
from drsf_common.io import sha256
from drsf_common.model_io import json_out,npy_out,png_out,bind
ASSET=Path(args.assets);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)

def procs():
 raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True);return {int(x.split(',')[1]) for x in raw.splitlines() if x.split(',')[0].strip()==args.gpu}

def guard(first=False):
 other=procs()-{os.getpid()}
 if other:raise RuntimeError('ExternalGPUprocessappeared;stopnosharingorkilling')
 if first:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);r=next([x.strip() for x in l.split(',')] for l in raw.splitlines() if l.split(',')[0].strip()==args.gpu)
  if int(r[1])<11000 or int(r[2])>5:raise RuntimeError('GPUbusybeforeload')

def main():
 guard(True);start=time.monotonic()
 # Redirect model diagnostic stdout so the stdout protocolcontainsJSONonly.
 protocol=sys.stdout;sys.stdout=sys.stderr
 import cv2,numpy as np,torch,timm
 torch.set_num_threads(1);cv2.setNumThreads(1)
 checkpoint=ASSET/'preview/seg_head.pth';source=Path(args.official_source)
 if sha256(checkpoint)!='847b0faa493187eb3a373ce8e1299fb487870169549fa1576bdac9d1a3947438' or sha256(source)!='dbc674bf24d3b66e2795554b5583a1e44d5c47d00b6902ca0ac3d029bb0ac730':raise ValueError('Pinned DF2 source/checkpoint SHA conflict')
 from drsf_common.model_io import verify_checkpoint_coverage
 sys.argv=[str(source),'--seg_module',str(checkpoint),'--input_image','NOT_USED','--save_dir',str(out),'--vit_head_dir',str(ASSET/'preview/vit_head'),'--mllm_dir',str(ASSET/'preview'),'--img_size','1024']
 spec=importlib.util.spec_from_file_location('official_df2_production',source);official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
 create=timm.create_model
 def local(name,*a,**kw):
  if name!='vit_large_patch16_dinov3.lvd1689m':raise ValueError('Unexpectedbackbone')
  kw['pretrained']=False;return create(name,*a,**kw)
 timm.create_model=local
 try:model=official.ViT()
 finally:timm.create_model=create
 state={k.removeprefix('module.'):v for k,v in torch.load(checkpoint,map_location='cpu',weights_only=True).items()};verify_checkpoint_coverage({k:tuple(v.shape) for k,v in model.state_dict().items()},{k:tuple(v.shape) for k,v in state.items()});model.load_state_dict(state,strict=True);del state;gc.collect();model=model.to('cuda:0').eval();head=official.VitHeadFeatures(torch.device('cuda:0')).eval();transform=official.build_transform(1024);torch.cuda.synchronize();guard()
 meta=dict(input_size=[1024,1024],resize='stretch bilinear,official',crop=None,padding=None,normalize_mean=[.485,.456,.406],normalize_std=[.229,.224,.225],map_restore='bilinear two-class logits tooriginalH/W,align_corners=False;softmax/argmaxafterrestore',checkpoint_sha256=sha256(checkpoint),official_source_sha256=sha256(source),checkpoint_tensors=446,strict_loading=True,dtypes='FP16DINO;FP32decoder;BF16Qwenvisual',paper_dynamic_calibration=False,probability_calibrated=False)
 print(json.dumps(dict(status='READY',pid=os.getpid(),GPU_UUID=args.gpu,load_seconds=time.monotonic()-start)),file=protocol,flush=True)
 for line in sys.stdin:
  request=json.loads(line)
  if request.get('stop'):break
  began=time.monotonic();path=Path(request['image']);key=request['sha'];folder=out/key
  try:
   guard()
   if sha256(path)!=key:raise ValueError('DF2 input SHA conflict')
   if (folder/'result.json').exists():raise RuntimeError('Unexpectedworkerduplicate;caller must usecache')
   image=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB);h,w=image.shape[:2];tensor=transform(image=image)['image'].unsqueeze(0).to('cuda:0')
   with torch.inference_mode():
    vector=head([str(path)]);logits=model(tensor,vector);up=torch.nn.functional.interpolate(logits.float(),size=(h,w),mode='bilinear',align_corners=False);prob=torch.softmax(up,dim=1)[0,1].cpu().numpy().astype(np.float32);native=logits[0].float().cpu().numpy();binary=up[0].argmax(0).cpu().numpy().astype(np.uint8)*255
   if not np.isfinite(prob).all() or not 0<=prob.min()<=prob.max()<=1:raise ValueError('Nonfiniteprobability')
   folder.mkdir(parents=True,exist_ok=True);outputs={'probability':npy_out(folder/'pixel_fake_probability.npy',prob),'binary':png_out(folder/'native_binary.png',binary),'native_logits':npy_out(folder/'native_logits.npy',native)};torch.cuda.synchronize();seconds=time.monotonic()-began
   record=dict(status='SUCCESS',image_sha256=key,image_path=str(path),model_version='DefakerOne2_Preview',preprocessing_config=meta,outputs=outputs,inference_seconds=seconds,GPU_UUID=args.gpu,classification_run=False,pixel_model_only=True,original_width=w,original_height=h,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,worker_pid=os.getpid());json_out(folder/'result.json',record)
   del tensor,vector,logits,up,prob,native;gc.collect()
   print(json.dumps(dict(status='SUCCESS',result=str(folder/'result.json'),seconds=seconds)),file=protocol,flush=True)
  except BaseException as exc:
   print(json.dumps(dict(status='FAILED',error_type=type(exc).__name__,error=str(exc),automatic_retry=False)),file=protocol,flush=True);break
 print(json.dumps(dict(status='CLOSED')),file=protocol,flush=True)

if __name__=='__main__':main()
