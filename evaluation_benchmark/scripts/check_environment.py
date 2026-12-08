"""Metadata-only environment check. --gpu explicitly opts into a small kernel."""
import sys,os,json,platform,importlib.metadata,shutil,argparse
p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');a=p.parse_args()
result=dict(python=platform.python_version(),platform=platform.platform(),packages={},ffmpeg_binary=shutil.which('ffmpeg'),ffprobe_binary=shutil.which('ffprobe'),GPU_check='NOT_EXECUTED')
for name in ['numpy','Pillow','scipy','scikit-learn','opencv-python','opencv-python-headless','PyYAML','torch','torchvision','dlib','transformers']:
 try:result['packages'][name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:result['packages'][name]=None
try:
 import cv2
 result['opencv_version']=cv2.__version__;result['opencv_video_backend']=[line.strip() for line in cv2.getBuildInformation().splitlines() if any(x in line for x in ['FFMPEG:','avcodec:','avformat:','avutil:'])]
except ImportError:result['opencv_version']=None
if a.gpu:
 if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:raise ValueError('Select one own idle GPU explicitly')
 import torch
 result.update(torch_CUDA_build=torch.version.cuda,available=torch.cuda.is_available(),architectures=torch.cuda.get_arch_list())
 if result['available']:result.update(GPU_check='EXPLICIT_SMALL_KERNEL_EXECUTED',kernel_sum=float(torch.ones(2,device='cuda:0').sum()))
print(json.dumps(result,indent=2))
