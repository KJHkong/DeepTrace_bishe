"""Portable inventory; torch/CUDA are loaded only with an explicit --gpu."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def inspect_environment(gpu=False):
    packages = {}
    for name in ['torch', 'torchvision', 'numpy', 'scipy', 'Pillow', 'opencv-python-headless',
                 'PyWavelets', 'transformers', 'timm', 'huggingface_hub', 'mmcv']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = dict(python=platform.python_version(), platform=platform.platform(),
                  packages=packages, target=dict(python='3.12', torch='2.8.0', CUDA='12.8'),
                  GPU_check='NOT_EXECUTED', full_pipeline_verified=False)
    if gpu:
        if shutil.which('nvidia-smi'):
            command = ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']
            result['nvidia_smi'] = subprocess.check_output(command, text=True, timeout=15).splitlines()
        import torch
        result['torch_cuda_build'] = torch.version.cuda
        result['CUDA_available'] = torch.cuda.is_available()
        result['compiled_architectures'] = torch.cuda.get_arch_list()
        if result['CUDA_available']:
            result['visible_device_0'] = torch.cuda.get_device_name(0)
            result['capability'] = list(torch.cuda.get_device_capability(0))
            result['kernel_sum'] = float(torch.ones(2, device='cuda:0').sum().item())
            result['GPU_check'] = 'SMALL_KERNEL_EXECUTED'
        else:
            result['GPU_check'] = 'CUDA_UNAVAILABLE'
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true', help='Run only on your own selected GPU instance')
    args = parser.parse_args()
    print(json.dumps(inspect_environment(gpu=args.gpu), ensure_ascii=False, indent=2))
