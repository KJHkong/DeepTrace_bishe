"""Target core environment plan; explicit execution only in the selected env."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def install_plan():
    # Official PyTorch previous-versions page: 2.8.0/0.23.0 + CUDA12.8.
    # https://pytorch.org/get-started/previous-versions/#v280
    return [[sys.executable, '-m', 'pip', 'install', 'torch==2.8.0', 'torchvision==0.23.0',
             '--index-url', 'https://download.pytorch.org/whl/cu128'],
            [sys.executable, '-m', 'pip', 'install', '-r', str(ROOT / 'requirements-core.target.txt')]]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = install_plan()
    print(json.dumps(dict(status='TARGET_PLAN_NOT_AN_ENVIRONMENT_LOCK', commands=plan,
                         generators_and_external_models='Separate envs; see docs/environment_guide.md'), indent=2))
    if args.execute:
        if sys.version_info[:2] != (3, 12):
            raise SystemExit('Select your personal Python3.12 environment before installing')
        for command in plan:
            subprocess.run(command, check=True)
