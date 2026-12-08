from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for relative in ['shared/src', 'project1_deepfake_attacker/src',
                 'project2_deeptrace/bass/src', 'project2_deeptrace/detector/src']:
    sys.path.insert(0, str(ROOT / relative))
