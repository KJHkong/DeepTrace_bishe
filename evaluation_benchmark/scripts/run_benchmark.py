import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dfceb.io import read,rows,bind
from dfceb.protocol import validate_integrity_manifest
from dfceb.layer_protocol import layer_for
from dfceb.thresholds import resolve_threshold
from dfceb.adapters import load_adapter
from dfceb.runner import run_predictions
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--roots',required=True);p.add_argument('--adapter',required=True);p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--threshold',type=float,default=.5);p.add_argument('--calibration-receipt');p.add_argument('--protocol',default=str(Path(__file__).resolve().parents[1]/'protocols/video_level_protocol.yaml'));p.add_argument('--layer',choices=['L1','L2','L3','L4']);p.add_argument('--expected-methods',nargs='+');p.add_argument('--purpose',choices=['EVALUATION','SMOKE_ONLY'],default='EVALUATION');a=p.parse_args()
if Path(a.output).exists():raise FileExistsError('Use a new Run; do not repeat existing attempts')
units=rows(a.manifest);validate_integrity_manifest(units)
if a.layer and any(layer_for(u)!=a.layer for u in units):raise ValueError('Declared layer/membership mismatch')
threshold=resolve_threshold(a.threshold,a.calibration_receipt,a.manifest)
config=read(a.adapter);adapter=load_adapter(config);print(run_predictions(a.manifest,read(a.roots),adapter,a.output,a.bootstrap,threshold['threshold'],threshold,bind(a.protocol),a.layer,a.expected_methods,a.purpose))
