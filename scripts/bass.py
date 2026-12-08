"""Public paired data -> Raw maps -> Train-only Norm/Patch targets."""
import _bootstrap
import argparse
from bass.pipeline import generate,fit_targets
from bass.delivery import evaluate_references,build_gallery
parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='stage',required=True)
p=sub.add_parser('generate');p.add_argument('--pairs',required=True);p.add_argument('--output',required=True);p.add_argument('--df2-artifacts');p.add_argument('--roi-artifacts')
p=sub.add_parser('fit-targets');p.add_argument('--raw-run',required=True);p.add_argument('--output',required=True)
p=sub.add_parser('evaluate');p.add_argument('--raw-run',required=True);p.add_argument('--references',required=True);p.add_argument('--output',required=True)
p=sub.add_parser('gallery');p.add_argument('--raw-run',required=True);p.add_argument('--output',required=True)
a=parser.parse_args()
if a.stage=='generate':generate(a.pairs,a.output,a.df2_artifacts,a.roi_artifacts)
elif a.stage=='fit-targets':fit_targets(a.raw_run,a.output)
elif a.stage=='evaluate':evaluate_references(a.raw_run,a.references,a.output)
else:build_gallery(a.raw_run,a.output)
