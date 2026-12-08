import _bootstrap
import argparse
from drsf_common.io import read
from deeptrace.runner import train
parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
a=parser.parse_args();print(train(read(a.config),a.output))
