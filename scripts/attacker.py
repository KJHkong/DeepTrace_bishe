import _bootstrap
import argparse
from drsf_common.io import read,rows
from drsf_attacker.runtime import run_tasks
parser=argparse.ArgumentParser();parser.add_argument('--tasks',required=True);parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
a=parser.parse_args();run_tasks(rows(a.tasks),read(a.config),a.output)
