# tools/download_data.py - download the seven benchmarks of the paper to ./dataset (or --root).
#   python -m tools.download_data
#   python -m tools.download_data --root ./dataset --datasets ETTh1 weather
# Uses the same sources and checks as run.py (libs/ts_data.py); files that are already valid are skipped.
import argparse
from types import SimpleNamespace

from libs import config as C
from libs.ts_data import DATASETS, fetch

PAPER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "weather", "electricity", "exchange"]

p = argparse.ArgumentParser()
p.add_argument("--root", default="./dataset", help="folder for benchmark files")
p.add_argument("--datasets", nargs="+", default=PAPER, choices=sorted(DATASETS))
a = p.parse_args()

C.args = SimpleNamespace(root=a.root)          # fetch() reads the folder from config
for name in a.datasets:
    try:
        print(f"{name:12s} ok  {fetch(name)}")
    except FileNotFoundError as e:
        print(f"{name:12s} FAILED  {e}")
