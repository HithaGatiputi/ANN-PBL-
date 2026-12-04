"""Run Person 1's whole data pipeline in order, stopping at the first failure.

    .venv/bin/python scripts/run_data_pipeline.py            # build everything from data/raw
    .venv/bin/python scripts/run_data_pipeline.py --from samples   # resume from a step

Downloads are separate (they are slow and resumable):
    .venv/bin/python -m src.data.histdata      # Gold, USD index, S&P 500, WTI oil
    .venv/bin/python -m src.data.dukascopy     # US T-Bond
    .venv/bin/python -m src.data.fred          # macro series
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STEPS = [
    ("events", "src.data.events"),
    ("market", "src.preprocessing.market"),
    ("features", "src.preprocessing.features"),
    ("samples", "src.preprocessing.samples"),
    ("finbert", "src.nlp.finbert"),
    ("tensors", "src.preprocessing.build_tensors"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="events", choices=[s for s, _ in STEPS])
    args = ap.parse_args()
    names = [s for s, _ in STEPS]
    for name, mod in STEPS[names.index(args.start):]:
        t0 = time.time()
        print(f"\n=== {name} ({mod}) ===", flush=True)
        importlib.import_module(mod).build()
        print(f"=== {name} done in {time.time() - t0:.0f}s ===", flush=True)
    print("\nPipeline finished. Run the checks:  .venv/bin/python -m pytest tests/test_data -q")


if __name__ == "__main__":
    main()
