# RC-DGNN: Reaction-Conditioned Dynamic GNN for Event-Driven Gold Forecasting

ANNDL PBL. We observe the first 60 minutes of the market's reaction to a US economic release across five
assets (Gold, USD index, US T-Bond, S&P 500, Brent oil) and predict whether gold is higher 60 minutes later.

- **Data contract (read first):** [DATA_CONTRACT.md](DATA_CONTRACT.md): sample timing, splits, tensor shapes.
- **Data card:** [data/data_card.md](data/data_card.md): sources, counts, limitations (generated from the build).

## Team and code ownership

| Person | Branch | Folders |
|---|---|---|
| 1: Data & NLP | `data-nlp` | `src/data/`, `src/preprocessing/`, `src/nlp/`, `src/visualization/eda.py`, `notebooks/eda/`, `tests/test_data/` |
| 2: Reaction signature & RC-DGNN | `rc-dgnn` | `src/reaction/`, `src/graph/`, `src/models/`, `src/training/`, `tests/test_proposed/` |
| 3: Baselines, evaluation, dashboard | `baselines-evaluation` | `src/baselines/`, `src/evaluation/`, `src/visualization/`, `app/`, `tests/test_evaluation/` |

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Getting the data

The processed dataset (`data/processed/`, about 200 MB) is too large for git. Two options:

1. **Download the built dataset** from the team drive folder and unzip it into `data/processed/`.
   Then check it: `.venv/bin/python -m pytest tests/test_data -q`
2. **Rebuild it from scratch** (about 10 hours, almost all of it the bond download):

```bash
.venv/bin/python -m src.data.histdata       # Gold, USD index, S&P 500, Brent (minutes)
.venv/bin/python -m src.data.dukascopy      # US T-Bond (hours; resumable, rerun if interrupted)
.venv/bin/python -m src.data.fred           # macro series
.venv/bin/python scripts/run_data_pipeline.py
.venv/bin/python -m src.visualization.eda
.venv/bin/python -m src.data.data_card
.venv/bin/python -m pytest tests/test_data -q
```

The economic calendar (`data/raw/events/investing_calendar_2019_2025.xlsx`) is versioned in git.

## Using the dataset (Persons 2 and 3)

```python
from src.data.dataset import make_loaders
train_dl, val_dl, test_dl = make_loaders(batch_size=64)
batch = next(iter(train_dl))
batch["X_market"]      # [B, 36, 5, 12]  scaled market features
batch["X_event"]       # [B, 36, 44]     FinBERT-PCA + sentiment + category + surprise
batch["event_mask"]    # [B, 36]         True from the bar an event becomes known
batch["raw_close"]     # [B, 36, 5]      unscaled prices for reaction signatures
batch["X_reaction"]    # [B, 36, 5, 7]   from data/processed/reaction_features.npz (Person 2)
batch["y"]             # [B]             1 = gold up after 60 min
```

Asset order everywhere: `0 Gold, 1 USD, 2 Bonds, 3 Equities, 4 Oil`. Full key list: DATA_CONTRACT.md §10.
Every model must use these loaders and the splits in `data/processed/splits.json`; never re-split.

## Revision experiments

The main dataset (`data/processed/*.npz, *.parquet`) is unchanged. The additions are opt-in; every run is registered in
`configs/experiments.json`.

```python
make_loaders(variant="fold1")          # walk-forward fold1/2/3 (test 2023, 2024, 2025)
make_loaders(variant="window30")       # reaction window 15/30/45/60/90 min; T = 24 + minutes/5
make_loaders(label="y_common_h120")    # horizons 15/30/60/120/240; neutral zone y_nz010/025/050; r_norm
make_loaders(macro="pit")              # strict point-in-time macro values
make_loaders(mask_assets=["Oil"])      # leave-one-asset-out
```

`window60` holds fewer samples than the main dataset, because all five windows share one sample set. Compare windows with
each other, not with the main result. Models that hard-code T = 36 need T taken from the batch.

Rebuild: `python -m` each of `src.preprocessing.extra_labels`, `src.preprocessing.variants`, `src.data.audit`,
`src.data.gold_alt`, `src.visualization.revision_tables`. Outputs: `reports/tables/`, `reports/figures/revision/`,
`reports/point_in_time_audit.md`.

## Model experiments

All baselines, ablations, walk-forward folds, windows, horizons, asset and self-loop tests: 694 training runs, 5 seeds each
(logistic regression 1). The 10 self-loop runs were registered after the first 684 had finished. Needs the revision data above. Finished runs are skipped, so an interrupted command can be repeated.

```bash
.venv/bin/python -m src.experiments.run tune 6   # hyperparameters, validation AUC only (6 = worker processes)
.venv/bin/python -m src.experiments.run all 6    # neural models, about 6 hours on an 8-core laptop
.venv/bin/python -m src.experiments.trees        # logistic regression, random forest, XGBoost, LightGBM
.venv/bin/python -m src.experiments.analyse      # result tables and charts
.venv/bin/python -m src.experiments.graphs       # learned-graph analysis
.venv/bin/python -m src.experiments.backtest     # returns before costs
.venv/bin/python -m src.experiments.extras overlap   # several releases close together
.venv/bin/python -m src.experiments.extras cost      # time per epoch and memory; run on an idle machine
.venv/bin/python -m src.experiments.extras figures   # protocol, feature heatmap, horizon chart
.venv/bin/python -m pytest tests -q
```

Outputs: `reports/tables/experiments/`, `reports/figures/experiments/`; predictions in `artifacts/experiments/` (git-ignored).
On macOS, `trees` uses the OpenMP library bundled with torch, so Homebrew's `libomp` is not needed.

## Layout

```
configs/          data_config.json (dev_config.json = test build only)
data/raw/         downloads (git-ignored except the calendar)
data/processed/   built dataset (git-ignored except splits.json, feature_schema.json)
src/data/         downloaders, event parser, dataset loader, data card
src/preprocessing market panel, features, samples & splits, tensors
src/nlp/          FinBERT
scripts/          run_data_pipeline.py
reports/figures/  EDA and result figures
tests/test_data/  contract checks (35 tests)
```

## Git workflow

Work on your own branch, merge `main` into it regularly, and open a pull request to merge into `main`.
Never push unfinished code to `main`. Don't change another person's folders without telling them.
Don't commit data, model weights or `.env`.
