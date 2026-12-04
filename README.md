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
