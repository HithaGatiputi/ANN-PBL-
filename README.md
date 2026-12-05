# AurumGraph | Event-Driven Gold Intelligence

AurumGraph estimates whether Gold will rise in the 60 minutes following the prediction cut-off. It uses the first hour of reaction to a historical economic release across Gold, USD, Bonds, Equities, and Oil. The frozen dataset contains 4,813 samples from 2019 to 2025 at five-minute resolution. Each sample contains 24 pre-event and 12 reaction bars, followed by a separate target window.

RC-DGNN builds a directed adjacency matrix for every bar. The edge generator conditions weights on observed market reactions and event context. A weighted two-head GAT feeds an LSTM, then the prediction head combines its temporal state with macro and cutoff event context.

`Economic release → Market Reaction Signature → Dynamic Graph → Weighted GAT → LSTM → Gold UP/DOWN`

## Run the historical dashboard

From a checkout of this branch, create a Python 3.11 environment and install `requirements.txt`. In PowerShell:

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

On macOS or Linux, substitute `python3.11` and `.venv/bin/python`. Place the team's original processed files in `data/processed/`, including `tensors.npz`, `samples.parquet`, and `events.parquet`. Keep the checked-in `feature_schema.json`, `splits.json`, and `reaction_features.npz`. Download the original dataset as described below. The dashboard reads saved checkpoints and evaluation artifacts on demand. Startup does not train or rebuild data.

The seven pages cover the overview, historical checkpoint inference, reaction signatures and masks, learned graphs with a time slider and reaction masking, model performance, ablations, and errors and dataset insights. Outcomes can be revealed separately from cutoff-time inputs.

## Reproducing experiments

Run from the repository root with the environment's Python:

```bash
python -m src.reaction.signature
python -m src.training.train_rc_dgnn --variant rc_dgnn
python -m src.baselines.train_baselines
python -m src.evaluation.comparative
python -m src.visualization.evaluation_plots
```

The RC-DGNN trainer also supports `--variant all` for ablations. Baseline training reuses the existing no-reaction ablation for the equivalent event-conditioned dynamic graph entry in the comparison. The static correlation baseline is a distinct model from the learned-static ablation. Regeneration commands write to the experiment artifact paths. Keep a copy of published artifacts if you want to compare a new run, and restart the app to refresh its caches.

Results use the same frozen test IDs and a decision threshold of 0.5. Macro F1 is the primary metric. Detailed results are in [the comparison CSV](artifacts/evaluation/model_comparison.csv), [class metrics](artifacts/evaluation/class_metrics.json), and [the ablation CSV](artifacts/rc_dgnn/ablation_results.csv). Learned graph weights represent predictive relationships. FinBERT sentiment, missing price bars, overlapping releases, and historical distribution shifts can affect results. This is a historical demonstration.

## Held-out model comparison

| Model | Accuracy | Macro F1 | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| LSTM (Market Only) | 0.5318 | 0.5295 | 0.5347 | 0.3306 |
| RC-DGNN (Proposed) | 0.5356 | 0.5076 | 0.5227 | 0.2510 |
| Static GNN + LSTM | 0.5256 | 0.5066 | 0.5083 | 0.2512 |
| LSTM + FinBERT | 0.5044 | 0.5041 | 0.5256 | 0.3034 |
| Persistence (Prev 60m) | 0.4806 | 0.4774 | 0.4844 | 0.2591 |
| Event Dynamic GNN | 0.4744 | 0.4387 | 0.5548 | 0.2499 |
| Majority Class | 0.5618 | 0.3597 | 0.5000 | 0.2484 |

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
src/reaction/     causal reaction signatures
src/graph/        dynamic adjacency and weighted GAT
src/models/       RC-DGNN checkpoint architecture
src/training/     RC-DGNN training and ablations
src/baselines/    statistical and neural baselines
src/evaluation/   aligned metrics and error analysis
app/              Streamlit dashboard
artifacts/        checkpoints, predictions, and evaluation exports
scripts/          run_data_pipeline.py
reports/figures/  EDA and result figures
tests/test_data/  contract checks (35 tests)
```

## Git workflow

Work on your own branch, merge `main` into it regularly, and open a pull request to merge into `main`.
Never push unfinished code to `main`. Don't change another person's folders without telling them.
Don't commit data, model weights or `.env`.
