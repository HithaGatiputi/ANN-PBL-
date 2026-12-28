# RC-DGNN training and evaluation handoff

Run the suite from the repository root with the existing environment and
processed dataset. The runner trains the full model first and shares the
chronological loaders across experiments.

```powershell
.venv/Scripts/python.exe -m src.training.train_rc_dgnn
```

Pass `--variant` with one of these values for an individual run.

| Variant | Configuration |
|---|---|
| `rc_dgnn` | Full model |
| `without_reaction_conditioning` | Disable the reaction branch in both nodes and edges |
| `static_graph` | Learn one adjacency shared by all samples and time steps |
| `without_event_embeddings` | Remove the 32 FinBERT PCA dimensions and retain sentiment, category, and surprise |
| `reaction_node_features_only` | Keep reaction features in node inputs and exclude them from the edge generator |

## Checkpoint and inference

```python
import torch
from src.models import RCDGNN, RCDGNNConfig

checkpoint = torch.load(
    "artifacts/rc_dgnn/best_model.pt", map_location="cpu", weights_only=True
)
model = RCDGNN(RCDGNNConfig(**checkpoint["model_config"]))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# batch is a CPU batch from the existing dataset loader.
with torch.inference_mode():
    logits, adjacency = model(batch, return_graph=True)
    p_up = logits.sigmoid()
    p_down = 1 - p_up
    y_pred = (p_up >= 0.5).long()
```

Request graph weights with `return_graph=True` only when needed.
`adjacency[b, t, receiver, sender]` is the edge prior before the GAT's
per-head attention. Asset order is Gold, USD, Bonds, Equities, Oil.
The static variant returns the shared adjacency in the same shape.

## Files for evaluation

The full model uses `artifacts/rc_dgnn/`. An ablation uses
`artifacts/rc_dgnn/ablations/<variant>/`. Each run stores its checkpoint,
configuration, epoch history, validation metrics, test metrics, and test
predictions. Checkpoints are selected by validation macro F1 at 0.5.
An exact tie keeps the earlier epoch. The test loader is traversed once per run
after reloading the selected checkpoint.

Read `test_predictions.csv` directly for evaluation. Its columns are
`sample_id, y_true, y_prob, y_pred, model_name`. Join on `sample_id` if
cutoff timestamps or event metadata are needed. The probability is for Gold UP.
Precision and recall use UP as the positive class. Macro F1 weights both
classes equally. Confusion matrices use DOWN then UP on both axes, with true
labels as rows and predictions as columns.

`artifacts/rc_dgnn/ablation_results.csv` compares runs using their saved
validation and test metrics. The full model's loss and F1 histories and the
ablation comparison are plotted in `reports/figures/rc_dgnn/`.

`artifacts/rc_dgnn/graph_weights/` contains an NPZ archive of full adjacency
sequences, a CSV of sample and event IDs, and three figures. Events were
selected from chronological test metadata across distinct categories where
available. Bar 23 closes at anchor grid time and bar 35 closes 60 minutes
later. The figures show model edge priors and are descriptive. Changes across
bars can reflect market inputs and event context as well as reaction features.
