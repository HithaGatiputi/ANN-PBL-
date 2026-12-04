"""FinBERT sentiment + embeddings for every event text.

Model  : ProsusAI/finbert (BERT-base, 768-d hidden).
Embed  : mean of the last hidden layer over real tokens (attention-masked) -> 768-d.
Sent.  : softmax of the classification head, reordered to (positive, neutral, negative).
Nothing here is fitted on data, so it runs on all events at once without leakage
(PCA, which IS fitted, happens later on the training split only).

Outputs: data/processed/event_embeddings.npy  float32 [n_events, 768], row i = events.parquet row i
         data/processed/events.parquet          event table + sentiment columns
Usage:   python -m src.nlp.finbert
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
from src.config import CFG  # noqa: E402
SRC = ROOT / "data" / "interim" / "events_clean.parquet"
PROC = ROOT / "data" / "processed"
SENT_ORDER = ["positive", "neutral", "negative"]


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def encode(texts, batch_size=64):
    name = CFG["nlp"]["model"]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(device())
    label_idx = [model.config.label2id.get(k, {v.lower(): i for i, v in model.config.id2label.items()}[k]) for k in SENT_ORDER]
    embs, sents = [], []
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i: i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device())
        out = model(**b, output_hidden_states=True)
        h = out.hidden_states[-1]
        m = b["attention_mask"].unsqueeze(-1).float()
        embs.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
        sents.append(torch.softmax(out.logits.float(), -1)[:, label_idx].cpu().numpy())
    return np.vstack(embs).astype(np.float32), np.vstack(sents).astype(np.float32)


def build():
    torch.manual_seed(CFG["seed"])
    ev = pd.read_parquet(SRC)
    emb, sent = encode(ev.text.tolist())
    assert emb.shape == (len(ev), 768) and np.isfinite(emb).all()
    assert np.allclose(sent.sum(1), 1, atol=1e-4)
    for i, k in enumerate(SENT_ORDER):
        ev[f"sent_{k}"] = sent[:, i]
    ev["emb_row"] = np.arange(len(ev))
    PROC.mkdir(parents=True, exist_ok=True)
    np.save(PROC / "event_embeddings.npy", emb)
    ev.to_parquet(PROC / "events.parquet", index=False)
    print(f"FinBERT on {device()}: {emb.shape}; mean sentiment "
          + ", ".join(f"{k}={ev[f'sent_{k}'].mean():.3f}" for k in SENT_ORDER))


if __name__ == "__main__":
    build()
