"""Reproducible stratified 70/15/15 split (+ chronological sensitivity split). Indices saved to disk."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def make_splits(df: pd.DataFrame, seed: int = C.RANDOM_SEED) -> dict[str, np.ndarray]:
    """Return {'train','validation','test'} -> positional row indices. Stratified on the target."""
    idx = np.arange(len(df))
    y = df[C.TARGET].to_numpy()
    f = C.SPLIT_FRACTIONS
    tr, rest = train_test_split(idx, test_size=1 - f["train"], stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=f["test"] / (f["validation"] + f["test"]),
                              stratify=y[rest], random_state=seed)
    return {"train": np.sort(tr), "validation": np.sort(va), "test": np.sort(te)}


def chronological_split(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Contiguous blocks in UDI order (sensitivity analysis only; NOT used for any decision)."""
    order = np.argsort(df["UDI"].to_numpy(), kind="stable")
    n = len(df); a = int(round(C.SPLIT_FRACTIONS["train"] * n)); b = a + int(round(C.SPLIT_FRACTIONS["validation"] * n))
    return {"train": order[:a], "validation": order[a:b], "test": order[b:]}


def save_splits(df: pd.DataFrame, splits: dict, seed: int = C.RANDOM_SEED) -> dict:
    y = df[C.TARGET].to_numpy()
    info = {
        "seed": seed, "fractions": C.SPLIT_FRACTIONS, "stratified_on": C.TARGET,
        "indices_are": "UDI values (stable ids), not positions",
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "positives": {k: int(y[v].sum()) for k, v in splits.items()},
        "prevalence_pct": {k: round(100 * float(y[v].mean()), 3) for k, v in splits.items()},
        "udi": {k: df["UDI"].to_numpy()[v].tolist() for k, v in splits.items()},
    }
    C.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.PROCESSED_SPLIT_PATH.write_text(json.dumps(info))
    return info


def load_splits(df: pd.DataFrame) -> dict[str, np.ndarray]:
    info = json.loads(C.PROCESSED_SPLIT_PATH.read_text())
    pos = {u: i for i, u in enumerate(df["UDI"].to_numpy())}
    return {k: np.array([pos[u] for u in v]) for k, v in info["udi"].items()}


def get_xy(df: pd.DataFrame, idx=None):
    d = df if idx is None else df.iloc[idx]
    return d[C.FEATURES].reset_index(drop=True), d[C.TARGET].to_numpy()
