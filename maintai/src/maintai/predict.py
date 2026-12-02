"""Prediction module: strict input validation + single/batch prediction through ONE code path.

Never retrains. Loads a project-produced artifact (trusted file; joblib executes code on load).
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import config as C
from .artifacts import load_artifact
from .evaluate import get_scores

FORBIDDEN = [C.TARGET] + C.FAILURE_MODES  # post-outcome fields: must never be accepted as inputs
ALIAS_TO_CANON = {**C.API_ALIASES, **{c: c for c in C.FEATURES}}


class InputValidationError(ValueError):
    """Raised with a human-readable list of every problem found."""


class Predictor:
    def __init__(self, pipeline, metadata: dict):
        self.pipeline = pipeline
        self.meta = metadata
        self.threshold = float(metadata["threshold"])
        self.band_factor = float(metadata.get("risk_band_factor", C.RISK_BAND_FACTOR))
        self.ranges = metadata.get("feature_ranges_train", {})

    @classmethod
    def load(cls, model_path=None, metadata_path=None) -> "Predictor":
        pipe, meta = load_artifact(model_path, metadata_path)
        return cls(pipe, meta)

    # ------------------------------------------------------------------ validation
    def validate(self, data: Any, ignore_id_columns: bool = False) -> pd.DataFrame:
        """Accept a dict, list of dicts, or DataFrame (canonical or API-alias names). Return ordered frame."""
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            df = pd.DataFrame(list(data))
        errs: list[str] = []
        if df.empty:
            raise InputValidationError("no input rows supplied")
        if len(df) > C.MAX_BATCH:
            raise InputValidationError(f"batch too large: {len(df)} > {C.MAX_BATCH}")

        leak = [c for c in df.columns if c in FORBIDDEN]
        if leak:
            errs.append(f"fields {leak} are outcome labels and are not accepted as model inputs")
        if ignore_id_columns:
            df = df.drop(columns=[c for c in C.ID_COLS if c in df.columns])
        canon = {}
        for c in df.columns:
            if c in leak:
                continue
            if c in ALIAS_TO_CANON:
                canon[c] = ALIAS_TO_CANON[c]
            else:
                errs.append(f"unexpected field '{c}'")
        df = df.rename(columns=canon)
        dup = [c for c in df.columns if list(df.columns).count(c) > 1]
        if dup:
            errs.append(f"duplicate fields after name normalisation: {sorted(set(dup))}")
        missing = [c for c in C.FEATURES if c not in df.columns]
        if missing:
            errs.append(f"missing required fields: {missing}")
        if errs:
            raise InputValidationError("; ".join(errs))

        df = df[C.FEATURES].copy()
        df["Type"] = df["Type"].astype(str).str.strip().str.upper()
        bad_t = sorted(set(df["Type"]) - {"L", "M", "H"})
        if bad_t:
            errs.append(f"Type must be one of L, M, H; got {bad_t}")
        for c in C.NUMERIC_FEATURES:
            col = pd.to_numeric(df[c], errors="coerce")
            bad = col.isna() | ~np.isfinite(col.astype(float))
            if bad.any():
                errs.append(f"{c}: non-numeric or non-finite at rows {list(df.index[bad])}")
                continue
            lo, hi = C.INPUT_BOUNDS[c]
            oob = (col <= lo) | (col > hi)
            if oob.any():
                errs.append(f"{c}: outside sanity bounds ({lo}, {hi}] at rows {list(df.index[oob])}")
            df[c] = col.astype(float)
        if errs:
            raise InputValidationError("; ".join(errs))
        return df.reset_index(drop=True)

    def _band(self, p: float) -> str:
        if p >= self.threshold:
            return "High"
        return "Elevated" if p >= self.band_factor * self.threshold else "Low"

    def _warnings(self, row: pd.Series) -> list[str]:
        w = []
        for c, (lo, hi) in self.ranges.items():
            if row[c] < lo or row[c] > hi:
                w.append(f"{c}={row[c]:g} outside training range [{lo:g}, {hi:g}]; prediction is an extrapolation")
        return w

    # ------------------------------------------------------------------ prediction
    def predict_frame(self, data: Any, ignore_id_columns: bool = False) -> pd.DataFrame:
        X = self.validate(data, ignore_id_columns)
        p = get_scores(self.pipeline, X)
        out = X.copy()
        out["failure_probability"] = p
        out["predicted_failure"] = p >= self.threshold
        out["threshold"] = self.threshold
        out["risk_band"] = [self._band(v) for v in p]
        out["warnings"] = [self._warnings(r) for _, r in X.iterrows()]
        return out

    def predict_one(self, record: dict) -> dict:
        r = self.predict_frame(record).iloc[0]
        return {"failure_probability": float(r.failure_probability), "predicted_failure": bool(r.predicted_failure),
                "threshold": float(r.threshold), "risk_band": r.risk_band, "warnings": list(r.warnings)}

    def predict_records(self, records: Iterable[dict]) -> list[dict]:
        df = self.predict_frame(list(records))
        return [{"failure_probability": float(r.failure_probability), "predicted_failure": bool(r.predicted_failure),
                 "threshold": float(r.threshold), "risk_band": r.risk_band, "warnings": list(r.warnings)} for _, r in df.iterrows()]

    def info(self) -> dict:
        m = self.meta
        return {k: m.get(k) for k in ("model_name", "model_version", "trained_utc", "features_in_order", "excluded_from_inputs",
                                       "target_definition", "threshold", "threshold_policy", "risk_bands", "feature_set",
                                       "dataset", "validation_metrics", "test_metrics", "calibration_validation", "score_semantics", "package_versions")}
