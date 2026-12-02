"""Save/load the serialized pipeline and its metadata (feature schema, threshold, provenance, versions)."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config as C


def package_versions() -> dict:
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}


def feature_ranges(X: pd.DataFrame) -> dict:
    return {c: [float(X[c].min()), float(X[c].max())] for c in C.NUMERIC_FEATURES}


def save_artifact(pipeline, metadata: dict, model_path=None, metadata_path=None) -> None:
    model_path = model_path or C.MODEL_PATH
    metadata_path = metadata_path or C.METADATA_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_in_order": C.FEATURES,
        "excluded_from_inputs": C.ID_COLS + [C.TARGET] + C.FAILURE_MODES,
        "target_definition": f"{C.TARGET} == 1 (dataset's binary failure label; NOT a time-to-failure / RUL forecast)",
        "package_versions": package_versions(),
        **metadata,
    }
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(meta, indent=2, default=float))


def load_artifact(model_path=None, metadata_path=None):
    """Load a project-produced artifact. NOTE: joblib/pickle executes code on load -> trusted files only."""
    model_path = model_path or C.MODEL_PATH
    metadata_path = metadata_path or C.METADATA_PATH
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"model artifact missing ({model_path}); run `python scripts/train.py` first")
    return joblib.load(model_path), json.loads(metadata_path.read_text())
