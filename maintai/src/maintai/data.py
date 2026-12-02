"""Raw data loading and strict schema validation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


class SchemaError(ValueError):
    """Raised when the dataset does not match the documented AI4I schema."""


def load_raw(path: Path | str = C.RAW_PATH) -> pd.DataFrame:
    """Read the raw CSV. `utf-8-sig` transparently strips the BOM present in the file.

    The file on disk is never modified (raw data is immutable).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_schema(df: pd.DataFrame, expected_rows: int | None = C.EXPECTED_N_ROWS) -> None:
    """Fail loudly on missing/unexpected columns, wrong row count, or invalid target/flag encodings."""
    problems: list[str] = []
    cols = list(df.columns)
    missing = [c for c in C.EXPECTED_COLUMNS if c not in cols]
    extra = [c for c in cols if c not in C.EXPECTED_COLUMNS]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(df)}")
    if not problems:
        for col in [C.TARGET] + C.FAILURE_MODES:
            bad = set(df[col].unique()) - {0, 1}
            if bad:
                problems.append(f"{col} has non-binary values: {sorted(bad)}")
        bad_types = set(df["Type"].unique()) - {"L", "M", "H"}
        if bad_types:
            problems.append(f"Type has unexpected levels: {sorted(bad_types)}")
        for col in C.NUMERIC_FEATURES:
            if not pd.api.types.is_numeric_dtype(df[col]):
                problems.append(f"{col} is not numeric (dtype={df[col].dtype})")
    if problems:
        raise SchemaError("; ".join(problems))
