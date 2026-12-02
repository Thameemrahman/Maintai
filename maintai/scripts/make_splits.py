"""Create and persist the stratified 70/15/15 split."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maintai.data import load_raw, validate_schema  # noqa: E402
from maintai.split import make_splits, save_splits  # noqa: E402

df = load_raw(); validate_schema(df)
info = save_splits(df, make_splits(df))
print(json.dumps({k: info[k] for k in ("seed", "sizes", "positives", "prevalence_pct")}, indent=2))
