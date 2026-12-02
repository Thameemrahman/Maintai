"""CLI prediction. Examples (PowerShell):
  python scripts/predict.py --type M --air 300.1 --process 310.2 --rpm 1500 --torque 40 --wear 100
  python scripts/predict.py --csv new_machines.csv --out predictions.csv
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from maintai.predict import InputValidationError, Predictor

ap = argparse.ArgumentParser()
ap.add_argument("--type"); ap.add_argument("--air", type=float); ap.add_argument("--process", type=float)
ap.add_argument("--rpm", type=float); ap.add_argument("--torque", type=float); ap.add_argument("--wear", type=float)
ap.add_argument("--csv", type=Path); ap.add_argument("--out", type=Path)
a = ap.parse_args()
try:
    p = Predictor.load()
    if a.csv:
        out = p.predict_frame(pd.read_csv(a.csv, encoding="utf-8-sig"), ignore_id_columns=True)
        (out.to_csv(a.out, index=False) if a.out else print(out.to_string(index=False)))
    else:
        rec = {"Type": a.type, "Air temperature [K]": a.air, "Process temperature [K]": a.process,
               "Rotational speed [rpm]": a.rpm, "Torque [Nm]": a.torque, "Tool wear [min]": a.wear}
        print(json.dumps(p.predict_one(rec), indent=2))
except (InputValidationError, FileNotFoundError) as e:
    sys.exit(f"error: {e}")
