"""Run the data audit and write reports/data_audit.{json,md}."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maintai import config as C  # noqa: E402
from maintai.audit import audit_dataset, render_markdown, save_audit  # noqa: E402
from maintai.data import load_raw, validate_schema  # noqa: E402

df = load_raw()
validate_schema(df)
res = audit_dataset(df)
prov = json.loads(C.PROVENANCE_PATH.read_text()) if C.PROVENANCE_PATH.exists() else None
md = render_markdown(res, prov)
save_audit(res, md)
print(md)
