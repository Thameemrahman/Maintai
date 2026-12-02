"""Generate EDA figures + contiguous-block failure table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maintai import config as C  # noqa: E402
from maintai.data import load_raw, validate_schema  # noqa: E402
from maintai.eda import block_failure_table, make_all  # noqa: E402

df = load_raw(); validate_schema(df)
for p in make_all(df):
    print("saved", p.relative_to(C.ROOT))
t = block_failure_table(df)
t.to_csv(C.REPORTS_DIR / "failure_rate_by_udi_block.csv")
print(t.to_string())
