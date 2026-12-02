"""Central project configuration. Single source of truth for column names and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT / "data" / "raw"
DATA_PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RAW_FILENAME = "ai4i2020.csv"
RAW_PATH = DATA_RAW_DIR / RAW_FILENAME
PROVENANCE_PATH = DATA_RAW_DIR / "PROVENANCE.json"

# Official source (UCI ML Repository, dataset id 601, CC BY 4.0, DOI 10.24432/C5HS5C)
OFFICIAL_PAGE = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
OFFICIAL_ZIP_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
# Fallback used ONLY when the official host is unreachable. Provenance records which was used.
FALLBACK_URL = (
    "https://raw.githubusercontent.com/lingchenlijing/"
    "AI4I-2020-Predictive-Maintenance-Dataset/master/data/ai4i2020.csv"
)

# Schema
ID_COLS = ["UDI", "Product ID"]
TARGET = "Machine failure"
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # post-outcome: never model inputs
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXPECTED_COLUMNS = ID_COLS + ["Type"] + NUMERIC_FEATURES + [TARGET] + FAILURE_MODES
EXPECTED_N_ROWS = 10_000

# Experimental protocol
RANDOM_SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# ---------------------------------------------------------------------------
# Phase 2+ configuration
# ---------------------------------------------------------------------------
import os  # noqa: E402

OSF_LIMITS = {"L": 11_000, "M": 12_000, "H": 13_000}  # documented overstrain limits [min*Nm]
ENGINEERED_FEATURES = ["temp_diff_K", "power_W", "strain_minNm", "strain_ratio"]

PROCESSED_SPLIT_PATH = DATA_PROCESSED_DIR / "split_indices.json"
RESULTS_DIR = REPORTS_DIR / "results"
MODEL_PATH = Path(os.environ.get("MAINTAI_MODEL_PATH", MODELS_DIR / "maintai_model.joblib"))
METADATA_PATH = Path(os.environ.get("MAINTAI_METADATA_PATH", MODELS_DIR / "model_metadata.json"))

# Benchmark budgets (kept small: sandbox has 1 CPU; documented in reports)
CV_FOLDS = 5
CV_REPEATS = 3
TUNE_ITER = 15
TUNE_CV_FOLDS = 5
SELECTION_AP_TOLERANCE = 0.01  # val-AP ties within this margin are broken by CV-AP

# Threshold policy (PROJECT-DEFINED ASSUMPTION, not a real industrial cost):
# maximise F-beta on validation data; beta=2 weights recall 4x as much as precision in the
# harmonic-mean sense, reflecting that a missed failure is assumed costlier than a false alarm.
THRESHOLD_BETA = 2.0
# Risk bands are relative to the frozen threshold t (project-defined, NOT an industry standard):
#   Low: p < 0.5*t ; Elevated: 0.5*t <= p < t ; High: p >= t  (High == flagged)
RISK_BAND_FACTOR = 0.5
# Illustrative FN:FP cost ratios for sensitivity tables (NOT real costs).
ILLUSTRATIVE_COST_RATIOS = [1, 5, 10, 20]

# API / predictor input contract. Bounds are generous project-defined sanity limits, not specs.
API_ALIASES = {
    "type": "Type",
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
INPUT_BOUNDS = {  # (exclusive_low, inclusive_high)
    "Air temperature [K]": (200.0, 400.0),
    "Process temperature [K]": (200.0, 450.0),
    "Rotational speed [rpm]": (0.0, 10_000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (-1e-9, 1_000.0),  # 0 allowed
}
MAX_BATCH = 1000
