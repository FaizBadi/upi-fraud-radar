"""
config.py - Central configuration for UPI Fraud Radar.
All paths and constants live here; no hard-coded paths elsewhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ── Data paths ────────────────────────────────────────────────────────────────
DATA_RAW_DIR       = ROOT / "data" / "raw"
DATA_PROCESSED_DIR = ROOT / "data" / "processed"
RAW_CSV            = DATA_RAW_DIR / "PS_20174392719_1491204439457_log.csv"   # optional (Kaggle PaySim)
DEMO_CSV           = DATA_RAW_DIR / "demo_paysim.csv"
PROCESSED_CSV      = DATA_PROCESSED_DIR / "processed_features.csv"            # used by dashboard charts
DEMO_FLAG_FILE     = DATA_PROCESSED_DIR / "is_demo.flag"

# ── Model / report paths ──────────────────────────────────────────────────────
MODELS_DIR         = ROOT / "models"
REPORTS_DIR        = ROOT / "reports"

DECISION_TREE_PKL  = MODELS_DIR / "decision_tree.pkl"
RANDOM_FOREST_PKL  = MODELS_DIR / "random_forest.pkl"
BEST_MODEL_PKL     = MODELS_DIR / "best_model.pkl"
SCALER_PKL         = MODELS_DIR / "scaler.pkl"
FEATURE_LIST_PKL   = MODELS_DIR / "feature_list.pkl"

METRICS_JSON       = REPORTS_DIR / "metrics.json"
MODEL_COMP_CSV     = REPORTS_DIR / "model_comparison.csv"
FEATURE_IMP_CSV    = REPORTS_DIR / "feature_importance.csv"

# ── Split / sample sizes ──────────────────────────────────────────────────────
TEST_SIZE          = 0.20          # stratified 80/20 split
RANDOM_STATE       = 42
MAX_LEGIT_TRAIN    = 300_000       # legitimate rows kept in the training sample
MAX_LEGIT_TEST     = 100_000       # (kept for reference; evaluation uses the FULL natural test set)
CV_FOLDS           = 5
BOOTSTRAP_N        = 1_000

# ── Demo generation parameters (python run_all.py --demo) ─────────────────────
DEMO_ROWS          = 300_000
DEMO_FRAUD_RATE    = 0.005
DEMO_FRAUD_TYPES   = ["TRANSFER", "CASH_OUT"]
DEMO_LEGIT_TYPES   = ["PAYMENT", "DEBIT", "TRANSFER", "CASH_OUT", "CASH_IN"]

# ── PaySim transaction types ──────────────────────────────────────────────────
TRANSACTION_TYPES  = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

for _d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, REPORTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
