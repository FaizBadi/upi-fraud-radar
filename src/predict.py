"""
predict.py - Score one payment from the command line using the same engine as the dashboard.

    python src/predict.py --list
    python src/predict.py --category 8 --amount 15000 --hour 11 --balance 80000
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from risk_engine import MERCHANT_CATEGORIES, assess, load_models  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Score a single UPI payment")
    ap.add_argument("--list", action="store_true", help="list category numbers")
    ap.add_argument("--category", type=int, default=0, help="category number (see --list)")
    ap.add_argument("--amount", type=float, default=5000)
    ap.add_argument("--hour", type=int, default=12, help="hour of day 0-23")
    ap.add_argument("--balance", type=float, default=None, help="account balance before payment (enables the ML drain check)")
    a = ap.parse_args()
    if a.list:
        for i, c in enumerate(MERCHANT_CATEGORIES):
            print(f"{i}: {c}")
        return
    r = assess(a.amount, MERCHANT_CATEGORIES[a.category], a.hour, a.balance, models=load_models())
    d = r.as_dict()
    d["reasons"] = [x.replace("<b>", "").replace("</b>", "") for x in d["reasons"]]
    print(json.dumps(d, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
