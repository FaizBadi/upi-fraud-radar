"""
run_all.py - Training pipeline for UPI Fraud Radar (Decision Tree + Random Forest).

    python run_all.py --demo     # synthetic data, no download needed (a few minutes)
    python run_all.py            # real PaySim CSV in data/raw/ (about 15-25 minutes)

Not needed to run the dashboard: trained models and reports are already included.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DEMO_FLAG_FILE, MODELS_DIR, PROCESSED_CSV, RANDOM_FOREST_PKL    # noqa: E402
from data_loader import load_data                                                # noqa: E402
from evaluate import run_evaluation                                              # noqa: E402
from preprocess import clean, engineer_features, save_processed, split_and_scale  # noqa: E402
from train import train_all                                                      # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(Path(__file__).parent / "pipeline.log", mode="w", encoding="utf-8")])
log = logging.getLogger("run_all")


def banner(msg):
    log.info("=" * 60)
    log.info("  %s", msg)
    log.info("=" * 60)


def main():
    ap = argparse.ArgumentParser(description="UPI Fraud Radar - training pipeline")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data instead of the real PaySim CSV")
    ap.add_argument("--force", action="store_true", help="allow --demo to overwrite the included real-data models")
    args = ap.parse_args()
    if args.demo and RANDOM_FOREST_PKL.exists() and not args.force:
        print("The included models were trained on the real PaySim data.\n"
              "--demo would REPLACE them with models trained on synthetic data.\n"
              "Add --force if you really want that (the dashboard graphs are never touched).")
        return
    t0 = time.time()

    if args.demo:
        DEMO_FLAG_FILE.write_text("demo")
    elif DEMO_FLAG_FILE.exists():
        DEMO_FLAG_FILE.unlink()

    banner("STEP 1/6  Load data" + ("  [DEMO]" if args.demo else ""))
    df = load_data(demo=args.demo)
    banner("STEP 2/6  Clean")
    df = clean(df)
    banner("STEP 3/6  Feature engineering")
    df = engineer_features(df)
    if args.demo and PROCESSED_CSV.exists():
        log.info("Dashboard chart data already present - left untouched.")
    else:
        save_processed(df)
    banner("STEP 4/6  Split, scale, SMOTE")
    data = split_and_scale(df)
    del df
    banner("STEP 5/6  Train Decision Tree + Random Forest")
    models = train_all(data)
    banner("STEP 6/6  Evaluate and select the deployed model")
    run_evaluation(models, data)
    banner(f"DONE in {(time.time() - t0) / 60:.1f} min  -  start the dashboard:  streamlit run app/app.py")


if __name__ == "__main__":
    main()
