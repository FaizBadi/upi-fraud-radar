# 🛡️ UPI Fraud Radar

Real-time machine learning & rule-based fraud detection system for UPI-style payments, featuring a FinTech Streamlit dashboard with interactive risk scoring, explainable signals, PDF/JSON audit report downloads, and dataset analytics.

Two models are trained and evaluated on the PaySim dataset: **Random Forest** (deployed champion) and **Decision Tree** (runner-up).

---

## 📸 Dashboard Preview

### Live Transaction Check
![Live Transaction Check Form](assets/dashboard_home.png)

### Real-Time Fraud Verdict, Risk Gauge & PDF Audit Slip
![Fraud Verdict and Audit Slip](assets/fraud_verdict.png)

### Analysis & Trends (24-Hour Circadian Risk, Security Ratio & Channels)
![Analysis and Trends](assets/analytics_trends.png)

### Model Leaderboard & Fraud Syndicate Patterns
![Model Leaderboard and Syndicates](assets/leaderboard_syndicates.png)

---

## ✨ Key Features

- **Live Transaction Check:** Strict client/server form validation across Payer (`UPI number`, `UPI holder name`, `Date of birth`), Payment (`Amount`, `Account balance`, `Category`), and Location & Time (`State / UT`, `6-digit PIN`, `Date`, `Time`), plus one-click quick demo presets (`Safe purchase`, `Job-task scam`, `Night transfer`).
- **Hybrid Risk Engine (`src/risk_engine.py`):** Combines domain context rules (category risk, off-peak midnight window, amount tiers, senior/minor age checks, PIN–state mismatch) with an ML account-drain detector (`Random Forest` & `Decision Tree`).
- **Explainable Verdict & Audit Report:** Displays a live risk gauge (`SAFE` / `SUSPICIOUS` / `CRITICAL`), context vs ML breakdown, individual risk signals, and downloadable **PDF** (via `reportlab`) / JSON audit reports.
- **Analytics & Trends:** Visualizes 24-hour circadian fraud spikes, overall legitimate vs fraud split, log-scale PaySim channel vulnerability, account-siphon impact, and amount-tier distribution.
- **Model Leaderboard & 1930 Emergency Guide:** Compares Random Forest vs Decision Tree on the full held-out test set, documents common UPI fraud syndicates, and provides the **1930** cybercrime emergency response steps.

---

## 🚀 Quick Start

Pre-trained models and reports are already included in `models/` and `reports/` — **no training is required to run the dashboard.**

### One-Click Launch
- **Windows:** Double-click `run_app.bat`
- **macOS / Linux:** `chmod +x run_app.sh && ./run_app.sh`

The first run creates `.venv` and installs `requirements.txt`, then starts the dashboard at **http://localhost:8501**.

### Manual Setup
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py
```

---

## 🧠 How Risk Is Calculated

```text
Context risk (rules)   category base risk × night × amount × age × PIN-state mismatch
ML risk (RF + DT)      account-drain check from the real balance entered in the form
Final risk             1 - (1 - context) × (1 - weight × ML)
                       < 30 SAFE  |  30–69.9 SUSPICIOUS  |  >= 70 CRITICAL
```

| Form Section | Fields | Used For |
|---|---|---|
| **1 · Payer** | `UPI number`, `Holder name`, `Date of birth` | Indian mobile validation (`6–9` prefix), audit slip, and age risk (`60+` on risky categories / `< 18`) |
| **2 · Payment** | `Transaction amount`, `Account balance`, `Category` | Context tier risk & ML account-drain check (`balance after payment`, `% spent`) |
| **3 · Location & Time** | `State / UT`, `PIN code`, `Date`, `Time` | State–PIN prefix mismatch check, midnight window (`0–7 hrs`), and future-date validation |

---

## 📊 Model Metrics

Evaluated on the full held-out PaySim test set (**1,272,524** transactions containing **1,643** frauds = natural `0.13%` rate; details in `reports/metrics.json`):

| Model | Precision | Recall | F1 Score | PR-AUC |
|---|---|---|---|---|
| **Random Forest** *(deployed)* | **88.31%** | **99.76%** | **93.68%** | **0.9986** |
| Decision Tree | 80.42% | 99.76% | 89.05% | 0.9348 |

---

## 📁 Project Structure

```text
upi-fraud-radar/
├── .streamlit/config.toml              # Light theme & server configuration
├── app/app.py                          # Streamlit dashboard UI & validation
├── assets/                             # README preview screenshots
├── data/
│   ├── processed/processed_features.csv # 300k fraud-enriched sample for dashboard charts
│   └── raw/.gitkeep                    # Place Kaggle PaySim CSV here to retrain
├── models/                             # Pre-trained Random Forest, Decision Tree, scaler & features
├── reports/                            # metrics.json, model_comparison.csv, feature_importance.csv
├── src/
│   ├── config.py                       # Paths & constants
│   ├── data_loader.py                  # PaySim / demo dataset loader
│   ├── preprocess.py                   # Cleaning, 8 engineered features, split, scaling & SMOTE
│   ├── train.py                        # Decision Tree & Random Forest training
│   ├── evaluate.py                     # Held-out evaluation, model selection & bootstrap CI
│   ├── predict.py                      # CLI scoring helper
│   └── risk_engine.py                  # Hybrid rule + ML scoring engine
├── tests/test_risk_engine.py           # Risk engine sanity tests
├── requirements.txt
├── run_all.py                          # Full training & evaluation pipeline
├── run_app.bat                         # Windows launcher
└── run_app.sh                          # macOS / Linux launcher
```

---

## 🧪 Tests & Retraining (Optional)

```bash
# Run risk engine sanity tests
python tests/test_risk_engine.py

# Score sample transactions via CLI
python src/predict.py --list

# Retrain on real PaySim CSV (place PS_20174392719_1491204439457_log.csv in data/raw/)
python run_all.py

# Or train on synthetic demo data (requires --force to overwrite included models)
python run_all.py --demo --force
```

---

## ⚠️ Notes & Limitations

- PaySim is **simulated** mobile-money data rather than real NPCI/UPI logs; category base risks encode domain knowledge for common Indian UPI scam patterns.
- The ML account-drain check applies to transfer-like categories (not merchant payments) and scales down below ₹10,000.
- Dashboard analytics charts read the fraud-enriched 300,000-row analysis sample (`data/processed/processed_features.csv`), so chart percentages are higher than the real-world `0.13%` test rate.
- **Disclaimer:** Demo/educational project — not financial advice. For real cyber fraud in India, call **1930** or report at [cybercrime.gov.in](https://cybercrime.gov.in).
