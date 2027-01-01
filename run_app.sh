#!/usr/bin/env bash
# ---- UPI Fraud Radar: one-click launcher (macOS / Linux) ----
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python -c "import streamlit" 2>/dev/null || { echo "Installing requirements (first run only) ..."; pip install --upgrade pip; pip install -r requirements.txt; }
echo "Starting dashboard at http://localhost:8501"
streamlit run app/app.py
