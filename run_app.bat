@echo off
REM ---- UPI Fraud Radar: one-click launcher (Windows) ----
cd /d "%~dp0"
if not exist .venv (
    echo Creating virtual environment ...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
python -c "import streamlit" 2>nul || (
    echo Installing requirements ^(first run only^) ...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
)
echo Starting dashboard at http://localhost:8501
streamlit run app\app.py
pause
