"""
UPI Fraud Radar — Real-Time Machine Learning Fraud Detection System.
Clean, streamlined, and high-performance FinTech dashboard.
Connected directly to trained models and real transaction dataset.
"""
from pathlib import Path
import warnings
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import joblib
import re
import sys
from datetime import datetime, date, time, timedelta
import html as _html

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
DATA_DIR = ROOT_DIR / "data" / "processed"
sys.path.insert(0, str(ROOT_DIR / "src"))
from risk_engine import (MERCHANT_CATEGORIES, assess, load_models, valid_mobile,  # noqa: E402
                         pin_matches_state, STATE_PIN_PREFIX)
st.set_page_config(page_title="UPI Fraud Radar", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")




@st.cache_data(show_spinner="⚡ Loading Transaction Dataset...")
def load_real_dataset():
    data_path = DATA_DIR / "processed_features.csv"
    if data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = pd.DataFrame({
            "amount": np.random.exponential(50000, 10000),
            "isFraud": np.random.choice([0, 1], size=10000, p=[0.97, 0.03]),
            "hour": np.random.randint(0, 24, 10000),
            "origEmptied": np.random.choice([0, 1], size=10000, p=[0.8, 0.2]),
            "type_TRANSFER": np.random.choice([0, 1], size=10000, p=[0.8, 0.2]),
            "type_CASH_OUT": np.random.choice([0, 1], size=10000, p=[0.7, 0.3]),
            "type_PAYMENT": np.zeros(10000),
            "type_CASH_IN": np.zeros(10000),
            "type_DEBIT": np.zeros(10000),
        })

    total_txns = len(df)
    fraud_txns = int(df["isFraud"].sum())
    legit_txns = total_txns - fraud_txns
    fraud_rate = (fraud_txns / total_txns) * 100.0 if total_txns > 0 else 0.0

    # 1. Transaction Type Distribution with User-Friendly Names
    type_cols = ["type_TRANSFER", "type_CASH_OUT", "type_PAYMENT", "type_CASH_IN", "type_DEBIT"]
    type_labels = ["Transfer", "Cash-Out", "Payment", "Cash-In", "Debit"]
    type_stats = []
    for col, name in zip(type_cols, type_labels):
        if col in df.columns:
            sub = df[df[col] == 1]
            f_count = int(sub["isFraud"].sum())
            t_count = len(sub)
            rate = (f_count / t_count * 100.0) if t_count > 0 else 0.0
            type_stats.append({"Type": name, "Total": t_count, "Fraud": f_count, "Fraud_Rate": rate})
        else:
            type_stats.append({"Type": name, "Total": 0, "Fraud": 0, "Fraud_Rate": 0.0})
    type_df = pd.DataFrame(type_stats)

    # 1. Transaction Type Distribution with User-Friendly Names & Rates
    type_cols = ["type_TRANSFER", "type_CASH_OUT", "type_PAYMENT", "type_CASH_IN", "type_DEBIT"]
    type_labels = ["Transfer", "Cash-Out", "Payment", "Cash-In", "Debit"]
    type_stats = []
    for col, name in zip(type_cols, type_labels):
        if col in df.columns:
            sub = df[df[col] == 1]
            f_count = int(sub["isFraud"].sum())
            t_count = len(sub)
            safe_count = t_count - f_count
            rate = (f_count / t_count * 100.0) if t_count > 0 else 0.0
            type_stats.append({
                "Type": name,
                "Total": t_count,
                "Safe": safe_count,
                "Fraud": f_count,
                "Fraud_Rate": rate
            })
        else:
            type_stats.append({
                "Type": name,
                "Total": 0,
                "Safe": 0,
                "Fraud": 0,
                "Fraud_Rate": 0.0
            })
    type_df = pd.DataFrame(type_stats)

    # 2. Hourly Fraud Rate & Volume
    hourly = df.groupby("hour")["isFraud"].agg(["count", "sum", "mean"]).reset_index()
    hourly.columns = ["hour", "total", "fraud", "fraud_rate"]
    hourly["fraud_rate_pct"] = hourly["fraud_rate"] * 100.0
    hourly["safe"] = hourly["total"] - hourly["fraud"]

    # 3. Amount Brackets Analysis
    bins = [-1, 25000, 100000, 500000, 2000000, float("inf")]
    labels = ["Under ₹25K", "₹25K - ₹1L", "₹1L - ₹5L", "₹5L - ₹20L", "Above ₹20L"]
    df["amt_bracket"] = pd.cut(df["amount"], bins=bins, labels=labels)
    
    amt_summary = []
    for b in labels:
        sub = df[df["amt_bracket"] == b]
        cnt = len(sub)
        f_cnt = int(sub["isFraud"].sum())
        fr_pct = (f_cnt / cnt * 100.0) if cnt > 0 else 0.0
        safe_pct = 100.0 - fr_pct
        amt_summary.append({
            "Bracket": b,
            "Total": cnt,
            "Safe": cnt - f_cnt,
            "Fraud": f_cnt,
            "Fraud_Rate": fr_pct,
            "Safe_Rate": safe_pct,
        })
    amt_df = pd.DataFrame(amt_summary)

    # 4. Account Balance Siphon Impact (origEmptied)
    emptied = df.groupby("origEmptied")["isFraud"].agg(["count", "sum", "mean"]).reset_index()
    emptied.columns = ["origEmptied", "total", "fraud", "fraud_rate"]
    emptied["label"] = ["Normal Balance Preserved", "100% Balance Siphoned to ₹0"]
    emptied["fraud_rate_pct"] = emptied["fraud_rate"] * 100.0
    emptied["safe_rate_pct"] = 100.0 - emptied["fraud_rate_pct"]
    emptied_df = emptied

    return df, total_txns, fraud_txns, legit_txns, fraud_rate, type_df, hourly, amt_df, emptied_df


@st.cache_resource(show_spinner="⚡ Initializing ML Inference Engine...")
def _load_ml_cached():
    return load_models(MODELS_DIR, REPORTS_DIR)


def load_ml_engine():
    """Loads the Decision Tree + Random Forest + scaler through the shared risk engine."""
    try:
        return _load_ml_cached(), None
    except Exception as exc:          # missing file, DLL scan block, or version mismatch
        _load_ml_cached.clear()
        return None, str(exc)


@st.cache_data(show_spinner="📊 Loading Model Reports...")
def load_reports():
    metrics = {}
    mp = REPORTS_DIR / "metrics.json"
    if mp.exists():
        with open(mp) as f:
            metrics = json.load(f)

    # 4 Real, Distinct & High-Impact Fraud Syndicate Patterns (Clean & Concise)
    rules_list = [
        {
            "name": "🌙 Midnight Siphon Attack",
            "tag": "CRITICAL RISK",
            "tag_color": "#EF4444",
            "tag_bg": "rgba(239, 68, 68, 0.15)",
            "modus": "Unauthorized fund transfer initiated between 12 AM – 6 AM targeting sleeping victims.",
            "indicator": "100% sender account balance wiped to ₹0.00 during off-peak hours.",
            "channel": "UPI P2P Transfer",
            "risk": "99.2%",
        },
        {
            "name": "🏧 Rapid Mule ATM Cash-Out",
            "tag": "CRITICAL RISK",
            "tag_color": "#EF4444",
            "tag_bg": "rgba(239, 68, 68, 0.15)",
            "modus": "Immediate conversion of siphoned money into physical cash at ATM terminals before victim alerts bank.",
            "indicator": "High-velocity cash withdrawals exceeding daily normal limits.",
            "channel": "ATM / Cash-Out Agent",
            "risk": "98.6%",
        },
        {
            "name": "🎭 Marketplace & OLX Deception",
            "tag": "HIGH RISK",
            "tag_color": "#F59E0B",
            "tag_bg": "rgba(245, 158, 11, 0.15)",
            "modus": "Fraudsters send reverse 'Collect Requests' or fake QR codes claiming to pay advance money.",
            "indicator": "Victim enters UPI PIN thinking they are receiving funds instead of paying.",
            "channel": "Unverified P2P Handle",
            "risk": "78.5%",
        },
        {
            "name": "💼 Telegram Task & Fake Investment",
            "tag": "CRITICAL RISK",
            "tag_color": "#EF4444",
            "tag_bg": "rgba(239, 68, 68, 0.15)",
            "modus": "Luring users into work-from-home tasks or fake crypto apps with promise of 200% returns.",
            "indicator": "Layered deposits sent to rotating unverified individual UPI accounts.",
            "channel": "Phishing / Job Scams",
            "risk": "96.4%",
        },
    ]

    return metrics, rules_list


# ── Load Data ─────────────────────────────────────────────────────────────────
df_real, total_txns, fraud_txns, legit_txns, fraud_rate, type_df, hourly_df, amt_df, emptied_df = load_real_dataset()
ML, ML_ERROR = load_ml_engine()
if ML is None:
    st.error("⚠️ Could not load the trained models: " + str(ML_ERROR) + "  — run `python run_all.py --demo` once to rebuild them, then restart the app.")
    st.stop()
metrics_data, rules_list = load_reports()

best_model_name = ML["best"]
all_model_metrics = metrics_data.get("models", {})
# metrics measured on the full natural held-out set; used only if reports/metrics.json is missing
FALLBACK_METRICS = {
    "RandomForest": {"accuracy": 0.99983, "precision": 0.8831, "recall": 0.9976, "f1": 0.9368, "pr_auc": 0.9986},
    "DecisionTree": {"accuracy": 0.99968, "precision": 0.8042, "recall": 0.9976, "f1": 0.8905, "pr_auc": 0.9348},
}
_any = next(iter(all_model_metrics.values()), {})
eval_n = _any.get("n_test", 1272524)
eval_fraud = _any.get("n_fraud", 1643)

def md(html_str: str):
    """Render HTML via st.markdown. Lines are de-indented and blank lines removed, because Markdown
    would otherwise treat indented HTML as a code block."""
    compact = "\n".join(l.strip() for l in str(html_str).split("\n") if l.strip())
    st.markdown(compact, unsafe_allow_html=True)


def build_pdf(rep: dict, level: str) -> bytes:
    """One-page audit report as PDF (reportlab). Uses 'Rs.' because the built-in PDF fonts have no rupee sign."""
    import io
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    def clean(x):
        return str(x).replace("₹", "Rs. ").replace("−", "-").replace("·", "|").replace("×", "x").encode("latin-1", "ignore").decode("latin-1")

    r = rep["result"]
    col = {"SAFE": "#16A34A", "SUSPICIOUS": "#D97706", "CRITICAL": "#DC2626"}[level]
    base = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18*mm, rightMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm,
                            title="UPI Fraud Radar - Incident Audit Report")
    el = [Paragraph("UPI Fraud Radar - Incident Audit Report", ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=17, leading=22)),
          Paragraph("Generated: " + clean(rep["generated_at"]), ParagraphStyle("g", parent=base, textColor=colors.grey)), Spacer(1, 8)]
    verdict = Table([[Paragraph("<font color='white'><b>%s</b> &nbsp; Risk score: %.1f / 100</font>" % (clean(r["level"]), r["score"]),
                                ParagraphStyle("v", parent=base, fontSize=12, leading=16))],
                     [Paragraph("<font color='white'>Recommended action: %s</font>" % clean(r["action"]), base)]], colWidths=[174*mm])
    verdict.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(col)), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                 ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    el += [verdict, Spacer(1, 10)]
    ml = ("RF %.0f%% | DT %.0f%%" % (r["rf_score"], r["dt_score"])) if r.get("rf_score") is not None else "Not applied"
    rows = [["UPI number (masked)", rep["upi_number"]], ["Payment category", rep["category"]],
            ["Transaction amount", "Rs. {:,.2f}".format(rep["amount"])], ["Balance before payment", "Rs. {:,.2f}".format(rep["balance_before"])],
            ["Balance after payment", "Rs. {:,.2f}".format(rep["balance_after"])], ["Date and time", rep["transaction_time"]],
            ["State / PIN", "%s / %s" % (rep["state"] or "-", rep["pin"] or "-")], ["Context risk (rules)", "%.1f%%" % r["context_score"]],
            ["ML account-drain check", ml], ["Final formula", "1 - (1 - context) x (1 - weight x ML)"]]
    t = Table([[Paragraph("<b>%s</b>" % clean(a), base), Paragraph(clean(b), base)] for a, b in rows], colWidths=[55*mm, 119*mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")), ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F3F4F6")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    el += [t, Spacer(1, 10), Paragraph("<b>Why this verdict</b>", ParagraphStyle("h", parent=base, fontSize=11.5, leading=16))]
    for i, x in enumerate(r["reasons"], 1):
        el.append(Paragraph("%d. %s" % (i, clean(x)), base))
    if level != "SAFE":
        el.append(Paragraph("If money was already deducted, call <b>1930</b> immediately and report at cybercrime.gov.in.", base))
    el += [Spacer(1, 14), Paragraph("Demo project on simulated PaySim data - not financial advice.", ParagraphStyle("f", parent=base, fontSize=8, textColor=colors.grey))]
    doc.build(el)
    return buf.getvalue()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html,section[data-testid="stMain"],[data-testid="stAppViewContainer"]{scroll-behavior:smooth;}
html,body,[class*="st-"],[data-testid="stAppViewContainer"]{font-family:'Inter',sans-serif;}
[data-testid="stAppViewContainer"],[data-testid="stApp"]{background:#F3F2EE;}
[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stToolbar"],footer{display:none!important;}
[data-testid="stMainBlockContainer"],.block-container{max-width:100%!important;width:100%!important;padding:74px 2rem 2rem 2rem!important;}
[data-testid="stElementContainer"]:has(.nav){position:fixed!important;top:0!important;left:0!important;right:0!important;width:100%!important;z-index:999999!important;margin:0!important;padding:0!important;}
[data-testid="stElementContainer"]:has(.sec-anchor){margin:0!important;padding:0!important;height:0!important;min-height:0!important;overflow:hidden;}
.nav{width:100%;background:rgba(243,242,238,.96);backdrop-filter:blur(8px);border-bottom:1px solid #E4E2DB;}
.nav-in{max-width:100%;width:100%;margin:0 auto;padding:12px 2rem;display:flex;align-items:center;justify-content:space-between;gap:12px;box-sizing:border-box;}
.nav-l{display:flex;align-items:center;gap:20px;flex-wrap:wrap;}
.logo{display:flex;align-items:center;gap:9px;font-weight:700;font-size:.92rem;color:#111;}
.logo i{position:relative;overflow:hidden;width:30px;height:30px;border-radius:9px;background:#111;color:#fff;display:inline-flex;align-items:center;justify-content:center;font-style:normal;font-size:.9rem;box-shadow:0 2px 8px rgba(17,17,17,.18);}
.logo i::after{content:'';position:absolute;inset:-6px;background:conic-gradient(from 0deg,transparent 0 265deg,rgba(22,163,74,.65) 340deg,transparent 360deg);animation:radar-spin 3.2s linear infinite;pointer-events:none;}
.logo i span{position:relative;z-index:1;}
.nav a{color:#4B5563;text-decoration:none;font-size:.78rem;font-weight:500;padding:6px 10px;border-radius:999px;cursor:pointer;transition:background .18s,color .18s,transform .15s;display:inline-block;}
.nav a:hover{background:rgba(255,255,255,.72);color:#111;transform:translateY(-1px);}
.nav a.act{background:#fff;color:#111;font-weight:600;box-shadow:0 2px 6px rgba(0,0,0,.08);}
.nav-r{display:flex;align-items:center;gap:14px;font-size:.72rem;white-space:nowrap;}
.radar-dot{position:relative;display:inline-block;width:8px;height:8px;border-radius:50%;background:#16A34A;margin-right:7px;vertical-align:middle;}
.radar-dot::after{content:'';position:absolute;inset:-3px;border-radius:50%;border:2px solid #16A34A;animation:sonar-ping 2s cubic-bezier(0,0,.2,1) infinite;}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#16A34A;margin-right:6px;}
.pill-dark{background:#111;color:#fff;border-radius:999px;padding:6px 12px;font-weight:600;font-size:.72rem;}
.h1{font-size:2rem;font-weight:800;color:#111;margin:0;letter-spacing:-.02em;}
.sub{font-size:.8rem;color:#6B7280;margin-top:2px;}
.stats{display:flex;gap:26px;justify-content:flex-end;}
.stat b{display:block;font-size:1.15rem;font-weight:800;color:#111;font-family:'JetBrains Mono',monospace;}
.stat span{font-size:.68rem;color:#6B7280;}
.sec-h{font-size:1.45rem;font-weight:800;color:#111;margin:34px 0 2px 0;letter-spacing:-.01em;}
.sec-s{font-size:.78rem;color:#6B7280;margin-bottom:12px;}
.card-t{font-size:.86rem;font-weight:700;color:#111;}
.card-s{font-size:.7rem;color:#6B7280;margin-bottom:6px;}
.cap{font-size:.7rem;color:#6B7280;margin-top:4px;line-height:1.5;}
.lbl{font-family:'JetBrains Mono',monospace;font-size:.62rem;letter-spacing:.12em;color:#6B7280;text-transform:uppercase;}
.step{display:flex;align-items:center;gap:8px;margin-bottom:6px;}
.step i{width:20px;height:20px;border-radius:50%;background:#111;color:#fff;font-size:.65rem;font-style:normal;display:inline-flex;align-items:center;justify-content:center;font-weight:700;}
.hint{font-size:.7rem;margin:-6px 0 10px 0;}
.hint.ok{color:#15803D;}.hint.warn{color:#B45309;background:#FEF3C7;padding:6px 9px;border-radius:6px;}
.hint.err{color:#B91C1C;background:#FEE2E2;padding:6px 9px;border-radius:6px;}.hint.info{color:#6B7280;}
.badge{text-align:center;color:#fff;border-radius:999px;padding:6px 14px;font-size:.7rem;font-weight:700;letter-spacing:.04em;margin:0 auto;width:fit-content;}
.bar{height:5px;border-radius:99px;background:#ECEAE3;overflow:hidden;margin:6px 0 4px 0;}
.bar>div{height:100%;border-radius:99px;transform-origin:left;animation:bar-grow .8s cubic-bezier(.22,1,.36,1) both;}
.verdict{position:relative;overflow:hidden;border-radius:12px;padding:14px 16px;color:#fff;animation:verdict-pop .48s cubic-bezier(.22,1,.36,1) both;}
.verdict::after{content:'';position:absolute;top:0;left:-80%;width:55%;height:100%;background:linear-gradient(105deg,transparent,rgba(255,255,255,.22),transparent);animation:sheen 3.8s ease-in-out infinite;pointer-events:none;}
.verdict-critical{animation:verdict-pop .48s cubic-bezier(.22,1,.36,1) both, threat-pulse 2.2s ease-in-out infinite;}
.verdict .t{font-family:'JetBrains Mono',monospace;font-size:.6rem;letter-spacing:.12em;opacity:.9;}
.verdict .a{font-size:1.2rem;font-weight:800;line-height:1.25;margin:4px 0 6px 0;}
.verdict .f{font-family:'JetBrains Mono',monospace;font-size:.6rem;opacity:.85;line-height:1.5;word-break:break-word;}
.row{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid #F0EEE8;font-size:.78rem;transition:background .15s;}
.row:last-child{border-bottom:none;}.row span:first-child{color:#6B7280;}.row span:last-child{font-weight:600;color:#111;text-align:right;}
.reason{display:flex;gap:12px;padding:10px 0;border-bottom:1px solid #F0EEE8;font-size:.78rem;color:#1F2937;line-height:1.5;animation:fade-slide .42s cubic-bezier(.22,1,.36,1) both;animation-delay:calc(var(--i,0) * 65ms);}
.reason:last-child{border-bottom:none;}
.reason i{flex:0 0 22px;height:22px;border-radius:50%;background:#FEE2E2;color:#DC2626;font-style:normal;font-size:.68rem;font-weight:700;display:flex;align-items:center;justify-content:center;}
.reason.g i{background:#DCFCE7;color:#15803D;}.reason.a i{background:#FEF3C7;color:#B45309;}
.warnbar{background:#FEF3C7;border:1px solid #FDE68A;border-radius:10px;padding:10px 14px;font-size:.76rem;color:#92400E;display:flex;justify-content:space-between;margin-top:14px;}
.warnbar a{color:#92400E;font-weight:700;text-decoration:none;}
.lb-row{display:grid;grid-template-columns:70px 1fr 110px 1fr 70px;gap:10px;align-items:center;margin:12px 0;font-size:.8rem;font-weight:600;}
.lb-row>span:first-child{text-align:right;font-family:'JetBrains Mono',monospace;}
.lb-row>span:last-child{text-align:left;font-family:'JetBrains Mono',monospace;}
.lb-bar{height:10px;border-radius:99px;background:#ECEAE3;overflow:hidden;}
.lb-bar>div{height:100%;border-radius:99px;transform-origin:left;animation:bar-grow .9s cubic-bezier(.22,1,.36,1) both;}
.lb-bar[style*="direction:rtl"]>div{transform-origin:right;}
.lb-c{text-align:center;color:#6B7280;font-size:.72rem;font-weight:500;}
.chip{display:inline-block;font-size:.62rem;font-weight:700;padding:3px 9px;border-radius:99px;}
.syn{display:grid;grid-template-columns:44px 1.5fr 1.5fr .9fr .9fr;gap:16px;align-items:center;min-height:90px;padding:16px 8px;border-bottom:1px solid #F0EEE8;border-radius:10px;transition:transform .2s cubic-bezier(.22,1,.36,1),background .2s ease;}
.syn:hover{background:#FAF9F6;transform:translateX(4px);}
.syn:last-child{border-bottom:none;}
.syn .n{width:34px;height:34px;border-radius:9px;background:#FEE2E2;color:#DC2626;font-weight:700;font-size:.78rem;display:flex;align-items:center;justify-content:center;}
.syn .n.a{background:#FEF3C7;color:#B45309;}
.syn h4{margin:0 0 3px 0;font-size:.9rem;font-weight:700;color:#111;display:flex;gap:8px;align-items:center;flex-wrap:wrap;}
.syn p{margin:0;font-size:.74rem;color:#6B7280;line-height:1.45;}
.sig{background:#FEF3C7;border:1px solid #FDE68A;border-radius:8px;padding:9px 11px;font-family:'JetBrains Mono',monospace;font-size:.66rem;color:#92400E;line-height:1.45;}
.mini{font-size:.62rem;letter-spacing:.1em;color:#6B7280;font-family:'JetBrains Mono',monospace;}
.hl{padding:0;height:100%;display:flex;flex-direction:column;justify-content:center;}
.st-key-hl_card{background:#FDECEA;border:1px solid #F8D3CE;border-radius:14px;padding:22px;transition:transform .24s cubic-bezier(.22,1,.36,1),box-shadow .24s ease;}
.st-key-hl_card:hover{transform:translateY(-2px);box-shadow:0 12px 26px rgba(220,38,38,.08);}
.hl .big{font-size:3rem;font-weight:800;color:#DC2626;font-family:'JetBrains Mono',monospace;}
.help{position:relative;overflow:hidden;background:linear-gradient(135deg,#B91C1C,#7F1D1D);border-radius:16px;padding:30px;margin-top:34px;color:#fff;}
.help::after{content:'';position:absolute;top:0;left:-65%;width:45%;height:100%;background:linear-gradient(105deg,transparent,rgba(255,255,255,.08),transparent);animation:sheen 6s ease-in-out infinite;pointer-events:none;}
.help .big{font-size:3.6rem;font-weight:800;line-height:1;}
.help .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:20px;}
.help .c{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.18);border-radius:12px;padding:16px;font-size:.78rem;line-height:1.5;transition:transform .2s cubic-bezier(.22,1,.36,1),background .2s,border-color .2s;}
.help .c:hover{transform:translateY(-3px);background:rgba(255,255,255,.16);border-color:rgba(255,255,255,.35);}
.help .c b{display:block;font-size:.9rem;margin-bottom:6px;}
.foot{text-align:center;font-size:.7rem;color:#6B7280;margin-top:26px;}
.st-key-card_form,.st-key-card_result,.st-key-card_slip,.st-key-card_why,.st-key-card_hourly,.st-key-card_ratio,.st-key-card_channel,.st-key-card_siphon,.st-key-card_lb,.st-key-card_syn,.st-key-card_amount{background:#fff;border:1px solid #E4E2DB;border-radius:14px;transition:transform .24s cubic-bezier(.22,1,.36,1),box-shadow .24s ease;}
.st-key-card_hourly:hover,.st-key-card_ratio:hover,.st-key-card_channel:hover,.st-key-card_siphon:hover,.st-key-card_amount:hover,.st-key-card_slip:hover,.st-key-card_why:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(17,17,17,.06);}
.st-key-card_form{position:relative;overflow:hidden;border:1px solid #DFDDD5!important;}
.st-key-card_form::before{content:'';position:absolute;top:0;left:-40%;width:40%;height:2px;background:linear-gradient(90deg,transparent,#16A34A,#111,transparent);animation:scan-line 4.8s ease-in-out infinite;z-index:2;pointer-events:none;}
.st-key-card_form [data-testid="stVerticalBlock"]{gap:.65rem;}
.st-key-card_form [data-testid="stTextInputRootElement"],.st-key-card_form [data-testid="stNumberInputContainer"],.st-key-card_form [data-testid="stDateInputField"],.st-key-card_form [data-testid="stTimeInputTimeDisplay"],.st-key-card_form [data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#FAF9F6!important;border:1.5px solid #D5D2C8!important;border-radius:10px!important;transition:border-color .15s,box-shadow .15s,background .15s;}
.st-key-card_form [data-testid="stTextInputRootElement"]:focus-within,.st-key-card_form [data-testid="stNumberInputContainer"]:focus-within,.st-key-card_form [data-testid="stDateInputField"]:focus-within,.st-key-card_form [data-testid="stTimeInputTimeDisplay"]:focus-within,.st-key-card_form [data-testid="stSelectbox"] [data-baseweb="select"]>div:focus-within{background:#fff!important;border-color:#111!important;box-shadow:0 0 0 3px rgba(17,17,17,.08)!important;}
.st-key-card_form [data-testid="stTextInputRootElement"] [data-baseweb="base-input"],.st-key-card_form [data-testid="stNumberInputContainer"] [data-baseweb="base-input"]{background:transparent!important;border:none!important;}
.reveal-pending{opacity:1;}
.reveal-show{animation:card-rise .5s cubic-bezier(.22,1,.36,1) both;}
.st-key-form_cols [data-testid="stColumn"]{display:flex;flex-direction:column;padding-bottom:0;}
.st-key-b_detect{margin-top:4px;}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;white-space:nowrap;transition:transform .14s cubic-bezier(.22,1,.36,1),box-shadow .18s ease!important;}
.stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 4px 12px rgba(17,17,17,.12);}
.stButton>button:active,.stDownloadButton>button:active{transform:scale(.98);}
@keyframes radar-spin{to{transform:rotate(360deg);}}
@keyframes sonar-ping{0%{transform:scale(.8);opacity:.85;}80%,100%{transform:scale(2.3);opacity:0;}}
@keyframes scan-line{0%{left:-40%;opacity:0;}15%{opacity:1;}85%{opacity:1;}100%{left:100%;opacity:0;}}
@keyframes bar-grow{from{transform:scaleX(0);}to{transform:scaleX(1);}}
@keyframes fade-slide{from{opacity:0;transform:translateX(-10px);}to{opacity:1;transform:translateX(0);}}
@keyframes verdict-pop{from{opacity:0;transform:scale(.95);}to{opacity:1;transform:scale(1);}}
@keyframes card-rise{from{opacity:.75;transform:translateY(12px);}to{opacity:1;transform:translateY(0);}}
@keyframes sheen{0%,55%{left:-80%;}100%{left:135%;}}
@keyframes threat-pulse{0%,100%{box-shadow:0 0 0 0 rgba(220,38,38,.35);}50%{box-shadow:0 0 0 10px rgba(220,38,38,0);}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>
"""
md(CSS)

# ── Small helpers ───────────────────────────────────────────────────────────────
def esc(x) -> str:
    return _html.escape(str(x))

def hint(kind: str, text: str):
    md(f"<div class='hint {kind}'>{text}</div>")

def anchor(name: str):
    st.html(f"<div id='{name}' class='sec-anchor' style='scroll-margin-top:80px;'></div>")

def section(title: str, sub: str, anchor_id: str):
    anchor(anchor_id)
    md(f"<div class='sec-h'>{title}</div><div class='sec-s'>{sub}</div>")

def card_head(title: str, sub: str = ""):
    md(f"<div class='card-t'>{title}</div><div class='card-s'>{sub}</div>")

def show(fig, h=300, mt=28):
    fig.update_layout(height=h, margin=dict(t=mt, b=30, l=40, r=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#4B5563", family="Inter", size=11),
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

RED, AMBER, GREEN, BLUE = "#DC2626", "#F59E0B", "#16A34A", "#3B5BDB"
LEVEL_UI = {  # level -> (colour, badge text, card title, reason class)
    "SAFE":       (GREEN, "SAFE TRANSACTION", "Why this verdict", "g"),
    "SUSPICIOUS": (AMBER, "SUSPICIOUS - VERIFY", "Why this verdict", "a"),
    "CRITICAL":   (RED,   "CRITICAL RISK", "Why this is flagged as fraud", ""),
}
STATES = sorted(STATE_PIN_PREFIX.keys())
best_m = all_model_metrics.get(best_model_name) or FALLBACK_METRICS.get(best_model_name, FALLBACK_METRICS["RandomForest"])
best_label = "Random Forest" if best_model_name == "RandomForest" else "Decision Tree"

# ── Top navigation + header ─────────────────────────────────────────────────────
st.html(f"""
<div class='nav'><div class='nav-in'>
  <div class='nav-l'>
    <div class='logo'><i><span>🛡</span></i>UPI Fraud Radar</div>
    <div><a class='act' href='#sec-predict'>Live Check</a><a href='#sec-analytics'>Analysis &amp; Trends</a>
    <a href='#sec-models'>Leaderboard</a><a href='#sec-patterns'>Syndicates</a><a href='#sec-amount'>Amounts</a>
    <a href='#sec-emergency'>1930 Guide</a></div>
  </div>
  <div class='nav-r'><span style='color:#111;background:transparent;'><span class='radar-dot'></span>System online</span>
    <span style='background:#111;color:#fff;border-radius:999px;padding:6px 12px;font-weight:600;font-size:.72rem;display:inline-block;'>{best_label} · F1 {best_m['f1']*100:.2f}%</span></div>
</div></div>
<script>
(() => {{
  const getScroller = () => {{
    for (const sel of ['section[data-testid="stMain"]', '[data-testid="stAppViewContainer"]']) {{
      const el = document.querySelector(sel);
      if (el && el.scrollHeight > el.clientHeight) return el;
    }}
    return document.scrollingElement || document.documentElement;
  }};
  const setActive = (id) => {{
    document.querySelectorAll('.nav a').forEach(a => {{
      a.classList.toggle('act', a.getAttribute('href') === '#' + id);
    }});
  }};
  const animateCount = (el) => {{
    if (el.dataset.counted) return;
    const raw = el.textContent.trim();
    const m = raw.match(/^([\\d,.]+)(.*)$/);
    if (!m) return;
    const end = parseFloat(m[1].replace(/,/g, ''));
    if (!isFinite(end)) return;
    const suffix = m[2] || '';
    const dec = (m[1].split('.')[1] || '').length;
    el.dataset.counted = '1';
    const dur = 950;
    const t0 = performance.now();
    const tick = (now) => {{
      const p = Math.min(1, (now - t0) / dur);
      const e = 1 - Math.pow(1 - p, 4);
      el.textContent = (end * e).toFixed(dec) + suffix;
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = raw;
    }};
    requestAnimationFrame(tick);
  }};
  const setupAnimations = () => {{
    document.querySelectorAll('.stat b').forEach(animateCount);
    const targets = document.querySelectorAll(
      '.st-key-card_hourly, .st-key-card_ratio, .st-key-card_channel, .st-key-card_siphon, .st-key-card_lb, .st-key-card_syn, .st-key-card_amount, .hl, .help'
    );
    if (!('IntersectionObserver' in window)) {{
      targets.forEach(el => el.classList.add('anim-in', 'reveal-show'));
      return;
    }}
    if (!window.__upiObs) {{
      const rootEl = document.querySelector('section[data-testid="stMain"]');
      window.__upiObs = new IntersectionObserver((entries) => {{
        for (const ent of entries) {{
          if (ent.isIntersecting) {{
            ent.target.classList.remove('reveal-pending');
            ent.target.classList.add('reveal-show', 'anim-in');
            window.__upiObs.unobserve(ent.target);
          }}
        }}
      }}, {{ root: rootEl || null, threshold: 0.05 }});
    }}
    targets.forEach(el => {{
      if (el.dataset.obsBound) return;
      el.dataset.obsBound = '1';
      const rect = el.getBoundingClientRect();
      if (rect.top < window.innerHeight * 0.96) {{
        el.classList.add('reveal-show', 'anim-in');
      }} else {{
        el.classList.add('reveal-pending');
        window.__upiObs.observe(el);
      }}
    }});
  }};
  if (!window.__upiNavBound) {{
    window.__upiNavBound = true;
    document.addEventListener('click', (e) => {{
      const link = e.target.closest('.nav a[href^="#"], .warnbar a[href^="#"]');
      if (!link) return;
      e.preventDefault();
      const id = link.getAttribute('href').slice(1);
      setActive(id);
      const target = document.getElementById(id);
      if (!target) return;
      const scroller = getScroller();
      const navEl = document.querySelector('.nav');
      const offset = (navEl ? navEl.getBoundingClientRect().height : 60) + 16;
      const isDoc = scroller === document.documentElement || scroller === document.body;
      const isTop = id === 'sec-predict';
      const top = isTop ? 0 : (isDoc
        ? target.getBoundingClientRect().top + window.scrollY - offset
        : scroller.scrollTop + target.getBoundingClientRect().top - scroller.getBoundingClientRect().top - offset);
      scroller.scrollTo({{ top: Math.max(0, top), behavior: 'smooth' }});
    }});
    const onScroll = () => {{
      const links = Array.from(document.querySelectorAll('.nav a[href^="#"]'));
      if (!links.length) return;
      const scroller = getScroller();
      const navEl = document.querySelector('.nav');
      const threshold = (navEl ? navEl.getBoundingClientRect().height : 60) + 40;
      const atBottom = scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 24;
      let current = links[0].getAttribute('href').slice(1);
      if (atBottom) {{
        current = links[links.length - 1].getAttribute('href').slice(1);
      }} else {{
        for (const a of links) {{
          const id = a.getAttribute('href').slice(1);
          const el = document.getElementById(id);
          if (el && el.getBoundingClientRect().top <= threshold) current = id;
        }}
      }}
      setActive(current);
    }};
    window.addEventListener('scroll', onScroll, true);
    new MutationObserver(() => setupAnimations()).observe(document.body, {{ childList: true, subtree: true }});
  }}
  setTimeout(setupAnimations, 80);
}})();
</script>
""", unsafe_allow_javascript=True)

anchor("sec-predict")
hc1, hc2 = st.columns([1.2, 1])
with hc1:
    md("<div class='h1'>UPI Fraud Detection</div>"
                "<div class='sub'>Enter transaction details below to perform instant AI fraud detection.</div>")
with hc2:
    md(f"""<div class='stats'>
      <div class='stat'><b>{best_m['f1']*100:.2f}%</b><span>F1 score</span></div>
      <div class='stat'><b>{best_m['recall']*100:.2f}%</b><span>Recall</span></div>
      <div class='stat'><b>{best_m['precision']*100:.2f}%</b><span>Precision</span></div>
      <div class='stat'><b>{best_m.get('pr_auc', 0.0):.4f}</b><span>PR-AUC</span></div></div>""")
md("<div style='height:14px'></div>")

# ══════════════════════════════════════════════════════════════════════════════
# 1. LIVE TRANSACTION CHECK
# ══════════════════════════════════════════════════════════════════════════════
st.session_state.setdefault("detected", False)
st.session_state.setdefault("inp_tx_date", date.today())
st.session_state.setdefault("inp_tx_time", datetime.now().time().replace(second=0, microsecond=0))

def _cat(prefix: str) -> str:
    return next((c for c in MERCHANT_CATEGORIES if c.startswith(prefix)), MERCHANT_CATEGORIES[0])

_YDAY = date.today() - timedelta(days=1)
SAMPLES = {
    "safe":  {"inp_upi_num": "9876543210", "inp_holder": "Rahul Sharma", "inp_dob": date(1990, 5, 14),
              "inp_state": "Maharashtra", "inp_pincode": "400001", "inp_amt": 1200.0, "inp_balance": 25000.0,
              "inp_cat": _cat("Food"), "inp_tx_date": _YDAY, "inp_tx_time": time(13, 30)},
    "scam":  {"inp_upi_num": "9123456780", "inp_holder": "Ramesh Patel", "inp_dob": date(1955, 3, 10),
              "inp_state": "Gujarat", "inp_pincode": "380015", "inp_amt": 15000.0, "inp_balance": 40000.0,
              "inp_cat": _cat("Work-from-Home"), "inp_tx_date": _YDAY, "inp_tx_time": time(15, 20)},
    "night": {"inp_upi_num": "9825012345", "inp_holder": "Meena Joshi", "inp_dob": date(1958, 2, 7),
              "inp_state": "Gujarat", "inp_pincode": "380015", "inp_amt": 60000.0, "inp_balance": 60000.0,
              "inp_cat": _cat("P2P — Unknown"), "inp_tx_date": _YDAY, "inp_tx_time": time(3, 10)},
}

def load_sample(name: str):
    for k, v in SAMPLES[name].items():
        st.session_state[k] = v
    st.session_state["detected"] = True

def clear_form():
    for k in ("inp_upi_num", "inp_holder", "inp_pincode"):
        st.session_state[k] = ""
    for k in ("inp_dob", "inp_state", "inp_amt", "inp_balance", "inp_cat"):
        st.session_state[k] = None
    st.session_state["inp_tx_date"] = date.today()
    st.session_state["inp_tx_time"] = datetime.now().time().replace(second=0, microsecond=0)
    st.session_state["detected"] = False

def _digits_only(key: str, n: int):
    st.session_state[key] = "".join(c for c in str(st.session_state.get(key) or "") if c.isdigit())[:n]

with st.container(border=True, key="card_form"):
    md("<span class='card-t'>Live Transaction Check</span> &nbsp;<span class='card-s'>Quick demo: click an "
                "example to fill the form and see the verdict instantly.</span>")
    q1, q2, q3, q4, _sp = st.columns([1.1, 1.1, 1.1, 1.1, 2.2], gap="small")
    q1.button("🟢 Safe purchase", on_click=load_sample, args=("safe",), width="stretch", key="b_safe")
    q2.button("🔴 Job-task scam", on_click=load_sample, args=("scam",), width="stretch", key="b_scam")
    q3.button("🔵 Night transfer", on_click=load_sample, args=("night",), width="stretch", key="b_night")
    q4.button("✕ Clear form", on_click=clear_form, width="stretch", key="b_clear")

    submitted = st.session_state["detected"]

    with st.container(key="form_cols"):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            md("<div class='step'><i>1</i><span class='lbl'>Payer</span></div>")
            st.text_input("UPI number *", max_chars=10, placeholder="10-digit mobile number", key="inp_upi_num",
                          on_change=_digits_only, args=("inp_upi_num", 10))
            upi_num = "".join(c for c in str(st.session_state.get("inp_upi_num") or "") if c.isdigit())[:10]
            if not upi_num:
                hint("err" if submitted else "info",
                     "Required: 10-digit Indian mobile number (starts with 6-9)." if submitted
                     else "Rule: 10-digit Indian mobile number (starts with 6-9).")
            elif len(upi_num) < 10:
                hint("err" if submitted else "warn", f"{len(upi_num)}/10 digits entered.")
            elif valid_mobile(upi_num):
                hint("ok", "✓ Valid 10-digit UPI number (10/10)")
            else:
                hint("err", "Not a valid Indian mobile number (starts with 6-9, no repeated digits).")
            upi_holder = st.text_input("UPI holder name *", placeholder="Full name", key="inp_holder")
            holder_clean = (upi_holder or "").strip()
            holder_valid = bool(holder_clean) and bool(re.search(r"[A-Za-z]{2,}", holder_clean)) and bool(re.fullmatch(r"[A-Za-z .'-]+", holder_clean))
            if submitted and not holder_clean:
                hint("err", "Required: enter UPI holder name.")
            elif holder_clean and not holder_valid:
                hint("err", "Enter a valid name (letters only, at least 2 characters).")
            dob = st.date_input("Date of birth *", value=None, min_value=date(1920, 1, 1), max_value=date.today(),
                                format="DD/MM/YYYY", key="inp_dob")
            if submitted and dob is None:
                hint("err", "Required: select date of birth.")
        with c2:
            md("<div class='step'><i>2</i><span class='lbl'>Payment</span></div>")
            tx_amount = st.number_input("Transaction amount (Rs) *", min_value=0.0, value=None, step=50.0, format="%.2f",
                                        placeholder="e.g. 5000.00", key="inp_amt")
            if submitted and (tx_amount is None or tx_amount <= 0.0):
                hint("err", "Required: enter an amount greater than 0.")
            acct_balance = st.number_input("Account balance before payment (Rs) *", min_value=0.0, value=None, step=500.0,
                                           format="%.2f", placeholder="e.g. 50000.00", key="inp_balance",
                                           help="Needed for the ML account-drain check. It is never stored.")
            if acct_balance is not None and tx_amount and tx_amount > acct_balance:
                hint("err", "Amount is more than the account balance - this payment would fail.")
            elif acct_balance is not None and tx_amount and tx_amount == acct_balance:
                hint("warn", "This payment will empty the whole account balance (₹0 left).")
            elif acct_balance is None:
                hint("err" if submitted else "info",
                     "Required: enter account balance before payment." if submitted
                     else "Required: lets the Decision Tree / Random Forest check for account-draining fraud.")
            merchant_cat = st.selectbox("Merchant / Payment category *", options=MERCHANT_CATEGORIES, index=None,
                                        format_func=lambda x: str(x).split(" (")[0],
                                        placeholder="Select category...", key="inp_cat")
            if submitted and merchant_cat is None:
                hint("err", "Required: select a payment category.")
        with c3:
            md("<div class='step'><i>3</i><span class='lbl'>Location &amp; Time</span></div>")
            selected_state = st.selectbox("State / Union Territory *", options=STATES, index=None,
                                          placeholder="Select state or union territory...", key="inp_state")
            if submitted and not selected_state:
                hint("err", "Required: select a State / Union Territory.")
            st.text_input("Pin code *", max_chars=6, placeholder="6-digit PIN (e.g. 380015)", key="inp_pincode",
                          on_change=_digits_only, args=("inp_pincode", 6))
            pin_code = "".join(c for c in str(st.session_state.get("inp_pincode") or "") if c.isdigit())[:6]
            if not pin_code:
                hint("err" if submitted else "info",
                     "Required: enter a 6-digit PIN code." if submitted
                     else "Rule: exactly 6 numeric digits.")
            elif len(pin_code) < 6:
                hint("err" if submitted else "warn", f"{len(pin_code)}/6 digits entered.")
            else:
                _pm = pin_matches_state(pin_code, selected_state)
                if _pm is True:
                    hint("ok", f"✓ Valid 6-digit PIN code - matches {esc(selected_state)}")
                elif _pm is False:
                    hint("warn", f"PIN {pin_code} does not belong to {esc(selected_state)} - adds to the risk score.")
                else:
                    hint("ok", "✓ Valid 6-digit PIN code")
            dc1, dc2 = st.columns(2, gap="small")
            with dc1:
                tx_date = st.date_input("Transaction date *", max_value=date.today(),
                                        format="DD/MM/YYYY", key="inp_tx_date")
            with dc2:
                tx_time = st.time_input("Transaction time *", step=60, format="12h", key="inp_tx_time")
            if submitted and (tx_date is None or tx_time is None):
                hint("err", "Required: select both transaction date and time.")

    if st.button("Click to Detect →", type="primary", width="stretch", key="b_detect"):
        st.session_state["detected"] = True
        st.rerun()

    # ── Validation ──
    now_dt = datetime.now()
    has_amt = tx_amount is not None and tx_amount > 0.0
    errors = []
    if len(upi_num) < 10:
        errors.append("Enter a complete <b>10-digit UPI number</b>.")
    elif not valid_mobile(upi_num):
        errors.append("<b>UPI number</b> must be a valid Indian mobile number (starts with 6-9, not repeated digits).")
    if not holder_clean:
        errors.append("Enter the <b>UPI holder name</b>.")
    elif not holder_valid:
        errors.append("<b>UPI holder name</b> must contain valid letters (at least 2 characters).")
    if dob is None:
        errors.append("Select the <b>date of birth</b>.")
    if not has_amt:
        errors.append("Enter a valid <b>transaction amount</b> greater than 0.")
    if acct_balance is None:
        errors.append("Enter the <b>account balance before payment</b> (needed for the ML drain check).")
    elif has_amt and tx_amount > acct_balance:
        errors.append("The <b>amount is more than the account balance</b> - the payment would fail.")
    if merchant_cat is None:
        errors.append("Select a <b>merchant / payment category</b>.")
    if not selected_state:
        errors.append("Select a <b>State / Union Territory</b>.")
    if not pin_code:
        errors.append("Enter a <b>6-digit PIN code</b>.")
    elif len(pin_code) < 6:
        errors.append(f"<b>PIN code</b> must contain exactly 6 digits ({len(pin_code)} entered).")
    if tx_date is None:
        errors.append("Select the <b>transaction date</b>.")
    if tx_time is None:
        errors.append("Select the <b>transaction time</b>.")
    if tx_date is not None and tx_time is not None:
        if datetime.combine(tx_date, tx_time) > now_dt + timedelta(minutes=2):
            errors.append("<b>Transaction date / time</b> cannot be in the future.")
        if dob is not None and dob > tx_date:
            errors.append("<b>Date of birth</b> cannot be after the transaction date.")
    t_obj = tx_time if tx_time is not None else now_dt.time()
    d_obj = tx_date if tx_date is not None else now_dt.date()

if not st.session_state["detected"]:
    md("<div style='text-align:center;padding:22px;margin-top:14px;border:1px dashed #CFCBC0;border-radius:12px;"
                "color:#6B7280;font-size:.82rem;'>Fill in the details above (or click a quick demo) and press "
                "<b>Click to Detect</b> to see the verdict.</div>")
elif errors:
    md("<div style='background:#FEE2E2;border:1px solid #FCA5A5;border-radius:10px;padding:14px 18px;margin-top:14px;"
                "font-size:.82rem;color:#991B1B;'><b>Please fix the following errors before running detection:</b><br>"
                + "<br>".join(f"• {e}" for e in errors) + "</div>")
else:
    amt, bal = float(tx_amount), float(acct_balance)
    res = assess(amt, merchant_cat, int(t_obj.hour), bal, dob=dob, tx_date=d_obj, state=selected_state,
                 pin=pin_code, models=ML)
    score = res.score
    colr, badge_txt, why_title, rcls = LEVEL_UI[res.level]
    masked = upi_num[:2] + "XXXXXX" + upi_num[-2:]
    bal_after = max(bal - amt, 0.0)

    with st.container(border=True, key="card_result"):
        g1, g2, g3 = st.columns([1, 1.25, 1.1], gap="large")
        with g1:
            md("<div class='lbl'>Fraud risk score</div>")
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=score,
                number={"suffix": "%", "valueformat": ".0f", "font": {"size": 44, "color": "#111", "family": "Inter"}},
                gauge={"axis": {"range": [0, 100], "tickcolor": "#9CA3AF", "tickfont": {"size": 11}},
                       "bar": {"color": colr, "thickness": 0.3}, "bgcolor": "#F3F2EE", "borderwidth": 0,
                       "steps": [{"range": [0, 30], "color": "#DCFCE7"}, {"range": [30, 70], "color": "#FEF3C7"},
                                 {"range": [70, 100], "color": "#FEE2E2"}]}))
            fig_g.update_layout(height=210, margin=dict(t=18, b=0, l=28, r=28), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_g, width="stretch", config={"displayModeBar": False})
            md(f"<div class='badge' style='background:{colr}'>{badge_txt}</div>")
        with g2:
            md("<div class='lbl'>Risk breakdown</div>")
            ctx_sub = " · ".join(f"{esc(n)} ×{m:g}" for n, m in res.factors) or "Category base risk only"
            md(f"""
            <div style='display:flex;justify-content:space-between;margin-top:12px;font-size:.82rem;'>
              <b>Context risk (rules)</b><b style='color:{colr};font-family:JetBrains Mono,monospace;'>{res.context_score:.1f}%</b></div>
            <div class='bar'><div style='width:{min(res.context_score,100):.1f}%;background:{colr}'></div></div>
            <div class='cap'>{esc(res.category_label)} · {ctx_sub}</div>
            <div style='display:flex;justify-content:space-between;margin-top:16px;font-size:.82rem;'>
              <b>ML account-drain check</b>
              <b style='font-family:JetBrains Mono,monospace;'>{("RF %.0f%% · DT %.0f%%" % (res.rf_score, res.dt_score)) if res.rf_score is not None else "Not applied"}</b></div>
            <div class='bar'><div style='width:{min(res.ml_score or 0,100):.1f}%;background:{AMBER}'></div></div>
            <div class='cap'>{esc(res.ml_note)}</div>""")
        with g3:
            md("<div class='lbl'>Verdict</div>")
            md(f"""<div class='verdict verdict-{res.level.lower()}' style='background:{colr};margin-top:8px;'>
              <div class='t'>RECOMMENDED ACTION</div><div class='a'>{esc(res.action)}</div>
              <div class='f'>Final = 1 − (1 − context) × (1 − weight × ML)</div></div>""")
            report = {
                "generated_at": now_dt.isoformat(timespec="seconds"), "upi_number": masked,
                "category": merchant_cat, "amount": amt, "balance_before": bal, "balance_after": bal_after,
                "transaction_time": f"{d_obj.isoformat()} {t_obj.strftime('%H:%M')}",
                "state": selected_state, "pin": pin_code,
                "result": {**res.as_dict(), "reasons": [re.sub(r"<[^>]+>", "", r) for r in res.reasons]},
            }
            md("<div style='height:8px'></div>")
            try:
                st.download_button("Download audit report (PDF)", data=build_pdf(report, res.level),
                                   file_name="upi_fraud_audit_report.pdf", mime="application/pdf",
                                   width="stretch", key="dl_report")
            except Exception:   # reportlab missing -> fall back to JSON so the button never disappears
                st.download_button("Download audit report (JSON)", data=json.dumps(report, indent=2, ensure_ascii=False),
                                   file_name="upi_fraud_audit_report.json", mime="application/json",
                                   width="stretch", key="dl_report")

    a1, a2 = st.columns([1, 1.25], gap="medium")
    with a1:
        with st.container(border=True, key="card_slip", height="stretch"):
            holder = esc(upi_holder.strip()) if upi_holder and upi_holder.strip() else "Not specified"
            age_txt = f" | Age {res.age}" if res.age is not None else ""
            md(f"""<div style='display:flex;justify-content:space-between;'><span class='card-t'>Incident audit slip</span>
              <span class='card-s' style='color:{colr};font-weight:700;'>Verdict: {badge_txt}</span></div>
              <div class='row'><span>UPI number</span><span>{masked}</span></div>
              <div class='row'><span>UPI holder name</span><span>{holder}{age_txt}</span></div>
              <div class='row'><span>Payment category</span><span>{esc(merchant_cat.split(' (')[0])}</span></div>
              <div class='row'><span>Transaction amount</span><span>₹{amt:,.2f}</span></div>
              <div class='row'><span>Balance after payment</span><span>₹{bal_after:,.2f}</span></div>
              <div class='row'><span>Date &amp; time</span><span>{d_obj.strftime('%d/%m/%Y')} {t_obj.strftime('%I:%M %p')}</span></div>
              <div class='row'><span>Location (State / PIN)</span><span>{esc(selected_state or 'Not selected')} ({pin_code or 'N/A'})</span></div>""")
    with a2:
        with st.container(border=True, key="card_why", height="stretch"):
            reasons = list(res.reasons)
            if res.level != "SAFE":
                reasons.append(f"<b>Action required:</b> {esc(res.action)}. If money was already deducted, dial <b>1930</b> immediately.")
            items = "".join(f"<div class='reason {rcls}' style='--i:{i-1};'><i>{i}</i><div>{r}</div></div>" for i, r in enumerate(reasons, 1))
            md(f"<div style='display:flex;justify-content:space-between;'><span class='card-t'>{why_title}</span>"
                        f"<span class='card-s'>{len(reasons)} signals</span></div>{items}")
    if res.level != "SAFE":
        md("<div class='warnbar'><span><b>Emergency guidance:</b> if money was unauthorizedly debited, refer to the "
                    "1930 Emergency Action Protocol at the bottom of this page.</span><a href='#sec-emergency'>Jump to 1930 Guide ↓</a></div>")

# ══════════════════════════════════════════════════════════════════════════════
# 2. ANALYSIS & TRENDS  (charts read data/processed/processed_features.csv)
# ══════════════════════════════════════════════════════════════════════════════
section("Analysis &amp; Trends", "Patterns in the PaySim analysis sample: circadian risk, security ratio, channels and balance depletion.",
        "sec-analytics")

ga, gb = st.columns([1.55, 1], gap="medium")
with ga:
    with st.container(border=True, key="card_hourly", height="stretch"):
        hr = hourly_df.set_index("hour")["fraud_rate_pct"].reindex(range(24), fill_value=0.0)
        peak = float(hr.loc[0:6].max())
        card_head("24-hour circadian fraud risk window", "Share of sample transactions that are fraud, by hour of day (0-23)")
        fig = go.Figure()
        fig.add_vrect(x0=0, x1=7, fillcolor="rgba(220,38,38,0.05)", line_width=0)
        fig.add_trace(go.Scatter(x=list(hr.index), y=[float(v) for v in hr.values], mode="lines",
                                 line=dict(color=RED, width=3, shape="spline"), fill="tozeroy",
                                 fillcolor="rgba(220,38,38,0.07)", name="Fraud share %"))
        fig.add_annotation(x=0, y=1.10, xref="paper", yref="paper", showarrow=False, xanchor="left",
                           text=f"<b>MIDNIGHT SIPHON ZONE · UP TO {peak:.1f}% OF SAMPLE</b>",
                           font=dict(color=RED, size=11, family="JetBrains Mono"))
        fig.update_xaxes(range=[0, 23], dtick=4, gridcolor="#F0EEE8")
        fig.update_yaxes(range=[0, 100], gridcolor="#F0EEE8")
        show(fig, 300, mt=38)
        md("<div class='cap'>Hours 0-7 show the highest fraud share. Note: this is the fraud-enriched analysis "
                    "sample, so the real-world fraud rate is far lower (about 0.13% on the full PaySim test set).</div>")
with gb:
    with st.container(border=True, key="card_ratio", height="stretch"):
        card_head("Transaction security ratio", "Legitimate vs fraud in the analysis sample")
        fig = go.Figure(go.Pie(labels=["Legitimate (safe)", "Confirmed fraud"], values=[int(legit_txns), int(fraud_txns)],
                               hole=0.74, marker=dict(colors=[GREEN, RED]), textinfo="none", sort=False))
        fig.add_annotation(text=f"<b>{total_txns:,}</b><br><span style='font-size:10px'>TOTAL ANALYZED</span>",
                           showarrow=False, font=dict(size=22, color="#111"))
        fig.update_layout(showlegend=False)
        show(fig, 300)
        md(f"<div class='cap' style='text-align:center'><span style='color:{GREEN}'>●</span> Legitimate {legit_txns:,} "
                    f"({100 - fraud_rate:.2f}%) &nbsp; <span style='color:{RED}'>●</span> Fraud {fraud_txns:,} ({fraud_rate:.2f}%)</div>")

gc, gd = st.columns(2, gap="medium")
with gc:
    with st.container(border=True, key="card_channel", height="stretch"):
        card_head("Payment channel vulnerability", "Safe vs fraud count (log scale) · PaySim transaction types")
        fig = go.Figure()
        fig.add_bar(x=type_df["Type"], y=[v if v > 0 else None for v in type_df["Safe"]], name="Safe volume",
                    marker_color=BLUE, text=[f"{int(v):,}" if v > 0 else "" for v in type_df["Safe"]],
                    textposition="outside", cliponaxis=False)
        fig.add_bar(x=type_df["Type"], y=[v if v > 0 else None for v in type_df["Fraud"]], name="Fraud cases",
                    marker_color="#EF4444", text=[f"{int(v):,}" if v > 0 else "" for v in type_df["Fraud"]],
                    textposition="outside", cliponaxis=False)
        fig.update_layout(barmode="group")
        fig.update_yaxes(type="log", tickvals=[1, 10, 100, 1000, 10000, 100000], range=[0, 5.7], gridcolor="#F0EEE8")
        show(fig, 280, mt=32)
        _fr = type_df[type_df["Fraud"] > 0]
        _txt = " &amp; ".join(f"{esc(r.Type)} ({r.Fraud_Rate:.1f}% fraud)" for r in _fr.itertuples()) or "none"
        md(f"<div class='cap'>In this dataset all fraud sits in: {_txt}. PaySim types are simulated mobile-money "
                    "operations, not real UPI channels.</div>")
with gd:
    with st.container(border=True, key="card_siphon", height="stretch"):
        card_head("Account siphon impact", "Balance drained to ₹0 vs preserved")
        e = emptied_df.reset_index(drop=True)
        cats = ["Balance preserved", "Balance siphoned to ₹0"][:len(e)]
        fig = go.Figure()
        fig.add_bar(x=cats, y=[float(v) for v in e["safe_rate_pct"]], name="Safe ratio (%)", marker_color=GREEN,
                    text=[f"{v:.1f}%" for v in e["safe_rate_pct"]], textposition="outside")
        fig.add_bar(x=cats, y=[float(v) for v in e["fraud_rate_pct"]], name="Fraud risk (%)", marker_color="#EF4444",
                    text=[f"{v:.2f}%" for v in e["fraud_rate_pct"]], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 118], gridcolor="#F0EEE8")
        show(fig, 280)
        if len(e) == 2 and e["fraud"].sum() > 0:
            _spike = float(e.loc[1, "fraud_rate_pct"]) / max(float(e.loc[0, "fraud_rate_pct"]), 1e-9)
            _share = float(e.loc[1, "fraud"]) / float(e["fraud"].sum()) * 100.0
            md(f"<div class='cap'>In this sample, balance-draining transactions are ~{_spike:,.0f}× more likely to be "
                        f"fraud, and {_share:.1f}% of sample frauds empty the sender's account (a PaySim pattern, not a claim "
                        "about all cyber fraud).</div>")

# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL LEADERBOARD
# ══════════════════════════════════════════════════════════════════════════════
section("Model Leaderboard", "Decision Tree vs Random Forest, both trained on PaySim. The best one is deployed in the live checker.",
        "sec-models")
_other = "DecisionTree" if best_model_name == "RandomForest" else "RandomForest"
mA = all_model_metrics.get(best_model_name) or FALLBACK_METRICS[best_model_name]
mB = all_model_metrics.get(_other) or FALLBACK_METRICS[_other]
nm = lambda k: "Random Forest" if k == "RandomForest" else "Decision Tree"

def _w(v: float) -> float:       # bars start at 70% so small differences are visible
    return max(0.0, min(100.0, (float(v) - 0.70) / 0.30 * 100.0))

rows = ""
for lab, key in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1 score", "f1")]:
    a, b = mA[key], mB[key]
    rows += (f"<div class='lb-row'><span>{a*100:.2f}%</span>"
             f"<div class='lb-bar' style='direction:rtl'><div style='width:{_w(a):.1f}%;background:{GREEN}'></div></div>"
             f"<span class='lb-c'>{lab}</span>"
             f"<div class='lb-bar'><div style='width:{_w(b):.1f}%;background:{BLUE}'></div></div><span>{b*100:.2f}%</span></div>")
with st.container(border=True, key="card_lb"):
    md(f"""<div style='display:grid;grid-template-columns:1fr 110px 1fr;gap:10px;text-align:center;align-items:end;margin-bottom:8px;'>
      <div><span class='chip' style='background:#DCFCE7;color:#15803D'>RANK 1 · CHAMPION · DEPLOYED</span>
        <div style='font-size:1.2rem;font-weight:800;margin-top:6px'>{nm(best_model_name)}</div></div>
      <div class='lb-c'>VS</div>
      <div><span class='chip' style='background:#E0E7FF;color:#3730A3'>RANK 2 · RUNNER-UP</span>
        <div style='font-size:1.2rem;font-weight:800;margin-top:6px'>{nm(_other)}</div></div></div>{rows}""")

# ══════════════════════════════════════════════════════════════════════════════
# 4. FRAUD SYNDICATE PATTERNS
# ══════════════════════════════════════════════════════════════════════════════
section("Fraud Syndicate Patterns", "Four common cybercrime modus operandi against UPI users (domain knowledge; severity is expert-assigned, not model output).",
        "sec-patterns")
with st.container(border=True, key="card_syn"):
    for i, r in enumerate(rules_list, 1):
        nm_clean = re.sub(r"^[^A-Za-z0-9]+", "", r["name"])
        sev = float(str(r["risk"]).strip("%"))
        crit = r["tag"].startswith("CRITICAL")
        sc = RED if crit else AMBER
        md(f"""<div class='syn'>
          <div class='n {"" if crit else "a"}'>{i:02d}</div>
          <div><h4>{esc(nm_clean)} <span class='chip' style='background:{"#FEE2E2" if crit else "#FEF3C7"};color:{sc}'>{esc(r['tag'])}</span></h4>
            <p><i>Modus operandi:</i> {esc(r['modus'])}</p></div>
          <div class='sig'>DETECTION SIGNATURE: {esc(r['indicator'])}</div>
          <div><div class='mini'>CHANNEL</div><div style='font-size:.76rem;font-weight:600;margin-top:2px'>{esc(r['channel'])}</div></div>
          <div><div style='display:flex;justify-content:space-between'><span class='mini'>SEVERITY</span><b style='font-size:.74rem;color:{sc}'>{sev:.1f}%</b></div>
            <div class='bar'><div style='width:{sev:.1f}%;background:{sc}'></div></div></div></div>""")

# ══════════════════════════════════════════════════════════════════════════════
# 5. AMOUNT DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
section("Amount Distribution by Class", "Fraud probability across escalating transaction-value brackets (analysis sample).", "sec-amount")
am1, am2 = st.columns([1.7, 1], gap="medium")
with am1:
    with st.container(border=True, key="card_amount", height="stretch"):
        card_head("Safe vs fraud rate by amount tier", "Percentage of transactions per bracket")
        fig = go.Figure()
        fig.add_bar(x=list(amt_df["Bracket"]), y=[float(v) for v in amt_df["Safe_Rate"]], name="Safe transactions (%)",
                    marker_color=GREEN, text=[f"{v:.1f}%" for v in amt_df["Safe_Rate"]], textposition="outside")
        fig.add_bar(x=list(amt_df["Bracket"]), y=[float(v) for v in amt_df["Fraud_Rate"]], name="Fraud risk rate (%)",
                    marker_color="#EF4444", text=[f"{v:.1f}%" for v in amt_df["Fraud_Rate"]], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 118], gridcolor="#F0EEE8")
        show(fig, 300, mt=32)
with am2:
    with st.container(border=False, height="stretch", key="hl_card"):
        lo, hi = amt_df.iloc[0], amt_df.iloc[-1]
        md(f"""<div class='hl'><div class='mini' style='color:#B91C1C'>KEY EMPIRICAL INSIGHT</div>
          <div class='big'>{hi['Fraud_Rate']:.1f}%</div>
          <div style='font-size:.8rem;color:#374151;line-height:1.6'>In the analysis sample, the lowest bracket ({esc(lo['Bracket'])})
          has a fraud rate of {lo['Fraud_Rate']:.1f}%, while the highest bracket ({esc(hi['Bracket'])}) reaches {hi['Fraud_Rate']:.1f}%.
          Fraud probability rises sharply with the transaction amount.</div></div>""")

# ══════════════════════════════════════════════════════════════════════════════
# 6. EMERGENCY 1930 GUIDE + FOOTER
# ══════════════════════════════════════════════════════════════════════════════
anchor("sec-emergency")
md("""<div class='help'>
  <div style='display:flex;gap:22px;align-items:center;flex-wrap:wrap;'>
    <div class='big'>1930</div>
    <div><div class='mini' style='color:#FECACA'>NATIONAL CYBER HELPLINE · EMERGENCY</div>
      <div style='font-size:1.4rem;font-weight:800;'>Emergency action steps if money was deducted</div>
      <div style='font-size:.8rem;opacity:.9'>Reporting within the first few hours (the "golden hour") gives the best chance to freeze stolen funds.</div></div></div>
  <div class='grid'>
    <div class='c'><b>01 · Call 1930 Helpline</b>Dial 1930 (National Cyber Financial Fraud Reporting) immediately from your registered mobile. Keep your 12-digit UPI reference ID ready.</div>
    <div class='c'><b>02 · Freeze UPI &amp; NetBanking</b>Open your bank mobile app or netbanking immediately and reset credentials to stop further unauthorized debits.</div>
    <div class='c'><b>03 · File on cybercrime.gov.in</b>Register a formal complaint on the official portal and keep the acknowledgement receipt for bank dispute claims.</div>
  </div></div>
<div class='foot'>UPI Fraud Radar · Machine-learning fraud detection system. Models trained on the simulated PaySim dataset; charts use a
fraud-enriched analysis sample. Demo project - not financial advice.</div>""")
