"""
risk_engine.py - Transparent hybrid fraud-risk engine used by the dashboard.

The final score combines TWO independent pieces of evidence:

  1. CONTEXT RISK  (rule layer, domain knowledge)
       Starts from a base probability for the payment category and multiplies
       the odds by factors for night-time, amount size, customer age and
       PIN / state mismatch.

  2. ML RISK       (Decision Tree + Random Forest trained on PaySim)
       Detects the "account drain" pattern that PaySim fraud follows
       (sender balance wiped to zero by a TRANSFER).  It uses the REAL balance
       entered by the user - nothing is invented.

Final risk uses a "noisy-OR":      R = 1 - (1 - R_context) * (1 - w * R_ml)

so either signal alone can raise the alarm and both together raise it further.
Every factor that changed the score is returned, so the verdict is explainable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# ── Payment categories: (group, base fraud probability, short label) ──────────
CATEGORIES = {
    "Online Shopping & E-Commerce (Amazon, Flipkart)":    ("merchant", 0.005, "Online shopping"),
    "Food & Dining (Swiggy, Zomato, Restaurants)":         ("merchant", 0.004, "Food & dining"),
    "Grocery & Supermarket (Blinkit, Zepto, Mart)":        ("merchant", 0.004, "Grocery"),
    "Travel & Ticketing (IRCTC, MakeMyTrip, Uber)":        ("merchant", 0.008, "Travel & ticketing"),
    "Utility Bills & Recharge (Electricity, Gas, Mobile)": ("merchant", 0.003, "Utility bill"),
    "Entertainment & Media (BookMyShow, OTT)":             ("merchant", 0.006, "Entertainment"),
    "P2P — Friends & Family (Personal Transfer)":          ("p2p_friend", 0.05, "Personal transfer"),
    "P2P — Unknown / OLX Deals (Unverified UPI)":          ("p2p_unknown", 0.35, "Unverified payee"),
    "Work-from-Home Tasks (Telegram / WhatsApp Scam)":     ("scam", 0.93, "Work-from-home task"),
    "Investment & Crypto Schemes (High-Return Traps)":     ("scam", 0.94, "Investment / crypto scheme"),
}
MERCHANT_CATEGORIES = list(CATEGORIES.keys())

# ── Tunable constants ─────────────────────────────────────────────────────────
ML_WEIGHT = 0.75            # max influence of the ML drain check on the final score
ML_MIN_AMOUNT = 1_000.0     # below this the ML drain check has no weight
ML_FULL_AMOUNT = 10_000.0   # from this amount the ML check has full weight
LEVEL_SAFE, LEVEL_WARN = 30.0, 70.0
RECEIVER_OLD_BALANCE = 50_000.0   # neutral receiver profile (receiver data is not known)

# amount tiers: (threshold, odds multiplier, text) - first match wins (largest first)
AMOUNT_TIERS = {
    "merchant":    [(500_000, 60.0, "far above the standard ₹1 lakh UPI limit"),
                    (100_000, 6.0,  "above the standard ₹1 lakh UPI limit"),
                    (25_000,  1.5,  "a large merchant payment")],
    "p2p_friend":  [(500_000, 15.0, "extremely large for a personal transfer"),
                    (100_000, 4.0,  "above the standard ₹1 lakh UPI limit"),
                    (25_000,  2.5,  "a large personal transfer"),
                    (10_000,  1.3,  "a sizeable personal transfer")],
    "p2p_unknown": [(500_000, 15.0, "extremely large for an unverified payee"),
                    (100_000, 4.0,  "above the standard ₹1 lakh UPI limit"),
                    (25_000,  2.5,  "a large amount for an unverified payee"),
                    (10_000,  1.3,  "a sizeable amount for an unverified payee")],
    "scam":        [],
}

# first two PIN digits that belong to each state / UT (used for a soft location check)
STATE_PIN_PREFIX = {
    "Andaman and Nicobar Islands": {"74"}, "Andhra Pradesh": {"51", "52", "53"}, "Arunachal Pradesh": {"79"},
    "Assam": {"78"}, "Bihar": {"80", "81", "82", "84", "85"}, "Chandigarh": {"16"}, "Chhattisgarh": {"49"},
    "Dadra and Nagar Haveli and Daman and Diu": {"39"}, "Delhi (National Capital Region)": {"11", "12", "13", "20"},
    "Goa": {"40"}, "Gujarat": {"36", "37", "38", "39"}, "Haryana": {"12", "13"}, "Himachal Pradesh": {"17"},
    "Jammu and Kashmir": {"18", "19"}, "Jharkhand": {"81", "82", "83"}, "Karnataka": {"56", "57", "58", "59"},
    "Kerala": {"67", "68", "69"}, "Ladakh": {"19"}, "Lakshadweep": {"68"}, "Madhya Pradesh": {"45", "46", "47", "48"},
    "Maharashtra": {"40", "41", "42", "43", "44"}, "Manipur": {"79"}, "Meghalaya": {"79"}, "Mizoram": {"79"},
    "Nagaland": {"79"}, "Odisha": {"75", "76", "77"}, "Puducherry": {"60", "53", "67"}, "Punjab": {"14", "15", "16"},
    "Rajasthan": {"30", "31", "32", "33", "34"}, "Sikkim": {"73"}, "Tamil Nadu": {"60", "61", "62", "63", "64"},
    "Telangana": {"50"}, "Tripura": {"79"},
    "Uttar Pradesh": {"20", "21", "22", "23", "24", "25", "26", "27", "28"},
    "Uttarakhand": {"24", "26"}, "West Bengal": {"70", "71", "72", "73", "74"},
}

FEATURES_FALLBACK = [
    "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "hour", "isNight",
    "balanceDiffOrig", "balanceDiffDest", "origEmptied", "errorOrig", "errorDest", "amountToBalanceRatio",
    "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER",
]


# ── helpers ───────────────────────────────────────────────────────────────────
def pin_matches_state(pin: str, state: Optional[str]) -> Optional[bool]:
    """True / False if checkable, None if the check does not apply."""
    if not pin or len(pin) != 6 or not state or state not in STATE_PIN_PREFIX:
        return None
    return pin[:2] in STATE_PIN_PREFIX[state]


def age_on(dob: Optional[date], on: Optional[date]) -> Optional[int]:
    if not dob or not on:
        return None
    return on.year - dob.year - ((on.month, on.day) < (dob.month, dob.day))


def valid_mobile(num: str) -> bool:
    """Indian mobile numbers are 10 digits, start with 6-9 and are not a repeated digit."""
    return len(num) == 10 and num.isdigit() and num[0] in "6789" and len(set(num)) > 2


def materiality(amount: float) -> float:
    """0 below Rs 1,000 -> 1 from Rs 10,000 (tiny drains carry no real exposure)."""
    return float(np.clip((amount - ML_MIN_AMOUNT) / (ML_FULL_AMOUNT - ML_MIN_AMOUNT), 0.0, 1.0))


def _fmt(x: float) -> str:
    return f"₹{x:,.0f}"


def level_of(score: float) -> str:
    return "SAFE" if score < LEVEL_SAFE else ("SUSPICIOUS" if score < LEVEL_WARN else "CRITICAL")


# ── model loading ─────────────────────────────────────────────────────────────
def load_models(models_dir: Path = MODELS_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    import joblib
    feat_path = models_dir / "feature_list.pkl"
    out = {
        "scaler": joblib.load(models_dir / "scaler.pkl"),
        "features": joblib.load(feat_path) if feat_path.exists() else FEATURES_FALLBACK,
        "DecisionTree": joblib.load(models_dir / "decision_tree.pkl"),
        "RandomForest": joblib.load(models_dir / "random_forest.pkl"),
        "best": "RandomForest",
    }
    mp = reports_dir / "metrics.json"
    if mp.exists():
        try:
            out["best"] = json.loads(mp.read_text()).get("best_model", "RandomForest")
        except Exception:
            pass
    if out["best"] not in ("DecisionTree", "RandomForest"):
        out["best"] = "RandomForest"
    return out


def build_feature_row(amount: float, balance: float, hour: int, txn_type: str, features: list) -> pd.DataFrame:
    """PaySim-style feature row built from REAL user inputs (balance before, amount, hour)."""
    ob = float(balance)
    nb = max(ob - float(amount), 0.0)
    od = RECEIVER_OLD_BALANCE
    nd = od + float(amount)
    d = {
        "amount": float(amount), "oldbalanceOrg": ob, "newbalanceOrig": nb,
        "oldbalanceDest": od, "newbalanceDest": nd, "hour": int(hour), "isNight": int(hour < 8),
        "balanceDiffOrig": ob - nb, "balanceDiffDest": nd - od,
        "origEmptied": int(nb == 0 and ob > 0),
        "errorOrig": nb + amount - ob, "errorDest": od + amount - nd,
        "amountToBalanceRatio": float(amount) / (ob + 1.0),
    }
    for t in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"):
        d[f"type_{t}"] = int(txn_type == t)
    for f in features:
        d.setdefault(f, 0.0)
    return pd.DataFrame([d])[features]


# ── result object ─────────────────────────────────────────────────────────────
@dataclass
class RiskResult:
    score: float                      # final risk 0-100
    level: str                        # SAFE / SUSPICIOUS / CRITICAL
    action: str
    context_score: float              # rule-layer risk 0-100
    ml_score: Optional[float]         # primary-model probability 0-100 (None if not run)
    dt_score: Optional[float] = None
    rf_score: Optional[float] = None
    ml_weight: float = 0.0
    ml_note: str = ""
    txn_type: str = "PAYMENT"
    category_label: str = ""
    age: Optional[int] = None
    drained: bool = False
    reasons: list = field(default_factory=list)   # HTML-safe sentences (most important first)
    factors: list = field(default_factory=list)   # (label, odds multiplier)

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}


# ── main entry point ──────────────────────────────────────────────────────────
def assess(amount: float, category: str, hour: int, balance: Optional[float] = None,
           dob: Optional[date] = None, tx_date: Optional[date] = None,
           state: Optional[str] = None, pin: str = "", models: Optional[dict] = None) -> RiskResult:
    group, base, label = CATEGORIES.get(category, ("merchant", 0.01, "Payment"))
    amount = float(amount)
    txn_type = "PAYMENT" if group == "merchant" else "TRANSFER"
    age = age_on(dob, tx_date)
    drained = balance is not None and balance > 0 and amount >= balance

    odds = base / (1.0 - base)
    factors: list = []
    reasons: list = []
    safe_notes: list = []

    # 1. category --------------------------------------------------------------
    if group == "scam":
        reasons.append(f"<b>Known scam pattern:</b> “{label}” payments are among the most common UPI frauds. Genuine employers and investment firms never ask you to pay first.")
    elif group == "p2p_unknown":
        reasons.append("<b>Unverified payee:</b> deals with unknown UPI IDs (OLX / marketplace) are a favourite of fake-QR and “collect request” scammers.")
    elif group == "p2p_friend":
        safe_notes.append("<b>Personal transfer:</b> low base risk, but UPI payments are irreversible, so confirm the receiver.")
    else:
        safe_notes.append(f"<b>Low-risk category:</b> {label} payments have a very low dispute rate.")

    # 2. time of day -----------------------------------------------------------
    night_mult, note = 1.0, ""
    if hour < 6:
        night_mult, note = (4.0 if group == "p2p_friend" else 3.0), "deep-night hours (12-6 AM), when most fraud happens"
    elif hour < 8:
        night_mult, note = 1.6, "early-morning hours (6-8 AM)"
    elif hour >= 22:
        night_mult, note = 1.4, "late-night hours (after 10 PM)"
    if night_mult > 1.0:
        odds *= night_mult
        factors.append(("Night-time", night_mult))
        if group != "scam":
            reasons.append(f"<b>Off-hours payment:</b> made during {note}.")
    else:
        safe_notes.append("<b>Normal timing:</b> daytime / evening activity.")

    # 3. amount ----------------------------------------------------------------
    amt_mult = 1.0
    for thr, mult, txt in AMOUNT_TIERS[group]:
        if amount >= thr:
            amt_mult = mult
            odds *= mult
            factors.append(("Large amount", mult))
            reasons.append(f"<b>High value:</b> {_fmt(amount)} is {txt}.")
            break
    if amt_mult == 1.0 and group != "scam":
        safe_notes.append(f"<b>Normal amount:</b> {_fmt(amount)} is within the usual range for this category.")

    # 4. age -------------------------------------------------------------------
    if age is not None:
        if age >= 60 and group in ("p2p_unknown", "scam"):
            odds *= 1.8
            factors.append(("Senior citizen", 1.8))
            reasons.append("<b>Vulnerable profile:</b> senior citizens (60+) are the most targeted group for UPI scams.")
        elif age < 18:
            odds *= 1.5
            factors.append(("Minor", 1.5))
            reasons.append("<b>Minor account holder:</b> payments by under-18 users need extra verification.")

    # 5. location --------------------------------------------------------------
    if pin_matches_state(pin, state) is False:
        odds *= 1.5
        factors.append(("PIN-state mismatch", 1.5))
        reasons.append(f"<b>Location mismatch:</b> PIN code {pin} does not belong to {state}.")

    # 6. balance drain on merchant payments (ML is not applied to PAYMENT) ------
    if drained and txn_type == "PAYMENT" and amount >= 5_000:
        odds *= 2.5
        factors.append(("Balance drained", 2.5))
        reasons.append("<b>Balance drain:</b> this payment empties the entire account balance.")

    r_ctx = min(odds / (1.0 + odds), 0.99)

    # 7. ML drain check --------------------------------------------------------
    ml_score = dt_score = rf_score = None
    w = 0.0
    if models is None:
        ml_note = "ML models not loaded"
    elif balance is None:
        ml_note = "Balance not provided - ML drain check skipped"
    elif amount > balance:
        ml_note = "Amount exceeds balance - ML drain check skipped"
    elif txn_type == "PAYMENT":
        ml_note = "Merchant payment - PaySim has no fraud of this type, so ML is not applied"
    else:
        X = models["scaler"].transform(build_feature_row(amount, balance, hour, "TRANSFER", models["features"]).values)
        dt_score = float(models["DecisionTree"].predict_proba(X)[0, 1]) * 100.0
        rf_score = float(models["RandomForest"].predict_proba(X)[0, 1]) * 100.0
        ml_score = dt_score if models["best"] == "DecisionTree" else rf_score
        w = ML_WEIGHT * materiality(amount)
        ml_note = (f"Amount below {_fmt(ML_MIN_AMOUNT)} - ML drain check not weighted" if w == 0.0
                   else f"{models['best']} drain check applied (weight {w:.2f})")
        if drained and w > 0 and ml_score >= 50:
            reasons.append(f"<b>Account-drain pattern:</b> the payment empties your balance to ₹0 - the signature of the fraud cases the models were trained on (Random Forest {rf_score:.0f}%, Decision Tree {dt_score:.0f}%).")
        elif w > 0 and ml_score < 20:
            safe_notes.append(f"<b>Balance stays healthy:</b> models see no account-drain pattern ({_fmt(balance - amount)} would remain).")

    r_ml = (ml_score or 0.0) / 100.0
    score = float(np.clip((1.0 - (1.0 - r_ctx) * (1.0 - w * r_ml)) * 100.0, 0.0, 100.0))
    level = level_of(score)

    if level == "SAFE":
        out_reasons = (safe_notes + [r for r in reasons if "Off-hours" in r or "High value" in r])[:3]
        if not out_reasons:
            out_reasons = ["<b>No risk signals:</b> nothing unusual about this transaction."]
        action = "Allow - safe to proceed"
    else:
        out_reasons = reasons[:4] if reasons else ["<b>Elevated risk:</b> several small risk signals add up."]
        action = ("Verify the receiver by phone before paying" if level == "SUSPICIOUS"
                  else "Block - do not approve this payment")

    return RiskResult(
        score=round(score, 1), level=level, action=action, context_score=round(r_ctx * 100, 1),
        ml_score=None if ml_score is None else round(ml_score, 1),
        dt_score=None if dt_score is None else round(dt_score, 1),
        rf_score=None if rf_score is None else round(rf_score, 1),
        ml_weight=round(w, 3), ml_note=ml_note, txn_type=txn_type, category_label=label, age=age,
        drained=bool(drained), reasons=out_reasons, factors=factors,
    )
