"""Sanity tests for the risk engine.  Run:  python tests/test_risk_engine.py   (or pytest)"""
import sys, warnings
from datetime import date
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from risk_engine import MERCHANT_CATEGORIES as C, assess, load_models, valid_mobile, pin_matches_state, age_on

SHOP, FOOD, GROC, TRAV, UTIL, ENT, FRIEND, UNKNOWN, WFH, INVEST = C
M = load_models()
T = date(2026, 11, 29)


def run(amount, cat, hour, bal, **kw):
    return assess(amount, cat, hour, bal, models=M, tx_date=T, **kw)


# (description, args, expected level)
CASES = [
    ("small shopping, daytime",          (2500, SHOP, 11, 40000),     "SAFE"),
    ("utility bill at 2 AM",             (500, UTIL, 2, 8000),        "SAFE"),
    ("friend Rs 2,000 daytime",          (2000, FRIEND, 11, 30000),   "SAFE"),
    ("friend Rs 60,000 afternoon",       (60000, FRIEND, 14, 300000), "SAFE"),
    ("friend Rs 60,000 at 3 AM",         (60000, FRIEND, 3, 300000),  "SUSPICIOUS"),
    ("friend Rs 5 lakh at 3 AM",         (500000, FRIEND, 3, 900000), "CRITICAL"),
    ("friend: whole balance drained",    (15000, FRIEND, 11, 15000),  "SUSPICIOUS"),
    ("friend: tiny balance, tiny amount", (200, FRIEND, 10, 200),     "SAFE"),
    ("OLX / unknown payee Rs 500",       (500, UNKNOWN, 11, 20000),   "SUSPICIOUS"),
    ("unknown payee, drained, 3 AM",     (60000, UNKNOWN, 3, 60000),  "CRITICAL"),
    ("work-from-home scam Rs 100",       (100, WFH, 11, 5000),        "CRITICAL"),
    ("work-from-home scam Rs 15,000",    (15000, WFH, 11, 80000),     "CRITICAL"),
    ("investment scheme Rs 2 lakh",      (200000, INVEST, 3, 500000), "CRITICAL"),
    ("shopping Rs 9 lakh at 3 AM",       (900000, SHOP, 3, 1000000),  "SUSPICIOUS"),
]


def test_levels():
    bad = []
    for name, args, expect in CASES:
        r = run(*args)
        if r.level != expect:
            bad.append(f"{name}: got {r.level} ({r.score}), expected {expect}")
    assert not bad, "\n".join(bad)


def test_monotonic_night_and_amount():
    assert run(60000, FRIEND, 3, 300000).score > run(60000, FRIEND, 14, 300000).score
    assert run(150000, FRIEND, 14, 900000).score > run(5000, FRIEND, 14, 900000).score


def test_scam_category_never_safe():
    for cat in (WFH, INVEST):
        for amt in (100, 5000, 100000):
            assert run(amt, cat, 12, 500000).level == "CRITICAL"


def test_drain_raises_risk_for_transfers():
    assert run(20000, FRIEND, 11, 20000).score > run(20000, FRIEND, 11, 200000).score + 30


def test_helpers():
    assert valid_mobile("9876543210") and not valid_mobile("1234456789") and not valid_mobile("9999999999")
    assert pin_matches_state("380051", "Gujarat") is True and pin_matches_state("110001", "Gujarat") is False
    assert age_on(date(2000, 5, 26), date(2026, 11, 29)) == 26


def test_age_and_location_raise_risk():
    base = run(8000, UNKNOWN, 12, 90000).score
    assert run(8000, UNKNOWN, 12, 90000, dob=date(1955, 1, 1), state="Gujarat", pin="380051").score > base
    assert run(8000, UNKNOWN, 12, 90000, state="Gujarat", pin="110001").score > base


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
    print("All tests passed")
