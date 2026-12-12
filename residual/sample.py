"""Realistic synthetic student spending (seeded). Used for the demo, tests and screenshots."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import DEFAULT_FIXED_BILLS, SEED

NOTES = {
    "Chai & snacks": ["chai", "chai at dhaba", "chai + paratha", "samosa", "biscuits", "cold drink", "chips",
                      "chai and pakora", "juice", "tea with friends", "anda paratha", "coffee"],
    "Eating out & delivery": ["biryani", "foodpanda order", "pizza with friends", "burger", "shawarma",
                              "karahi dinner", "broast", "zinger burger", "cafe dinner", "kfc", "fries and shake"],
    "Transport": ["careem to campus", "indrive to saddar", "rickshaw", "bus fare", "metro bus", "bykea ride",
                  "uber home", "rickshaw to market", "careem to f-6", "indrive airport"],
    "Study": ["photocopy notes", "printouts", "book shop", "calculator", "stationery", "lab manual",
              "assignment prints", "past papers prints"],
    "Shopping": ["new shirt", "shoes", "daraz order", "sweater", "toiletries", "bedsheet", "jeans"],
    "Outings & fun": ["cinema", "outing with friends", "bowling", "trip to murree", "gaming zone", "birthday treat",
                      "f-9 park picnic", "concert ticket"],
    "Health": ["medicine", "pharmacy", "panadol", "doctor fee", "vitamins"],
    "Mobile & internet": ["easyload", "data bundle", "netflix share"],
    "Other": ["haircut", "gift", "donation", "repairs"],
}


def _month_starts(today: dt.date, n_past: int):
    first = today.replace(day=1)
    out = []
    y, m = first.year, first.month
    for _ in range(n_past):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(dt.date(y, m, 1))
    return sorted(out) + [first]


def generate(today: dt.date | None = None, months: int = 6, allowance: float = 35000.0, seed: int = SEED):
    """Return ``(expenses, income)`` DataFrames: ``months`` full past months plus the current month to ``today``."""
    today = today or dt.date.today()
    rng = np.random.default_rng(seed)
    starts = _month_starts(today, months)
    splurge = {starts[1], starts[-2]} if months >= 3 else set()      # two "overspender" months
    rows, inc = [], []

    def add(day, cat, amt, note=None, method=None, fixed=False):
        rows.append({"date": pd.Timestamp(day), "amount": float(round(amt / 10) * 10), "category": cat,
                     "note": note or str(rng.choice(NOTES[cat])),
                     "method": method or str(rng.choice(["Cash", "Cash", "Cash", "JazzCash", "Easypaisa", "Card"])),
                     "fixed": fixed})

    for ms in starts:
        last = (pd.Timestamp(ms) + pd.offsets.MonthEnd(0)).date()
        end = min(last, today) if ms == starts[-1] else last
        heavy = 1.4 if ms in splurge else 1.0
        inc.append({"date": pd.Timestamp(ms), "amount": allowance, "source": "Allowance from home"})
        for b in DEFAULT_FIXED_BILLS:
            d = ms.replace(day=b["day"])
            if d <= end:
                add(d, b["category"], b["amount"], b["name"], "Cash", True)
        big_days = set(rng.choice(range(1, last.day + 1), size=2, replace=False))
        for day in pd.date_range(ms, end):
            wkend = day.weekday() >= 4                                   # Fri, Sat, Sun
            late = day.day > 22                                          # money gets tighter late in the month
            for _ in range(rng.poisson(1.7)):
                add(day, "Chai & snacks", rng.uniform(50, 180))
            if rng.random() < (0.55 if wkend else 0.18) * heavy * (0.7 if late else 1):
                add(day, "Eating out & delivery", rng.uniform(450, 1300) * (heavy ** 0.5))
            if rng.random() < 0.25:
                add(day, "Transport", rng.uniform(120, 520))
            if rng.random() < 0.05:
                add(day, "Study", rng.uniform(150, 1200))
            if rng.random() < 0.03:
                add(day, "Health", rng.uniform(150, 900))
            if rng.random() < 0.03:
                add(day, "Mobile & internet", rng.uniform(100, 500))
            if rng.random() < 0.02:
                add(day, "Other", rng.uniform(200, 800))
            if day.day in big_days:
                cat = "Outings & fun" if (wkend or rng.random() < 0.5) else "Shopping"
                add(day, cat, rng.uniform(1500, 3500) * heavy)
    exp = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    exp.insert(0, "id", range(1, len(exp) + 1))
    income = pd.DataFrame(inc)
    income.insert(0, "id", range(1, len(income) + 1))
    return exp, income
