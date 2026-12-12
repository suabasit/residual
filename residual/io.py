"""CSV import and export."""
from __future__ import annotations

import io

import pandas as pd

from .categorise import Categoriser
from .config import CATEGORIES

ALIASES = {
    "date": ["date", "day", "transaction date", "txn date", "time", "datetime"],
    "amount": ["amount", "amt", "price", "cost", "debit", "spent", "value", "rs", "pkr", "bdt"],
    "note": ["note", "notes", "description", "details", "item", "narration", "remarks", "title"],
    "category": ["category", "type", "tag"],
    "fixed": ["fixed", "recurring"],
    "method": ["method", "payment", "payment method", "mode", "account"],
}


def guess_columns(df: pd.DataFrame) -> dict:
    low = {c.lower().strip(): c for c in df.columns}
    out = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in low:
                out[key] = low[n]
                break
    return out


def parse_dates(s: pd.Series, dayfirst: bool = True) -> pd.Series:
    """Parse dates row by row. ISO dates (2026-12-01) are always year-month-day; others follow ``dayfirst``."""
    text = s.astype(str).str.strip()
    iso = text.str.match(r"\d{4}-\d{1,2}-\d{1,2}")
    out = pd.to_datetime(text.where(iso), errors="coerce", format="mixed", utc=True)
    other = pd.to_datetime(text.where(~iso), errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
    return out.fillna(other).dt.tz_localize(None).dt.normalize()


def parse_amounts(s: pd.Series) -> pd.Series:
    """First number in each cell, ignoring currency text, signs and thousands commas ("Rs. 1,200" → 1200)."""
    num = s.astype(str).str.replace(",", "", regex=False).str.extract(r"(\d+(?:\.\d+)?|\.\d+)", expand=False)
    return pd.to_numeric(num, errors="coerce")


def import_expenses(df: pd.DataFrame, mapping: dict, categoriser: Categoriser | None = None,
                    dayfirst: bool = True) -> pd.DataFrame:
    """Turn any CSV into Residual's expense table. Missing categories are filled by the categoriser.

    Rows without a readable date or a positive amount are dropped.
    """
    out = pd.DataFrame(index=df.index)
    out["date"] = parse_dates(df[mapping["date"]], dayfirst)
    out["amount"] = parse_amounts(df[mapping["amount"]])
    out["note"] = df[mapping["note"]].fillna("").astype(str) if mapping.get("note") else ""
    out["method"] = df[mapping["method"]].fillna("").astype(str) if mapping.get("method") else "Cash"
    cat = categoriser or Categoriser().fit([], [])
    given = df[mapping["category"]].fillna("").astype(str).str.strip() if mapping.get("category") else [""] * len(df)
    known = {c.lower(): c for c in CATEGORIES}                  # unknown or blank categories are auto-detected
    out["category"] = [known.get(g.lower()) or cat.predict(n)[0] for g, n in zip(given, out["note"], strict=True)]
    out["fixed"] = (df[mapping["fixed"]].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
                    if mapping.get("fixed") else False)
    out = out.dropna(subset=["date", "amount"])
    out = out[out["amount"] > 0].sort_values("date").reset_index(drop=True)
    out.insert(0, "id", range(1, len(out) + 1))
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    d = df.copy()
    if "date" in d:
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    d.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
