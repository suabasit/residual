"""Storage: an in-memory store (demo / tests) and a SQLite-backed store (local use)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from .config import DEFAULT_FIXED_BILLS, DEFAULT_SETTINGS

EXP_COLS = ["id", "date", "amount", "category", "note", "method", "fixed"]
INC_COLS = ["id", "date", "amount", "source"]
BILL_COLS = ["name", "amount", "day", "category"]


def _empty(cols):
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})


class MemoryStore:
    """All data lives in pandas DataFrames. Subclasses add persistence via ``_save``."""

    def __init__(self):
        self.expenses = _empty(EXP_COLS)
        self.income = _empty(INC_COLS)
        self.bills = pd.DataFrame(DEFAULT_FIXED_BILLS, columns=BILL_COLS)
        self.settings = dict(DEFAULT_SETTINGS)
        self._normalise()

    # ---------- helpers ----------
    def _normalise(self):
        e = self.expenses
        e["id"] = pd.to_numeric(e["id"], errors="coerce").astype("Int64")
        e["date"] = pd.to_datetime(e["date"]).dt.normalize()
        e["amount"] = pd.to_numeric(e["amount"], errors="coerce").astype(float)
        e["fixed"] = e["fixed"].fillna(False).astype(bool)
        for c in ["category", "note", "method"]:
            e[c] = e[c].fillna("").astype(str)
        i = self.income
        i["id"] = pd.to_numeric(i["id"], errors="coerce").astype("Int64")
        i["date"] = pd.to_datetime(i["date"]).dt.normalize()
        i["amount"] = pd.to_numeric(i["amount"], errors="coerce").astype(float)
        i["source"] = i["source"].fillna("").astype(str)
        b = self.bills
        b["amount"] = pd.to_numeric(b["amount"], errors="coerce").astype(float)
        b["day"] = pd.to_numeric(b["day"], errors="coerce").fillna(1).astype(int).clip(1, 28)

    def _next_id(self, df) -> int:
        return int(df["id"].max()) + 1 if len(df) and df["id"].notna().any() else 1

    def _save(self):
        """No-op for the in-memory store."""

    # ---------- expenses ----------
    def add_expense(self, date, amount, category, note="", method="Cash", fixed=False) -> int:
        new_id = self._next_id(self.expenses)
        row = pd.DataFrame([{"id": new_id, "date": pd.Timestamp(date).normalize(), "amount": float(amount),
                             "category": category, "note": note, "method": method, "fixed": bool(fixed)}])
        self.expenses = pd.concat([self.expenses, row], ignore_index=True) if len(self.expenses) else row
        self._normalise()
        self._save()
        return new_id

    def add_expenses(self, rows: pd.DataFrame):
        """Append many expenses with a single save."""
        new = rows.copy()
        first = self._next_id(self.expenses)
        new["id"] = range(first, first + len(new))
        self.expenses = pd.concat([self.expenses, new[EXP_COLS]], ignore_index=True) if len(self.expenses) \
            else new[EXP_COLS].reset_index(drop=True)
        self._normalise()
        self._save()

    def update_expense(self, exp_id: int, **fields):
        idx = self.expenses.index[self.expenses["id"] == exp_id]
        for k, v in fields.items():
            if k in EXP_COLS and k != "id":
                self.expenses.loc[idx, k] = v
        self._normalise()
        self._save()

    def delete_expense(self, exp_id: int):
        self.expenses = self.expenses[self.expenses["id"] != exp_id].reset_index(drop=True)
        self._save()

    # ---------- income ----------
    def add_income(self, date, amount, source="Allowance") -> int:
        new_id = self._next_id(self.income)
        row = pd.DataFrame([{"id": new_id, "date": pd.Timestamp(date).normalize(), "amount": float(amount),
                             "source": source}])
        self.income = pd.concat([self.income, row], ignore_index=True) if len(self.income) else row
        self._normalise()
        self._save()
        return new_id

    def delete_income(self, inc_id: int):
        self.income = self.income[self.income["id"] != inc_id].reset_index(drop=True)
        self._save()

    # ---------- settings and bills ----------
    def set_settings(self, **kw):
        self.settings.update(kw)
        self._save()

    def set_bills(self, bills: pd.DataFrame):
        self.bills = bills[BILL_COLS].dropna(subset=["name", "amount"]).reset_index(drop=True)
        self._normalise()
        self._save()

    # ---------- bulk ----------
    def replace_all(self, expenses: pd.DataFrame, income: pd.DataFrame | None = None):
        exp = expenses.copy()
        if "id" not in exp or exp["id"].isna().all():
            exp["id"] = range(1, len(exp) + 1)
        for c in EXP_COLS:
            if c not in exp:
                exp[c] = False if c == "fixed" else ""
        self.expenses = exp[EXP_COLS].reset_index(drop=True)
        if income is not None:
            inc = income.copy()
            if "id" not in inc or inc["id"].isna().all():
                inc["id"] = range(1, len(inc) + 1)
            self.income = inc[INC_COLS].reset_index(drop=True)
        self._normalise()
        self._save()

    def clear(self):
        self.expenses, self.income = _empty(EXP_COLS), _empty(INC_COLS)
        self._normalise()
        self._save()


class SQLiteStore(MemoryStore):
    """Same interface; every change is written to a local SQLite file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__()
        self._load()

    def _load(self):
        with closing(sqlite3.connect(self.path)) as con, con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "expenses" in tables:
                self.expenses = pd.read_sql("SELECT * FROM expenses", con)
            if "income" in tables:
                self.income = pd.read_sql("SELECT * FROM income", con)
            if "bills" in tables:
                self.bills = pd.read_sql("SELECT * FROM bills", con)
            if "settings" in tables:
                row = con.execute("SELECT value FROM settings WHERE key='settings'").fetchone()
                if row:
                    self.settings.update(json.loads(row[0]))
        self._normalise()

    def _save(self):
        with closing(sqlite3.connect(self.path)) as con, con:
            e = self.expenses.copy()
            e["date"] = e["date"].dt.strftime("%Y-%m-%d")
            e["fixed"] = e["fixed"].astype(int)
            e.to_sql("expenses", con, if_exists="replace", index=False)
            i = self.income.copy()
            i["date"] = i["date"].dt.strftime("%Y-%m-%d")
            i.to_sql("income", con, if_exists="replace", index=False)
            self.bills.to_sql("bills", con, if_exists="replace", index=False)
            con.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("INSERT OR REPLACE INTO settings VALUES ('settings', ?)", (json.dumps(self.settings),))
