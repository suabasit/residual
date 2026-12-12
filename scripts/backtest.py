"""Measure forecast accuracy on past months and save reports/accuracy.json.

Usage:  python scripts/backtest.py            (8 months of seeded sample data)
"""
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from residual.forecast import backtest, backtest_summary, calibration_factor  # noqa: E402
from residual.sample import generate  # noqa: E402
from residual.store import MemoryStore  # noqa: E402

TODAY = dt.date(2026, 12, 12)          # fixed so the report is reproducible

if __name__ == "__main__":
    rows = []
    for seed in (10, 11, 12, 13, 14):  # five synthetic students NOT used while tuning the model
        s = MemoryStore()
        e, i = generate(TODAY, months=8, seed=seed)
        s.replace_all(e, i)
        bt = backtest(s.expenses, s.income, s.bills, s.settings, today=TODAY)
        bt["student"] = seed
        rows.append(bt)
    import pandas as pd

    allbt = pd.concat(rows, ignore_index=True)
    summary = backtest_summary(allbt)
    print(summary.to_string())
    out = {
        "data": "synthetic: 5 students x 7 months (an 8th, the first, only provides history), seed-controlled",
        "calibration_factor": round(calibration_factor(allbt), 2),
        "by_cutoff_day": summary.reset_index().to_dict(orient="records"),
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "accuracy.json").write_text(json.dumps(out, indent=2))
    print("saved reports/accuracy.json")
