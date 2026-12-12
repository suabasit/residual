"""Leak detection and spending-pattern discovery."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import CATEGORIES, money
from .linalg import kmeans, pca


def month_slice(expenses: pd.DataFrame, month: pd.Period, as_of: dt.date | None = None) -> pd.DataFrame:
    e = expenses[expenses["date"].dt.to_period("M") == month]
    if as_of is not None:
        e = e[e["date"] <= pd.Timestamp(as_of)]
    return e


def find_leaks(expenses: pd.DataFrame, month: pd.Period, as_of: dt.date, cur: str = "Rs", top: int = 5) -> list[dict]:
    """Plain-English money leaks for the month so far, ranked by extra cost.

    * **Above usual:** a category on pace to cost well above its average of the previous 3 months.
    * **Small but frequent:** many small purchases that add up (e.g. chai ×38).
    * **Weekend effect:** weekend days cost much more than weekdays.
    """
    var = expenses[~expenses["fixed"]]
    as_of_ts = pd.Timestamp(as_of)
    cur_m = month_slice(var, month, as_of)
    day = as_of_ts.day
    n_days = month.days_in_month
    leaks = []

    prev = var[(var["date"].dt.to_period("M") < month) & (var["date"].dt.to_period("M") >= month - 3)]
    n_prev = prev["date"].dt.to_period("M").nunique()
    if n_prev:
        usual = prev.groupby("category")["amount"].sum() / n_prev
        monthly = prev.groupby([prev["date"].dt.to_period("M"), "category"])["amount"].sum().unstack(fill_value=0)
        sd = monthly.std(ddof=1) if n_prev >= 2 else usual * 0.3
        pace = cur_m.groupby("category")["amount"].sum() / day * n_days
        for cat, p in pace.items():
            u = float(usual.get(cat, 0.0))
            if u <= 0 or p < 600:
                continue
            extra = p - u
            z = extra / max(float(sd.get(cat, u * 0.3)), u * 0.15, 1.0)
            if extra > 0 and (extra / u > 0.25) and z > 1.0:
                leaks.append({"kind": "Above usual", "category": cat, "extra": float(extra),
                              "title": f"{cat} is {extra / u * 100:.0f}% above your usual",
                              "detail": f"At this pace it costs {money(p, cur)} this month vs your usual "
                                        f"{money(u, cur)}: about {money(extra, cur)} extra."})

    small = cur_m[cur_m["amount"] <= 250]
    if len(small):
        g = small.groupby("category")["amount"].agg(["count", "sum"])
        for cat, r in g.iterrows():
            proj = r["sum"] / day * n_days
            if r["count"] >= max(8, day * 0.6) and proj >= 1500:
                leaks.append({"kind": "Small but frequent", "category": cat, "extra": float(proj * 0.3),
                              "title": f"{cat}: {int(r['count'])} small buys = {money(r['sum'], cur)} so far",
                              "detail": f"Heading for about {money(proj, cur)} this month. Cutting a third "
                                        f"saves {money(proj * 0.3, cur)}."})

    if day >= 7:
        daily = cur_m.groupby("date")["amount"].sum().reindex(pd.date_range(month.start_time, as_of_ts), fill_value=0)
        wk = daily[daily.index.day_of_week >= 4].mean()
        wd = daily[daily.index.day_of_week < 4].mean()
        if wd > 0 and wk > 1.6 * wd:
            weekends_left = sum(1 for d in pd.date_range(as_of_ts + pd.Timedelta(days=1), month.end_time)
                                if d.weekday() >= 4)
            leaks.append({"kind": "Weekend effect", "category": "All", "extra": float((wk - wd) * weekends_left),
                          "title": f"Fri–Sun cost {wk / wd:.1f}× a normal day",
                          "detail": f"Weekend days average {money(wk, cur)} vs {money(wd, cur)} on weekdays. "
                                    f"{weekends_left} weekend days are left this month."})
    return sorted(leaks, key=lambda d: -d["extra"])[:top]


def day_matrix(expenses: pd.DataFrame) -> pd.DataFrame:
    """One row per day, one column per category: everyday spending, with zero-spend days filled in."""
    var = expenses[~expenses["fixed"]]
    if not len(var):
        return pd.DataFrame()
    pivot = var.pivot_table(index="date", columns="category", values="amount", aggfunc="sum", fill_value=0.0)
    pivot = pivot.reindex(pd.date_range(pivot.index.min(), pivot.index.max()), fill_value=0.0)
    return pivot[[c for c in CATEGORIES if c in pivot.columns]]


def spending_components(expenses: pd.DataFrame):
    """PCA of the log-scaled day × category matrix.

    Returns ``(scores, directions, explained)``, or ``None`` with under 2 categories or 15 days of data.
    """
    M = day_matrix(expenses)
    if M.shape[1] < 2 or len(M) < 15:
        return None
    scores, V, explained = pca(np.log1p(M.values), 2)
    names = ["Direction 1", "Direction 2"]
    return pd.DataFrame(scores, index=M.index, columns=names), pd.DataFrame(V, index=M.columns, columns=names), explained


def day_types(expenses: pd.DataFrame, k: int = 3, seed: int = 946) -> pd.DataFrame:
    """Cluster days by their category spending (log scale) with our k-means and give each cluster a name."""
    var = expenses[~expenses["fixed"]]
    if var["date"].nunique() < k * 5:
        return pd.DataFrame()
    pivot = day_matrix(expenses)
    days, cats = pivot.index, list(pivot.columns)
    X = np.log1p(pivot.values)
    labels, C, _ = kmeans(X, k, seed=seed)
    totals = pivot.sum(axis=1).values
    order = np.argsort([totals[labels == j].mean() if np.any(labels == j) else 0 for j in range(k)])
    names = {}
    for rank, j in enumerate(order):
        top_cat = pd.Series(np.expm1(C[j]), index=cats).idxmax()
        if rank == 0:
            names[j] = "Quiet day"
        elif rank == k - 1:
            names[j] = "Splurge day"
        else:
            names[j] = "Everyday" if k == 3 else f"Mostly {top_cat.lower()}"
    out = pd.DataFrame({"date": days, "total": totals, "cluster": labels})
    out["day_type"] = out["cluster"].map(names)
    return out
