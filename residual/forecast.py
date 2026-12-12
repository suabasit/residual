"""Month-end forecast, shortfall day, safe-to-spend and status.

Model for everyday (non-fixed) daily spending, fitted by robust weighted least squares:

    spend_day = β₀ + Σ γ_k · weekday_k  (+ δ · this_month)  + extra

* weekday dummies capture weekend splurges (Monday is the baseline, avoiding the dummy trap),
* ``this_month`` shifts the level when this month is running hotter or cooler than usual,
* weights favour recent months, Huber IRLS stops one-off big spends dominating the level,
* ``extra`` adds back the *expected* value of occasional big spends that the robust fit trims.
Fixed bills (mess, mobile package…) are added on their due days.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .linalg import huber_irls

HISTORY_MONTHS = 3
SHIFT_PENALTY = 2.0      # ridge strength on the "this month is different" level, in days of evidence
CURRENT_WEIGHT = 1.0


@dataclass
class Forecast:
    month: pd.Period
    as_of: dt.date
    days_in_month: int
    available: float
    spent_so_far: float
    month_end: float
    low: float
    high: float
    naive: float
    upcoming_fixed: float
    pred_variable_remaining: float
    shortfall_day: int | None
    safe_today: float
    status: str                          # "on track" | "tight" | "short"
    leftover: float
    path: pd.DataFrame = field(repr=False)          # day, actual_cum, forecast_cum, low_cum, high_cum
    remaining_by_category: pd.Series = field(repr=False)
    weekday_effect: pd.Series = field(repr=False)
    model_note: str = ""
    system: dict | None = field(default=None, repr=False)      # the fitted least-squares problem, for "The maths" page


def month_of(d) -> pd.Period:
    return pd.Timestamp(d).to_period("M")


def _daily(exp: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    days = pd.date_range(start, end, freq="D")
    s = exp[(exp["date"] >= start) & (exp["date"] <= end)].groupby("date")["amount"].sum()
    return s.reindex(days, fill_value=0.0)


def _design(days: pd.DatetimeIndex, current_flag: np.ndarray | None) -> np.ndarray:
    wd = days.day_of_week.values
    cols = [np.ones(len(days))] + [(wd == k).astype(float) for k in range(1, 7)]
    if current_flag is not None:
        cols.append(current_flag.astype(float))
    return np.column_stack(cols)


def available_money(income: pd.DataFrame, month: pd.Period, settings: dict) -> float:
    m = income[income["date"].dt.to_period("M") == month]["amount"].sum() if len(income) else 0.0
    return float(m) if m > 0 else float(settings.get("allowance", 0.0))


def forecast(expenses: pd.DataFrame, income: pd.DataFrame, bills: pd.DataFrame, settings: dict,
             month: pd.Period, as_of: dt.date, cut_pct: dict | None = None,
             planned: list[tuple[int, float]] | None = None, calib: float = 1.0) -> Forecast:
    """Forecast the month containing ``as_of``. Only expenses up to ``as_of`` are used.

    ``cut_pct`` maps category → % cut applied to the predicted remaining spend (what-if).
    ``planned`` is a list of (day, amount) extra expenses to add (what-if).
    ``calib`` widens the range by a factor learned from past forecast errors (see ``calibration_factor``).
    """
    cut_pct, planned = cut_pct or {}, planned or []
    start = month.start_time.normalize()
    end = month.end_time.normalize()
    n_days = end.day
    as_of_ts = pd.Timestamp(as_of).normalize()
    D = int((as_of_ts - start).days) + 1
    D = max(1, min(D, n_days))
    exp = expenses[expenses["date"] <= as_of_ts]
    var = exp[~exp["fixed"]]
    month_exp = exp[(exp["date"] >= start)]
    spent = float(month_exp["amount"].sum())
    available = available_money(income, month, settings)
    buffer = float(settings.get("buffer", 0.0))

    # ---------- training rows: up to 3 past months + this month so far ----------
    hist_start = (month - HISTORY_MONTHS).start_time.normalize()
    first_data = var["date"].min() if len(var) else start
    hist_start = max(hist_start, first_data.normalize() if pd.notna(first_data) else start)
    hist = _daily(var, hist_start, start - pd.Timedelta(days=1)) if hist_start < start else pd.Series(dtype=float)
    cur = _daily(var, start, start + pd.Timedelta(days=D - 1))
    has_hist = len(hist) >= 14
    use_shift = has_hist and D >= 3

    system = None
    if not has_hist and D < 3:
        level = float(cur.mean()) if len(cur) else 0.0
        future_days = pd.date_range(start + pd.Timedelta(days=D), end)
        pred = pd.Series(level, index=future_days)
        sigma, wd_eff, note = max(level, 1.0), pd.Series(0.0, index=list("MTWTFSS")), "Too little data: using simple pace"
        sigma_level = 0.5 * level
    else:
        days = hist.index.append(cur.index) if has_hist else cur.index
        y = np.r_[hist.values, cur.values] if has_hist else cur.values
        flag = np.r_[np.zeros(len(hist)), np.ones(len(cur))] if has_hist else None
        months_ago = np.r_[(month - hist.index.to_period("M")).map(lambda x: x.n).values if has_hist else [],
                           np.zeros(len(cur))]
        w = 0.6 ** months_ago
        w[-len(cur):] = 0.5 ** ((D - 1 - np.arange(len(cur))) / 14)        # recent days count more
        w[-len(cur):] *= CURRENT_WEIGHT
        X = _design(days, flag if use_shift else None)
        lam = np.full(X.shape[1], 0.5 * w.sum() / 30)                  # gentle shrinkage of effects towards 0
        lam[0] = 0.0                                                    # never penalise the base level
        if use_shift:
            lam[-1] = SHIFT_PENALTY * CURRENT_WEIGHT * 7               # partial pooling of this month's level
        theta, scale, h = huber_irls(X, y, w, ridge=lam)
        names = ["Base (Monday)", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] + (["This month"] if use_shift else [])
        system = {"X": X, "y": y, "w": w * h, "ridge": lam, "theta": theta, "names": names, "days": days}
        r = y - X @ theta
        extra = float(np.average(np.maximum(r - 1.345 * scale, 0.0), weights=w))
        sigma = float(np.sqrt(np.average(r ** 2, weights=w)))
        # month-to-month uncertainty in the everyday level (how different whole months are)
        if has_hist:
            mm = hist.groupby(hist.index.to_period("M")).mean()
            sigma_between = float(mm.std(ddof=1)) if len(mm) >= 2 else 0.25 * float(mm.mean())
        else:
            sigma_between = 0.25 * float(cur.mean())
        sigma_level = sigma_between / np.sqrt(1 + D / 7)
        future_days = pd.date_range(start + pd.Timedelta(days=D), end)
        Xf = _design(future_days, np.ones(len(future_days)) if use_shift else None)
        pred = pd.Series(np.maximum(Xf @ theta + extra, 0.0), index=future_days)
        wd_eff = pd.Series(np.r_[0.0, theta[1:7]], index=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        note = "Robust weighted least squares (weekday effects" + (", this-month level)" if use_shift else ")")

    # ---------- category split of the predicted remaining everyday spend ----------
    cats_cur = var[var["date"] >= start].groupby("category")["amount"].sum()
    cats_hist = var[(var["date"] >= hist_start) & (var["date"] < start)].groupby("category")["amount"].sum()
    hist_days = max(len(hist), 1)
    blend = cats_cur.add(cats_hist / hist_days * 30, fill_value=0.0)
    shares = blend / blend.sum() if blend.sum() > 0 else pd.Series(dtype=float)
    remaining_var = float(pred.sum())
    by_cat = (shares * remaining_var).sort_values(ascending=False)
    if cut_pct:
        factor_by_cat = pd.Series({c: 1 - cut_pct.get(c, 0) / 100 for c in by_cat.index})
        new_by_cat = by_cat * factor_by_cat
        scale_f = new_by_cat.sum() / by_cat.sum() if by_cat.sum() > 0 else 1.0
        pred = pred * scale_f
        by_cat = new_by_cat
        remaining_var = float(pred.sum())

    # ---------- fixed bills not yet paid ----------
    paid_names = set(month_exp[month_exp["fixed"]]["note"].str.lower())
    fixed_future = pd.Series(0.0, index=pred.index)
    upcoming = 0.0
    for b in bills.itertuples():
        if b.name.lower() in paid_names:
            continue
        due = start + pd.Timedelta(days=int(min(b.day, n_days)) - 1)
        if due > as_of_ts:
            fixed_future[due] += float(b.amount)
            upcoming += float(b.amount)
        # a bill whose due day has passed is assumed paid, even if it was never logged
    for day, amt in planned:
        dd = start + pd.Timedelta(days=int(min(max(day, D + 1), n_days)) - 1)
        if dd in fixed_future.index:
            fixed_future[dd] += float(amt)
            upcoming += float(amt)

    # ---------- path, totals, range ----------
    actual_daily = _daily(month_exp, start, start + pd.Timedelta(days=D - 1))
    actual_cum = actual_daily.cumsum()
    fut_cum = spent + (pred + fixed_future).cumsum()
    month_end = spent + remaining_var + upcoming
    R = len(pred)
    k = np.arange(1, R + 1)
    half = calib * 1.28 * np.sqrt(k * sigma ** 2 + (k * sigma_level) ** 2) if R else np.array([])
    path = pd.DataFrame({"day": np.arange(1, n_days + 1)})
    path["actual_cum"] = np.r_[actual_cum.values, [np.nan] * R]
    path["forecast_cum"] = np.r_[[np.nan] * (D - 1), [spent], fut_cum.values]
    path["low_cum"] = np.r_[[np.nan] * (D - 1), [spent], fut_cum.values - half]
    path["high_cum"] = np.r_[[np.nan] * (D - 1), [spent], fut_cum.values + half]
    low = month_end - (half[-1] if R else 0.0)
    high = month_end + (half[-1] if R else 0.0)

    over = fut_cum[fut_cum > available]
    shortfall = int(over.index[0].day) if len(over) else None
    if spent > available:                                  # already over: report the day it actually happened
        shortfall = int((actual_cum > available).values.argmax()) + 1
    leftover = available - month_end
    days_left = n_days - D + 1                                        # including today
    safe = (available - spent - upcoming - buffer) / days_left if days_left > 0 else 0.0
    status = "short" if leftover < 0 else ("tight" if leftover < buffer else "on track")
    naive = spent / D * n_days

    return Forecast(month=month, as_of=as_of_ts.date(), days_in_month=n_days, available=available,
                    spent_so_far=spent, month_end=month_end, low=low, high=high, naive=naive,
                    upcoming_fixed=upcoming, pred_variable_remaining=remaining_var, shortfall_day=shortfall,
                    safe_today=max(safe, 0.0), status=status, leftover=leftover, path=path,
                    remaining_by_category=by_cat, weekday_effect=wd_eff, model_note=note, system=system)


def backtest(expenses: pd.DataFrame, income: pd.DataFrame, bills: pd.DataFrame, settings: dict,
             cutoffs=(5, 10, 15, 20), today: dt.date | None = None) -> pd.DataFrame:
    """Forecast every complete past month from data up to each cut-off day and compare with the actual total.

    Three baselines are scored next to the model: ``naive`` (spent ÷ days × days in month), ``bill_aware``
    (the same pace, but only for everyday spending, with fixed bills added once) and ``last3`` (the average of
    up to 3 previous months; missing for the first month).
    """
    if not len(expenses):
        return pd.DataFrame()
    today = pd.Timestamp(today or dt.date.today())
    months = sorted(expenses["date"].dt.to_period("M").unique())
    rows = []
    for m in months:
        if m.end_time.normalize() >= today.normalize():
            continue
        in_m = expenses[expenses["date"].dt.to_period("M") == m]
        actual = float(in_m["amount"].sum())
        before = expenses[(expenses["date"].dt.to_period("M") < m) & (expenses["date"].dt.to_period("M") >= m - 3)]
        n_before = before["date"].dt.to_period("M").nunique()
        last3 = float(before["amount"].sum()) / n_before if n_before else np.nan
        for c in cutoffs:
            as_of = (m.start_time + pd.Timedelta(days=c - 1)).date()
            f = forecast(expenses, income, bills, settings, m, as_of)
            everyday = in_m[(in_m["date"] <= pd.Timestamp(as_of)) & ~in_m["fixed"]]["amount"].sum()
            bill_aware = f.spent_so_far + everyday / c * (f.days_in_month - c) + f.upcoming_fixed
            rows.append({"month": str(m), "cutoff_day": c, "actual": actual, "model": f.month_end,
                         "naive": f.naive, "bill_aware": bill_aware, "last3": last3, "low": f.low, "high": f.high})
    df = pd.DataFrame(rows)
    if len(df):
        df["model_err"] = df["model"] - df["actual"]
        df["naive_err"] = df["naive"] - df["actual"]
        df["half"] = (df["high"] - df["model"]).clip(lower=1e-9)
        df["score"] = df["model_err"].abs() / df["half"]
        # leave-one-month-out calibration: each month's range is widened using the *other* months only
        loo = []
        for r in df.itertuples():
            others = df.loc[df["month"] != r.month, "score"]
            q = _calib_from_scores(others)
            loo.append(abs(r.model_err) <= q * r.half)
        df["in_range"] = loo
    return df


def _calib_from_scores(scores: pd.Series, coverage: float = 0.8) -> float:
    if len(scores) < 4:
        return 1.5
    return float(np.clip(np.quantile(scores, coverage), 1.0, 5.0))


def calibration_factor(bt: pd.DataFrame) -> float:
    """Factor that makes the 80% range cover 80% of past forecast errors (split-conformal style)."""
    return _calib_from_scores(bt["score"]) if len(bt) else 1.5


def backtest_summary(bt: pd.DataFrame) -> pd.DataFrame:
    """Average errors per cut-off day. The first month is skipped (no history) unless it is the only one."""
    if not len(bt):
        return pd.DataFrame()
    if bt["last3"].notna().any():                         # compare every method on the same months
        bt = bt.dropna(subset=["last3"])
    g = bt.groupby("cutoff_day")
    out = pd.DataFrame({
        "months": g.size(),
        "model_MAE": g["model_err"].apply(lambda e: e.abs().mean()),
        "naive_MAE": g["naive_err"].apply(lambda e: e.abs().mean()),
        "model_MAPE_%": g.apply(lambda d: (d["model_err"].abs() / d["actual"]).mean() * 100, include_groups=False),
        "naive_MAPE_%": g.apply(lambda d: (d["naive_err"].abs() / d["actual"]).mean() * 100, include_groups=False),
        "bill_aware_MAPE_%": g.apply(lambda d: ((d["bill_aware"] - d["actual"]).abs() / d["actual"]).mean() * 100,
                                     include_groups=False),
        "last3_MAPE_%": g.apply(lambda d: ((d["last3"] - d["actual"]).abs() / d["actual"]).mean() * 100,
                                include_groups=False),
        "range_coverage_%": g["in_range"].mean() * 100,
    })
    return out.round(1)
