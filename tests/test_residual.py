import datetime as dt
import io

import numpy as np
import pandas as pd
import pytest

from residual import linalg as la
from residual.categorise import Categoriser
from residual.forecast import backtest, backtest_summary, forecast
from residual.insights import day_types, find_leaks
from residual.io import guess_columns, import_expenses, parse_amounts, to_csv_bytes
from residual.sample import generate
from residual.store import MemoryStore, SQLiteStore

TODAY = dt.date(2026, 12, 12)
rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def store():
    s = MemoryStore()
    e, i = generate(TODAY)
    s.replace_all(e, i)
    return s


# ---------------- linear algebra ----------------
def test_qr_and_least_squares_match_numpy():
    X = rng.standard_normal((40, 5))
    y = rng.standard_normal(40)
    Q, R = la.mgs_qr(X)
    assert np.allclose(Q.T @ Q, np.eye(5)) and np.allclose(Q @ R, X)
    assert np.allclose(la.least_squares(X, y), np.linalg.lstsq(X, y, rcond=None)[0])


def test_weighted_and_ridge_least_squares():
    X = np.column_stack([np.ones(30), rng.standard_normal((30, 2))])
    y = rng.standard_normal(30)
    w = rng.uniform(0.1, 2, 30)
    W = np.diag(w)
    ref = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    assert np.allclose(la.weighted_least_squares(X, y, w), ref)
    lam = np.array([0.0, 3.0, 3.0])
    ref_r = np.linalg.solve(X.T @ W @ X + np.diag(lam), X.T @ W @ y)
    assert np.allclose(la.weighted_least_squares(X, y, w, lam), ref_r)


def test_huber_resists_outliers():
    X = np.ones((50, 1))
    y = np.full(50, 100.0)
    y[:3] = 5000.0
    theta, _, _ = la.huber_irls(X, y, np.ones(50))
    assert abs(theta[0] - 100) < 30 < abs(y.mean() - 100)


def test_kmeans_separates_clear_clusters():
    X = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 0.1, (20, 2))])
    labels, _, _ = la.kmeans(X, 2)
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1 and labels[0] != labels[-1]


# ---------------- storage ----------------
def test_store_crud_and_sqlite_roundtrip(tmp_path):
    s = SQLiteStore(tmp_path / "k.db")
    i = s.add_expense("2026-12-01", 250, "Chai & snacks", "chai")
    s.add_income("2026-12-01", 30000)
    s.update_expense(i, amount=300.0)
    s.set_settings(buffer=500.0)
    s2 = SQLiteStore(tmp_path / "k.db")
    assert s2.expenses["amount"].tolist() == [300.0]
    assert s2.settings["buffer"] == 500.0 and s2.income["amount"].sum() == 30000
    s2.delete_expense(i)
    assert len(SQLiteStore(tmp_path / "k.db").expenses) == 0


# ---------------- forecast ----------------
def test_forecast_is_consistent(store):
    f = forecast(store.expenses, store.income, store.bills, store.settings, pd.Period("2026-12"), TODAY)
    assert f.spent_so_far == pytest.approx(store.expenses[store.expenses.date.dt.month == 12]["amount"].sum())
    assert f.low < f.month_end < f.high
    assert f.month_end == pytest.approx(f.spent_so_far + f.pred_variable_remaining + f.upcoming_fixed)
    assert f.status in {"on track", "tight", "short"}
    assert (f.shortfall_day is None) == (f.leftover >= 0) or f.shortfall_day is not None


def test_forecast_works_on_day_one_with_no_history():
    s = MemoryStore()
    s.add_expense("2026-12-01", 200, "Chai & snacks", "chai")
    f = forecast(s.expenses, s.income, s.bills, s.settings, pd.Period("2026-12"), dt.date(2026, 12, 1))
    assert np.isfinite(f.month_end) and f.month_end > 200


def test_what_if_cut_lowers_forecast(store):
    args = (store.expenses, store.income, store.bills, store.settings, pd.Period("2026-12"), TODAY)
    base = forecast(*args)
    cut = forecast(*args, cut_pct={"Eating out & delivery": 50})
    assert cut.month_end < base.month_end


def test_backtest_beats_naive_baseline():
    s = MemoryStore()
    e, i = generate(TODAY, months=8)
    s.replace_all(e, i)
    summ = backtest_summary(backtest(s.expenses, s.income, s.bills, s.settings, today=TODAY))
    assert (summ["model_MAE"] < summ["naive_MAE"]).all()


# ---------------- categoriser, insights, io ----------------
def test_categoriser_handles_spelling_variants():
    c = Categoriser().fit([], [])
    assert c.predict("biriyani")[0] == "Eating out & delivery"
    assert c.predict("kareem to uni")[0] == "Transport"
    assert c.predict("photocopy of notes")[0] == "Study"


def test_categoriser_learns_from_user_labels():
    c = Categoriser().fit(["gym fee", "gym membership"], ["Health", "Health"])
    assert c.predict("gym")[0] == "Health"


def test_leaks_and_day_types(store):
    leaks = find_leaks(store.expenses, pd.Period("2026-12"), TODAY)
    assert all({"title", "detail", "extra"} <= set(x) for x in leaks)
    d = day_types(store.expenses)
    assert set(d["day_type"]) == {"Quiet day", "Everyday", "Splurge day"}


def test_csv_import_guesses_columns_and_categorises():
    raw = pd.DataFrame({"Transaction Date": ["01/12/2026", "02/12/2026"], "Debit": ["Rs 1,200", "150"],
                        "Description": ["foodpanda pizza", "chai"]})
    m = guess_columns(raw)
    out = import_expenses(raw, m)
    assert out["amount"].tolist() == [1200.0, 150.0]
    assert out["category"].tolist() == ["Eating out & delivery", "Chai & snacks"]


def test_jacobi_eigen_solver_matches_numpy():
    B = rng.standard_normal((30, 7))
    S = B.T @ B
    lam, V = la.jacobi_eigh(S)
    assert np.allclose(lam, np.linalg.eigvalsh(S)[::-1])
    assert np.allclose(V.T @ V, np.eye(7)) and np.allclose(V @ np.diag(lam) @ V.T, S)


def test_pca_finds_the_main_direction():
    t = rng.standard_normal(200)
    X = np.column_stack([3 * t, 4 * t]) + rng.normal(0, 0.01, (200, 2))
    scores, V, explained = la.pca(X, 1)
    assert np.allclose(V[:, 0], [0.6, 0.8], atol=0.01) and explained[0] > 0.99 and scores.shape == (200, 1)


def test_qr_rejects_dependent_columns():
    x = rng.standard_normal(20)
    with pytest.raises(np.linalg.LinAlgError):
        la.mgs_qr(np.column_stack([np.ones(20), x, np.zeros(20)]))


def test_forecast_residual_is_orthogonal_to_the_column_space(store):
    sy = forecast(store.expenses, store.income, store.bills, store.settings, pd.Period("2026-12"), TODAY).system
    A, b = la.augmented_system(sy["X"], sy["y"], sy["w"], sy["ridge"])
    assert np.linalg.norm(A.T @ (b - A @ sy["theta"])) < 1e-8 * np.linalg.norm(A) * np.linalg.norm(b)


def test_shortfall_day_is_when_money_actually_ran_out():
    s = MemoryStore()
    s.add_expense("2026-12-02", 40000, "Other", "laptop")
    f = forecast(s.expenses, s.income, s.bills, s.settings, pd.Period("2026-12"), TODAY)
    assert f.shortfall_day == 2


def test_csv_export_import_roundtrip(store):
    raw = pd.read_csv(io.BytesIO(to_csv_bytes(store.expenses)))
    back = import_expenses(raw, guess_columns(raw))
    cols = ["date", "amount", "category", "note", "method", "fixed"]
    key = ["date", "amount", "category", "note", "method"]
    a, b = (d[cols].sort_values(key).reset_index(drop=True) for d in (store.expenses, back))
    assert len(a) == len(b) and all((a[c].values == b[c].values).all() for c in cols)


def test_amount_parsing():
    assert parse_amounts(pd.Series(["Rs. 1,200", "Rs 150.50", "-90", "2500"])).tolist() == [1200, 150.5, 90, 2500]


def test_bulk_add_gives_unique_ids():
    s = MemoryStore()
    s.add_expense("2026-12-01", 100, "Other")
    e, _ = generate(TODAY, months=1)
    s.add_expenses(e)
    assert len(s.expenses) == len(e) + 1 and s.expenses["id"].is_unique
