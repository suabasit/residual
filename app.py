"""Residual: know your month-end before it arrives.  Run with:  streamlit run app.py"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from residual import linalg as la
from residual.categorise import Categoriser
from residual.config import CATEGORIES, CURRENCIES, METHODS, money
from residual.forecast import backtest, backtest_summary, calibration_factor, forecast
from residual.insights import day_types, find_leaks, spending_components
from residual.io import guess_columns, import_expenses, to_csv_bytes
from residual.sample import generate
from residual.store import MemoryStore, SQLiteStore

st.set_page_config(page_title="Residual · month-end money predictor", page_icon="💸", layout="wide")

ROOT = Path(__file__).resolve().parent
DEMO = os.environ.get("RESIDUAL_DEMO") == "1" or Path("/mount/src").exists()   # Streamlit Cloud → demo mode
REPO_URL = "https://github.com/suabasit/residual"
TODAY = dt.date.today()
COLORS = {"actual": "#4fd1c5", "forecast": "#f5b94a", "money": "#a78bfa", "bad": "#ff7d93", "good": "#6ee7a0"}
DAY_COLORS = {"Quiet day": "#199e70", "Everyday": "#9085e9", "Splurge day": "#e66767"}
METHOD_COLORS = {"Residual": "#3987e5", "Simple pace": "#d95926", "Pace, bills handled": "#199e70",
                 "Average of last 3 months": "#c98500"}
CAT_COLORS = dict(zip(CATEGORIES, (px.colors.qualitative.Pastel + px.colors.qualitative.Set3)[:len(CATEGORIES)], strict=True))


# ------------------------------------------------------------------ store
def get_store():
    if "store" not in st.session_state:
        if DEMO:
            s = MemoryStore()
            e, i = generate(TODAY)
            s.replace_all(e, i)
        else:
            s = SQLiteStore(ROOT / "data" / "residual.db")
        st.session_state.store = s
    return st.session_state.store


S = get_store()
CUR = S.settings.get("currency", "Rs")


def fmt(x):
    return money(x, CUR)


def data_key():
    """Fingerprint of everything the forecast depends on, so any edit refreshes the cached results."""
    tables = [int(pd.util.hash_pandas_object(d, index=False).sum()) for d in (S.expenses, S.income, S.bills) if len(d)]
    return str((tables, len(S.expenses), len(S.income), len(S.bills), sorted(S.settings.items()), TODAY))


# Arguments starting with "_" are not part of Streamlit's cache key, so ``key`` must not have an underscore:
# the cache is shared by every visitor, and their data must not be mixed up.
@st.cache_data(show_spinner=False, max_entries=50)
def _calib(key, _e, _i, _b, _s):
    bt = backtest(_e, _i, _b, _s, today=TODAY)
    return (calibration_factor(bt) if len(bt) else 1.5), bt


def get_calib():
    return _calib(data_key(), S.expenses, S.income, S.bills, S.settings)


@st.cache_resource(show_spinner=False, max_entries=20)
def _categoriser(notes, cats):
    return Categoriser().fit(notes, cats)


def get_categoriser():
    e = S.expenses
    return _categoriser(tuple(e["note"]), tuple(e["category"]))


def style(fig, h=380):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""))
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.title("💸 Residual")
st.sidebar.caption("Know your month-end before it arrives")
PAGES = ["Dashboard", "Add expense", "Leaks & insights", "What-if", "History", "Accuracy", "The maths", "Settings & data"]
page = st.sidebar.radio("Go to", PAGES, label_visibility="collapsed")

months = sorted(set(S.expenses["date"].dt.to_period("M")) | {pd.Period(TODAY, "M")}) if len(S.expenses) \
    else [pd.Period(TODAY, "M")]
month = st.sidebar.selectbox("Month", months[::-1], format_func=lambda p: p.strftime("%B %Y"))
is_current = month == pd.Period(TODAY, "M")
if is_current:
    as_of = TODAY
else:
    day = st.sidebar.slider("Time travel: pretend today is day", 1, month.days_in_month,
                            min(15, month.days_in_month),
                            help="See what Residual would have predicted mid-month, and compare with what happened.")
    as_of = (month.start_time + pd.Timedelta(days=day - 1)).date()

st.sidebar.divider()
if DEMO:
    st.sidebar.info("**Demo mode:** sample student data. Your changes last only for this browser session. "
                    "Use *Settings & data* to upload or download your own CSV.")
else:
    st.sidebar.success("Your data is saved locally in `data/residual.db` and never leaves this computer.")
st.sidebar.caption(f"Designed and built by **Ahmad Basit** · [Source code]({REPO_URL})")

calib, BT = get_calib()


def run_forecast(**kw):
    return forecast(S.expenses, S.income, S.bills, S.settings, month, as_of, calib=calib, **kw)


def status_banner(f):
    if f.status == "short":
        gap = -f.leftover
        days_left = f.days_in_month - pd.Timestamp(f.as_of).day + 1
        gone = f.spent_so_far > f.available
        head = f"Money ran out on day {f.shortfall_day}" if gone else f"Money runs out on day {f.shortfall_day}"
        if gone:
            st.error(f"### 🔴 {head}\nYou've already spent **{fmt(f.spent_so_far - f.available)}** more than you had, and "
                     f"you're heading for **{fmt(gap)} short** by month-end.")
            return
        st.error(f"### 🔴 {head}\n"
                 f"At this pace you'll be **{fmt(gap)} short** by month-end. "
                 f"Spend about **{fmt(gap / max(days_left, 1))} less per day** to make it.")
    elif f.status == "tight":
        st.warning(f"### 🟡 Tight month\nYou'll probably finish with **{fmt(f.leftover)}** left, below your "
                   f"{fmt(S.settings.get('buffer', 0))} safety buffer.")
    else:
        st.success(f"### 🟢 On track\nYou should finish the month with about **{fmt(f.leftover)}** to spare.")


def path_chart(f, compare: pd.DataFrame | None = None, title="This month: spent so far and where it's heading"):
    p = f.path
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["day"], y=p["high_cum"], mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=p["day"], y=p["low_cum"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(245,185,74,.15)", name="likely range (80%)"))
    fig.add_trace(go.Scatter(x=p["day"], y=p["forecast_cum"], mode="lines", name="forecast",
                             line=dict(color=COLORS["forecast"], dash="dash", width=3)))
    fig.add_trace(go.Scatter(x=p["day"], y=p["actual_cum"], mode="lines+markers", name="spent so far",
                             line=dict(color=COLORS["actual"], width=3), marker=dict(size=4)))
    if compare is not None:
        fig.add_trace(go.Scatter(x=compare["day"], y=compare["cum"], mode="lines", name="what actually happened",
                                 line=dict(color="white", width=1.5, dash="dot")))
    fig.add_hline(y=f.available, line_color=COLORS["money"], line_width=2,
                  annotation_text=f"money for the month: {fmt(f.available)}", annotation_position="top left")
    if f.shortfall_day:
        fig.add_vline(x=f.shortfall_day, line_color=COLORS["bad"], line_dash="dot",
                      annotation_text=f"runs out: day {f.shortfall_day}")
    fig.update_layout(title=title, xaxis_title="day of month", yaxis_title=f"cumulative spend ({CUR})")
    return style(fig, 430)


# ================================================================== DASHBOARD
if page == "Dashboard":
    st.title(f"{month.strftime('%B %Y')}")
    if not len(S.expenses):
        st.info("No expenses yet. Add your first one on **Add expense**, or load the demo data under "
                "**Settings & data**.")
        st.stop()
    f = run_forecast()
    if not is_current:
        st.caption(f"⏪ Time travel: Residual only sees data up to **{f.as_of:%d %b}**, exactly what it would "
                   "have known that day. The dotted white line shows what really happened.")
    status_banner(f)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spent so far", fmt(f.spent_so_far), help="Everything logged this month up to today")
    c2.metric("Predicted month-end", fmt(f.month_end), help=f"80% range: {fmt(f.low)} – {fmt(f.high)}")
    c3.metric("Money left now", fmt(f.available - f.spent_so_far))
    c4.metric("Safe to spend today", fmt(f.safe_today),
              help="(money left − bills still due − safety buffer) ÷ days left, including today")
    cmp = None
    if not is_current:
        full = S.expenses[S.expenses["date"].dt.to_period("M") == month]
        d = full.groupby(full["date"].dt.day)["amount"].sum().reindex(range(1, month.days_in_month + 1),
                                                                         fill_value=0).cumsum()
        cmp = pd.DataFrame({"day": d.index, "cum": d.values})
        st.caption(f"Actual month-end: **{fmt(d.iloc[-1])}** · Residual predicted **{fmt(f.month_end)}** · "
                   f"simple pace method predicted **{fmt(f.naive)}**")
    st.plotly_chart(path_chart(f, cmp), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Where the rest of the month's money goes")
        rb = f.remaining_by_category[f.remaining_by_category > 1]
        if f.upcoming_fixed > 0:
            rb = pd.concat([rb, pd.Series({"Bills still due": f.upcoming_fixed})]).sort_values()
        if len(rb):
            fig = px.bar(x=rb.values, y=rb.index, orientation="h", labels={"x": CUR, "y": ""},
                         color=rb.index, color_discrete_map=CAT_COLORS | {"Bills still due": COLORS["money"]})
            fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig, 340), width="stretch")
        else:
            st.info("Nothing left to predict: the month is over.")
    with right:
        st.subheader("Your spending week")
        wd = f.weekday_effect
        fig = px.bar(x=wd.index, y=wd.values, labels={"x": "", "y": f"extra vs Monday ({CUR})"},
                     color=wd.values, color_continuous_scale=["#4fd1c5", "#f5b94a", "#ff7d93"])
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig, 340), width="stretch")
    with st.expander("How is this calculated?"):
        st.markdown(f"""
* **Model:** {f.model_note}. It learns your normal daily spending for each weekday from the last 3 months plus
  this month so far, giving recent days more weight. One-off big spends are down-weighted (Huber regression), then
  their *average* cost is added back so the forecast isn't too optimistic.
* **Bills still due** ({fmt(f.upcoming_fixed)}) are added on their due dates (see *Settings & data*).
* **Likely range:** widened by ×{calib:.2f}, learned from how wrong past forecasts were on your own data,
  so that about 80% of months land inside it.
* **Simple pace method** (spent so far ÷ days passed × days in month) would say **{fmt(f.naive)}**.
  It overreacts to big early bills like the mess fee.
""")

# ================================================================== ADD EXPENSE
elif page == "Add expense":
    st.title("Add expense")
    cat_model = get_categoriser()
    with st.form("add", clear_on_submit=True):
        c1, c2 = st.columns([1, 2])
        amount = c1.number_input(f"Amount ({CUR})", min_value=0.0, step=50.0, value=None, placeholder="e.g. 250")
        note = c2.text_input("What was it?", placeholder="e.g. chai with friends, careem to campus, biryani")
        c3, c4, c5 = st.columns(3)
        date = c3.date_input("Date", value=min(TODAY, month.end_time.date()) if not is_current else TODAY)
        cat_choice = c4.selectbox("Category", ["✨ Auto-detect"] + CATEGORIES)
        method = c5.selectbox("Paid with", METHODS)
        fixed = st.checkbox("This is a fixed monthly bill (mess, rent, package…)")
        ok = st.form_submit_button("Add expense", type="primary", width="stretch")
    if ok:
        if not amount:
            st.error("Enter an amount.")
        else:
            if cat_choice == "✨ Auto-detect":
                cat, conf, how = cat_model.predict(note)
                msg = f" · auto-detected as **{cat}** ({how}, {conf * 100:.0f}% sure)"
            else:
                cat, msg = cat_choice, ""
            S.add_expense(date, amount, cat, note, method, fixed)
            st.success(f"Added {fmt(amount)} for *{note or cat}*{msg}. You can fix the category under **History**.")
    st.subheader("Try the auto-categoriser")
    probe = st.text_input("Type any note", "kareem to uni", key="probe")
    if probe:
        cat, conf, how = cat_model.predict(probe)
        st.write(f"→ **{cat}** · {conf * 100:.0f}% confidence · via {how}")
        st.caption("It compares your note with every labelled note it has seen (TF-IDF vectors of words and "
                   "3-letter chunks, cosine similarity, 5 nearest neighbours vote). Spelling variants like "
                   "*biriyani* or *kareem* still match, and every expense you label teaches it more.")
    st.subheader("Recent")
    recent = S.expenses.sort_values(["date", "id"], ascending=False).head(10)
    st.dataframe(recent[["date", "amount", "category", "note", "method"]], hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn(format="DD MMM"),
                                "amount": st.column_config.NumberColumn(format=f"{CUR} %.0f")})

# ================================================================== LEAKS
elif page == "Leaks & insights":
    st.title("Leaks & insights")
    leaks = find_leaks(S.expenses, month, as_of, CUR)
    if not leaks:
        st.success("No obvious money leaks this month. 👏")
    for lk in leaks:
        icon = {"Above usual": "📈", "Small but frequent": "☕", "Weekend effect": "🎉"}[lk["kind"]]
        with st.container(border=True):
            st.markdown(f"#### {icon} {lk['title']}")
            st.write(lk["detail"])
            st.caption(lk["kind"])
    st.subheader("This month vs your usual, by category")
    var = S.expenses[~S.expenses["fixed"]]
    curm = var[(var["date"].dt.to_period("M") == month) & (var["date"] <= pd.Timestamp(as_of))]
    prev = var[(var["date"].dt.to_period("M") < month) & (var["date"].dt.to_period("M") >= month - 3)]
    n_prev = max(prev["date"].dt.to_period("M").nunique(), 1)
    dd = pd.Timestamp(as_of).day
    comp = pd.DataFrame({"This month (on pace)": curm.groupby("category")["amount"].sum() / dd * month.days_in_month,
                         "Usual month": prev.groupby("category")["amount"].sum() / n_prev}).fillna(0)
    comp = comp.sort_values("This month (on pace)")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=comp.index, x=comp["Usual month"], orientation="h", name="Usual month",
                         marker_color="#596275"))
    fig.add_trace(go.Bar(y=comp.index, x=comp["This month (on pace)"], orientation="h", name="This month (on pace)",
                         marker_color=COLORS["forecast"]))
    fig.update_layout(barmode="group", xaxis_title=CUR)
    st.plotly_chart(style(fig, 460), width="stretch")
    st.subheader("What kind of days do you have?")
    dt_ = day_types(S.expenses)
    if len(dt_):
        dt_ = dt_[dt_["date"] >= pd.Timestamp(month.start_time) - pd.DateOffset(months=2)]
        dt_["week"] = dt_["date"].dt.to_period("W").dt.start_time
        dt_["weekday"] = dt_["date"].dt.day_name().str[:3]
        fig = px.scatter(dt_, x="week", y="weekday", color="day_type", size=np.sqrt(dt_["total"] + 1),
                         hover_data={"date": "|%d %b", "total": ":,.0f", "week": False, "weekday": False},
                         category_orders={"weekday": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]},
                         color_discrete_map=DAY_COLORS,
                         labels={"week": "", "weekday": ""})
        st.plotly_chart(style(fig, 360), width="stretch")
        share = dt_.groupby("day_type")["total"].agg(["count", "mean"])
        st.caption(" · ".join(f"**{k}**: {int(r['count'])} days, avg {fmt(r['mean'])}" for k, r in share.iterrows())
                   + ". Days are grouped by k-means on what you spent in each category.")
    else:
        st.info("Log a few weeks of expenses to see your day types.")

# ================================================================== WHAT-IF
elif page == "What-if":
    st.title("What-if simulator")
    st.caption("Plan cuts or extra spends and see the effect on your month-end straight away.")
    base = run_forecast()
    cats = [c for c in base.remaining_by_category.index if base.remaining_by_category[c] > 50]
    cols = st.columns(3)
    cuts = {c: cols[i % 3].slider(f"Cut {c}", 0, 100, 0, 5, format="%d%%") for i, c in enumerate(cats)}
    st.markdown("**Planned extra expense**")
    c1, c2 = st.columns(2)
    extra = c1.number_input(f"Amount ({CUR})", 0.0, step=500.0, value=0.0, format="%.0f")
    days_ahead = list(range(pd.Timestamp(as_of).day + 1, month.days_in_month + 1))
    if days_ahead:
        extra_day = c2.selectbox("On day", days_ahead, index=len(days_ahead) - 1)
    else:
        extra, extra_day = 0.0, month.days_in_month
        c2.info("The month is over, so there are no days left to plan for.")
    new = run_forecast(cut_pct=cuts, planned=[(extra_day, extra)] if extra else None)
    a, b, c = st.columns(3)
    def _d(x):                                     # ASCII sign so Streamlit picks the right arrow and colour
        return f"{'-' if x < 0 else '+'}{CUR} {abs(x):,.0f}" if abs(x) >= 1 else None

    a.metric("Month-end spend", fmt(new.month_end), delta=_d(new.month_end - base.month_end), delta_color="inverse")
    b.metric("Left at month-end", fmt(new.leftover), delta=_d(new.leftover - base.leftover))
    c.metric("Safe to spend today", fmt(new.safe_today), delta=_d(new.safe_today - base.safe_today))
    status_banner(new)
    fig = go.Figure()
    for f_, name, col, dash in [(base, "current pace", "#596275", "dash"), (new, "with your plan", COLORS["good"],
                                                                             "solid")]:
        fig.add_trace(go.Scatter(x=f_.path["day"], y=f_.path["forecast_cum"], name=name,
                                 line=dict(color=col, dash=dash, width=3)))
    fig.add_trace(go.Scatter(x=base.path["day"], y=base.path["actual_cum"], name="spent so far",
                             line=dict(color=COLORS["actual"], width=3)))
    fig.add_hline(y=base.available, line_color=COLORS["money"], annotation_text="money for the month")
    fig.update_layout(xaxis_title="day of month", yaxis_title=f"cumulative spend ({CUR})")
    st.plotly_chart(style(fig, 420), width="stretch")

# ================================================================== HISTORY
elif page == "History":
    st.title(f"History · {month.strftime('%B %Y')}")
    m = S.expenses[S.expenses["date"].dt.to_period("M") == month].copy()
    if not len(m):
        st.info("Nothing logged in this month.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total spent", fmt(m["amount"].sum()))
    c2.metric("Transactions", len(m))
    c3.metric("Biggest single spend", fmt(m["amount"].max()))
    col_l, col_r = st.columns(2)
    by = m.groupby("category")["amount"].sum().sort_values(ascending=False)
    fig = px.pie(values=by.values, names=by.index, hole=0.55, color=by.index, color_discrete_map=CAT_COLORS)
    col_l.plotly_chart(style(fig, 360), width="stretch")
    daily = m.groupby([m["date"].dt.day, "category"])["amount"].sum().reset_index()
    fig = px.bar(daily, x="date", y="amount", color="category", color_discrete_map=CAT_COLORS,
                 labels={"date": "day", "amount": CUR})
    fig.update_layout(showlegend=False)
    col_r.plotly_chart(style(fig, 360), width="stretch")
    st.subheader("Transactions")
    q = st.text_input("Search notes", placeholder="e.g. careem")
    view = m[m["note"].str.contains(q, case=False, na=False)] if q else m
    view = view.sort_values("date", ascending=False)
    # edits are stored by row position, so the editor must reset whenever the visible rows change
    rev = st.session_state.setdefault("rev", 0)
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    edited = st.data_editor(
        view[["id", "date", "amount", "category", "note", "method", "fixed"]], hide_index=True, width="stretch",
        disabled=["id"], num_rows="fixed", key=f"ed-{month}-{q}-{rev}",
        column_config={"category": st.column_config.SelectboxColumn(options=CATEGORIES),
                       "method": st.column_config.SelectboxColumn(options=METHODS),
                       "date": st.column_config.DateColumn(format="DD MMM YYYY"),
                       "amount": st.column_config.NumberColumn(format=f"{CUR} %.0f", min_value=0)})
    c1, c2 = st.columns(2)
    if c1.button("💾 Save changes", type="primary"):
        changed = 0
        orig = view.set_index("id")
        for row in edited.itertuples():
            o = orig.loc[row.id]
            fields = {k: getattr(row, k) for k in ["date", "amount", "category", "note", "method", "fixed"]
                      if str(getattr(row, k)) != str(o[k])}
            if fields:
                S.update_expense(int(row.id), **fields)
                changed += 1
        st.session_state.rev += 1
        st.session_state.flash = f"Saved {changed} change(s). Category fixes also teach the auto-categoriser."
        st.rerun()
    del_id = c2.selectbox("Delete a transaction", [None] + view["id"].astype(int).tolist(),
                          format_func=lambda i: "—" if i is None else
                          f"#{i} · {fmt(view.set_index('id').loc[i, 'amount'])} · {view.set_index('id').loc[i, 'note']}")
    if del_id is not None and c2.button("🗑 Delete", type="secondary"):
        S.delete_expense(int(del_id))
        st.session_state.rev += 1
        st.rerun()

# ================================================================== ACCURACY
elif page == "Accuracy":
    st.title("How accurate is Residual?")
    st.write("For every finished month in your data, Residual pretends it is day 5, 10, 15 or 20, forecasts the "
             "month-end using only what it knew then, and compares with what really happened. It is scored against "
             "three simpler methods, because a model is only worth having if it beats the easy answers.")
    if not len(BT):
        st.info("Needs at least one finished month of data.")
        st.stop()
    summ = backtest_summary(BT)
    methods = {"model_MAPE_%": "Residual", "naive_MAPE_%": "Simple pace", "bill_aware_MAPE_%": "Pace, bills handled",
               "last3_MAPE_%": "Average of last 3 months"}
    long = summ.reset_index().melt(id_vars="cutoff_day", value_vars=list(methods),
                                   var_name="method", value_name="error")
    long["method"] = long["method"].map(methods)
    fig = px.bar(long, x="cutoff_day", y="error", color="method", barmode="group", text_auto=".0f",
                 color_discrete_map=METHOD_COLORS,
                 labels={"cutoff_day": "forecast made on day", "error": "average error (%)"})
    fig.update_xaxes(type="category")
    fig.update_traces(textposition="outside", textangle=0, cliponaxis=False)
    st.plotly_chart(style(fig, 400), width="stretch")
    st.caption("**Simple pace:** spent so far ÷ days passed × days in month. **Pace, bills handled:** the same, but only "
               "for everyday spending, with fixed bills added once. **Average of last 3 months:** ignores this month "
               "completely. Your first month is left out of the comparison, because there is no history to learn from yet.")
    c1, c2, c3 = st.columns(3)
    s10 = summ.loc[10] if 10 in summ.index else summ.iloc[0]
    c1.metric(f"Average error on day 10 (simple pace: {s10['naive_MAPE_%']:.0f}%)", f"{s10['model_MAPE_%']:.0f}%")
    c2.metric("Months tested", int(summ["months"].iloc[0]))
    c3.metric("Actual inside the 80% range", f"{summ['range_coverage_%'].mean():.0f}%",
              help="Checked leave-one-month-out: each month's range is calibrated on the other months only.")
    show = BT[["month", "cutoff_day", "actual", "model", "naive", "in_range"]].rename(
        columns={"model": "Residual forecast", "naive": "simple pace", "in_range": "inside 80% range"})
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format=f"{CUR} %.0f")
                                for c in ["actual", "Residual forecast", "simple pace"]})

# ================================================================== THE MATHS
elif page == "The maths":
    st.title("The maths, on your data")
    st.write("This page opens up the forecast: the actual matrices being solved right now, the QR factorisation behind "
             "them, and live checks that the hand-written routines are correct.")
    f = run_forecast()
    if f.system is None:
        st.info("There's too little data for a least-squares fit yet. Log at least 3 days, or load the demo data.")
        st.stop()
    sy = f.system
    A, b = la.augmented_system(sy["X"], sy["y"], sy["w"], sy["ridge"])
    Q, R = la.mgs_qr(A)
    theta = la.back_sub(R, Q.T @ b)
    names = sy["names"]

    st.subheader("1 · Write spending as a linear system")
    st.markdown(f"Each day is one equation: *base + weekday effect + this-month effect ≈ what you spent*. That gives "
                f"**{sy['X'].shape[0]} equations in {sy['X'].shape[1]} unknowns**. No exact solution exists, so we look "
                "for the closest one.")
    st.latex(r"\min_\theta\ \lVert A\theta-b\rVert^2,\qquad A=\begin{bmatrix}\sqrt{W}X\\\sqrt{\Lambda}\end{bmatrix},"
             r"\quad b=\begin{bmatrix}\sqrt{W}y\\0\end{bmatrix}")
    rows = pd.DataFrame(sy["X"].astype(int), columns=names)
    rows.insert(0, "Day", sy["days"].strftime("%a %d %b"))
    rows["Spent (y)"] = sy["y"]
    rows["Weight (w)"] = sy["w"].round(2)
    st.dataframe(rows.iloc[::-1], hide_index=True, width="stretch", height=250)
    st.caption("Older days and one-off big spends get a smaller weight, so they pull less on the answer.")

    st.subheader("2 · Factor it: A = QR")
    st.write("Modified Gram–Schmidt turns the columns of A into perpendicular unit vectors (Q). What remains is an upper "
             "triangular system, **Rθ = Qᵀb**, solved from the bottom row up.")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**R**")
        st.dataframe(pd.DataFrame(R, columns=names, index=names).round(2), width="stretch")
    with c2:
        st.markdown("**Solution θ**")
        st.dataframe(pd.DataFrame({"θ": theta}, index=names), width="stretch",
                     column_config={"θ": st.column_config.NumberColumn(format=f"{CUR} %.0f")})
    st.caption("θ is in money per day: the base is a normal Monday, and the others are the extra on top of it. Occasional "
               "big spends are added back afterwards.")

    st.subheader("3 · Check it")
    res = b - A @ theta
    ref = np.linalg.lstsq(A, b, rcond=None)[0]
    checks = pd.DataFrame([
        ("Q and R multiply back to A", "‖QR − A‖ / ‖A‖", np.linalg.norm(Q @ R - A) / np.linalg.norm(A)),
        ("Columns of Q are perpendicular unit vectors", "‖QᵀQ − I‖", np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]))),
        ("The residual is perpendicular to every column of A", "‖Aᵀr‖ / (‖A‖‖b‖)",
         np.linalg.norm(A.T @ res) / max(np.linalg.norm(A) * np.linalg.norm(b), 1e-300)),
        ("Same answer as NumPy's solver", "‖θ − θ_numpy‖ / ‖θ_numpy‖",
         np.linalg.norm(theta - ref) / max(np.linalg.norm(ref), 1e-300)),
    ], columns=["Check", "Formula", "err"])
    checks["Pass"] = np.where(checks["err"] < 1e-8, "✅", "❌")
    checks["Error"] = checks.pop("err").map("{:.1e}".format)
    st.dataframe(checks, hide_index=True, width="stretch")
    st.caption("Errors around 1e-15 are ordinary floating-point rounding. The third check is the heart of least squares: "
               "the best fit is a projection, so what's left over (the **residual**, where the app gets its name) is "
               "perpendicular to everything the model can explain.")

    st.subheader("4 · Eigenvectors: the directions your spending varies in")
    comp = spending_components(S.expenses)
    types = day_types(S.expenses)
    if comp is None or not len(types):
        st.info("Log a few weeks of expenses in at least two categories to see this.")
        st.stop()
    scores, V, explained = comp
    st.write(f"Each day is a point in {len(V)}-dimensional space, one axis per category. The eigenvectors of the covariance "
             "matrix (found with the Jacobi method) are the directions with the most variation. Projecting onto the top two "
             f"keeps **{explained.sum() * 100:.0f}%** of it and lets us draw your days on a flat map.")
    pts = scores.reset_index(names="date").merge(types, on="date")
    fig = px.scatter(pts, x="Direction 1", y="Direction 2", color="day_type", symbol="day_type",
                     color_discrete_map=DAY_COLORS, category_orders={"day_type": list(DAY_COLORS)},
                     hover_data={"date": "|%d %b %Y", "total": ":,.0f", "Direction 1": False, "Direction 2": False},
                     labels={"total": f"spent ({CUR})", "day_type": "day type"})
    fig.update_traces(marker=dict(size=9, line=dict(width=1.5, color="#11141a")))
    fig.update_layout(xaxis_title=f"direction 1 ({explained[0] * 100:.0f}% of variation)",
                      yaxis_title=f"direction 2 ({explained[1] * 100:.0f}%)")
    st.plotly_chart(style(fig, 430), width="stretch")
    st.markdown("**What each direction is made of**")
    st.dataframe(V.sort_values("Direction 1", key=abs, ascending=False).round(2), width="stretch")
    st.caption("A large number means that category drives the direction; opposite signs move against each other.")

# ================================================================== SETTINGS
elif page == "Settings & data":
    st.title("Settings & data")
    st.subheader("Your month")
    c1, c2, c3 = st.columns(3)
    cur_label = next((k for k, v in CURRENCIES.items() if v == CUR), list(CURRENCIES)[0])
    new_cur = c1.selectbox("Currency", list(CURRENCIES), index=list(CURRENCIES).index(cur_label))
    allowance = c2.number_input("Monthly allowance / budget", 0.0, step=1000.0,
                                value=float(S.settings.get("allowance", 35000)),
                                help="Used for any month where you haven't logged income.")
    buffer = c3.number_input("Safety buffer", 0.0, step=500.0, value=float(S.settings.get("buffer", 1000)),
                             help="Money you never want to touch. Kept out of 'safe to spend'.")
    if st.button("Save settings", type="primary"):
        S.set_settings(currency=CURRENCIES[new_cur], allowance=allowance, buffer=buffer)
        st.success("Saved.")
        st.rerun()

    st.subheader("Fixed monthly bills")
    st.caption("Added automatically to the forecast on their due day if you haven't logged them yet.")
    bills = st.data_editor(S.bills, num_rows="dynamic", hide_index=True, width="stretch", key="bills",
                           column_config={"category": st.column_config.SelectboxColumn(options=CATEGORIES),
                                          "day": st.column_config.NumberColumn(min_value=1, max_value=28),
                                          "amount": st.column_config.NumberColumn(format=f"{CUR} %.0f")})
    if st.button("Save bills"):
        S.set_bills(bills)
        st.success("Bills saved.")

    st.subheader("Income this month")
    with st.form("inc", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        ia = c1.number_input("Amount", 0.0, step=1000.0)
        idate = c2.date_input("Date", TODAY)
        isrc = c3.text_input("Source", "Allowance from home")
        if st.form_submit_button("Add income") and ia > 0:
            S.add_income(idate, ia, isrc)
            st.success("Income added.")
    inc_m = S.income[S.income["date"].dt.to_period("M") == month]
    if len(inc_m):
        st.dataframe(inc_m, hide_index=True, width="stretch")

    st.subheader("Import / export")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download expenses CSV", to_csv_bytes(S.expenses), "residual_expenses.csv", "text/csv")
    c2.download_button("⬇️ Download income CSV", to_csv_bytes(S.income), "residual_income.csv", "text/csv")
    up = st.file_uploader("Upload expenses from any CSV (bank, wallet or your own sheet)", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        st.dataframe(raw.head(), hide_index=True)
        guess = guess_columns(raw)
        cols = ["—"] + list(raw.columns)
        c1, c2, c3, c4 = st.columns(4)
        mp = {"date": c1.selectbox("Date column", cols, index=cols.index(guess.get("date", "—"))),
              "amount": c2.selectbox("Amount column", cols, index=cols.index(guess.get("amount", "—"))),
              "note": c3.selectbox("Note column", cols, index=cols.index(guess.get("note", "—"))),
              "category": c4.selectbox("Category column (optional)", cols, index=cols.index(guess.get("category", "—")))}
        mp = {k: v for k, v in mp.items() if v != "—"}
        mp |= {k: guess[k] for k in ("fixed", "method") if k in guess}
        mode = st.radio("Then", ["Add to my data", "Replace all my data"], horizontal=True)
        if st.button("Import", type="primary"):
            if "date" not in mp or "amount" not in mp:
                st.error("Choose at least the date and amount columns.")
            else:
                new = import_expenses(raw, mp, get_categoriser())
                if not len(new):
                    st.error("No usable rows: check that the date and amount columns are the right ones.")
                    st.stop()
                if mode == "Replace all my data":
                    S.replace_all(new)
                else:
                    S.add_expenses(new)
                st.success(f"Imported {len(new)} expenses. Missing categories were auto-detected.")
                if len(raw) > len(new):
                    st.warning(f"Skipped {len(raw) - len(new)} row(s) without a readable date or amount.")

    st.subheader("Start over")
    c1, c2 = st.columns(2)
    if c1.button("Load demo data (6 months of a sample student)"):
        e, i = generate(TODAY)
        S.replace_all(e, i)
        st.rerun()
    if c2.button("🗑 Clear all my data"):
        S.clear()
        st.rerun()
