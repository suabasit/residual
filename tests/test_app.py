"""Open every page of the real app, with and without data, and check nothing crashes."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Dashboard", "Add expense", "Leaks & insights", "What-if", "History", "Accuracy", "The maths", "Settings & data"]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("RESIDUAL_DEMO", "1")          # sample data in memory, never the local database
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    return at


def go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, f"{page}: {at.exception[0].message}"
    return at


def clear_data(at):
    go(at, "Settings & data")
    next(b for b in at.button if "Clear" in b.label).click().run()
    assert not at.exception


def test_page_list_is_complete(app):
    assert list(app.sidebar.radio[0].options) == PAGES


def test_every_page_with_demo_data(app):
    for p in PAGES:
        go(app, p)


def test_every_page_without_data(app):
    clear_data(app)
    for p in PAGES:
        go(app, p)


def test_every_page_at_the_end_of_a_past_month(app):
    app.sidebar.selectbox[0].select_index(1).run()
    for day in (app.sidebar.slider[0].max - 1, app.sidebar.slider[0].max, 1):
        app.sidebar.slider[0].set_value(int(day)).run()
        for p in PAGES:
            go(app, p)


def test_accuracy_page_follows_the_data(app):
    assert len(go(app, "Accuracy").metric) == 3
    clear_data(app)
    assert len(go(app, "Accuracy").metric) == 0       # once showed the previous data's results from a shared cache


def test_adding_an_expense(app):
    go(app, "Add expense")
    before = len(app.session_state.store.expenses)
    app.number_input[0].set_value(250.0)
    app.text_input[0].set_value("kareem to uni")
    next(b for b in app.button if b.label == "Add expense").click().run()
    assert not app.exception
    e = app.session_state.store.expenses
    assert len(e) == before + 1 and e.iloc[-1]["category"] == "Transport"
