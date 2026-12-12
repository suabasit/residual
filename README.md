<div align="center">

# 💸 Residual

**Know your month-end before it arrives.**

A money predictor for students: it tells you whether your allowance will last the month, *the day it runs out* if not, what's safe to spend today, and where your money is leaking. Every model is built on linear algebra written from scratch.

*In least squares, the residual is what's left after the best fit. In a student's month, it's what's left in your wallet. This app predicts the second using the first.*

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://residual-suabasit.streamlit.app)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/suabasit/residual?quickstart=1)
[![tests](https://github.com/suabasit/residual/actions/workflows/tests.yml/badge.svg)](https://github.com/suabasit/residual/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

![Residual dashboard](assets/dashboard.jpg)

## The problem

Students get a fixed allowance at the start of the month, then spend unevenly: chai every day, food delivery on weekends, an outing here and there. Most expense apps only show what you *already* spent, so the shortfall is noticed in the last week, when it's too late to adjust.

Residual looks **forward**. From day one it forecasts the month-end and warns you while there's still time to change course:

> 🔴 **Money runs out on day 26.** At this pace you'll be Rs 2,900 short by month-end. Spend about Rs 150 less per day to make it.

## Features

| | |
|---|---|
| 📈 **Month-end forecast** | Predicted total spend with an 80% range, updated with every expense |
| 🗓️ **Shortfall day** | The exact day your money runs out at the current pace, and the daily cut needed to avoid it |
| ✅ **Safe to spend today** | One number to check before you buy anything |
| ✨ **Auto-categoriser** | Type "kareem to uni" or "biriyani" and it picks the category, even with spelling variants and Roman Urdu. Learns from your corrections |
| 🔍 **Leak detector** | "Chai & snacks: 29 small buys = Rs 3,200 so far" · "Eating out is 42% above your usual" · "Fri–Sun cost 3× a normal day" |
| 🎚️ **What-if simulator** | "Cut delivery by 40%" or "add a Rs 3,000 trip on the 20th": see the new month-end instantly |
| ⏪ **Time travel** | Pick a past month, pretend it's day 15, and compare Residual's forecast with what really happened |
| 🎯 **Accuracy page** | Honest backtest on *your* data against three simpler methods |
| 📐 **The maths page** | The live matrices behind your forecast: the linear system, its QR factorisation, numerical checks against NumPy, and a PCA map of your days |
| 📥 **CSV import/export** | Import from any bank, wallet or spreadsheet export. Columns are guessed and missing categories auto-filled |
| 🔒 **Private by design** | Locally your data lives in a SQLite file on your computer. No accounts, no tracking, no external calls |

| | |
|---|---|
| ![Leaks](assets/leaks.jpg) | ![What-if](assets/what_if.jpg) |
| ![Accuracy](assets/accuracy.jpg) | ![The maths](assets/maths.jpg) |

## How accurate is it?

Backtest on 5 **simulated** students × 7 months (students not used while tuning). For each finished month, Residual pretends it is day 5/10/15/20, forecasts the month-end from only what it knew then, and is compared with the real total. Average error (`python scripts/backtest.py`):

| Forecast made on | Residual | Simple pace | Pace, bills handled | Average of last 3 months | Actual inside the 80% range |
|---|---|---|---|---|---|
| Day 5 | **11.7%** | 147.4% | 24.7% | 12.5% | 85.7% |
| Day 10 | **9.0%** | 56.6% | 14.3% | 12.5% | 94.3% |
| Day 15 | **8.6%** | 31.2% | 10.9% | 12.5% | 82.9% |
| Day 20 | **7.7%** | 16.4% | 8.3% | 12.5% | 74.3% |

**Reading this honestly**

* *Simple pace* (spent ÷ days × days in month) is easy to beat, because it multiplies one-off bills like the hostel mess fee. The other two are the real competition.
* Residual's biggest advantage is around day 10. On day 5 it is only slightly better than averaging past months, and by day 20 a bill-aware pace nearly catches up.
* A first month with no history is much harder (about 26% error on day 5), so it is left out of the table.
* The data is synthetic. Real spending is messier, so the Accuracy page reruns this backtest on **your own** data.

## How it works

**1. Forecasting everyday spending: robust, weighted least squares**

Daily non-fixed spending is modelled as

$$\text{spend}_d = \beta_0 + \sum_{k=\text{Tue}}^{\text{Sun}} \gamma_k\,[\text{weekday}(d)=k] + \delta\,[\text{this month}] + \varepsilon_d$$

* **Weekday effects** capture weekend splurges (Monday is the baseline, which avoids the dummy-variable trap).
* **δ** lets this month run hotter or cooler than usual. It is shrunk with a ridge penalty, so a quiet first week doesn't fool the model.
* **Weights** favour recent months. **Huber IRLS** down-weights one-off big spends, and their *expected* cost is then added back, so the forecast isn't over-optimistic.
* Solved with a hand-written **QR factorisation (Modified Gram–Schmidt)** on the augmented system $\begin{bmatrix}\sqrt{W}X\\\sqrt{\Lambda}\end{bmatrix}\theta \approx \begin{bmatrix}\sqrt{W}y\\0\end{bmatrix}$.
* **Fixed bills** are added on their due days. The **80% range** combines day-to-day and month-to-month variation, then is **calibrated on your own past forecast errors** (split-conformal style, checked leave-one-month-out).

**2. Auto-categoriser: TF-IDF + cosine similarity**

Each note becomes a TF-IDF vector of words *and* 3-letter chunks (so *biryani* ≈ *biriyani*, *careem* ≈ *kareem*). The 5 most similar labelled notes vote, weighted by cosine similarity, with a keyword fallback. Every expense you label becomes a new example.

**3. Day types: k-means**

Days are clustered (k-means++, written from scratch) by what you spent in each category, giving *Quiet days*, *Everyday* and *Splurge days* on a calendar.

**4. Map of your days: PCA**

The covariance matrix of the day × category table is diagonalised with a hand-written **Jacobi eigenvalue method**. Projecting each day onto the top two eigenvectors gives a 2-D map that shows which categories drive your spending.

No library solver is used for any of this. NumPy only supplies array arithmetic and norms. The tests check the QR, least-squares and eigenvalue routines against NumPy's reference results, and *The maths* page repeats the QR and least-squares checks live on your data.

### Linear algebra used, and where

| Concept | Used for | Code |
|---|---|---|
| Gram–Schmidt, QR, back substitution | Solving the forecast | `mgs_qr`, `back_sub` |
| Projection, orthogonality of the residual | Least squares, live checks | `least_squares` |
| Weighted and ridge least squares | Recent days count more; stable early in the month | `augmented_system` |
| Inner products and norms | Matching similar notes | `cosine_matrix` |
| Eigenvalues, eigenvectors, orthogonal diagonalisation | Map of your days | `jacobi_eigh`, `pca` |
| Distances and centroids | Grouping days | `kmeans` |

## Try it

| Option | |
|---|---|
| 🌐 **[Live demo](https://residual-suabasit.streamlit.app)** | Runs on 6 months of sample student data; nothing is saved |
| ☁️ **[Open in Codespaces](https://codespaces.new/suabasit/residual?quickstart=1)** | A cloud VS Code with the app running on port 8501 |
| 💻 **Run it on your computer (keeps your data)** | See below |

```bash
git clone https://github.com/suabasit/residual.git
cd residual
python -m pip install -r requirements-dev.txt
streamlit run app.py              # your data is saved in data/residual.db
python -m pytest                  # 27 tests
python scripts/backtest.py        # regenerate the accuracy report
```

Set the environment variable `RESIDUAL_DEMO=1` to run in demo mode with sample data held in memory (this happens automatically on Streamlit Cloud).

## Project structure

```
residual/
├── app.py                 # Streamlit app: Dashboard, Add expense, Leaks, What-if, History, Accuracy, The maths, Settings
├── residual/
│   ├── linalg.py          # MGS QR, back substitution, weighted + ridge least squares, Huber IRLS, Jacobi eigen, PCA, k-means, cosine
│   ├── forecast.py        # month-end forecast, shortfall day, safe-to-spend, calibrated range, backtest
│   ├── categorise.py      # TF-IDF + cosine nearest-neighbour categoriser
│   ├── insights.py        # leak detector, day-type clustering, PCA
│   ├── store.py           # in-memory and SQLite storage behind one interface
│   ├── io.py              # CSV import (column guessing) and export
│   ├── sample.py          # realistic synthetic student data (seeded)
│   └── config.py
├── scripts/backtest.py    # → reports/accuracy.json
├── tests/                 # unit tests + every app page opened with and without data
└── .devcontainer/, .github/workflows/tests.yml, .streamlit/config.toml
```

## Author

Designed and built by **Ahmad Basit** as a solo project, to put a university linear algebra course to work on a real problem. Released under the [MIT License](LICENSE).
