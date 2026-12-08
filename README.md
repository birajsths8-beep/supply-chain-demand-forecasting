# Supply-Chain Demand Forecasting — Sample Superstore Sales

A demand-forecasting project for a Business Analyst / Supply Chain Analyst
portfolio, by **Biraj Malepati** (M.S. Business Analytics, University of
New Haven, Dec 2026).

## Business question

How well can next year's monthly demand be forecast from past retail
sales — and does a simple seasonal baseline beat more "clever" forecasts?
For a supply-chain planner, the answer decides how much stock to hold:
over-forecast and you carry excess inventory; under-forecast and you
stock out in the peak season.

## Data

- **Dataset:** Sample Superstore — the retail sample distributed with
  Tableau ("Sample – Superstore"), a fictional e-commerce company.
- **Download (verified 2026-12-08, no login required):**
  `https://raw.githubusercontent.com/leonism/sample-superstore/master/data/superstore.csv`
  — a public mirror of the Tableau sample (repo:
  `https://github.com/leonism/sample-superstore`).
- **Licence / terms:** Tableau sample data, distributed for learning and
  demonstration; no separate licence file is stated in the mirror repo.
  It is used here as a sample dataset, with the source credited above.
- **Raw file:** 10,800 rows as downloaded, 21 columns, ~2.3 MB.
  It is committed in `data/raw/superstore.csv` so the project runs offline.
- **After cleaning:** 9,994 order lines, 3 Jan 2015 – 30 Dec 2018,
  793 customers, 5,015 orders.
  - 806 trailing rows with no Order Date were dropped (they carry no
    sales; their Row ID is the literal string "Yes").
  - 0 exact duplicates remained after that drop.
  - Total sales **$2,297,200.86**, total profit **$286,397.02**
    (margin **12.47%**), **37,873** units sold.

## Methods

1. **Clean** — parse Order / Ship Date, coerce Sales / Quantity /
   Profit to numeric, drop rows with no Order Date.
2. **Aggregate** — monthly total sales, quantity, profit and order
   count (48 months), plus sales/profit by category and region.
3. **Forecast, chronological holdout** — train Jan 2015 – Dec 2017
   (36 months), test Jan – Dec 2018 (12 months). No shuffling, no
   look-ahead: every model only sees data up to Dec 2017.
   - Naive: repeat the last training month
   - Seasonal naive: repeat the same month a year earlier
   - 3-month moving average: repeat the mean of the last 3 training months
   - Linear trend: OLS trend fitted on the training months only
4. **Evaluate** on the 2018 holdout with RMSE, MAE and MAPE.

No scikit-learn is needed — the baselines are implemented with
pandas / NumPy only.

## Results (actually obtained by running `src/forecast.py`, 2026-12-08)

| Model | RMSE | MAE | MAPE |
|---|---:|---:|---:|
| **Seasonal naive (same month last year)** | **$18,985.70** | **$15,467.89** | **24.5%** |
| Linear trend | $23,664.50 | $19,663.55 | 44.4% |
| 3-month moving average | $31,208.55 | $26,605.82 | 66.0% |
| Naive (last month) | $44,191.89 | $39,472.57 | 97.3% |

- The seasonal naive beats the naive forecast by **57.0% on RMSE**.
- September–December are consistently the biggest months and February
  the weakest, in every year — that seasonality is why the seasonal
  baseline wins.
- Sales by category: Technology $836,154 (margin 17.4%), Furniture
  $741,999 (margin **2.5%** — the lowest by far, despite being the
  second-biggest seller), Office Supplies $719,047 (margin 17.0%).
  Furniture's thin margin is the clearest follow-up question for a
  planner: price, discounting, or shipping cost.
- Sales by region: West $725,458, East $678,781, Central $501,240,
  South $391,722. Annual sales rose every year from $484,247 (2015)
  to $733,215 (2018).

Full numbers are in `outputs/results_summary.md` and
`outputs/forecast_metrics.csv`.

![Monthly sales](outputs/monthly_sales.png)
![2018 holdout forecast](outputs/forecast_holdout.png)
![Sales by category](outputs/category_sales.png)

## Tech stack

Python 3.10+, pandas, NumPy, Matplotlib. See `requirements.txt`.

## How to run

```bash
pip install -r requirements.txt
python download_data.py   # re-downloads data/raw/superstore.csv (optional — the file is already included)
python src/forecast.py    # cleans, forecasts, writes outputs/
```

## Folder structure

```
supply-chain-demand-forecasting/
├── README.md
├── requirements.txt
├── download_data.py          # fetches the public Superstore CSV
├── src/
│   └── forecast.py           # cleaning, monthly aggregation, holdout forecast, charts
├── data/
│   ├── raw/superstore.csv    # public source data, as downloaded (2.3 MB)
│   └── cleaned/
│       ├── monthly_sales.csv       # 48-month series used for forecasting
│       ├── sales_by_category.csv
│       └── sales_by_region.csv
└── outputs/
    ├── monthly_sales.png
    ├── forecast_holdout.png
    ├── category_sales.png
    ├── forecast_metrics.csv
    └── results_summary.md
```

## Connection to my other work

The same discipline — clean first, document the joins and quality
gaps, then test a seasonal baseline on a chronological holdout before
trusting a more complex model — is what I used in my Port Authority
of NY & NJ transportation capstone, where a seasonal baseline cut
RMSE by ~50% versus a tree ensemble on 5.38M traffic records.
