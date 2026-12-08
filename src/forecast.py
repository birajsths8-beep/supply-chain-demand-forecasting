"""Supply-chain / retail demand forecasting — Sample Superstore sales.

What it does, end to end:
  1. Loads data/raw/superstore.csv (run download_data.py first, or place
     the file there yourself).
  2. Cleans it: drops the 806 trailing rows with no Order Date, drops
     exact duplicates, parses dates, coerces Sales / Quantity / Profit.
  3. Aggregates to monthly total sales (48 months, Jan 2015 – Dec 2018)
     and summarises sales / profit by category and region.
  4. Forecasts monthly sales with a chronological holdout:
     train = Jan 2015 – Dec 2017 (36 months), test = Jan 2018 – Dec 2018
     (12 months). Models compared on the holdout, on RMSE / MAE / MAPE:
       - naive: repeat the last training month
       - seasonal naive: repeat the same month a year earlier
       - 3-month moving average: repeat the mean of the last 3 training months
       - linear trend: OLS trend fitted on the training months only
  5. Writes charts to outputs/ and metrics / a results summary to outputs/.

No scikit-learn is needed: the baselines above are implemented with
pandas / NumPy only, which keeps the project runnable on a plain
pandas + matplotlib install. The point of the comparison is the one
Biraj Malepati's Port Authority capstone also found — a simple seasonal
baseline is hard to beat on strongly seasonal demand, and it is the
model a planner can actually explain.

Usage (from the project root):
    python download_data.py
    python src/forecast.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "superstore.csv"
CLEANED_DIR = ROOT / "data" / "cleaned"
OUT = ROOT / "outputs"


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))))


def mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(actual - predicted) / actual) * 100)


def df_to_md(df):
    """Render a DataFrame as a Markdown table without needing tabulate."""
    cols = [""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        vals = [str(idx)] + [f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        raise FileNotFoundError(
            f"{RAW} not found. Run `python download_data.py` first "
            "(it fetches the public Sample Superstore CSV, no login required)."
        )

    raw = pd.read_csv(RAW, parse_dates=["Order Date", "Ship Date"])
    n_raw = len(raw)
    n_missing_date = int(raw["Order Date"].isna().sum())

    # --- Cleaning -------------------------------------------------------
    # The mirror file ends with 806 trailing rows with no Order Date
    # (Row ID is the literal string "Yes" in those rows). They carry no
    # sales, so they are dropped, not imputed.
    df = raw.dropna(subset=["Order Date"]).copy()
    n_after_date_drop = len(df)
    df = df.drop_duplicates()
    n_clean = len(df)
    for col in ["Sales", "Quantity", "Profit", "Discount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Sales", "Quantity"])
    print(f"Raw rows: {n_raw:,}")
    print(f"Rows dropped (missing Order Date): {n_missing_date:,}")
    print(f"Rows after date drop: {n_after_date_drop:,}; exact duplicates removed: {n_after_date_drop - n_clean}")
    print(f"Clean rows: {len(df):,}  ({df['Order Date'].min().date()} to {df['Order Date'].max().date()})")
    print(f"Total sales: ${df['Sales'].sum():,.2f}  |  Total profit: ${df['Profit'].sum():,.2f}  "
          f"|  Margin: {100 * df['Profit'].sum() / df['Sales'].sum():.2f}%  |  Units: {df['Quantity'].sum():,.0f}")

    # --- Monthly demand -------------------------------------------------
    monthly = (
        df.set_index("Order Date")
        .resample("M")
        .agg(sales=("Sales", "sum"), quantity=("Quantity", "sum"),
             profit=("Profit", "sum"), orders=("Order ID", "nunique"))
    )
    monthly.index.name = "month"
    monthly.to_csv(CLEANED_DIR / "monthly_sales.csv")
    print(f"\nMonthly series: {len(monthly)} months, "
          f"mean monthly sales ${monthly['sales'].mean():,.2f}, "
          f"std ${monthly['sales'].std():,.2f}")

    by_category = df.groupby("Category").agg(sales=("Sales", "sum"), profit=("Profit", "sum"),
                                              quantity=("Quantity", "sum")).sort_values("sales", ascending=False)
    by_category["margin_pct"] = 100 * by_category["profit"] / by_category["sales"]
    by_category.to_csv(CLEANED_DIR / "sales_by_category.csv")
    by_region = df.groupby("Region").agg(sales=("Sales", "sum"), profit=("Profit", "sum")).sort_values("sales", ascending=False)
    by_region.to_csv(CLEANED_DIR / "sales_by_region.csv")
    print("\nSales by category:\n", by_category.round(2).to_string())
    print("\nSales by region:\n", by_region.round(2).to_string())
    print("\nAnnual sales:\n", df.groupby(df["Order Date"].dt.year)["Sales"].sum().round(2).to_string())

    # --- Chronological holdout forecast --------------------------------
    sales = monthly["sales"]
    train, test = sales.iloc[:-12], sales.iloc[-12:]
    assert len(train) == 36 and len(test) == 12, (len(train), len(test))

    forecasts = {
        "naive (last month)": np.repeat(train.iloc[-1], 12),
        "seasonal naive (same month last year)": train.iloc[-12:].to_numpy(),
        "3-month moving average": np.repeat(train.iloc[-3:].mean(), 12),
        "linear trend": np.polyval(np.polyfit(np.arange(len(train)), train.to_numpy(), 1),
                                   np.arange(len(train), len(train) + 12)),
    }
    rows = []
    for name, pred in forecasts.items():
        rows.append({
            "model": name,
            "rmse": round(rmse(test, pred), 2),
            "mae": round(mae(test, pred), 2),
            "mape_pct": round(mape(test, pred), 2),
        })
    metrics = pd.DataFrame(rows).sort_values("rmse")
    metrics.to_csv(OUT / "forecast_metrics.csv", index=False)
    print("\nHoldout (2018, 12 months) — lower is better:\n", metrics.to_string(index=False))
    best = metrics.iloc[0]
    print(f"\nBest model: {best['model']} — RMSE ${best['rmse']:,.2f}, "
          f"MAE ${best['mae']:,.2f}, MAPE {best['mape_pct']:.1f}%")
    print(f"Seasonal naive beats naive by "
          f"{100 * (1 - metrics.set_index('model').loc['seasonal naive (same month last year)', 'rmse'] / metrics.set_index('model').loc['naive (last month)', 'rmse']):.1f}% on RMSE.")

    # --- Charts ---------------------------------------------------------
    plt.rcParams.update({"figure.dpi": 150})
    # 1. Monthly sales
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly.index, monthly["sales"], marker="o", ms=3, label="Monthly sales")
    ax.axvspan(train.index[-1], test.index[-1], color="grey", alpha=0.15, label="Holdout (2018)")
    ax.set_title("Monthly sales — Sample Superstore, Jan 2015 – Dec 2018")
    ax.set_ylabel("Sales ($)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "monthly_sales.png")
    plt.close(fig)

    # 2. Holdout: actual vs seasonal naive and trend
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(test.index, test.values, marker="o", label="Actual (2018)")
    ax.plot(test.index, forecasts["seasonal naive (same month last year)"], marker="s",
            label="Seasonal naive")
    ax.plot(test.index, forecasts["linear trend"], marker="^", label="Linear trend")
    ax.plot(test.index, forecasts["naive (last month)"], marker="x", label="Naive")
    ax.set_title("2018 holdout: actual vs forecast models (monthly sales)")
    ax.set_ylabel("Sales ($)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "forecast_holdout.png")
    plt.close(fig)

    # 3. Sales by category
    fig, ax = plt.subplots(figsize=(8, 4))
    by_category["sales"].plot.bar(ax=ax, color=["#2c7fb8", "#41b6c4", "#a1dab4"])
    ax.set_title("Total sales by category, 2015–2018")
    ax.set_ylabel("Sales ($)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "category_sales.png")
    plt.close(fig)

    # --- Results summary ------------------------------------------------
    summary = f"""# Supply-chain demand forecasting — results

Run on {pd.Timestamp.now().date()} from `data/raw/superstore.csv`
(Sample Superstore, Tableau sample dataset, public mirror — see README).

## Data after cleaning
- Raw rows downloaded: {n_raw:,}
- Rows dropped (missing Order Date, trailing junk rows): {n_missing_date:,}
- Clean rows: {len(df):,} ({df['Order Date'].min().date()} to {df['Order Date'].max().date()})
- Total sales: ${df['Sales'].sum():,.2f}
- Total profit: ${df['Profit'].sum():,.2f} (margin {100 * df['Profit'].sum() / df['Sales'].sum():.2f}%)
- Units sold: {df['Quantity'].sum():,.0f}
- Monthly series: {len(monthly)} months; mean monthly sales ${monthly['sales'].mean():,.2f}

## Sales by category
{df_to_md(by_category.round(2))}

## Sales by region
{df_to_md(by_region.round(2))}

## Holdout forecast (train Jan 2015–Dec 2017, test Jan–Dec 2018)
{df_to_md(metrics.set_index('model'))}

## What this means
- The best model on the 2018 holdout was **{best['model']}**
  (RMSE ${best['rmse']:,.2f}, MAE ${best['mae']:,.2f}, MAPE {best['mape_pct']:.1f}%).
- Seasonal demand is strong: September–December are consistently the
  biggest months, and February is consistently the weakest. A seasonal
  baseline that repeats last year's same month captures that pattern,
  which is why it beats a naive last-month forecast and a 3-month
  moving average on this data.
- For planning, the implication is the same one in the Port Authority
  capstone: start from a seasonal baseline, and only add complexity
  where it demonstrably beats it on a chronological holdout.

## Files
- `outputs/monthly_sales.png` — monthly sales, 2015–2018
- `outputs/forecast_holdout.png` — actual vs forecasts, 2018 holdout
- `outputs/category_sales.png` — sales by category
- `outputs/forecast_metrics.csv` — RMSE / MAE / MAPE for every model
- `data/cleaned/monthly_sales.csv` — the 48-month series used for forecasting
"""
    (OUT / "results_summary.md").write_text(summary, encoding="utf-8")
    print("\nWrote outputs/ monthly_sales.png, forecast_holdout.png, category_sales.png,")
    print("forecast_metrics.csv and results_summary.md")
    print("Wrote data/cleaned/ monthly_sales.csv, sales_by_category.csv, sales_by_region.csv")


if __name__ == "__main__":
    main()
