# Supply-chain demand forecasting — results

Run on 2026-12-08 from `data/raw/superstore.csv`
(Sample Superstore, Tableau sample dataset, public mirror — see README).

## Data after cleaning
- Raw rows downloaded: 10,800
- Rows dropped (missing Order Date, trailing junk rows): 806
- Clean rows: 9,994 (2015-01-03 to 2018-12-30)
- Total sales: $2,297,200.86
- Total profit: $286,397.02 (margin 12.47%)
- Units sold: 37,873
- Monthly series: 48 months; mean monthly sales $47,858.35

## Sales by category
|  | sales | profit | quantity | margin_pct |
|---|---|---|---|---|
| Technology | 836,154.03 | 145,454.95 | 6,939.00 | 17.40 |
| Furniture | 741,999.80 | 18,451.27 | 8,028.00 | 2.49 |
| Office Supplies | 719,047.03 | 122,490.80 | 22,906.00 | 17.04 |

## Sales by region
|  | sales | profit |
|---|---|---|
| West | 725,457.82 | 108,418.45 |
| East | 678,781.24 | 91,522.78 |
| Central | 501,239.89 | 39,706.36 |
| South | 391,721.90 | 46,749.43 |

## Holdout forecast (train Jan 2015–Dec 2017, test Jan–Dec 2018)
|  | rmse | mae | mape_pct |
|---|---|---|---|
| seasonal naive (same month last year) | 18,985.70 | 15,467.89 | 24.52 |
| linear trend | 23,664.50 | 19,663.55 | 44.41 |
| 3-month moving average | 31,208.55 | 26,605.82 | 66.00 |
| naive (last month) | 44,191.89 | 39,472.57 | 97.32 |

## What this means
- The best model on the 2018 holdout was **seasonal naive (same month last year)**
  (RMSE $18,985.70, MAE $15,467.89, MAPE 24.5%).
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
