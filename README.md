# InsightMart India – Customer and Business Performance Analytics

**MCA (Data Analytics) project – Project ID: MCA-DA-ANALYTICS-001**
*Customer and Business Performance Analytics Decision Support Platform*

This repository holds the data, Python scripts and outputs behind the project workbook. It turns raw website/app session data into validated KPIs, segment insights, charts, a forecast and prioritised recommendations for the anonymised client **InsightMart India**.

> **Academic note on data:** no dataset was supplied with the project, so the data here is **simulated** in Python (fixed seed 42). It contains 81,800 raw sessions (26 columns, Oct 2024 – Sep 2026) with data-quality errors added on purpose to practise cleaning. No real customer data is used, and the patterns found are built into the simulation.

---

## Repository structure

```
.
├── 1_generate_data.py          # Step 1 – creates insightmart_raw.csv (seed 42)
├── 2_clean_and_analyse.py      # Step 2 – cleans data, KPIs, statistics, forecast, charts
├── requirements.txt            # Python libraries needed
├── data/
│   ├── insightmart_raw.csv.zip     # raw data (81,800 rows, with errors)
│   └── insightmart_clean.csv.zip   # cleaned data (80,771 rows, 36 columns)
└── outputs/
    ├── charts/                 # c1–c8 PNG charts used in the workbook
    └── tables/                 # monthly KPIs, segment tables, cleaning log, results.json
```

The CSVs are zipped only to keep the files small; unzip them to get the plain CSV files.

## How to reproduce

```bash
pip install -r requirements.txt
python 1_generate_data.py        # writes insightmart_raw.csv (+ _truth.csv for checking only)
python 2_clean_and_analyse.py    # writes insightmart_clean.csv, charts, tables, results.json
```

Because the random seed is fixed, re-running the scripts produces **byte-for-byte identical** raw and clean CSV files to the ones in `data/`.

## Method (12 activities, in short)

Raw data → data-quality profiling → cleaning and derived fields → validation → descriptive and diagnostic analysis → segments and funnel → statistics (correlation, hypothesis tests, confidence intervals) → charts/dashboard → forecast and scenarios → recommendations.

### Data cleaning log

| Issue | Rows | Action |
|---|---|---|
| Duplicate sessions | 969 | Kept first copy, removed the rest |
| Inconsistent device / region / channel labels | 1,780 / 2,380 / 287 | Trimmed, fixed case, mapped to standard names |
| Missing region / device / channel | 808 / 565 / 404 | Labelled "Unknown" (rows kept) |
| Future-dated sessions | 25 | Removed |
| Response time in seconds instead of ms | 480 | Multiplied by 1000 |
| Zero / negative response time | 242 | Median of same device + region |
| Invalid discount (<0% or >60%) | 12 | Median discount of the same channel |
| Invalid rating (outside 1–5) | 10 | Set to blank |
| Order placed but order value missing | 29 | Removed |
| Extreme order value (typing error, >30× median) | 6 | Removed |
| Large genuine bulk orders | 38 | Kept and flagged |

Validation: row counts and revenue reconciled raw → clean, and revenue/orders recalculated independently in SQL to match pandas.

## Key results (cleaned data)

| KPI | Value |
|---|---|
| Sessions / Orders | 80,771 / 4,892 |
| Revenue | INR 1.92 crore |
| Conversion rate | 6.06% (95% CI 5.89%–6.22%) |
| Average order value | INR 3,927 |
| Cart abandonment | 61.6% |
| Profit margin | 14.7% |
| Repeat-buyer rate | 28.5% |
| Median / P95 response time | 1,099 ms / 2,292 ms |
| Top 10% of buyers' share of revenue | ~40% |

### Top insights and recommendations

1. **Mobile converts at 4.62% vs 8.95% on desktop** while making up 62% of traffic → redesign and speed up mobile checkout, A/B test each change (target conversion 6.73%).
2. **Orders with 15%+ discount earn only 2.4% margin; Electronics is 53% of revenue at 4.1% margin** → cap discounts at 15%, bundle Electronics with higher-margin items (target margin ~16.5%).
3. **Slow pages convert far less (8.7% fast vs 1.8% very slow); a slow release in Feb 2026 cut conversion to 4.39%** → optimise slow APIs, release testing and rollback plan (target median response < 1,000 ms).

### Forecast (Oct–Dec 2026)

Four methods were tested on a Jul–Sep 2026 holdout. **Seasonal naive × revenue growth** had the lowest error (MAPE ≈ 15%).

| Scenario | Oct–Dec 2026 revenue |
|---|---|
| Base | INR 37.6 lakh |
| Upside (mobile fixes close 25% of the gap to desktop) | INR 41.8 lakh |
| Downside | INR 30.7 lakh |

## Limitations

- Data is simulated: results show the method, not real market facts.
- Correlation is not causation – A/B tests are needed to confirm the drivers.
- Only 24 monthly points, so the forecast is uncertain (~15% error).
- No marketing, delivery, returns or competitor data, so true profit may be lower.

## Tools

Python 3 (pandas, numpy, scipy, matplotlib) and SQL for an independent check.

---
*For academic use only. Client identity is anonymised.*
