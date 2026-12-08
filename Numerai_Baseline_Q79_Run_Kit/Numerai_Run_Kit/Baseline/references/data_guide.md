# Numerai v6 Data Guide

Written by Sahana Nadig from the EDA notebook (`notebooks/eda_sahana.ipynb`). Version 1.
Numbers come from `results/eda/summary.json` and are refreshed every time the notebook runs.

## What one row is

Each row is one stock (`numerai_ticker`) on one date. Dates are weekly, and Numerai calls each
week an era. The training file has 4,329,443 rows over 835 weeks, from
2003-01-03 to 2018-12-28, covering 14,254 different stocks.

## Features

`features.json` groups the features into sets. We use the small set: 101 columns,
which is 100 anonymized numeric features plus `feature_country`. The numeric
features take a few whole number values (0, 1, 2, 3, 4 in a 100,000-row sample).
Numeric features with missing values: None of the 100 numeric features have missing values.

`feature_country` is text, so it has to be dropped or encoded before modeling. The data covers
47 countries. The largest are US 41.8%, JP 15.6%, GB 4.5%, KR 4.0%, TW 3.8%. This is a global stock market,
not only U.S. stocks.

## Target

`target` is future performance over 60 business days, compared to the other stocks that same week.
Numerai ranks the stocks every week and puts them into five buckets, so the split is always the same:
0.0: 5.0%, 0.25: 20.0%, 0.5: 50.0%, 0.75: 20.0%, 1.0: 5.0%. A model should be judged week by week, not on all rows mixed together.

## The set of stocks changes over time

The number of stocks per week grows from 2,399 to 6,778
in the training years, with a clear drop during the 2008 to 2009 financial crisis (chart 01).
A model trained on early years sees a different market than the one it is tested on.

## Recent years

The later years are in a separate validation file: 2,724,886 rows over 408 weeks,
from 2019-01-04 to 2026-10-23. 85,489 of these rows have no
target yet, because their 60 business days have not passed. These rows must be left out of training and scoring.

The average strength of the feature-target correlation was 0.0055 in 2003 to 2018 and
0.0052 from 2019 onward. 32 of the 100 small
features changed the sign of their correlation between the two periods. See charts 05 and 06.
Most features have correlations close to zero, so some of these sign changes are likely noise rather than real shifts.

## Split check

To do: run `prepare_data.py` from the team repo and confirm the training and validation date
ranges, the 65-weekday gap and the row counts.

## Charts

All charts are in `results/eda/`:

![Stocks per week, 2003 to 2018](../results/eda_sahana/01_stocks_per_week.png)

![Target values](../results/eda_sahana/02_target_values.png)

![Top 15 countries](../results/eda_sahana/03_countries.png)

![Stocks per week, all years](../results/eda_sahana/04_stocks_per_week_all_years.png)

![Feature-target correlation by year](../results/eda_sahana/05_signal_by_year.png)

![Top 5 features over time](../results/eda_sahana/06_top_features_over_time.png)
