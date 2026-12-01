# QQQ 5-Day Return Forecasting

## Overview

Notebook-based experiment forecasting the next five trading days' log return for
the QQQ ETF from daily OHLCV data. It compares Ridge regression, XGBoost, and an
LSTM, then evaluates a long/cash strategy against buy-and-hold.

## Quick start

Requires Python 3.12. Run these commands from the repository root. The raw QQQ
snapshot and cached experiment results are included.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt notebook
jupyter notebook HW3_QQQ_5d_return_report.ipynb
```

Select the Python kernel from `.venv` and run the notebook cells in order. If
Jupyter asks for the original `hw3-qqq` kernel, choose `Python 3 (ipykernel)`
from the new environment.

## Usage

To execute the report without the web UI and keep its executed copy in a separate
file, use the same environment.

```bash
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=python3 \
  --output-dir=/tmp --output qqq-executed \
  HW3_QQQ_5d_return_report.ipynb
```

The notebook uses the checked-in OHLCV snapshot from 2000-01-03 to 2026-06-12
and reuses result tables where available. It can write tables and figures back
to `artifacts/` even when it reuses cached results.

## Results

The notebook generates 695 features and compares variance and correlation
filters, random forest importance, and forward and backward selection on
chronologically ordered data. Ridge with backward-selected features had the
lowest validation RMSE, `0.033893`.

On the test split, Ridge recorded MAE `0.021475`, RMSE `0.027677`, SMAPE `162.448`,
R² `-0.0316`, and directional accuracy `53.74%`. The backtest applies a
one-day signal lag and a 5 basis point cost on position changes.

| Strategy | Total return | Sharpe | Maximum drawdown |
| --- | ---: | ---: | ---: |
| Model long/cash | 90.4% | 1.21 | -17.7% |
| Buy-and-hold | 167.7% | 1.43 | -22.8% |

In this run, lower drawdown came with lower return and Sharpe. The current
chronological splits have no gap at the boundaries, so adjacent five-day
targets can overlap across splits.

## Project structure

| Path | Purpose |
| --- | --- |
| [`HW3_QQQ_5d_return_report.ipynb`](HW3_QQQ_5d_return_report.ipynb) | Data analysis, model selection, evaluation, and backtest |
| [`data/raw/QQQ_ohlcv.csv`](data/raw/QQQ_ohlcv.csv) | Daily OHLCV snapshot |
| [`src/`](src/) | Data, feature engineering, model training, and evaluation helpers |
| [`artifacts/tables/`](artifacts/tables/) and [`artifacts/figures/`](artifacts/figures/) | Saved metrics, predictions, and plots |
