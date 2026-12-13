# QQQ 5-Day Return Forecasting

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![PyTorch 2.15.0](https://img.shields.io/badge/PyTorch-2.15.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![XGBoost 3.4.1](https://img.shields.io/badge/XGBoost-3.4.1-247BA0?style=flat-square)

## Overview

Research pipeline forecasting the next five trading days' log return for
the QQQ ETF from daily OHLCV data. It compares Ridge regression, XGBoost, and an
LSTM, then evaluates a long/cash strategy against buy-and-hold.

## Quick start

Requires Python 3.12 and uv. Run these commands from the repository root. The raw QQQ
snapshot and saved experiment results are included.

On macOS, install the OpenMP runtime for XGBoost with `brew install libomp`.

```bash
uv sync --locked
uv run --locked python -m src.pipeline
```

The pipeline loads the bundled OHLCV snapshot, selects features, trains the
models, and runs the holdout backtest. It writes tables and plots under
`artifacts/` and the feature matrix under `data/processed/`.

## Usage

Use a separate output directory to keep the reports from different runs.

```bash
uv run --locked python -m src.pipeline --output-dir /tmp/qqq-results
```

Open the [report notebook](notebooks/qqq_forecast_report.ipynb) to inspect the
saved tables and plots.

## Results

The pipeline generates 695 features and compares variance and correlation
filters, random forest importance, and forward and backward selection on
chronologically ordered data. Train/validation, validation/test, and CV
boundaries leave a five-observation gap so training targets end before the
next evaluation period. Models are compared on the same validation dates.
Ridge with backward-selected features had the lowest validation RMSE, `0.034078`.

On the test split, Ridge recorded MAE `0.021460`, RMSE `0.027637`, SMAPE `163.053`,
R² `-0.0286`, and directional accuracy `52.64%`. The backtest applies a
one-day signal lag and a 5 basis point cost on position changes.

| Strategy | Total return | Sharpe | Maximum drawdown |
| --- | ---: | ---: | ---: |
| Model long/cash | 92.1% | 1.24 | -17.3% |
| Buy-and-hold | 167.7% | 1.43 | -22.8% |

In this run, lower drawdown came with lower return and Sharpe.

## Checks

```bash
uv run --locked ruff check
uv run --locked python -m unittest discover -s tests -v
```

Run the [Backtest workflow](https://github.com/simply-mike/qqq-5d-return-forecasting/actions/workflows/backtest.yml)
manually to download regenerated tables and figures as a GitHub Actions artifact.

## Project structure

| Path | Purpose |
| --- | --- |
| [`src/pipeline.py`](src/pipeline.py) | Training, model selection, and holdout backtest |
| [`data/raw/QQQ_ohlcv.csv`](data/raw/QQQ_ohlcv.csv) | Daily OHLCV snapshot |
| [`src/`](src/) | Data, feature engineering, model training, and evaluation helpers |
| [`artifacts/tables/`](artifacts/tables/) and [`artifacts/figures/`](artifacts/figures/) | Saved metrics, predictions, and plots |
