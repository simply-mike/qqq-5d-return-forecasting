# QQQ 5-Day Return Forecasting

Machine learning project for forecasting the future 5-day log return of the QQQ ETF.

The project is framed as a financial time-series task: instead of predicting the exact price level, models estimate `future_5d_log_return`, and the final model is evaluated both with regression metrics and a simple `long/cash` trading strategy.

## Project Summary

- Instrument: QQQ ETF
- Data frequency: daily OHLCV
- Period: 2000-01-03 to 2026-06-12
- Target: future 5-day log return
- Features generated: 695
- Feature selection: low variance filter, correlation filter, Random Forest importance, Forward Selection, Backward Selection
- Models: Ridge Regression, XGBoost, LSTM
- Final model: Ridge Regression on the Backward Selection feature set

## Main Results

Best validation model by RMSE:

- `Ridge / backward`
- validation RMSE: `0.033893`

Final test metrics:

- MAE: `0.021475`
- RMSE: `0.027677`
- SMAPE: `162.448`
- R^2: `-0.0316`
- directional accuracy: `0.5374`

Backtest summary:

- `long/cash` total return: `90.4%`
- `buy-and-hold` total return: `167.7%`
- `long/cash` Sharpe: `1.21`
- `buy-and-hold` Sharpe: `1.43`
- `long/cash` max drawdown: `-17.7%`
- `buy-and-hold` max drawdown: `-22.8%`

The strategy did not outperform buy-and-hold by return or Sharpe ratio, but it reduced maximum drawdown. In this setup, the model is more useful as a risk-control signal than as a standalone alpha source.

## Repository Structure

```text
.
├── HW3_QQQ_5d_return_report.ipynb
├── artifacts
│   ├── figures
│   └── tables
├── data
│   └── raw
│       └── QQQ_ohlcv.csv
├── src
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── models.py
│   ├── plots.py
│   └── selection.py
└── requirements.txt
```

## How To Run

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open and run:

```text
HW3_QQQ_5d_return_report.ipynb
```

The notebook uses cached tables and figures from `artifacts/` where available, so rerunning the report is fast. The source modules in `src/` contain the data loading, feature engineering, feature selection, model training, and backtest logic.

## Notes

The project intentionally uses chronological train, validation, and test splits to avoid look-ahead leakage. The final backtest shifts the signal by one day and includes a 5 bps transaction cost on position changes.
