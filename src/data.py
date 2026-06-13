from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    END_DATE,
    FORECAST_HORIZON,
    RAW_DATA_DIR,
    START_DATE,
    TARGET_COLUMN,
    TICKER,
)


def raw_data_path(ticker: str = TICKER):
    return RAW_DATA_DIR / f"{ticker}_ohlcv.csv"


def _normalize_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        if len(result.columns.names) > 1 and result.columns.names[0] == "Price":
            result.columns = result.columns.get_level_values(0)
        else:
            result.columns = result.columns.get_level_values(-1)

    expected = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    missing = [column for column in expected if column not in result.columns]
    if missing:
        raise ValueError(f"Missing expected OHLCV columns: {missing}")

    result = result[expected].copy()
    result.columns.name = None
    result.index = pd.to_datetime(result.index)
    result.index.name = "Date"
    return result.sort_index()


def download_ohlcv(
    ticker: str = TICKER,
    start: str = START_DATE,
    end: str | None = END_DATE,
) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise ValueError(f"No data returned by yfinance for ticker={ticker!r}.")
    return _normalize_yfinance_columns(df)


def load_ohlcv(
    ticker: str = TICKER,
    start: str = START_DATE,
    end: str | None = END_DATE,
    force_download: bool = False,
) -> pd.DataFrame:
    path = raw_data_path(ticker)
    if path.exists() and not force_download:
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        return _normalize_yfinance_columns(df)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = download_ohlcv(ticker=ticker, start=start, end=end)
    df.to_csv(path)
    return df


def add_future_log_return(
    df: pd.DataFrame,
    price_col: str = "Adj Close",
    horizon: int = FORECAST_HORIZON,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    result = df.copy()
    result[target_col] = np.log(result[price_col].shift(-horizon) / result[price_col])
    return result


def add_return_columns(
    df: pd.DataFrame,
    price_col: str = "Adj Close",
    horizon: int = FORECAST_HORIZON,
) -> pd.DataFrame:
    result = df.copy()
    result["daily_log_return"] = np.log(result[price_col] / result[price_col].shift(1))
    result[f"past_{horizon}d_log_return"] = np.log(
        result[price_col] / result[price_col].shift(horizon)
    )
    result = add_future_log_return(result, price_col=price_col, horizon=horizon)
    return result


def basic_data_checks(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "start": df.index.min(),
        "end": df.index.max(),
        "missing_share": df.isna().mean().sort_values(ascending=False),
        "duplicated_index": int(df.index.duplicated().sum()),
    }
