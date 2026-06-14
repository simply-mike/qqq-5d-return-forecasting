from __future__ import annotations

import numpy as np
import pandas as pd


def smape(y_true, y_pred, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum((np.abs(y_true) + np.abs(y_pred)) / 2, eps)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1
    return float(drawdown.min())


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.std(ddof=1) == 0:
        return np.nan
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std(ddof=1))


def trading_summary(returns: pd.Series, periods_per_year: int = 252) -> dict:
    returns = returns.dropna()
    equity = (1 + returns).cumprod()
    years = len(returns) / periods_per_year
    total_return = equity.iloc[-1] - 1 if len(equity) else np.nan
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan
    return {
        "total_return": float(total_return),
        "annualized_return": float(annual_return),
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(periods_per_year)),
        "sharpe": annualized_sharpe(returns, periods_per_year),
        "max_drawdown": max_drawdown(equity) if len(equity) else np.nan,
        "win_rate": float((returns > 0).mean()) if len(returns) else np.nan,
    }


def long_cash_strategy_returns(
    daily_returns: pd.Series,
    predicted_horizon_returns: pd.Series,
    threshold: float = 0.0,
    transaction_cost: float = 0.0005,
    returns_are_log: bool = False,
) -> pd.DataFrame:
    daily_returns = np.expm1(daily_returns) if returns_are_log else daily_returns
    frame = pd.DataFrame(
        {
            "daily_return": daily_returns,
            "predicted_horizon_return": predicted_horizon_returns,
        }
    ).dropna()
    frame["raw_signal"] = (frame["predicted_horizon_return"] > threshold).astype(float)
    frame["signal"] = frame["raw_signal"].shift(1).fillna(0.0)
    frame["turnover"] = frame["signal"].diff().abs().fillna(frame["signal"].abs())
    frame["strategy_return"] = frame["signal"] * frame["daily_return"] - frame["turnover"] * transaction_cost
    frame["buy_hold_return"] = frame["daily_return"]
    frame["strategy_equity"] = (1 + frame["strategy_return"]).cumprod()
    frame["buy_hold_equity"] = (1 + frame["buy_hold_return"]).cumprod()
    return frame


def strategy_comparison(strategy_frame: pd.DataFrame) -> pd.DataFrame:
    strategy = trading_summary(strategy_frame["strategy_return"])
    buy_hold = trading_summary(strategy_frame["buy_hold_return"])
    strategy["average_exposure"] = float(strategy_frame["signal"].mean())
    strategy["turnover"] = float(strategy_frame["turnover"].mean())
    buy_hold["average_exposure"] = 1.0
    buy_hold["turnover"] = 0.0
    return pd.DataFrame(
        [
            {"strategy": "model_long_cash", **strategy},
            {"strategy": "buy_and_hold", **buy_hold},
        ]
    )
