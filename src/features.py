from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FORECAST_HORIZON, TARGET_COLUMN


PRICE_COL = "Adj Close"


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def _safe_log(series: pd.Series) -> pd.Series:
    return np.log(series.where(series > 0))


def _rsi(series: pd.Series, window: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = _safe_divide(avg_gain, avg_loss)
    return 100 - (100 / (1 + rs))


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    ranges = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def _atr(df: pd.DataFrame, window: int) -> pd.Series:
    return _true_range(df).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def _obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum()


def _stochastic_k(df: pd.DataFrame, window: int) -> pd.Series:
    low = df["Low"].rolling(window).min()
    high = df["High"].rolling(window).max()
    return 100 * _safe_divide(df["Close"] - low, high - low)


def _williams_r(df: pd.DataFrame, window: int) -> pd.Series:
    low = df["Low"].rolling(window).min()
    high = df["High"].rolling(window).max()
    return -100 * _safe_divide(high - df["Close"], high - low)


def _rolling_autocorr(series: pd.Series, window: int, lag: int) -> pd.Series:
    return series.rolling(window).corr(series.shift(lag))


def _spectral_entropy(values: np.ndarray) -> float:
    values = values - np.nanmean(values)
    power = np.abs(np.fft.rfft(values)) ** 2
    power = power[1:]
    total = np.nansum(power)
    if total <= 0 or not np.isfinite(total):
        return np.nan
    probs = power / total
    return float(-np.nansum(probs * np.log(probs + 1e-12)))


def _spectral_centroid(values: np.ndarray) -> float:
    values = values - np.nanmean(values)
    power = np.abs(np.fft.rfft(values)) ** 2
    freqs = np.fft.rfftfreq(len(values))
    power = power[1:]
    freqs = freqs[1:]
    total = np.nansum(power)
    if total <= 0 or not np.isfinite(total):
        return np.nan
    return float(np.nansum(freqs * power) / total)


def _spectral_energy(values: np.ndarray) -> float:
    values = values - np.nanmean(values)
    return float(np.nansum(values**2))


def _spectral_dominant_frequency(values: np.ndarray) -> float:
    values = values - np.nanmean(values)
    power = np.abs(np.fft.rfft(values)) ** 2
    freqs = np.fft.rfftfreq(len(values))
    if len(power) <= 1:
        return np.nan
    idx = int(np.nanargmax(power[1:]) + 1)
    return float(freqs[idx])


def _add_base_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    features["base__adj_close"] = close
    features["base__close"] = df["Close"]
    features["base__volume"] = df["Volume"]
    features["base__daily_log_return"] = daily_return
    features[f"base__past_{FORECAST_HORIZON}d_log_return"] = np.log(
        close / close.shift(FORECAST_HORIZON)
    )
    features["base__high_low_range"] = _safe_divide(df["High"] - df["Low"], close)
    features["base__open_close_return"] = np.log(df["Close"] / df["Open"])
    features["base__close_to_high"] = _safe_divide(df["Close"], df["High"])
    features["base__close_to_low"] = _safe_divide(df["Close"], df["Low"])
    features["base__log_volume"] = _safe_log(df["Volume"])


def _add_lag_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))
    past_return = np.log(close / close.shift(FORECAST_HORIZON))
    volume_log = _safe_log(df["Volume"])
    intraday_range = _safe_divide(df["High"] - df["Low"], close)

    lag_sources = {
        "price": close,
        "daily_return": daily_return,
        f"past_{FORECAST_HORIZON}d_return": past_return,
        "log_volume": volume_log,
        "intraday_range": intraday_range,
    }
    for name, series in lag_sources.items():
        for lag in range(1, 31):
            features[f"lag__{name}_lag_{lag}"] = series.shift(lag)

    for lag in [5, 10, 21, 42, 63, 126, 252]:
        features[f"lag__seasonal_price_lag_{lag}"] = close.shift(lag)
        features[f"lag__seasonal_return_lag_{lag}"] = daily_return.shift(lag)

    for lag in range(1, 11):
        features[f"lag__price_diff_lag_{lag}"] = close.diff().shift(lag)
        features[f"lag__return_diff_lag_{lag}"] = daily_return.diff().shift(lag)
        features[f"lag__log_price_lag_{lag}"] = _safe_log(close).shift(lag)


def _add_rolling_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))
    volume_log = _safe_log(df["Volume"])

    windows = [3, 5, 7, 10, 14, 21, 30, 42, 63]
    stats = {
        "mean": lambda x: x.mean(),
        "median": lambda x: x.median(),
        "std": lambda x: x.std(),
        "min": lambda x: x.min(),
        "max": lambda x: x.max(),
        "range": lambda x: x.max() - x.min(),
        "var": lambda x: x.var(),
        "skew": lambda x: x.skew(),
        "kurt": lambda x: x.kurt(),
        "q25": lambda x: x.quantile(0.25),
        "q75": lambda x: x.quantile(0.75),
    }

    for window in windows:
        rolling_return = daily_return.rolling(window)
        rolling_price = close.rolling(window)
        for stat_name, func in stats.items():
            if stat_name == "kurt" and window < 4:
                continue
            features[f"roll__return_{stat_name}_{window}"] = func(rolling_return)
            features[f"roll__price_{stat_name}_{window}"] = func(rolling_price)
        features[f"roll__return_iqr_{window}"] = (
            features[f"roll__return_q75_{window}"] - features[f"roll__return_q25_{window}"]
        )
        features[f"roll__price_iqr_{window}"] = (
            features[f"roll__price_q75_{window}"] - features[f"roll__price_q25_{window}"]
        )
        features[f"roll__price_zscore_{window}"] = _safe_divide(
            close - features[f"roll__price_mean_{window}"],
            features[f"roll__price_std_{window}"],
        )
        features[f"roll__return_zscore_{window}"] = _safe_divide(
            daily_return - features[f"roll__return_mean_{window}"],
            features[f"roll__return_std_{window}"],
        )

    for window in [5, 10, 21, 30, 63]:
        rolling_volume = volume_log.rolling(window)
        features[f"roll__log_volume_mean_{window}"] = rolling_volume.mean()
        features[f"roll__log_volume_std_{window}"] = rolling_volume.std()
        features[f"roll__log_volume_zscore_{window}"] = _safe_divide(
            volume_log - features[f"roll__log_volume_mean_{window}"],
            features[f"roll__log_volume_std_{window}"],
        )


def _add_ema_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    for span in [3, 5, 7, 10, 12, 14, 20, 26, 30, 50, 100, 200]:
        ema = close.ewm(span=span, adjust=False, min_periods=span).mean()
        ema_return = daily_return.ewm(span=span, adjust=False, min_periods=span).mean()
        dema = 2 * ema - ema.ewm(span=span, adjust=False, min_periods=span).mean()
        tema = (
            3 * ema
            - 3 * ema.ewm(span=span, adjust=False, min_periods=span).mean()
            + ema.ewm(span=span, adjust=False, min_periods=span)
            .mean()
            .ewm(span=span, adjust=False, min_periods=span)
            .mean()
        )

        features[f"ema__price_ema_{span}"] = ema
        features[f"ema__return_ema_{span}"] = ema_return
        features[f"ema__price_dema_{span}"] = dema
        features[f"ema__price_tema_{span}"] = tema
        features[f"ema__price_to_ema_{span}"] = _safe_divide(close, ema) - 1

    for alpha in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        features[f"ema__price_alpha_{str(alpha).replace('.', '_')}"] = close.ewm(
            alpha=alpha,
            adjust=False,
        ).mean()


def _add_technical_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    for window in [7, 14, 21, 30]:
        features[f"tech__rsi_{window}"] = _rsi(close, window)
        features[f"tech__stoch_k_{window}"] = _stochastic_k(df, window)
        features[f"tech__stoch_d_{window}"] = features[f"tech__stoch_k_{window}"].rolling(3).mean()
        features[f"tech__williams_r_{window}"] = _williams_r(df, window)
        features[f"tech__roc_{window}"] = close.pct_change(window)
        features[f"tech__momentum_{window}"] = close - close.shift(window)
        features[f"tech__atr_{window}"] = _atr(df, window)
        features[f"tech__volatility_ratio_{window}"] = _safe_divide(
            daily_return.rolling(window).std(),
            daily_return.rolling(window * 2).std(),
        )

    for fast, slow, signal in [(12, 26, 9), (5, 35, 5), (19, 39, 9)]:
        fast_ema = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
        slow_ema = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd = fast_ema - slow_ema
        macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
        features[f"tech__macd_{fast}_{slow}"] = macd
        features[f"tech__macd_signal_{fast}_{slow}_{signal}"] = macd_signal
        features[f"tech__macd_hist_{fast}_{slow}_{signal}"] = macd - macd_signal

    for window in [10, 20, 30, 50]:
        mid = close.rolling(window).mean()
        std = close.rolling(window).std()
        upper = mid + 2 * std
        lower = mid - 2 * std
        features[f"tech__bollinger_mid_{window}"] = mid
        features[f"tech__bollinger_upper_{window}"] = upper
        features[f"tech__bollinger_lower_{window}"] = lower
        features[f"tech__bollinger_width_{window}"] = _safe_divide(upper - lower, mid)
        features[f"tech__bollinger_position_{window}"] = _safe_divide(close - lower, upper - lower)

    obv = _obv(df)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    for window in [5, 10, 21, 30]:
        features[f"tech__obv_ema_{window}"] = obv.ewm(
            span=window,
            adjust=False,
            min_periods=window,
        ).mean()
        features[f"tech__vwap_{window}"] = _safe_divide(
            (typical_price * df["Volume"]).rolling(window).sum(),
            df["Volume"].rolling(window).sum(),
        )


def _add_calendar_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    index = df.index
    features["time__dayofweek"] = pd.Series(index.dayofweek, index=index)
    features["time__dayofmonth"] = pd.Series(index.day, index=index)
    features["time__month"] = pd.Series(index.month, index=index)
    features["time__quarter"] = pd.Series(index.quarter, index=index)
    features["time__dayofyear"] = pd.Series(index.dayofyear, index=index)
    features["time__weekofyear"] = pd.Series(index.isocalendar().week.astype(int), index=index)
    features["time__is_month_start"] = pd.Series(index.is_month_start.astype(int), index=index)
    features["time__is_month_end"] = pd.Series(index.is_month_end.astype(int), index=index)
    features["time__is_quarter_start"] = pd.Series(index.is_quarter_start.astype(int), index=index)
    features["time__is_quarter_end"] = pd.Series(index.is_quarter_end.astype(int), index=index)

    dayofweek = features["time__dayofweek"]
    month = features["time__month"]
    dayofyear = features["time__dayofyear"]
    features["time__dayofweek_sin"] = np.sin(2 * np.pi * dayofweek / 7)
    features["time__dayofweek_cos"] = np.cos(2 * np.pi * dayofweek / 7)
    features["time__month_sin"] = np.sin(2 * np.pi * month / 12)
    features["time__month_cos"] = np.cos(2 * np.pi * month / 12)
    features["time__dayofyear_sin"] = np.sin(2 * np.pi * dayofyear / 365.25)
    features["time__dayofyear_cos"] = np.cos(2 * np.pi * dayofyear / 365.25)

    for value in range(5):
        features[f"time__dow_{value}"] = (dayofweek == value).astype(int)
    for value in range(1, 13):
        features[f"time__month_{value}"] = (month == value).astype(int)


def _add_statistical_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    for window in [30, 63, 126]:
        for lag in [1, 2, 3, 5, 10, 21]:
            if lag < window:
                features[f"stat__return_autocorr_w{window}_lag{lag}"] = _rolling_autocorr(
                    daily_return,
                    window,
                    lag,
                )
        mean_abs = daily_return.abs().rolling(window).mean()
        std = daily_return.rolling(window).std()
        mean = daily_return.rolling(window).mean()
        features[f"stat__return_cv_{window}"] = _safe_divide(std, mean.abs())
        features[f"stat__return_energy_{window}"] = daily_return.rolling(window).apply(
            lambda values: float(np.nansum(values**2)),
            raw=True,
        )
        features[f"stat__return_zero_crossings_{window}"] = daily_return.rolling(window).apply(
            lambda values: float(np.nansum(np.diff(np.signbit(values)))),
            raw=True,
        )
        features[f"stat__mean_abs_return_{window}"] = mean_abs
        features[f"stat__local_extrema_count_{window}"] = daily_return.rolling(window).apply(
            lambda values: float(
                np.nansum(
                    ((values[1:-1] > values[:-2]) & (values[1:-1] > values[2:]))
                    | ((values[1:-1] < values[:-2]) & (values[1:-1] < values[2:]))
                )
            ),
            raw=True,
        )


def _add_frequency_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    for window in [30, 63, 126]:
        rolling = daily_return.rolling(window)
        features[f"freq__return_spectral_entropy_{window}"] = rolling.apply(
            _spectral_entropy,
            raw=True,
        )
        features[f"freq__return_spectral_centroid_{window}"] = rolling.apply(
            _spectral_centroid,
            raw=True,
        )
        features[f"freq__return_spectral_energy_{window}"] = rolling.apply(
            _spectral_energy,
            raw=True,
        )
        features[f"freq__return_dominant_frequency_{window}"] = rolling.apply(
            _spectral_dominant_frequency,
            raw=True,
        )


def _add_composite_features(features: dict[str, pd.Series], df: pd.DataFrame) -> None:
    close = df[PRICE_COL]
    daily_return = np.log(close / close.shift(1))

    for short, long in [(5, 21), (10, 30), (21, 63), (30, 126), (50, 200)]:
        short_ma = close.rolling(short).mean()
        long_ma = close.rolling(long).mean()
        short_vol = daily_return.rolling(short).std()
        long_vol = daily_return.rolling(long).std()
        features[f"comp__ma_ratio_{short}_{long}"] = _safe_divide(short_ma, long_ma) - 1
        features[f"comp__price_distance_ma_{short}"] = _safe_divide(close, short_ma) - 1
        features[f"comp__ma_cross_{short}_{long}"] = (short_ma > long_ma).astype(float)
        features[f"comp__volatility_change_{short}_{long}"] = _safe_divide(short_vol, long_vol) - 1
        features[f"comp__return_mean_to_vol_{short}_{long}"] = _safe_divide(
            daily_return.rolling(short).mean(),
            long_vol,
        )

    for window in [10, 20, 30]:
        rolling_min = close.rolling(window).min()
        rolling_max = close.rolling(window).max()
        features[f"comp__price_channel_position_{window}"] = _safe_divide(
            close - rolling_min,
            rolling_max - rolling_min,
        )
        features[f"comp__drawdown_from_rolling_max_{window}"] = close / rolling_max - 1


def make_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    required = ["Open", "High", "Low", "Close", PRICE_COL, "Volume"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns required for feature generation: {missing}")

    working = df.sort_index().copy()
    features: dict[str, pd.Series] = {}

    _add_base_features(features, working)
    _add_lag_features(features, working)
    _add_rolling_features(features, working)
    _add_ema_features(features, working)
    _add_technical_features(features, working)
    _add_calendar_features(features, working)
    _add_statistical_features(features, working)
    _add_frequency_features(features, working)
    _add_composite_features(features, working)

    feature_matrix = pd.DataFrame(features, index=working.index)
    feature_matrix = feature_matrix.replace([np.inf, -np.inf], np.nan)
    leaked = [column for column in feature_matrix.columns if TARGET_COLUMN in column or column.startswith("future_")]
    if leaked:
        raise ValueError(f"Future-looking columns leaked into features: {leaked}")
    return feature_matrix


def describe_feature_groups(columns: list[str]) -> pd.DataFrame:
    groups = []
    for column in columns:
        groups.append(column.split("__", 1)[0] if "__" in column else "other")
    return (
        pd.Series(groups, name="group")
        .value_counts()
        .rename_axis("feature_group")
        .reset_index(name="n_features")
    )
