from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FORECAST_HORIZON


@dataclass(frozen=True)
class ChronologicalSplit:
    train_index: pd.Index
    validation_index: pd.Index
    test_index: pd.Index


def chronological_train_validation_test_split(
    index: pd.Index,
    train_size: float = 0.70,
    validation_size: float = 0.15,
    *,
    gap: int = FORECAST_HORIZON,
) -> ChronologicalSplit:
    """Split an ordered index and purge the targets just before each holdout."""

    if not 0 < train_size < 1:
        raise ValueError("train_size must be between 0 and 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if train_size + validation_size >= 1:
        raise ValueError("train_size + validation_size must be below 1.")
    if gap < 0:
        raise ValueError("gap must be non-negative.")

    n = len(index)
    train_end = int(n * train_size)
    validation_end = int(n * (train_size + validation_size))
    if train_end <= gap or validation_end - train_end <= gap:
        raise ValueError("train and validation must each contain more observations than gap.")
    return ChronologicalSplit(
        train_index=index[: train_end - gap],
        validation_index=index[train_end : validation_end - gap],
        test_index=index[validation_end:],
    )


def remove_low_variance_features(
    X_train: pd.DataFrame,
    variance_threshold: float = 1e-12,
    min_unique_values: int = 2,
) -> tuple[list[str], pd.DataFrame]:
    variances = X_train.var(axis=0)
    unique_counts = X_train.nunique(axis=0, dropna=True)
    keep_mask = (variances > variance_threshold) & (unique_counts >= min_unique_values)
    kept = keep_mask[keep_mask].index.tolist()
    report = pd.DataFrame(
        {
            "feature": X_train.columns,
            "variance": variances.values,
            "n_unique": unique_counts.values,
            "dropped_low_variance": ~keep_mask.values,
        }
    ).sort_values(["dropped_low_variance", "variance"], ascending=[False, True])
    return kept, report


def remove_high_correlation_features(
    X_train: pd.DataFrame,
    columns: Iterable[str],
    threshold: float = 0.95,
) -> tuple[list[str], pd.DataFrame]:
    columns = list(columns)
    corr = X_train[columns].corr().abs()
    mean_abs_corr = corr.mean(axis=0).fillna(0)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = upper.stack().reset_index()
    pairs.columns = ["feature_a", "feature_b", "abs_corr"]
    pairs = pairs[pairs["abs_corr"] > threshold].sort_values("abs_corr", ascending=False)

    dropped: set[str] = set()
    drop_rows = []
    for feature_a, feature_b, abs_corr in pairs.itertuples(index=False):
        if feature_a in dropped or feature_b in dropped:
            continue
        if mean_abs_corr[feature_a] >= mean_abs_corr[feature_b]:
            drop_feature = feature_a
            keep_feature = feature_b
        else:
            drop_feature = feature_b
            keep_feature = feature_a
        dropped.add(drop_feature)
        drop_rows.append(
            {
                "dropped_feature": drop_feature,
                "kept_feature": keep_feature,
                "abs_corr": abs_corr,
                "dropped_mean_abs_corr": mean_abs_corr[drop_feature],
                "kept_mean_abs_corr": mean_abs_corr[keep_feature],
            }
        )

    kept = [column for column in columns if column not in dropped]
    report = pd.DataFrame(drop_rows)
    return kept, report


def random_forest_importance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    columns: Iterable[str],
    random_state: int = 42,
    n_estimators: int = 300,
    max_depth: int | None = 8,
    min_samples_leaf: int = 10,
    n_jobs: int = -1,
) -> pd.DataFrame:
    columns = list(columns)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train[columns], y_train)
    return (
        pd.DataFrame({"feature": columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def preselect_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    variance_threshold: float = 1e-12,
    correlation_threshold: float = 0.95,
    top_n: int = 50,
    random_state: int = 42,
    n_estimators: int = 300,
) -> dict[str, object]:
    low_variance_kept, variance_report = remove_low_variance_features(
        X_train,
        variance_threshold=variance_threshold,
    )
    corr_kept, correlation_report = remove_high_correlation_features(
        X_train,
        low_variance_kept,
        threshold=correlation_threshold,
    )
    importance = random_forest_importance(
        X_train,
        y_train,
        corr_kept,
        random_state=random_state,
        n_estimators=n_estimators,
    )
    top_features = importance.head(top_n)["feature"].tolist()
    summary = pd.DataFrame(
        [
            {"stage": "initial", "n_features": X_train.shape[1]},
            {"stage": "after_low_variance_filter", "n_features": len(low_variance_kept)},
            {"stage": "after_correlation_filter", "n_features": len(corr_kept)},
            {"stage": f"top_{top_n}_by_random_forest", "n_features": len(top_features)},
        ]
    )
    return {
        "selected_features": top_features,
        "summary": summary,
        "variance_report": variance_report,
        "correlation_report": correlation_report,
        "importance": importance,
        "low_variance_features": low_variance_kept,
        "correlation_filtered_features": corr_kept,
    }


def _make_default_estimator(alpha: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _score_loss(y_true: pd.Series, y_pred: np.ndarray, metric: str) -> float:
    if metric == "rmse":
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    raise ValueError(f"Unsupported metric: {metric!r}. Use 'rmse' or 'mae'.")


def evaluate_feature_subset(
    X: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    *,
    estimator=None,
    n_splits: int = 5,
    metric: str = "rmse",
) -> float:
    if not features:
        return np.inf
    estimator = _make_default_estimator() if estimator is None else estimator
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=FORECAST_HORIZON)
    fold_losses = []
    for train_idx, validation_idx in splitter.split(X):
        model = clone(estimator)
        X_train, X_validation = X.iloc[train_idx][features], X.iloc[validation_idx][features]
        y_train, y_validation = y.iloc[train_idx], y.iloc[validation_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_validation)
        fold_losses.append(_score_loss(y_validation, y_pred, metric))
    return float(np.mean(fold_losses))


def forward_selection(
    X: pd.DataFrame,
    y: pd.Series,
    candidate_features: list[str],
    *,
    estimator=None,
    n_splits: int = 5,
    metric: str = "rmse",
    max_features: int = 30,
    min_relative_improvement: float = 0.005,
) -> tuple[list[str], pd.DataFrame]:
    selected: list[str] = []
    remaining = list(candidate_features)
    history = []
    best_loss = np.inf

    while remaining and len(selected) < max_features:
        step_results = []
        for feature in remaining:
            loss = evaluate_feature_subset(
                X,
                y,
                selected + [feature],
                estimator=estimator,
                n_splits=n_splits,
                metric=metric,
            )
            step_results.append((feature, loss))
        best_feature, candidate_loss = min(step_results, key=lambda item: item[1])
        relative_improvement = (
            np.inf if np.isinf(best_loss) else (best_loss - candidate_loss) / abs(best_loss)
        )
        should_accept = np.isinf(best_loss) or relative_improvement >= min_relative_improvement
        history.append(
            {
                "iteration": len(selected) + 1,
                "action": "add",
                "feature": best_feature,
                "metric": metric,
                "cv_loss": candidate_loss,
                "relative_improvement": relative_improvement,
                "accepted": should_accept,
                "n_features": len(selected) + int(should_accept),
            }
        )
        if not should_accept:
            break
        selected.append(best_feature)
        remaining.remove(best_feature)
        best_loss = candidate_loss

    return selected, pd.DataFrame(history)


def backward_selection(
    X: pd.DataFrame,
    y: pd.Series,
    initial_features: list[str],
    *,
    estimator=None,
    n_splits: int = 5,
    metric: str = "rmse",
    min_features: int = 15,
    max_relative_worsening: float = 0.01,
) -> tuple[list[str], pd.DataFrame]:
    selected = list(initial_features)
    current_loss = evaluate_feature_subset(
        X,
        y,
        selected,
        estimator=estimator,
        n_splits=n_splits,
        metric=metric,
    )
    history = [
        {
            "iteration": 0,
            "action": "start",
            "feature": None,
            "metric": metric,
            "cv_loss": current_loss,
            "relative_worsening": 0.0,
            "accepted": True,
            "n_features": len(selected),
        }
    ]

    while len(selected) > min_features:
        step_results = []
        for feature in selected:
            subset = [candidate for candidate in selected if candidate != feature]
            loss = evaluate_feature_subset(
                X,
                y,
                subset,
                estimator=estimator,
                n_splits=n_splits,
                metric=metric,
            )
            step_results.append((feature, loss))
        feature_to_remove, candidate_loss = min(step_results, key=lambda item: item[1])
        relative_worsening = (candidate_loss - current_loss) / abs(current_loss)
        should_accept = relative_worsening <= max_relative_worsening
        history.append(
            {
                "iteration": len(history),
                "action": "remove",
                "feature": feature_to_remove,
                "metric": metric,
                "cv_loss": candidate_loss,
                "relative_worsening": relative_worsening,
                "accepted": should_accept,
                "n_features": len(selected) - int(should_accept),
            }
        )
        if not should_accept:
            break
        selected.remove(feature_to_remove)
        current_loss = candidate_loss

    return selected, pd.DataFrame(history)
