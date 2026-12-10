from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from .config import (
    ARTIFACTS_DIR,
    END_DATE,
    FORECAST_HORIZON,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    START_DATE,
    TARGET_COLUMN,
    TICKER,
)
from .data import add_return_columns, load_ohlcv
from .features import make_feature_matrix
from .metrics import long_cash_strategy_returns, strategy_comparison
from .models import (
    evaluate_predictions,
    predict_lstm,
    set_global_seed,
    train_boosting_model,
    train_lstm_model,
    train_ridge_model,
)
from .plots import plot_backtest, plot_residuals, plot_selection, plot_validation, set_plot_style
from .selection import (
    backward_selection,
    chronological_train_validation_test_split,
    forward_selection,
    preselect_features,
)


def select_features(X_train, y_train, tables, figures):
    preselection = preselect_features(
        X_train,
        y_train,
        variance_threshold=1e-12,
        correlation_threshold=0.95,
        top_n=50,
        random_state=RANDOM_SEED,
        n_estimators=100,
    )

    candidate_features = preselection["selected_features"]
    preselection_summary = preselection["summary"]
    importance_table = preselection["importance"]

    forward_features, forward_history = forward_selection(
        X_train[candidate_features],
        y_train,
        candidate_features,
        n_splits=5,
        metric="rmse",
        max_features=50,
        min_relative_improvement=0.005,
    )

    backward_features, backward_history = backward_selection(
        X_train[candidate_features],
        y_train,
        candidate_features,
        n_splits=5,
        metric="rmse",
        min_features=15,
        max_relative_worsening=0.01,
    )

    selection_summary = pd.DataFrame(
        [
            {"method": "RandomForest top-50", "n_features": len(candidate_features)},
            {"method": "Forward Selection", "n_features": len(forward_features)},
            {"method": "Backward Selection", "n_features": len(backward_features)},
            {
                "method": "Forward/Backward intersection",
                "n_features": len(set(forward_features) & set(backward_features)),
            },
        ]
    )

    selection_summary.to_csv(tables / "selection_summary.csv", index=False)
    preselection_summary.to_csv(tables / "preselection_summary.csv", index=False)
    importance_table.to_csv(tables / "rf_feature_importance.csv", index=False)
    forward_history.to_csv(tables / "forward_selection_history.csv", index=False)
    backward_history.to_csv(tables / "backward_selection_history.csv", index=False)
    pd.Series(forward_features, name="feature").to_csv(
        tables / "forward_selected_features.csv",
        index=False,
    )
    pd.Series(backward_features, name="feature").to_csv(
        tables / "backward_selected_features.csv",
        index=False,
    )

    plot_selection(forward_history, backward_history, figures)
    return {
        "rf_top_50": candidate_features,
        "forward": forward_features,
        "backward": backward_features,
    }


def fit_validation_models(
    X_train, y_train, X_validation, y_validation, feature_sets, tables, figures
):
    lstm_params = {
        "sequence_length": 20,
        "hidden_size": 64,
        "num_layers": 1,
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "batch_size": 64,
        "max_epochs": 50,
        "patience": 8,
    }
    lstm_model, lstm_history, lstm_pred = train_lstm_model(
        X_train[feature_sets["backward"]],
        y_train,
        X_validation[feature_sets["backward"]],
        y_validation,
        random_state=RANDOM_SEED,
        **lstm_params,
    )
    evaluation_index = lstm_pred.index
    y_eval = y_validation.loc[evaluation_index]
    fitted_models = {("LSTM", "backward"): lstm_model}
    validation_runs = [("LSTM", "backward", "torch", lstm_params, lstm_pred.to_numpy())]

    for feature_set_name, columns in feature_sets.items():
        print(f"Training models for {feature_set_name} ({len(columns)} features)")
        X_fit = X_train[columns]
        X_eval = X_validation.loc[evaluation_index, columns]
        for trained in (
            train_ridge_model(X_fit, y_train),
            train_boosting_model(X_fit, y_train, random_state=RANDOM_SEED),
        ):
            fitted_models[(trained.name, feature_set_name)] = trained.model
            validation_runs.append(
                (
                    trained.name,
                    feature_set_name,
                    trained.backend,
                    trained.best_params,
                    trained.model.predict(X_eval),
                )
            )

    metric_rows = []
    parameter_rows = []
    prediction_frames = []
    for model_name, feature_set, backend, params, predictions in validation_runs:
        metric_rows.append(
            evaluate_predictions(
                y_eval,
                predictions,
                model_name=model_name,
                feature_set=feature_set,
                split="validation",
            )
        )
        parameter_rows.append(
            {
                "model": model_name,
                "feature_set": feature_set,
                "backend": backend,
                "best_params": params,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "Date": evaluation_index,
                    "model": model_name,
                    "feature_set": feature_set,
                    "y_true": y_eval.to_numpy(),
                    "y_pred": predictions,
                }
            )
        )

    validation_metrics = pd.DataFrame(metric_rows).sort_values("RMSE")
    model_parameters = pd.DataFrame(parameter_rows)
    validation_predictions = pd.concat(prediction_frames, ignore_index=True)
    validation_metrics.to_csv(tables / "model_validation_metrics.csv", index=False)
    model_parameters.to_csv(tables / "model_parameters.csv", index=False)
    validation_predictions.to_csv(tables / "validation_predictions.csv", index=False)
    lstm_history.to_csv(tables / "lstm_training_history.csv", index=False)
    validation_metrics.loc[validation_metrics["model"] == "LSTM"].to_csv(
        tables / "lstm_validation_metrics.csv",
        index=False,
    )
    validation_predictions.loc[validation_predictions["model"] == "LSTM"].to_csv(
        tables / "lstm_validation_predictions.csv",
        index=False,
    )

    plot_validation(lstm_history, validation_metrics, figures)
    return validation_metrics.iloc[0], fitted_models


def evaluate_holdout(
    X,
    y,
    X_test,
    y_test,
    model_frame,
    split,
    feature_sets,
    best_validation_row,
    fitted_models,
    tables,
    figures,
):
    model_name = best_validation_row["model"]
    feature_set = best_validation_row["feature_set"]
    columns = feature_sets[feature_set]
    final_model = fitted_models[(model_name, feature_set)]

    if model_name == "LSTM":
        context = X.loc[X.index < split.test_index[0], columns].tail(
            final_model.sequence_length - 1
        )
        test_inputs = pd.concat([context, X_test[columns]])
        test_prediction = predict_lstm(final_model, test_inputs, index=test_inputs.index).loc[
            split.test_index
        ]
    else:
        fit_index = X.index[X.index <= split.validation_index[-1]]
        final_model = clone(final_model).fit(X.loc[fit_index, columns], y.loc[fit_index])
        test_prediction = pd.Series(
            final_model.predict(X_test[columns]), index=X_test.index, name="y_pred"
        )

    test_metrics = pd.DataFrame(
        [
            evaluate_predictions(
                y_test,
                test_prediction,
                model_name=model_name,
                feature_set=feature_set,
                split="test",
            )
        ]
    )
    test_predictions = pd.DataFrame(
        {
            "Date": test_prediction.index,
            "model": model_name,
            "feature_set": feature_set,
            "y_true": y_test.to_numpy(),
            "y_pred": test_prediction.to_numpy(),
        }
    )
    strategy_frame = long_cash_strategy_returns(
        model_frame.loc[split.test_index, "daily_log_return"],
        test_prediction,
        threshold=0.0,
        transaction_cost=0.0005,
        returns_are_log=True,
    )
    backtest_summary = strategy_comparison(strategy_frame)

    test_metrics.to_csv(tables / "test_metrics.csv", index=False)
    test_predictions.to_csv(tables / "test_predictions.csv", index=False)
    strategy_frame.to_csv(tables / "test_backtest_daily.csv")
    backtest_summary.to_csv(tables / "test_backtest_summary.csv", index=False)

    plot_backtest(strategy_frame, test_predictions, model_name, feature_set, figures)
    return test_predictions, test_metrics, backtest_summary


def report_residuals(test_predictions, tables, figures):
    residuals = test_predictions.copy()
    residuals["residual"] = residuals["y_true"] - residuals["y_pred"]
    residuals["abs_error"] = residuals["residual"].abs()

    worst_errors = residuals.sort_values("abs_error", ascending=False).head(10)
    worst_errors.to_csv(tables / "test_worst_errors.csv", index=False)
    plot_residuals(residuals, figures)


def run(output_dir: Path = ARTIFACTS_DIR) -> None:
    tables, figures = output_dir / "tables", output_dir / "figures"
    processed = PROCESSED_DATA_DIR if output_dir == ARTIFACTS_DIR else output_dir / "processed"
    for path in (tables, figures, processed):
        path.mkdir(parents=True, exist_ok=True)
    set_plot_style()
    set_global_seed(RANDOM_SEED)
    raw = load_ohlcv(TICKER, start=START_DATE, end=END_DATE, force_download=False)
    data = add_return_columns(raw, horizon=FORECAST_HORIZON)
    features = make_feature_matrix(data)
    model_frame = features.join(data[[TARGET_COLUMN, "daily_log_return"]]).dropna()
    model_frame.to_csv(processed / f"{TICKER}_features_target.csv.gz", compression="gzip")
    X = model_frame[features.columns]
    y = model_frame[TARGET_COLUMN]
    split = chronological_train_validation_test_split(model_frame.index)
    X_train, y_train = X.loc[split.train_index], y.loc[split.train_index]
    X_validation, y_validation = X.loc[split.validation_index], y.loc[split.validation_index]
    X_test, y_test = X.loc[split.test_index], y.loc[split.test_index]

    feature_sets = select_features(X_train, y_train, tables, figures)
    best_model, fitted_models = fit_validation_models(
        X_train, y_train, X_validation, y_validation, feature_sets, tables, figures
    )
    predictions, metrics, backtest = evaluate_holdout(
        X,
        y,
        X_test,
        y_test,
        model_frame,
        split,
        feature_sets,
        best_model,
        fitted_models,
        tables,
        figures,
    )
    report_residuals(predictions, tables, figures)
    print(metrics.round(6).to_string(index=False))
    print(backtest.round(6).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and backtest QQQ five-day return models.")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()
    run(args.output_dir.resolve())


if __name__ == "__main__":
    main()
