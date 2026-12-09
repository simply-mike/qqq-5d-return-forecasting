from __future__ import annotations

import random
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FORECAST_HORIZON
from .metrics import smape


os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


@dataclass
class FittedModelResult:
    name: str
    model: object
    best_params: dict
    backend: str


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        pass


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "SMAPE": smape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "directional_accuracy": float((np.sign(y_true) == np.sign(y_pred)).mean()),
    }


def evaluate_predictions(
    y_true: pd.Series,
    y_pred,
    *,
    model_name: str,
    feature_set: str,
    split: str,
) -> dict[str, object]:
    row = {
        "model": model_name,
        "feature_set": feature_set,
        "split": split,
    }
    row.update(regression_metrics(y_true, y_pred))
    return row


def train_ridge_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    alphas: Iterable[float] = (0.01, 0.1, 1, 10, 100, 1000),
    n_splits: int = 5,
    n_jobs: int = 1,
) -> FittedModelResult:
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ]
    )
    search = GridSearchCV(
        pipeline,
        param_grid={"model__alpha": list(alphas)},
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=n_splits, gap=FORECAST_HORIZON),
        n_jobs=n_jobs,
    )
    search.fit(X_train, y_train)
    return FittedModelResult(
        name="Ridge",
        model=search.best_estimator_,
        best_params=search.best_params_,
        backend="sklearn",
    )


def _make_xgboost_regressor(random_state: int = 42):
    from xgboost import XGBRegressor

    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )


def train_boosting_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    random_state: int = 42,
    n_splits: int = 5,
    n_jobs: int = 1,
) -> FittedModelResult:
    model = _make_xgboost_regressor(random_state=random_state)
    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [3],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
    }
    search = GridSearchCV(
        model,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=n_splits, gap=FORECAST_HORIZON),
        n_jobs=n_jobs,
    )
    search.fit(X_train, y_train)
    return FittedModelResult(
        name="XGBoost",
        model=search.best_estimator_,
        best_params=search.best_params_,
        backend="xgboost",
    )


class TorchLSTMRegressor:
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        import torch
        from torch import nn

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                lstm_dropout = dropout if num_layers > 1 else 0.0
                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=lstm_dropout,
                    batch_first=True,
                )
                self.dropout = nn.Dropout(dropout)
                self.output = nn.Linear(hidden_size, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = self.dropout(out[:, -1, :])
                return self.output(out).squeeze(-1)

        self.torch = torch
        self.model = _Model()


def make_lstm_sequences(
    X: pd.DataFrame,
    y: pd.Series,
    sequence_length: int = 20,
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    X_values = X.to_numpy(dtype=np.float32)
    y_values = y.to_numpy(dtype=np.float32)
    sequences = []
    targets = []
    indices = []
    for end in range(sequence_length - 1, len(X_values)):
        start = end - sequence_length + 1
        sequences.append(X_values[start : end + 1])
        targets.append(y_values[end])
        indices.append(y.index[end])
    return np.asarray(sequences), np.asarray(targets), pd.Index(indices)


def train_lstm_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    *,
    sequence_length: int = 20,
    hidden_size: int = 64,
    num_layers: int = 1,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    max_epochs: int = 80,
    patience: int = 10,
    random_state: int = 42,
) -> tuple[TorchLSTMRegressor, pd.DataFrame, pd.Series]:
    set_global_seed(random_state)
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        index=X_train.index,
        columns=X_train.columns,
    )
    X_validation_scaled = pd.DataFrame(
        scaler.transform(X_validation),
        index=X_validation.index,
        columns=X_validation.columns,
    )

    X_seq_train, y_seq_train, _ = make_lstm_sequences(
        X_train_scaled,
        y_train,
        sequence_length=sequence_length,
    )
    X_seq_val, y_seq_val, val_index = make_lstm_sequences(
        X_validation_scaled,
        y_validation,
        sequence_length=sequence_length,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    regressor = TorchLSTMRegressor(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model = regressor.model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    train_ds = TensorDataset(torch.tensor(X_seq_train), torch.tensor(y_seq_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    X_val_tensor = torch.tensor(X_seq_val, device=device)
    y_val_tensor = torch.tensor(y_seq_val, device=device)

    best_state = None
    best_val_loss = np.inf
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(X_val_tensor), y_val_tensor).detach().cpu())
        train_loss = float(np.mean(train_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )

        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    regressor.model = model
    regressor.scaler = scaler
    regressor.sequence_length = sequence_length
    regressor.device = device

    predictions = predict_lstm(regressor, X_validation, index=y_validation.index)
    predictions = predictions.loc[val_index]
    return regressor, pd.DataFrame(history), predictions


def predict_lstm(
    regressor: TorchLSTMRegressor,
    X: pd.DataFrame,
    *,
    index: pd.Index,
) -> pd.Series:
    import torch

    X_scaled = pd.DataFrame(
        regressor.scaler.transform(X),
        index=X.index,
        columns=X.columns,
    )
    dummy_y = pd.Series(np.zeros(len(X_scaled), dtype=np.float32), index=index)
    X_seq, _, seq_index = make_lstm_sequences(
        X_scaled,
        dummy_y,
        sequence_length=regressor.sequence_length,
    )
    regressor.model.eval()
    with torch.no_grad():
        tensor = torch.tensor(X_seq, device=regressor.device)
        pred = regressor.model(tensor).detach().cpu().numpy()
    return pd.Series(pred, index=seq_index, name="prediction")
