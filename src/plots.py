from __future__ import annotations


def set_plot_style() -> None:
    import os

    from .config import CACHE_DIR, MPLCONFIG_DIR

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MPLCONFIG_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 5)
    plt.rcParams["axes.titleweight"] = "bold"


def plot_selection(forward_history, backward_history, figures):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    forward_history.plot(
        x="iteration",
        y="cv_loss",
        marker="o",
        ax=ax[0],
        legend=False,
        title="Forward selection CV RMSE",
    )
    backward_history.plot(
        x="iteration",
        y="cv_loss",
        marker="o",
        ax=ax[1],
        legend=False,
        title="Backward selection CV RMSE",
    )
    ax[0].set_ylabel("RMSE")
    ax[1].set_ylabel("RMSE")
    plt.tight_layout()
    fig.savefig(figures / "feature_selection_cv_loss.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_validation(lstm_history, validation_metrics, figures):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lstm_history["epoch"], lstm_history["train_loss"], marker="o", label="train")
    ax.plot(lstm_history["epoch"], lstm_history["validation_loss"], marker="o", label="validation")
    ax.set_title("LSTM learning curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(figures / "lstm_learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    plot_data = validation_metrics.copy()
    plot_data["model_features"] = plot_data["model"] + " / " + plot_data["feature_set"]
    sns.barplot(data=plot_data, x="RMSE", y="model_features", ax=ax, color="steelblue")
    ax.set_title("Validation RMSE by model and feature set")
    ax.set_xlabel("RMSE for future 5-day log return")
    ax.set_ylabel("")
    plt.tight_layout()
    fig.savefig(figures / "model_validation_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_backtest(strategy_frame, test_predictions, model_name, feature_set, figures):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 5))
    strategy_frame[["strategy_equity", "buy_hold_equity"]].plot(ax=ax)
    ax.set_title(f"Test equity curve: {model_name}/{feature_set} vs buy-and-hold")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(figures / "test_backtest_equity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    test_predictions.set_index("Date")[["y_true", "y_pred"]].plot(ax=ax)
    ax.set_title("Test predictions vs actual future 5-day log return")
    ax.set_ylabel("5-day log return")
    plt.tight_layout()
    fig.savefig(figures / "test_predictions_vs_actual.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(residuals, figures):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    sns.histplot(residuals["residual"], bins=50, kde=True, ax=ax[0], color="steelblue")
    ax[0].set_title("Distribution of test residuals")
    residuals.set_index("Date")["residual"].plot(ax=ax[1], color="darkred")
    ax[1].axhline(0, color="black", linewidth=1)
    ax[1].set_title("Test residuals over time")
    plt.tight_layout()
    fig.savefig(figures / "test_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
