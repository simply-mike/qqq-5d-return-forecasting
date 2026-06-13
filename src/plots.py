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
