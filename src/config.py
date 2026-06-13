from pathlib import Path


RANDOM_SEED = 42

TICKER = "QQQ"
START_DATE = "2000-01-01"
END_DATE = None

FORECAST_HORIZON = 5
TARGET_COLUMN = "future_5d_log_return"

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"
MODELS_DIR = ARTIFACTS_DIR / "models"
MPLCONFIG_DIR = ARTIFACTS_DIR / "matplotlib"
CACHE_DIR = ARTIFACTS_DIR / "cache"


def ensure_directories() -> None:
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        MODELS_DIR,
        MPLCONFIG_DIR,
        CACHE_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
