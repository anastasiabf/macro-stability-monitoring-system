"""Centralized configuration using Pydantic Settings, loaded from .env."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with sensible defaults."""

    # ---- Paths ----
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    MODEL_DIR: Path = PROJECT_ROOT / "models"
    DASHBOARD_OUTPUT_DIR: Path = PROJECT_ROOT / "dashboard"

    # ---- Date range for training ----
    TRAIN_START: str = "2023-01"
    TRAIN_END: str = "2024-02"
    PREDICT_MONTH: str = "2024-06"

    # ---- Random Forest hyperparameters ----
    RF_N_ESTIMATORS: int = 100
    RF_MAX_DEPTH: int | None = None
    RF_MIN_SAMPLES_SPLIT: int = 2
    RF_RANDOM_STATE: int = 42

    # ---- ARIMA defaults ----
    ARIMA_ORDER: tuple = (1, 1, 1)

    # ---- BI inflation target ----
    BI_INFLATION_TARGET: float = 2.5
    BI_INFLATION_TOLERANCE: float = 1.0

    # ---- Elasticsearch ----
    ELASTIC_HOST: str = "10.12.1.50"
    ELASTIC_PORT: int = 5200
    ELASTIC_USER: str = "ingest_ai"
    ELASTIC_PASS: str = "1ngest4i2o23"
    ELASTIC_BANK_SCORE_INDEX: str = "regional-bank-scoring-recommendation-*"
    ELASTIC_BANK_EVENT_INDEX: str = "bank-event-calendar-*"
    ELASTIC_EPU_INDEX: str = "economy-policy-uncertainty-index-*"
    ELASTIC_PPU_INDEX: str = "political-policy-uncertainty-index-*"

    # ---- Server ports ----
    API_SERVER_PORT: int = 8921
    DASHBOARD_SERVER_PORT: int = 8922

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",  # Ignore unrelated keys in .env (e.g., openai_api_key)
    }


settings = Settings()
