"""Application configuration with portable paths across Android Termux and Windows 11."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Resolve project root portably regardless of current working directory
CORE_DIR = Path(__file__).resolve().parent
APP_DIR = CORE_DIR.parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


def _resolve_dir(env_key: str, default_path: Path) -> Path:
    raw = os.getenv(env_key)
    path = Path(raw).expanduser().resolve() if raw else default_path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


class Settings:
    """Centralized runtime settings."""

    APP_NAME: str = "AutoMLOps"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    SECRET_KEY: str = os.getenv(
        "AUTOMLOPS_SECRET_KEY",
        "automlops-dev-secret-key-change-in-production-9f8a7b6c5d4e3f2a",
    )
    JWT_ALGORITHM: str = os.getenv("AUTOMLOPS_JWT_ALGORITHM", "HS256")
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(
        os.getenv("AUTOMLOPS_ACCESS_TOKEN_EXPIRE_MINUTES", str(60 * 24))
    )

    DATASETS_DIR: Path = _resolve_dir("AUTOMLOPS_DATASETS_DIR", PROJECT_ROOT / "datasets")
    MODEL_STORAGE_DIR: Path = _resolve_dir(
        "AUTOMLOPS_MODEL_STORAGE_DIR", PROJECT_ROOT / "model_storage"
    )
    DB_PATH: Path = Path(
        os.getenv("AUTOMLOPS_DB_PATH", str((BACKEND_DIR / "automlops.db").resolve()))
    ).resolve()

    @property
    def DATABASE_URL(self) -> str:
        # Use POSIX forward slashes so SQLite URL works cleanly on both Windows and POSIX
        return f"sqlite:///{self.DB_PATH.as_posix()}"

    MAX_UPLOAD_MB: int = int(os.getenv("AUTOMLOPS_MAX_UPLOAD_MB", "50"))
    CORS_ORIGINS: List[str] = [
        o.strip()
        for o in os.getenv(
            "AUTOMLOPS_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:3000",
        ).split(",")
        if o.strip()
    ]


settings = Settings()
