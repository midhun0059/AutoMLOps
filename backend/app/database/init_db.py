"""Safe database initialization and idempotent schema migration checks."""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.database.base import Base
from app.database.session import engine as default_engine
import app.models.db_models  # noqa: F401 - register all ORM models


def init_db(target_engine: Engine | None = None) -> None:
    """Create all tables safely and ensure expected indexes/columns exist."""
    eng = target_engine or default_engine
    Base.metadata.create_all(bind=eng)
    _run_safe_migrations(eng)


def _run_safe_migrations(eng: Engine) -> None:
    """Idempotent lightweight schema migration helper for future-proofing SQLite."""
    inspector = inspect(eng)
    existing_tables = set(inspector.get_table_names())
    # Example safe column checks if upgrading an older database file
    expected_columns = {
        "deployments": {
            "latency_sla_ms": "FLOAT NOT NULL DEFAULT 250.0",
            "drift_threshold": "FLOAT NOT NULL DEFAULT 0.25",
            "error_rate_threshold": "FLOAT NOT NULL DEFAULT 0.05",
        },
        "experiments": {
            "batch_id": "VARCHAR(64)",
        },
    }
    with eng.begin() as conn:
        for table, cols in expected_columns.items():
            if table not in existing_tables:
                continue
            current_cols = {c["name"] for c in inspector.get_columns(table)}
            for col_name, col_def in cols.items():
                if col_name not in current_cols:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))


if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")
