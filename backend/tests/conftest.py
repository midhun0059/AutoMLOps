"""Pytest fixtures providing isolated temp SQLite DB and storage directories per test session."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.database.init_db import init_db
from app.database.session import create_db_engine
from app.main import app
from sqlalchemy.orm import sessionmaker


@pytest.fixture(scope="session")
def test_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("automlops_test")
    datasets_dir = root / "datasets"
    models_dir = root / "model_storage"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = root / "test_automlops.db"

    settings.DATASETS_DIR = datasets_dir
    settings.MODEL_STORAGE_DIR = models_dir
    settings.DB_PATH = db_path

    eng = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=eng, future=True)
    init_db(eng)

    import app.database.session as session_mod

    session_mod.engine = eng
    session_mod.SessionLocal = TestSessionLocal

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    from app.database.session import get_db

    app.dependency_overrides[get_db] = override_get_db
    return root


@pytest.fixture()
def client(test_workspace) -> TestClient:
    return TestClient(app)


def register_and_login(
    client: TestClient, username: str, email: str, password: str = "secret123"
) -> Dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={
            "username": username,
            "email": email,
            "password": password,
            "full_name": username.title(),
        },
    )
    if res.status_code == 409:
        res = client.post(
            "/api/auth/login",
            json={"username_or_email": username, "password": password},
        )
    assert res.status_code in (200, 201), res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
