"""Tests for Modules 4, 5, 6, 7, 8: Datasets, Exploration, Preprocessing, Task Detection & Recommendations."""

from __future__ import annotations

import io

from tests.conftest import register_and_login


def test_dataset_upload_explore_preprocess_detect_recommend(client):
    headers = register_and_login(client, "ds_tester", "ds@example.com")
    proj = client.post("/api/projects", headers=headers, json={"name": "DS Test Project"}).json()

    csv_data = (
        "age,income,city,churn\n"
        "25,50000,NYC,no\n"
        "32,72000,LA,no\n"
        "45,,NYC,yes\n"
        "51,110000,SF,yes\n"
        "28,54000,LA,no\n"
        "39,88000,SF,yes\n"
        "39,88000,SF,yes\n"
        "22,42000,NYC,no\n"
        "48,95000,LA,yes\n"
        "30,61000,NYC,no\n"
    )
    upload = client.post(
        "/api/datasets/upload",
        headers=headers,
        data={"project_id": str(proj["id"]), "name": "Customer Churn CSV"},
        files={"file": ("churn.csv", io.BytesIO(csv_data.encode("utf-8")), "text/csv")},
    )
    assert upload.status_code == 201, upload.text
    ds = upload.json()
    assert ds["row_count"] == 10
    assert ds["column_count"] == 4
    assert ds["missing_values_count"] == 1

    # Preview
    prev = client.get(f"/api/datasets/{ds['id']}/preview", headers=headers)
    assert prev.status_code == 200
    assert len(prev.json()["rows"]) == 10

    # Explore
    exp = client.get(
        f"/api/datasets/{ds['id']}/explore",
        headers=headers,
        params={"target_column": "churn"},
    )
    assert exp.status_code == 200
    exp_json = exp.json()
    assert exp_json["duplicate_rows"] == 1
    assert len(exp_json["column_profiles"]) == 4
    assert "age" in exp_json["correlation_matrix"]

    # Preprocessing
    prep = client.post(
        f"/api/datasets/{ds['id']}/preprocess",
        headers=headers,
        json={
            "remove_duplicates": True,
            "missing_strategy": "median",
            "categorical_encoding": "one_hot",
            "scaling": "standard",
            "target_column": "churn",
        },
    )
    assert prep.status_code == 201, prep.text
    prep_ds = prep.json()
    assert prep_ds["is_preprocessed"] is True
    assert prep_ds["row_count"] == 9
    assert prep_ds["missing_values_count"] == 0

    # Task detection & manual override
    det = client.post(
        "/api/ml/detect-task",
        headers=headers,
        json={"dataset_id": ds["id"], "target_column": "churn"},
    )
    assert det.status_code == 200
    assert det.json()["detected_task_type"] == "classification"

    det_ov = client.post(
        "/api/ml/detect-task",
        headers=headers,
        json={
            "dataset_id": ds["id"],
            "target_column": "churn",
            "override_task_type": "feature_selection",
        },
    )
    assert det_ov.status_code == 200
    assert det_ov.json()["effective_task_type"] == "feature_selection"
    assert det_ov.json()["is_overridden"] is True

    # Recommendations
    rec = client.post(
        "/api/ml/recommend",
        headers=headers,
        json={"dataset_id": ds["id"], "task_type": "classification", "target_column": "churn"},
    )
    assert rec.status_code == 200
    assert len(rec.json()["recommendations"]) == 8
