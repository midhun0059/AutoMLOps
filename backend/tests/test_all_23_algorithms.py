"""Verification test for ALL 23 ML algorithms across all 5 task types + batch training."""

from __future__ import annotations

from tests.conftest import register_and_login


def test_all_23_algorithms_train_and_evaluate(client):
    headers = register_and_login(client, "ml_23_tester", "ml23@example.com")
    proj = client.post("/api/projects", headers=headers, json={"name": "23 Algos Benchmark"}).json()

    avail_res = client.get("/api/ml/algorithms", headers=headers)
    assert avail_res.status_code == 200
    avail = avail_res.json()
    assert avail["total_algorithms"] == 23
    assert avail["available_count"] == 23

    ds_cls = client.post(
        "/api/datasets/sample",
        headers=headers,
        json={"project_id": proj["id"], "sample_type": "classification"},
    ).json()
    ds_reg = client.post(
        "/api/datasets/sample",
        headers=headers,
        json={"project_id": proj["id"], "sample_type": "regression"},
    ).json()
    ds_clu = client.post(
        "/api/datasets/sample",
        headers=headers,
        json={"project_id": proj["id"], "sample_type": "clustering"},
    ).json()

    algos = avail["algorithms"]

    # Train all 8 classification algorithms sequentially via /train-batch
    cls_algos = [{"algorithm_key": a["key"]} for a in algos if a["task_type"] == "classification"]
    assert len(cls_algos) == 8
    cls_batch = client.post(
        "/api/ml/train-batch",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds_cls["id"],
            "task_type": "classification",
            "target_column": "species",
            "algorithms": cls_algos,
        },
    )
    assert cls_batch.status_code == 201, cls_batch.text
    assert cls_batch.json()["completed_runs"] == 8
    for exp in cls_batch.json()["experiments"]:
        assert exp["metrics"]["accuracy"] > 0.5
        assert exp["artifact_path"]

    # Train all 8 regression algorithms sequentially via /train-batch
    reg_algos = [{"algorithm_key": a["key"]} for a in algos if a["task_type"] == "regression"]
    assert len(reg_algos) == 8
    reg_batch = client.post(
        "/api/ml/train-batch",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds_reg["id"],
            "task_type": "regression",
            "target_column": "price_usd",
            "algorithms": reg_algos,
        },
    )
    assert reg_batch.status_code == 201, reg_batch.text
    assert reg_batch.json()["completed_runs"] == 8
    for exp in reg_batch.json()["experiments"]:
        assert "rmse" in exp["metrics"]
        assert exp["artifact_path"]

    # Train all 4 clustering algorithms
    clu_algos = [{"algorithm_key": a["key"]} for a in algos if a["task_type"] == "clustering"]
    assert len(clu_algos) == 4
    clu_batch = client.post(
        "/api/ml/train-batch",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds_clu["id"],
            "task_type": "clustering",
            "algorithms": clu_algos,
        },
    )
    assert clu_batch.status_code == 201, clu_batch.text
    assert clu_batch.json()["completed_runs"] == 4

    # Train both dimensionality reduction algorithms
    dr_algos = [{"algorithm_key": a["key"]} for a in algos if a["task_type"] == "dimensionality_reduction"]
    assert len(dr_algos) == 2
    dr_batch = client.post(
        "/api/ml/train-batch",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds_clu["id"],
            "task_type": "dimensionality_reduction",
            "algorithms": dr_algos,
        },
    )
    assert dr_batch.status_code == 201, dr_batch.text
    assert dr_batch.json()["completed_runs"] == 2
    for exp in dr_batch.json()["experiments"]:
        assert exp["metrics"]["cumulative_explained_variance"] > 0

    # Train SelectKBest feature selection
    fs_run = client.post(
        "/api/ml/train",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds_cls["id"],
            "task_type": "feature_selection",
            "target_column": "species",
            "algorithm_key": "select_k_best",
            "hyperparameters": {"k": 3},
        },
    )
    assert fs_run.status_code == 201, fs_run.text
    assert fs_run.json()["status"] == "completed"
    assert fs_run.json()["metrics"]["k_selected"] == 3
