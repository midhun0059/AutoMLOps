"""End-to-end test covering all lifecycle stages: Train -> Compare -> Register -> Deploy -> Predict -> Drift -> Retrain -> Promote."""

from __future__ import annotations

from tests.conftest import register_and_login


def test_full_mlops_lifecycle_e2e(client):
    headers = register_and_login(client, "e2e_user", "e2e@example.com")

    # 1. Project & Dataset
    proj = client.post("/api/projects", headers=headers, json={"name": "E2E Churn Lifecycle"}).json()
    ds = client.post(
        "/api/datasets/sample",
        headers=headers,
        json={"project_id": proj["id"], "sample_type": "classification"},
    ).json()

    # 2. Train 2 models & Compare
    batch = client.post(
        "/api/ml/train-batch",
        headers=headers,
        json={
            "project_id": proj["id"],
            "dataset_id": ds["id"],
            "task_type": "classification",
            "target_column": "species",
            "algorithms": [
                {"algorithm_key": "logistic_regression"},
                {"algorithm_key": "random_forest_classifier", "hyperparameters": {"n_estimators": 20}},
            ],
        },
    ).json()
    exp_ids = [e["id"] for e in batch["experiments"]]
    cmp_res = client.post(
        "/api/experiments/compare", headers=headers, json={"experiment_ids": exp_ids}
    )
    assert cmp_res.status_code == 200
    best_id = cmp_res.json()["best_experiment_id"]
    assert best_id in exp_ids

    # 3. Reproduce via rerun
    rerun = client.post(f"/api/experiments/{best_id}/rerun", headers=headers)
    assert rerun.status_code == 200
    assert rerun.json()["status"] == "completed"

    # 4. Register Model v1
    reg = client.post(
        "/api/registry/models",
        headers=headers,
        json={
            "project_id": proj["id"],
            "experiment_id": best_id,
            "name": "species-classifier",
            "stage": "Production",
        },
    )
    assert reg.status_code == 201
    model_id = reg.json()["model"]["id"]
    ver1_id = reg.json()["version"]["id"]
    assert reg.json()["version"]["version_number"] == 1

    # 5. Deploy v1
    dep = client.post(
        "/api/deployments",
        headers=headers,
        json={
            "project_id": proj["id"],
            "registered_model_id": model_id,
            "model_version_id": ver1_id,
            "name": "species-prod-api",
            "drift_threshold": 0.20,
        },
    ).json()
    dep_id = dep["id"]

    # 6. Configure Retraining Policy (low min_predictions for testing)
    policy = client.post(
        "/api/retraining/policies",
        headers=headers,
        json={
            "project_id": proj["id"],
            "registered_model_id": model_id,
            "deployment_id": dep_id,
            "dataset_id": ds["id"],
            "name": "Drift Guardrail",
            "drift_threshold": 0.20,
            "min_predictions": 3,
            "auto_approve": False,
            "auto_promote": False,
        },
    )
    assert policy.status_code == 201

    # 7. Predict with severely drifted inputs -> trigger Drift Alert & Retraining Job
    for _ in range(3):
        pred = client.post(
            f"/api/deployments/{dep_id}/predict",
            headers=headers,
            json={
                "features": {
                    "sepal_length": 42.0,
                    "sepal_width": 25.0,
                    "petal_length": 60.0,
                    "petal_width": 19.0,
                    "region": "antarctica",
                }
            },
        )
        assert pred.status_code == 200
        assert pred.json()["prediction"] in {"class_alpha", "class_beta", "class_gamma"}

    # Check monitoring & drift
    mon = client.get(f"/api/deployments/{dep_id}/monitoring", headers=headers).json()
    assert mon["error_stats"]["total_requests"] == 3
    assert mon["drift_report"]["overall_drift_score"] > 0.20
    assert mon["drift_report"]["severity"] in {"warning", "critical"}

    # Check prediction logs
    logs = client.get(f"/api/deployments/{dep_id}/logs", headers=headers).json()
    assert logs["total"] == 3

    # 8. Retraining job should be pending_approval; approve & promote to Production -> v2
    jobs = client.get("/api/retraining/jobs", headers=headers).json()["items"]
    assert len(jobs) >= 1
    job_id = jobs[0]["id"]

    approved = client.post(
        f"/api/retraining/jobs/{job_id}/approve",
        headers=headers,
        json={"notes": "Approved after drift spike", "promote_to_production": True},
    )
    assert approved.status_code == 200, approved.text
    job_done = approved.json()
    assert job_done["status"] == "promoted"
    assert job_done["new_version_number"] == 2

    # Deployment automatically hot-swapped to v2 and still serves predictions
    dep_after = client.get(f"/api/deployments/{dep_id}", headers=headers).json()
    assert dep_after["version_number"] == 2

    # Dashboard summary reflects everything
    dash = client.get("/api/dashboard/summary", headers=headers).json()
    assert dash["kpis"]["total_projects"] >= 1
    assert dash["kpis"]["total_predictions"] >= 3
