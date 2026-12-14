"""Modules 10, 11, 12: Experiment Tracking, Model Evaluation & Model Comparison."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.api.ml import serialize_experiment
from app.database.session import get_db
from app.ml_engine.trainer import resolve_artifact_path, run_training_experiment
from app.models.db_models import Dataset, Experiment, Project, User
from app.models.schemas import ExperimentCompareRequest

router = APIRouter(prefix="/experiments", tags=["Experiments & Comparison"])


@router.get("")
def list_experiments(
    project_id: Optional[int] = Query(None),
    task_type: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    batch_id: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Experiment).filter(Experiment.owner_id == current_user.id)
    if project_id is not None:
        query = query.filter(Experiment.project_id == project_id)
    if task_type:
        query = query.filter(Experiment.task_type == task_type)
    if status_filter:
        query = query.filter(Experiment.status == status_filter)
    if batch_id:
        query = query.filter(Experiment.batch_id == batch_id)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            Experiment.name.ilike(term) | Experiment.algorithm_name.ilike(term)
        )

    total = query.count()
    rows = (
        query.order_by(Experiment.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [serialize_experiment(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("/compare")
def compare_experiments(
    payload: ExperimentCompareRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Module 11: Side-by-side comparison of multiple experiments owned by the user."""
    experiments = []
    for exp_id in payload.experiment_ids:
        exp = get_owned_resource(db, Experiment, exp_id, current_user.id, "Experiment")
        experiments.append(exp)

    serialized = [serialize_experiment(e) for e in experiments]
    all_metric_keys = sorted(
        {k for item in serialized for k in item.get("metrics", {}).keys()}
    )

    best_exp = None
    completed = [item for item in serialized if item["status"] == "completed" and item["primary_metric_value"] is not None]
    if completed:
        best_exp = max(completed, key=lambda x: float(x["primary_metric_value"]))

    chart_data = []
    for item in serialized:
        entry = {
            "id": item["id"],
            "name": f"#{item['id']} {item['algorithm_name']}",
            "algorithm_name": item["algorithm_name"],
            "duration_ms": item["duration_ms"],
        }
        for mk in all_metric_keys:
            val = item.get("metrics", {}).get(mk)
            if isinstance(val, (int, float)):
                entry[mk] = val
        chart_data.append(entry)

    return {
        "count": len(serialized),
        "metric_keys": all_metric_keys,
        "best_experiment_id": best_exp["id"] if best_exp else None,
        "experiments": serialized,
        "chart_data": chart_data,
    }


@router.get("/{experiment_id}")
def get_experiment_detail(
    experiment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = get_owned_resource(db, Experiment, experiment_id, current_user.id, "Experiment")
    return serialize_experiment(exp)


@router.post("/{experiment_id}/rerun")
def rerun_experiment(
    experiment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Reproduce an exact experiment run using its saved configuration and seed."""
    orig = get_owned_resource(db, Experiment, experiment_id, current_user.id, "Experiment")
    project = get_owned_resource(db, Project, orig.project_id, current_user.id, "Project")
    dataset = get_owned_resource(db, Dataset, orig.dataset_id, current_user.id, "Dataset")

    new_exp = run_training_experiment(
        db=db,
        owner_id=current_user.id,
        project=project,
        dataset=dataset,
        task_type=orig.task_type,
        algorithm_key=orig.algorithm_key,
        target_column=orig.target_column,
        feature_columns=json.loads(orig.feature_columns_json or "[]"),
        hyperparameters=json.loads(orig.hyperparameters_json or "{}"),
        preprocessing_config=json.loads(orig.preprocessing_config_json or "{}"),
        test_size=orig.test_size,
        random_seed=orig.random_seed,
        name=f"{orig.name} (Re-run)",
    )
    return serialize_experiment(new_exp)


@router.delete("/{experiment_id}")
def delete_experiment(
    experiment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exp = get_owned_resource(db, Experiment, experiment_id, current_user.id, "Experiment")
    if exp.artifact_path:
        resolve_artifact_path(exp.artifact_path).unlink(missing_ok=True)
    db.delete(exp)
    db.commit()
    return {"message": "Experiment deleted", "id": experiment_id}
