"""Modules 7, 8, 9: Task Detection, Algorithm Recommendation, Availability & Training."""

from __future__ import annotations

import json
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.ml_engine.algorithms import get_algorithm_availability
from app.ml_engine.recommender import recommend_algorithms
from app.ml_engine.task_detector import VALID_TASKS, detect_ml_task
from app.ml_engine.trainer import run_training_experiment
from app.models.db_models import Dataset, Experiment, Project, User
from app.models.schemas import (
    BatchTrainRequest,
    RecommendRequest,
    TaskDetectRequest,
    TrainRequest,
)
from app.services.dataset_service import load_dataframe

router = APIRouter(prefix="/ml", tags=["ML Engine & Training"])


def serialize_experiment(exp: Experiment) -> dict:
    return {
        "id": exp.id,
        "owner_id": exp.owner_id,
        "project_id": exp.project_id,
        "dataset_id": exp.dataset_id,
        "batch_id": exp.batch_id,
        "name": exp.name,
        "task_type": exp.task_type,
        "target_column": exp.target_column,
        "feature_columns": json.loads(exp.feature_columns_json or "[]"),
        "algorithm_key": exp.algorithm_key,
        "algorithm_name": exp.algorithm_name,
        "engine_used": exp.engine_used,
        "hyperparameters": json.loads(exp.hyperparameters_json or "{}"),
        "preprocessing_config": json.loads(exp.preprocessing_config_json or "{}"),
        "test_size": exp.test_size,
        "random_seed": exp.random_seed,
        "status": exp.status,
        "metrics": json.loads(exp.metrics_json or "{}"),
        "primary_metric_name": exp.primary_metric_name,
        "primary_metric_value": exp.primary_metric_value,
        "evaluation_details": json.loads(exp.evaluation_details_json or "{}"),
        "artifact_path": exp.artifact_path,
        "duration_ms": exp.duration_ms,
        "error_message": exp.error_message,
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
        "completed_at": exp.completed_at.isoformat() if exp.completed_at else None,
    }


@router.get("/algorithms")
def list_available_algorithms(current_user: User = Depends(get_current_user)):
    """Return all 23 algorithms, hyperparameter schemas, and runtime availability."""
    return get_algorithm_availability()


@router.post("/detect-task")
def detect_task(
    payload: TaskDetectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")
    df = load_dataframe(dataset)
    if payload.target_column and payload.target_column not in df.columns:
        raise HTTPException(status_code=400, detail="Target column not found in dataset")
    if payload.override_task_type and payload.override_task_type not in VALID_TASKS:
        raise HTTPException(status_code=400, detail="Invalid override_task_type")
    return detect_ml_task(
        df,
        target_column=payload.target_column,
        override_task_type=payload.override_task_type,
    )


@router.post("/recommend")
def get_recommendations(
    payload: RecommendRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.task_type not in VALID_TASKS:
        raise HTTPException(status_code=400, detail="Invalid task_type")
    dataset = get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")
    df = load_dataframe(dataset)
    return recommend_algorithms(df, payload.task_type, target_column=payload.target_column)


@router.post("/train", status_code=status.HTTP_201_CREATED)
def train_single_model(
    payload: TrainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    dataset = get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")
    if dataset.project_id != project.id:
        raise HTTPException(status_code=400, detail="Dataset does not belong to selected project")

    exp = run_training_experiment(
        db=db,
        owner_id=current_user.id,
        project=project,
        dataset=dataset,
        task_type=payload.task_type,
        algorithm_key=payload.algorithm_key,
        target_column=payload.target_column,
        feature_columns=payload.feature_columns,
        hyperparameters=payload.hyperparameters,
        preprocessing_config=payload.preprocessing_config,
        test_size=payload.test_size,
        random_seed=payload.random_seed,
        name=payload.name,
    )
    return serialize_experiment(exp)


@router.post("/train-batch", status_code=status.HTTP_201_CREATED)
def train_sequential_batch(
    payload: BatchTrainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Sequential multi-algorithm training run sharing identical dataset, split, and seed."""
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    dataset = get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")
    if dataset.project_id != project.id:
        raise HTTPException(status_code=400, detail="Dataset does not belong to selected project")
    if not payload.algorithms:
        raise HTTPException(status_code=400, detail="Select at least one algorithm to train")

    batch_id = f"batch_{uuid4().hex[:10]}"
    results = []
    for item in payload.algorithms:
        algo_key = item.get("algorithm_key")
        if not algo_key:
            continue
        hp = item.get("hyperparameters") or {}
        run_name = (
            f"{payload.name_prefix} - {algo_key}" if payload.name_prefix else None
        )
        exp = run_training_experiment(
            db=db,
            owner_id=current_user.id,
            project=project,
            dataset=dataset,
            task_type=payload.task_type,
            algorithm_key=algo_key,
            target_column=payload.target_column,
            feature_columns=payload.feature_columns,
            hyperparameters=hp,
            preprocessing_config=payload.preprocessing_config,
            test_size=payload.test_size,
            random_seed=payload.random_seed,
            name=run_name,
            batch_id=batch_id,
        )
        results.append(serialize_experiment(exp))

    return {
        "batch_id": batch_id,
        "total_runs": len(results),
        "completed_runs": sum(1 for r in results if r["status"] == "completed"),
        "failed_runs": sum(1 for r in results if r["status"] == "failed"),
        "experiments": results,
    }
