"""Module 2: Professional Dashboard aggregate statistics and activity."""

from __future__ import annotations

import json
from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.database.session import get_db
from app.models.db_models import (
    Dataset,
    Deployment,
    Experiment,
    ModelVersion,
    PredictionLog,
    Project,
    RegisteredModel,
    RetrainingJob,
    User,
)

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/summary")
def get_dashboard_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return real per-user aggregate metrics, charts, and recent activity."""
    uid = current_user.id

    total_projects = db.query(func.count(Project.id)).filter(Project.owner_id == uid).scalar() or 0
    total_datasets = db.query(func.count(Dataset.id)).filter(Dataset.owner_id == uid).scalar() or 0
    total_experiments = db.query(func.count(Experiment.id)).filter(Experiment.owner_id == uid).scalar() or 0
    completed_experiments = (
        db.query(func.count(Experiment.id))
        .filter(Experiment.owner_id == uid, Experiment.status == "completed")
        .scalar()
        or 0
    )
    total_models = (
        db.query(func.count(RegisteredModel.id))
        .filter(RegisteredModel.owner_id == uid)
        .scalar()
        or 0
    )
    total_versions = (
        db.query(func.count(ModelVersion.id))
        .filter(ModelVersion.owner_id == uid)
        .scalar()
        or 0
    )
    active_deployments = (
        db.query(func.count(Deployment.id))
        .filter(Deployment.owner_id == uid, Deployment.status == "active")
        .scalar()
        or 0
    )
    total_predictions = (
        db.query(func.count(PredictionLog.id))
        .filter(PredictionLog.owner_id == uid)
        .scalar()
        or 0
    )
    pending_retraining = (
        db.query(func.count(RetrainingJob.id))
        .filter(RetrainingJob.owner_id == uid, RetrainingJob.status == "pending_approval")
        .scalar()
        or 0
    )

    recent_experiments_rows = (
        db.query(Experiment)
        .filter(Experiment.owner_id == uid)
        .order_by(Experiment.created_at.desc())
        .limit(8)
        .all()
    )
    recent_experiments = [
        {
            "id": e.id,
            "name": e.name,
            "project_id": e.project_id,
            "task_type": e.task_type,
            "algorithm_key": e.algorithm_key,
            "algorithm_name": e.algorithm_name,
            "status": e.status,
            "primary_metric_name": e.primary_metric_name,
            "primary_metric_value": e.primary_metric_value,
            "duration_ms": e.duration_ms,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        }
        for e in recent_experiments_rows
    ]

    # Task distribution chart
    task_counts = (
        db.query(Experiment.task_type, func.count(Experiment.id))
        .filter(Experiment.owner_id == uid)
        .group_by(Experiment.task_type)
        .all()
    )
    experiments_by_task = [
        {"task_type": t or "unknown", "count": c} for t, c in task_counts
    ]

    # Algorithm performance chart (best primary metric per algorithm)
    completed_rows = (
        db.query(Experiment)
        .filter(Experiment.owner_id == uid, Experiment.status == "completed")
        .order_by(Experiment.created_at.desc())
        .limit(50)
        .all()
    )
    algo_stats = defaultdict(list)
    for exp in completed_rows:
        if exp.primary_metric_value is not None:
            algo_stats[exp.algorithm_name].append(float(exp.primary_metric_value))

    algorithm_performance = [
        {
            "algorithm": algo,
            "avg_score": round(sum(vals) / len(vals), 4),
            "runs": len(vals),
        }
        for algo, vals in algo_stats.items()
    ][:10]

    # Recent prediction telemetry
    recent_logs = (
        db.query(PredictionLog)
        .filter(PredictionLog.owner_id == uid)
        .order_by(PredictionLog.created_at.desc())
        .limit(25)
        .all()
    )
    prediction_telemetry = [
        {
            "id": log.id,
            "deployment_id": log.deployment_id,
            "latency_ms": round(log.latency_ms, 2),
            "drift_score": round(log.drift_score, 4),
            "status": log.status,
            "timestamp": log.created_at.isoformat() if log.created_at else None,
        }
        for log in reversed(recent_logs)
    ]

    active_deployment_list = (
        db.query(Deployment)
        .filter(Deployment.owner_id == uid)
        .order_by(Deployment.updated_at.desc())
        .limit(5)
        .all()
    )
    deployments_summary = [
        {
            "id": d.id,
            "name": d.name,
            "status": d.status,
            "environment": d.environment,
            "request_count": d.request_count,
            "error_count": d.error_count,
            "avg_latency_ms": round(d.avg_latency_ms, 2),
        }
        for d in active_deployment_list
    ]

    return {
        "kpis": {
            "total_projects": total_projects,
            "total_datasets": total_datasets,
            "total_experiments": total_experiments,
            "completed_experiments": completed_experiments,
            "total_models": total_models,
            "total_versions": total_versions,
            "active_deployments": active_deployments,
            "total_predictions": total_predictions,
            "pending_retraining": pending_retraining,
        },
        "recent_experiments": recent_experiments,
        "experiments_by_task": experiments_by_task,
        "algorithm_performance": algorithm_performance,
        "prediction_telemetry": prediction_telemetry,
        "deployments_summary": deployments_summary,
    }
