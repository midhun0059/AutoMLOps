"""Modules 15 & 16: Deployment Lifecycle, Authenticated Prediction & Monitoring API."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.models.db_models import (
    Deployment,
    ModelVersion,
    PredictionLog,
    Project,
    RegisteredModel,
    User,
)
from app.models.schemas import (
    DeploymentCreateRequest,
    DeploymentUpdateRequest,
    PredictBatchRequest,
    PredictRequest,
)
from app.services.deployment_service import (
    create_deployment_record,
    get_deployment_monitoring,
    run_prediction,
    serialize_deployment,
)
from app.services.retraining_service import evaluate_policies_for_deployment

router = APIRouter(prefix="/deployments", tags=["Deployments & Monitoring"])


@router.get("")
def list_deployments(
    project_id: Optional[int] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Deployment).filter(Deployment.owner_id == current_user.id)
    if project_id is not None:
        query = query.filter(Deployment.project_id == project_id)
    if status_filter:
        query = query.filter(Deployment.status == status_filter)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(Deployment.name.ilike(term) | Deployment.endpoint_slug.ilike(term))
    total = query.count()
    rows = (
        query.order_by(Deployment.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [serialize_deployment(db, d) for d in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("", status_code=status.HTTP_201_CREATED)
def create_deployment(
    payload: DeploymentCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    reg_model = get_owned_resource(
        db, RegisteredModel, payload.registered_model_id, current_user.id, "Registered model"
    )
    version = get_owned_resource(
        db, ModelVersion, payload.model_version_id, current_user.id, "Model version"
    )
    if reg_model.project_id != project.id:
        raise HTTPException(status_code=400, detail="Model does not belong to selected project")

    dep = create_deployment_record(
        db=db,
        owner_id=current_user.id,
        project_id=project.id,
        reg_model=reg_model,
        version=version,
        name=payload.name,
        environment=payload.environment,
        latency_sla_ms=payload.latency_sla_ms,
        drift_threshold=payload.drift_threshold,
        error_rate_threshold=payload.error_rate_threshold,
    )
    return serialize_deployment(db, dep)


@router.get("/{deployment_id}")
def get_deployment(
    deployment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    return serialize_deployment(db, dep)


@router.patch("/{deployment_id}")
def update_deployment(
    deployment_id: int,
    payload: DeploymentUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    if payload.status is not None:
        if payload.status not in {"active", "paused", "stopped"}:
            raise HTTPException(status_code=400, detail="Invalid deployment status")
        dep.status = payload.status
    if payload.model_version_id is not None:
        ver = get_owned_resource(
            db, ModelVersion, payload.model_version_id, current_user.id, "Model version"
        )
        if ver.registered_model_id != dep.registered_model_id:
            raise HTTPException(
                status_code=400, detail="Version belongs to a different registered model"
            )
        dep.model_version_id = ver.id
    if payload.environment is not None:
        dep.environment = payload.environment
    if payload.latency_sla_ms is not None:
        dep.latency_sla_ms = payload.latency_sla_ms
    if payload.drift_threshold is not None:
        dep.drift_threshold = payload.drift_threshold
    if payload.error_rate_threshold is not None:
        dep.error_rate_threshold = payload.error_rate_threshold
    db.commit()
    db.refresh(dep)
    return serialize_deployment(db, dep)


@router.delete("/{deployment_id}")
def delete_deployment(
    deployment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    db.delete(dep)
    db.commit()
    return {"message": "Deployment deleted", "id": deployment_id}


@router.post("/{deployment_id}/predict")
def predict_single(
    deployment_id: int,
    payload: PredictRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    res = run_prediction(db, dep, [payload.features])
    triggered = evaluate_policies_for_deployment(db, dep)
    first = res["predictions"][0]
    return {
        "deployment_id": res["deployment_id"],
        "model_version_id": res["model_version_id"],
        "version_number": res["version_number"],
        "task_type": res["task_type"],
        "prediction": first["prediction"],
        "probabilities": first["probabilities"],
        "drift_score": first["drift_score"],
        "latency_ms": res["latency_ms"],
        "triggered_retraining_jobs": [j["id"] for j in triggered],
    }


@router.post("/{deployment_id}/predict-batch")
def predict_batch(
    deployment_id: int,
    payload: PredictBatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    res = run_prediction(db, dep, payload.records)
    triggered = evaluate_policies_for_deployment(db, dep)
    res["triggered_retraining_jobs"] = [j["id"] for j in triggered]
    return res


@router.get("/{deployment_id}/monitoring")
def get_monitoring(
    deployment_id: int,
    window: int = Query(100, ge=10, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    return get_deployment_monitoring(db, dep, window=window)


@router.get("/{deployment_id}/logs")
def get_prediction_logs(
    deployment_id: int,
    status_filter: Optional[str] = Query(None, alias="status"),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dep = get_owned_resource(db, Deployment, deployment_id, current_user.id, "Deployment")
    query = db.query(PredictionLog).filter(PredictionLog.deployment_id == dep.id)
    if status_filter:
        query = query.filter(PredictionLog.status == status_filter)
    total = query.count()
    logs = (
        query.order_by(PredictionLog.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [
            {
                "id": l.id,
                "deployment_id": l.deployment_id,
                "model_version_id": l.model_version_id,
                "input_features": json.loads(l.input_features_json or "{}"),
                "prediction_output": json.loads(l.prediction_output_json or "null"),
                "probabilities": json.loads(l.probabilities_json) if l.probabilities_json else None,
                "latency_ms": round(l.latency_ms, 2),
                "drift_score": round(l.drift_score, 4),
                "status": l.status,
                "error_message": l.error_message,
                "created_at": l.created_at.isoformat() if l.created_at else None,
            }
            for l in logs
        ],
        "total": total,
        "page": page,
        "page_size": page_size,
    }
