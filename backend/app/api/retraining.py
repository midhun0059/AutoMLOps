"""Module 17: Automatic Retraining Policies, Evaluation & Approval API."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.models.db_models import (
    Dataset,
    Deployment,
    Project,
    RegisteredModel,
    RetrainingJob,
    RetrainingPolicy,
    User,
)
from app.models.schemas import (
    RetrainingActionRequest,
    RetrainingPolicyCreateRequest,
    RetrainingPolicyUpdateRequest,
    RetrainingTriggerRequest,
)
from app.services.retraining_service import (
    _find_source_version,
    evaluate_single_policy,
    execute_retraining_job,
    promote_job_version,
    serialize_job,
    serialize_policy,
)

router = APIRouter(prefix="/retraining", tags=["Automatic Retraining"])


@router.get("/policies")
def list_policies(
    project_id: Optional[int] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(RetrainingPolicy).filter(RetrainingPolicy.owner_id == current_user.id)
    if project_id is not None:
        query = query.filter(RetrainingPolicy.project_id == project_id)
    rows = query.order_by(RetrainingPolicy.created_at.desc()).all()
    return {"items": [serialize_policy(db, p) for p in rows]}


@router.post("/policies", status_code=status.HTTP_201_CREATED)
def create_policy(
    payload: RetrainingPolicyCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    reg_model = get_owned_resource(
        db, RegisteredModel, payload.registered_model_id, current_user.id, "Registered model"
    )
    if reg_model.project_id != project.id:
        raise HTTPException(status_code=400, detail="Model does not belong to project")
    if payload.deployment_id:
        get_owned_resource(db, Deployment, payload.deployment_id, current_user.id, "Deployment")
    if payload.dataset_id:
        get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")

    policy = RetrainingPolicy(
        owner_id=current_user.id,
        project_id=project.id,
        registered_model_id=reg_model.id,
        deployment_id=payload.deployment_id,
        dataset_id=payload.dataset_id,
        name=payload.name.strip(),
        enabled=payload.enabled,
        drift_threshold=payload.drift_threshold,
        latency_threshold_ms=payload.latency_threshold_ms,
        error_rate_threshold=payload.error_rate_threshold,
        min_predictions=payload.min_predictions,
        max_model_age_days=payload.max_model_age_days,
        auto_approve=payload.auto_approve,
        auto_promote=payload.auto_promote,
    )
    db.add(policy)
    db.commit()
    db.refresh(policy)
    return serialize_policy(db, policy)


@router.patch("/policies/{policy_id}")
def update_policy(
    policy_id: int,
    payload: RetrainingPolicyUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    policy = get_owned_resource(
        db, RetrainingPolicy, policy_id, current_user.id, "Retraining policy"
    )
    for field in [
        "enabled",
        "dataset_id",
        "drift_threshold",
        "latency_threshold_ms",
        "error_rate_threshold",
        "min_predictions",
        "max_model_age_days",
        "auto_approve",
        "auto_promote",
    ]:
        val = getattr(payload, field)
        if val is not None:
            setattr(policy, field, val)
    db.commit()
    db.refresh(policy)
    return serialize_policy(db, policy)


@router.delete("/policies/{policy_id}")
def delete_policy(
    policy_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    policy = get_owned_resource(
        db, RetrainingPolicy, policy_id, current_user.id, "Retraining policy"
    )
    db.delete(policy)
    db.commit()
    return {"message": "Policy deleted", "id": policy_id}


@router.post("/evaluate")
def evaluate_all_policies(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    policies = (
        db.query(RetrainingPolicy)
        .filter(RetrainingPolicy.owner_id == current_user.id, RetrainingPolicy.enabled.is_(True))
        .all()
    )
    triggered = []
    for p in policies:
        res = evaluate_single_policy(db, p)
        if res:
            triggered.append(res)
    return {"evaluated_policies": len(policies), "triggered_jobs": triggered}


@router.get("/jobs")
def list_jobs(
    status_filter: Optional[str] = Query(None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(RetrainingJob).filter(RetrainingJob.owner_id == current_user.id)
    if status_filter:
        query = query.filter(RetrainingJob.status == status_filter)
    rows = query.order_by(RetrainingJob.created_at.desc()).all()
    return {"items": [serialize_job(db, j) for j in rows]}


@router.post("/trigger", status_code=status.HTTP_201_CREATED)
def trigger_retraining(
    payload: RetrainingTriggerRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    reg_model = get_owned_resource(
        db, RegisteredModel, payload.registered_model_id, current_user.id, "Registered model"
    )
    if payload.deployment_id:
        get_owned_resource(db, Deployment, payload.deployment_id, current_user.id, "Deployment")
    if payload.dataset_id:
        get_owned_resource(db, Dataset, payload.dataset_id, current_user.id, "Dataset")

    src_ver = _find_source_version(db, reg_model.id, payload.deployment_id)
    if not src_ver:
        raise HTTPException(status_code=400, detail="No registered model version found to retrain")

    job = RetrainingJob(
        owner_id=current_user.id,
        policy_id=payload.policy_id,
        registered_model_id=reg_model.id,
        deployment_id=payload.deployment_id,
        source_version_id=src_ver.id,
        trigger_reason=payload.trigger_reason,
        trigger_metrics_json="{}",
        status="pending_approval",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if payload.auto_approve:
        job = execute_retraining_job(
            db=db,
            job=job,
            approver_id=current_user.id,
            dataset_id=payload.dataset_id,
            notes="Triggered with immediate approval",
            promote_to_production=payload.auto_promote,
        )
    return serialize_job(db, job)


@router.post("/jobs/{job_id}/approve")
def approve_retraining_job(
    job_id: int,
    payload: RetrainingActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = get_owned_resource(db, RetrainingJob, job_id, current_user.id, "Retraining job")
    if job.status not in {"pending_approval", "failed"}:
        raise HTTPException(status_code=400, detail=f"Job is '{job.status}', cannot approve")
    updated = execute_retraining_job(
        db=db,
        job=job,
        approver_id=current_user.id,
        dataset_id=payload.dataset_id,
        notes=payload.notes,
        promote_to_production=payload.promote_to_production,
    )
    return serialize_job(db, updated)


@router.post("/jobs/{job_id}/promote")
def promote_retraining_job(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = get_owned_resource(db, RetrainingJob, job_id, current_user.id, "Retraining job")
    updated = promote_job_version(db, job)
    return serialize_job(db, updated)


@router.post("/jobs/{job_id}/reject")
def reject_retraining_job(
    job_id: int,
    payload: RetrainingActionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    job = get_owned_resource(db, RetrainingJob, job_id, current_user.id, "Retraining job")
    if job.status != "pending_approval":
        raise HTTPException(status_code=400, detail="Only pending jobs can be rejected")
    job.status = "rejected"
    job.approval_notes = payload.notes or "Rejected by owner"
    db.commit()
    db.refresh(job)
    return serialize_job(db, job)
