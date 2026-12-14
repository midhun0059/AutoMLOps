"""Module 17: Automatic Retraining Policies, Approval Queue & Model Promotion Service."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.ml_engine.trainer import run_training_experiment
from app.models.db_models import (
    Dataset,
    Deployment,
    Experiment,
    ModelVersion,
    Project,
    RegisteredModel,
    RetrainingJob,
    RetrainingPolicy,
)
from app.services.deployment_service import get_deployment_monitoring
from app.services.registry_service import (
    register_experiment_as_model_version,
    transition_version_stage,
)


def serialize_policy(db: Session, policy: RetrainingPolicy) -> Dict[str, Any]:
    reg_model = db.query(RegisteredModel).filter(RegisteredModel.id == policy.registered_model_id).first()
    dep = db.query(Deployment).filter(Deployment.id == policy.deployment_id).first() if policy.deployment_id else None
    return {
        "id": policy.id,
        "owner_id": policy.owner_id,
        "project_id": policy.project_id,
        "registered_model_id": policy.registered_model_id,
        "registered_model_name": reg_model.name if reg_model else None,
        "deployment_id": policy.deployment_id,
        "deployment_name": dep.name if dep else None,
        "dataset_id": policy.dataset_id,
        "name": policy.name,
        "enabled": policy.enabled,
        "drift_threshold": policy.drift_threshold,
        "latency_threshold_ms": policy.latency_threshold_ms,
        "error_rate_threshold": policy.error_rate_threshold,
        "min_predictions": policy.min_predictions,
        "max_model_age_days": policy.max_model_age_days,
        "auto_approve": policy.auto_approve,
        "auto_promote": policy.auto_promote,
        "last_evaluated_at": policy.last_evaluated_at.isoformat() if policy.last_evaluated_at else None,
        "created_at": policy.created_at.isoformat() if policy.created_at else None,
    }


def serialize_job(db: Session, job: RetrainingJob) -> Dict[str, Any]:
    reg_model = db.query(RegisteredModel).filter(RegisteredModel.id == job.registered_model_id).first()
    src_ver = db.query(ModelVersion).filter(ModelVersion.id == job.source_version_id).first() if job.source_version_id else None
    new_ver = db.query(ModelVersion).filter(ModelVersion.id == job.new_version_id).first() if job.new_version_id else None
    return {
        "id": job.id,
        "owner_id": job.owner_id,
        "policy_id": job.policy_id,
        "registered_model_id": job.registered_model_id,
        "registered_model_name": reg_model.name if reg_model else None,
        "deployment_id": job.deployment_id,
        "source_version_id": job.source_version_id,
        "source_version_number": src_ver.version_number if src_ver else None,
        "source_metric_value": src_ver.primary_metric_value if src_ver else None,
        "new_experiment_id": job.new_experiment_id,
        "new_version_id": job.new_version_id,
        "new_version_number": new_ver.version_number if new_ver else None,
        "new_version_stage": new_ver.stage if new_ver else None,
        "new_metric_value": new_ver.primary_metric_value if new_ver else None,
        "trigger_reason": job.trigger_reason,
        "trigger_metrics": json.loads(job.trigger_metrics_json or "{}"),
        "status": job.status,
        "approved_by": job.approved_by,
        "approval_notes": job.approval_notes,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }


def _find_source_version(db: Session, reg_model_id: int, deployment_id: Optional[int]) -> Optional[ModelVersion]:
    if deployment_id:
        dep = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if dep:
            ver = db.query(ModelVersion).filter(ModelVersion.id == dep.model_version_id).first()
            if ver:
                return ver
    prod = (
        db.query(ModelVersion)
        .filter(ModelVersion.registered_model_id == reg_model_id, ModelVersion.stage == "Production")
        .first()
    )
    if prod:
        return prod
    return (
        db.query(ModelVersion)
        .filter(ModelVersion.registered_model_id == reg_model_id)
        .order_by(ModelVersion.version_number.desc())
        .first()
    )


def evaluate_single_policy(db: Session, policy: RetrainingPolicy) -> Optional[Dict[str, Any]]:
    """Check thresholds for a policy and create (and optionally run) a RetrainingJob if triggered."""
    if not policy.enabled:
        return None

    policy.last_evaluated_at = datetime.now(timezone.utc)
    dep = (
        db.query(Deployment).filter(Deployment.id == policy.deployment_id).first()
        if policy.deployment_id
        else db.query(Deployment)
        .filter(Deployment.registered_model_id == policy.registered_model_id)
        .order_by(Deployment.updated_at.desc())
        .first()
    )

    src_ver = _find_source_version(db, policy.registered_model_id, dep.id if dep else None)
    if not src_ver:
        db.commit()
        return None

    # Avoid spamming duplicate pending jobs for the same policy
    existing_pending = (
        db.query(RetrainingJob)
        .filter(
            RetrainingJob.policy_id == policy.id,
            RetrainingJob.status.in_(["pending_approval", "running"]),
        )
        .first()
    )
    if existing_pending:
        db.commit()
        return None

    reasons: List[str] = []
    trigger_metrics: Dict[str, Any] = {}

    if dep:
        mon = get_deployment_monitoring(db, dep, window=100)
        total_preds = mon["error_stats"]["total_requests"]
        drift = mon["drift_report"]["overall_drift_score"]
        p95 = mon["latency_stats"]["p95_ms"]
        err_rate = mon["error_stats"]["error_rate"]
        trigger_metrics = {
            "total_predictions": total_preds,
            "overall_drift_score": drift,
            "p95_latency_ms": p95,
            "error_rate": err_rate,
        }
        if total_preds >= policy.min_predictions:
            if drift >= policy.drift_threshold:
                reasons.append(f"Drift score {drift} >= {policy.drift_threshold}")
            if p95 >= policy.latency_threshold_ms:
                reasons.append(f"p95 latency {p95} ms >= {policy.latency_threshold_ms} ms")
            if err_rate >= policy.error_rate_threshold:
                reasons.append(f"Error rate {err_rate} >= {policy.error_rate_threshold}")

    if src_ver.created_at:
        created = src_ver.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - created).days
        trigger_metrics["model_age_days"] = age_days
        if age_days >= policy.max_model_age_days:
            reasons.append(f"Model age {age_days}d >= {policy.max_model_age_days}d")

    if not reasons:
        db.commit()
        return None

    job = RetrainingJob(
        owner_id=policy.owner_id,
        policy_id=policy.id,
        registered_model_id=policy.registered_model_id,
        deployment_id=dep.id if dep else None,
        source_version_id=src_ver.id,
        trigger_reason="; ".join(reasons),
        trigger_metrics_json=json.dumps(trigger_metrics),
        status="pending_approval",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    if policy.auto_approve:
        job = execute_retraining_job(
            db=db,
            job=job,
            approver_id=policy.owner_id,
            dataset_id=policy.dataset_id,
            notes="Auto-approved by retraining policy",
            promote_to_production=policy.auto_promote,
        )
        return serialize_job(db, job)

    return serialize_job(db, job)


def evaluate_policies_for_deployment(db: Session, dep: Deployment) -> List[Dict[str, Any]]:
    policies = (
        db.query(RetrainingPolicy)
        .filter(
            RetrainingPolicy.owner_id == dep.owner_id,
            RetrainingPolicy.enabled.is_(True),
            (RetrainingPolicy.deployment_id == dep.id)
            | (RetrainingPolicy.registered_model_id == dep.registered_model_id),
        )
        .all()
    )
    triggered = []
    for p in policies:
        res = evaluate_single_policy(db, p)
        if res:
            triggered.append(res)
    return triggered


def execute_retraining_job(
    db: Session,
    job: RetrainingJob,
    approver_id: int,
    dataset_id: Optional[int] = None,
    notes: str = "",
    promote_to_production: bool = True,
) -> RetrainingJob:
    """Approve and execute retraining, mint a new ModelVersion, and optionally promote & swap deployment."""
    src_ver = db.query(ModelVersion).filter(ModelVersion.id == job.source_version_id).first()
    if not src_ver or not src_ver.experiment_id:
        job.status = "failed"
        job.approval_notes = "Source version or origin experiment not found"
        db.commit()
        raise HTTPException(status_code=400, detail=job.approval_notes)

    orig_exp = db.query(Experiment).filter(Experiment.id == src_ver.experiment_id).first()
    if not orig_exp:
        job.status = "failed"
        job.approval_notes = "Original experiment record missing"
        db.commit()
        raise HTTPException(status_code=400, detail=job.approval_notes)

    ds_id = dataset_id or orig_exp.dataset_id
    dataset = db.query(Dataset).filter(Dataset.id == ds_id, Dataset.owner_id == job.owner_id).first()
    project = db.query(Project).filter(Project.id == orig_exp.project_id).first()
    reg_model = db.query(RegisteredModel).filter(RegisteredModel.id == job.registered_model_id).first()
    if not dataset or not project or not reg_model:
        job.status = "failed"
        job.approval_notes = "Dataset, project, or registered model missing"
        db.commit()
        raise HTTPException(status_code=404, detail=job.approval_notes)

    job.status = "running"
    job.approved_by = approver_id
    job.approval_notes = notes
    db.commit()

    new_exp = run_training_experiment(
        db=db,
        owner_id=job.owner_id,
        project=project,
        dataset=dataset,
        task_type=orig_exp.task_type,
        algorithm_key=orig_exp.algorithm_key,
        target_column=orig_exp.target_column,
        feature_columns=json.loads(orig_exp.feature_columns_json or "[]"),
        hyperparameters=json.loads(orig_exp.hyperparameters_json or "{}"),
        preprocessing_config=json.loads(orig_exp.preprocessing_config_json or "{}"),
        test_size=orig_exp.test_size,
        random_seed=orig_exp.random_seed + 1,
        name=f"Retrain {reg_model.name} (Job #{job.id})",
    )

    if new_exp.status != "completed":
        job.new_experiment_id = new_exp.id
        job.status = "failed"
        job.approval_notes = f"{notes} | Training failed: {new_exp.error_message}".strip(" |")
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return job

    target_stage = "Production" if promote_to_production else "Staging"
    reg_result = register_experiment_as_model_version(
        db=db,
        owner_id=job.owner_id,
        project=project,
        experiment=new_exp,
        name=reg_model.name,
        stage=target_stage,
        notes=f"Auto-retrained via Job #{job.id}: {job.trigger_reason}",
    )
    new_ver_id = reg_result["version"]["id"]

    # If promoted and a deployment is linked, hot-swap the deployment to the new version
    if promote_to_production and job.deployment_id:
        dep = db.query(Deployment).filter(Deployment.id == job.deployment_id).first()
        if dep:
            dep.model_version_id = new_ver_id
            db.commit()

    job.new_experiment_id = new_exp.id
    job.new_version_id = new_ver_id
    job.status = "promoted" if promote_to_production else "completed"
    job.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(job)
    return job


def promote_job_version(db: Session, job: RetrainingJob) -> RetrainingJob:
    if not job.new_version_id:
        raise HTTPException(status_code=400, detail="Retraining job has not produced a new version")
    ver = db.query(ModelVersion).filter(ModelVersion.id == job.new_version_id).first()
    if not ver:
        raise HTTPException(status_code=404, detail="Model version not found")
    transition_version_stage(db, ver, "Production", f"Promoted from Retraining Job #{job.id}")
    if job.deployment_id:
        dep = db.query(Deployment).filter(Deployment.id == job.deployment_id).first()
        if dep:
            dep.model_version_id = ver.id
    job.status = "promoted"
    db.commit()
    db.refresh(job)
    return job
