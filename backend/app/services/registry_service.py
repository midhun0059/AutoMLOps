"""Modules 13 & 14: Model Registry & Model Versioning Service."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import joblib
from fastapi import HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml_engine.trainer import compute_artifact_checksum, resolve_artifact_path
from app.models.db_models import Experiment, ModelVersion, Project, RegisteredModel

VALID_STAGES = {"None", "Staging", "Production", "Archived"}


def serialize_version(ver: ModelVersion) -> Dict[str, Any]:
    return {
        "id": ver.id,
        "registered_model_id": ver.registered_model_id,
        "owner_id": ver.owner_id,
        "experiment_id": ver.experiment_id,
        "version_number": ver.version_number,
        "stage": ver.stage,
        "artifact_path": ver.artifact_path,
        "artifact_checksum": ver.artifact_checksum,
        "metrics": json.loads(ver.metrics_json or "{}"),
        "primary_metric_name": ver.primary_metric_name,
        "primary_metric_value": ver.primary_metric_value,
        "feature_schema": json.loads(ver.feature_schema_json or "[]"),
        "target_column": ver.target_column,
        "notes": ver.notes,
        "created_at": ver.created_at.isoformat() if ver.created_at else None,
        "promoted_at": ver.promoted_at.isoformat() if ver.promoted_at else None,
    }


def serialize_registered_model(db: Session, model: RegisteredModel) -> Dict[str, Any]:
    versions = (
        db.query(ModelVersion)
        .filter(ModelVersion.registered_model_id == model.id)
        .order_by(ModelVersion.version_number.desc())
        .all()
    )
    prod = next((v for v in versions if v.stage == "Production"), None)
    staging = next((v for v in versions if v.stage == "Staging"), None)
    latest = versions[0] if versions else None
    return {
        "id": model.id,
        "owner_id": model.owner_id,
        "project_id": model.project_id,
        "name": model.name,
        "description": model.description,
        "task_type": model.task_type,
        "algorithm_key": model.algorithm_key,
        "tags": json.loads(model.tags_json or "[]"),
        "version_count": len(versions),
        "latest_version": latest.version_number if latest else None,
        "production_version": prod.version_number if prod else None,
        "staging_version": staging.version_number if staging else None,
        "versions": [serialize_version(v) for v in versions],
        "created_at": model.created_at.isoformat() if model.created_at else None,
        "updated_at": model.updated_at.isoformat() if model.updated_at else None,
    }


def register_experiment_as_model_version(
    db: Session,
    owner_id: int,
    project: Project,
    experiment: Experiment,
    name: str,
    description: str = "",
    tags: Optional[List[str]] = None,
    stage: str = "Staging",
    notes: str = "",
) -> Dict[str, Any]:
    """Create (or append to) a RegisteredModel and mint a new immutable ModelVersion."""
    if experiment.status != "completed" or not experiment.artifact_path:
        raise HTTPException(
            status_code=400,
            detail="Only completed experiments with a saved artifact can be registered",
        )
    if stage not in VALID_STAGES:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {stage}")

    src_artifact = resolve_artifact_path(experiment.artifact_path)
    if not src_artifact.exists():
        raise HTTPException(status_code=404, detail="Experiment model artifact missing")

    clean_name = name.strip()
    reg_model = (
        db.query(RegisteredModel)
        .filter(
            RegisteredModel.owner_id == owner_id,
            RegisteredModel.project_id == project.id,
            RegisteredModel.name == clean_name,
        )
        .first()
    )
    if reg_model is None:
        reg_model = RegisteredModel(
            owner_id=owner_id,
            project_id=project.id,
            name=clean_name,
            description=description,
            task_type=experiment.task_type,
            algorithm_key=experiment.algorithm_key,
            tags_json=json.dumps(tags or []),
        )
        db.add(reg_model)
        db.commit()
        db.refresh(reg_model)
    else:
        if description:
            reg_model.description = description
        if tags:
            reg_model.tags_json = json.dumps(tags)

    max_ver = (
        db.query(func.max(ModelVersion.version_number))
        .filter(ModelVersion.registered_model_id == reg_model.id)
        .scalar()
        or 0
    )
    next_ver = int(max_ver) + 1

    # Copy immutable artifact into registry version directory
    rel_dir = Path(f"user_{owner_id}") / "registry" / f"model_{reg_model.id}"
    abs_dir = settings.MODEL_STORAGE_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)
    rel_ver_artifact = (rel_dir / f"v{next_ver}_{uuid4().hex[:6]}.joblib").as_posix()
    abs_ver_artifact = settings.MODEL_STORAGE_DIR / rel_ver_artifact
    shutil.copy2(src_artifact, abs_ver_artifact)
    checksum = compute_artifact_checksum(abs_ver_artifact)

    bundle = joblib.load(abs_ver_artifact)
    feature_schema = bundle.get("feature_schema", [])

    # If new version goes straight to Production, archive prior Production version
    if stage == "Production":
        db.query(ModelVersion).filter(
            ModelVersion.registered_model_id == reg_model.id,
            ModelVersion.stage == "Production",
        ).update({"stage": "Archived"})

    ver = ModelVersion(
        registered_model_id=reg_model.id,
        owner_id=owner_id,
        experiment_id=experiment.id,
        version_number=next_ver,
        stage=stage,
        artifact_path=rel_ver_artifact,
        artifact_checksum=checksum,
        metrics_json=experiment.metrics_json,
        primary_metric_name=experiment.primary_metric_name,
        primary_metric_value=experiment.primary_metric_value,
        feature_schema_json=json.dumps(feature_schema),
        target_column=experiment.target_column,
        baseline_stats_json=experiment.baseline_stats_json,
        notes=notes or f"Registered from Experiment #{experiment.id} ({experiment.algorithm_name})",
        promoted_at=datetime.now(timezone.utc) if stage == "Production" else None,
    )
    db.add(ver)
    db.commit()
    db.refresh(ver)
    db.refresh(reg_model)
    return {
        "model": serialize_registered_model(db, reg_model),
        "version": serialize_version(ver),
    }


def transition_version_stage(
    db: Session, version: ModelVersion, new_stage: str, notes: Optional[str] = None
) -> ModelVersion:
    if new_stage not in VALID_STAGES:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {new_stage}")
    if new_stage == "Production":
        db.query(ModelVersion).filter(
            ModelVersion.registered_model_id == version.registered_model_id,
            ModelVersion.stage == "Production",
            ModelVersion.id != version.id,
        ).update({"stage": "Archived"})
        version.promoted_at = datetime.now(timezone.utc)
    version.stage = new_stage
    if notes:
        version.notes = notes
    db.commit()
    db.refresh(version)
    return version
