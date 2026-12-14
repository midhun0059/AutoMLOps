"""Modules 13 & 14: Model Registry & Versioning API endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.ml_engine.trainer import resolve_artifact_path
from app.models.db_models import (
    Experiment,
    ModelVersion,
    Project,
    RegisteredModel,
    User,
)
from app.models.schemas import RegisterModelRequest, StageTransitionRequest
from app.services.registry_service import (
    register_experiment_as_model_version,
    serialize_registered_model,
    serialize_version,
    transition_version_stage,
)

router = APIRouter(prefix="/registry", tags=["Model Registry & Versioning"])


@router.get("/models")
def list_registered_models(
    project_id: Optional[int] = Query(None),
    task_type: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(RegisteredModel).filter(RegisteredModel.owner_id == current_user.id)
    if project_id is not None:
        query = query.filter(RegisteredModel.project_id == project_id)
    if task_type:
        query = query.filter(RegisteredModel.task_type == task_type)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            RegisteredModel.name.ilike(term) | RegisteredModel.description.ilike(term)
        )
    total = query.count()
    items = (
        query.order_by(RegisteredModel.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [serialize_registered_model(db, m) for m in items],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("/models", status_code=status.HTTP_201_CREATED)
def register_model(
    payload: RegisterModelRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    experiment = get_owned_resource(
        db, Experiment, payload.experiment_id, current_user.id, "Experiment"
    )
    if experiment.project_id != project.id:
        raise HTTPException(
            status_code=400, detail="Experiment does not belong to selected project"
        )
    return register_experiment_as_model_version(
        db=db,
        owner_id=current_user.id,
        project=project,
        experiment=experiment,
        name=payload.name,
        description=payload.description,
        tags=payload.tags,
        stage=payload.stage,
        notes=payload.notes,
    )


@router.get("/models/{model_id}")
def get_registered_model(
    model_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    model = get_owned_resource(
        db, RegisteredModel, model_id, current_user.id, "Registered model"
    )
    return serialize_registered_model(db, model)


@router.delete("/models/{model_id}")
def delete_registered_model(
    model_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    model = get_owned_resource(
        db, RegisteredModel, model_id, current_user.id, "Registered model"
    )
    versions = (
        db.query(ModelVersion).filter(ModelVersion.registered_model_id == model.id).all()
    )
    for v in versions:
        resolve_artifact_path(v.artifact_path).unlink(missing_ok=True)
    db.delete(model)
    db.commit()
    return {"message": "Registered model deleted", "id": model_id}


@router.post("/versions/{version_id}/stage")
def update_version_stage(
    version_id: int,
    payload: StageTransitionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ver = get_owned_resource(db, ModelVersion, version_id, current_user.id, "Model version")
    updated = transition_version_stage(db, ver, payload.stage, payload.notes)
    return serialize_version(updated)
