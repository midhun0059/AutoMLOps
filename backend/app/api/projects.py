"""Module 3: Multi-user Project Management API endpoints."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.models.db_models import (
    Dataset,
    Deployment,
    Experiment,
    Project,
    RegisteredModel,
    User,
)
from app.models.schemas import (
    ProjectCreateRequest,
    ProjectResponse,
    ProjectUpdateRequest,
)

router = APIRouter(prefix="/projects", tags=["Projects"])


def _serialize_project(db: Session, project: Project) -> ProjectResponse:
    dataset_count = db.query(func.count(Dataset.id)).filter(Dataset.project_id == project.id).scalar() or 0
    experiment_count = db.query(func.count(Experiment.id)).filter(Experiment.project_id == project.id).scalar() or 0
    model_count = db.query(func.count(RegisteredModel.id)).filter(RegisteredModel.project_id == project.id).scalar() or 0
    deployment_count = db.query(func.count(Deployment.id)).filter(Deployment.project_id == project.id).scalar() or 0
    try:
        tags = json.loads(project.tags_json or "[]")
    except json.JSONDecodeError:
        tags = []
    return ProjectResponse(
        id=project.id,
        owner_id=project.owner_id,
        name=project.name,
        description=project.description or "",
        status=project.status,
        default_task_type=project.default_task_type,
        tags=tags,
        dataset_count=dataset_count,
        experiment_count=experiment_count,
        model_count=model_count,
        deployment_count=deployment_count,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.get("", response_model=dict)
def list_projects(
    search: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, alias="status"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List projects owned by the authenticated user with search, filtering, and pagination."""
    query = db.query(Project).filter(Project.owner_id == current_user.id)
    if status_filter:
        query = query.filter(Project.status == status_filter)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(Project.name.ilike(term) | Project.description.ilike(term))

    total = query.count()
    items = (
        query.order_by(Project.updated_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [_serialize_project(db, p).dict() for p in items],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Create a new ML project owned by the current user."""
    project = Project(
        owner_id=current_user.id,
        name=payload.name.strip(),
        description=payload.description.strip(),
        default_task_type=payload.default_task_type,
        tags_json=json.dumps(payload.tags),
        status="active",
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return _serialize_project(db, project)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, project_id, current_user.id, "Project")
    return _serialize_project(db, project)


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(
    project_id: int,
    payload: ProjectUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, project_id, current_user.id, "Project")
    if payload.name is not None:
        project.name = payload.name.strip()
    if payload.description is not None:
        project.description = payload.description.strip()
    if payload.status is not None:
        if payload.status not in {"active", "archived"}:
            raise HTTPException(status_code=400, detail="Invalid project status")
        project.status = payload.status
    if payload.default_task_type is not None:
        project.default_task_type = payload.default_task_type
    if payload.tags is not None:
        project.tags_json = json.dumps(payload.tags)
    db.commit()
    db.refresh(project)
    return _serialize_project(db, project)


@router.delete("/{project_id}", status_code=status.HTTP_200_OK)
def delete_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, project_id, current_user.id, "Project")
    db.delete(project)
    db.commit()
    return {"message": "Project deleted", "id": project_id}
