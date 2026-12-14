"""Modules 4, 5, 6: Dataset Upload, Management, Exploration & Preprocessing API."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_owned_resource
from app.database.session import get_db
from app.models.db_models import Dataset, Project, User
from app.models.schemas import (
    DatasetPreprocessRequest,
    DatasetResponse,
    SampleDatasetRequest,
)
from app.services.dataset_service import (
    create_sample_dataset,
    explore_dataset,
    preprocess_and_save_dataset,
    preview_dataset,
    resolve_dataset_path,
    save_uploaded_dataset,
    serialize_dataset,
)

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.get("", response_model=dict)
def list_datasets(
    project_id: Optional[int] = Query(None),
    search: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Dataset).filter(Dataset.owner_id == current_user.id)
    if project_id is not None:
        query = query.filter(Dataset.project_id == project_id)
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(Dataset.name.ilike(term) | Dataset.original_filename.ilike(term))
    total = query.count()
    items = (
        query.order_by(Dataset.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [serialize_dataset(d).dict() for d in items],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.post("/upload", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    project_id: int = Form(...),
    name: Optional[str] = Form(None),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, project_id, current_user.id, "Project")
    dataset = await save_uploaded_dataset(db, current_user.id, project, file, name)
    return serialize_dataset(dataset)


@router.post("/sample", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
def generate_sample_dataset(
    payload: SampleDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = get_owned_resource(db, Project, payload.project_id, current_user.id, "Project")
    dataset = create_sample_dataset(
        db, current_user.id, project, payload.sample_type, payload.name
    )
    return serialize_dataset(dataset)


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, dataset_id, current_user.id, "Dataset")
    return serialize_dataset(dataset)


@router.get("/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: int,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, dataset_id, current_user.id, "Dataset")
    return preview_dataset(dataset, limit=limit, offset=offset)


@router.get("/{dataset_id}/explore")
def get_dataset_exploration(
    dataset_id: int,
    target_column: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, dataset_id, current_user.id, "Dataset")
    return explore_dataset(dataset, target_column=target_column)


@router.post("/{dataset_id}/preprocess", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
def preprocess_dataset(
    dataset_id: int,
    payload: DatasetPreprocessRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, dataset_id, current_user.id, "Dataset")
    new_ds = preprocess_and_save_dataset(db, current_user.id, dataset, payload)
    return serialize_dataset(new_ds)


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    dataset = get_owned_resource(db, Dataset, dataset_id, current_user.id, "Dataset")
    path = resolve_dataset_path(dataset.file_path)
    db.delete(dataset)
    db.commit()
    path.unlink(missing_ok=True)
    return {"message": "Dataset deleted", "id": dataset_id}
