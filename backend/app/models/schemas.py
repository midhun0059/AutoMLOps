"""Pydantic v1 request and response schemas for AutoMLOps."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, validator


# ---------- Auth ----------
class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: Optional[str] = Field(None, max_length=128)

    @validator("email")
    def validate_email(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v or "." not in v.split("@")[-1]:
            raise ValueError("Invalid email address")
        return v

    @validator("username")
    def validate_username(cls, v: str) -> str:
        v = v.strip()
        if not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Username may only contain letters, numbers, underscores, and hyphens")
        return v


class UserLoginRequest(BaseModel):
    username_or_email: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=6, max_length=128)


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    full_name: Optional[str]
    is_active: bool
    role: str
    created_at: datetime

    class Config:
        orm_mode = True


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserResponse


# ---------- Projects ----------
class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field("", max_length=2000)
    default_task_type: Optional[str] = None
    tags: List[str] = Field(default_factory=list)


class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=128)
    description: Optional[str] = Field(None, max_length=2000)
    status: Optional[str] = None
    default_task_type: Optional[str] = None
    tags: Optional[List[str]] = None


class ProjectResponse(BaseModel):
    id: int
    owner_id: int
    name: str
    description: str
    status: str
    default_task_type: Optional[str]
    tags: List[str]
    dataset_count: int = 0
    experiment_count: int = 0
    model_count: int = 0
    deployment_count: int = 0
    created_at: datetime
    updated_at: datetime


# ---------- Datasets & Preprocessing ----------
class SampleDatasetRequest(BaseModel):
    project_id: int
    sample_type: str = Field(..., description="classification | regression | clustering")
    name: Optional[str] = None


class DatasetPreprocessRequest(BaseModel):
    name: Optional[str] = None
    drop_columns: List[str] = Field(default_factory=list)
    remove_duplicates: bool = True
    missing_strategy: str = Field("median", description="drop_rows | mean | median | mode | constant")
    missing_fill_value: Optional[str] = None
    categorical_encoding: str = Field("label_encode", description="one_hot | label_encode | none")
    scaling: str = Field("standard", description="standard | minmax | robust | none")
    clip_outliers: bool = False
    outlier_iqr_factor: float = 1.5
    target_column: Optional[str] = None


class DatasetResponse(BaseModel):
    id: int
    owner_id: int
    project_id: int
    name: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    row_count: int
    column_count: int
    columns: List[str]
    dtypes: Dict[str, str]
    missing_values_count: int
    is_preprocessed: bool
    parent_dataset_id: Optional[int]
    preprocessing_config: Optional[Dict[str, Any]]
    created_at: datetime


# ---------- ML Task Detection, Recommendation & Training ----------
class TaskDetectRequest(BaseModel):
    dataset_id: int
    target_column: Optional[str] = None
    override_task_type: Optional[str] = None


class RecommendRequest(BaseModel):
    dataset_id: int
    task_type: str
    target_column: Optional[str] = None


class TrainRequest(BaseModel):
    project_id: int
    dataset_id: int
    name: Optional[str] = None
    task_type: str
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    algorithm_key: str
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    preprocessing_config: Dict[str, Any] = Field(default_factory=dict)
    test_size: float = Field(0.2, ge=0.05, le=0.5)
    random_seed: int = 42


class BatchTrainRequest(BaseModel):
    project_id: int
    dataset_id: int
    name_prefix: Optional[str] = None
    task_type: str
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None
    algorithms: List[Dict[str, Any]]  # [{"algorithm_key": "...", "hyperparameters": {...}}]
    preprocessing_config: Dict[str, Any] = Field(default_factory=dict)
    test_size: float = Field(0.2, ge=0.05, le=0.5)
    random_seed: int = 42


class ExperimentCompareRequest(BaseModel):
    experiment_ids: List[int] = Field(..., min_items=1)


# ---------- Model Registry & Versioning ----------
class RegisterModelRequest(BaseModel):
    project_id: int
    experiment_id: int
    name: str = Field(..., min_length=1, max_length=128)
    description: str = ""
    tags: List[str] = Field(default_factory=list)
    stage: str = "Staging"
    notes: str = ""


class StageTransitionRequest(BaseModel):
    stage: str = Field(..., description="None | Staging | Production | Archived")
    notes: Optional[str] = None


# ---------- Deployment & Predictions ----------
class DeploymentCreateRequest(BaseModel):
    project_id: int
    registered_model_id: int
    model_version_id: int
    name: str = Field(..., min_length=1, max_length=128)
    environment: str = "production"
    latency_sla_ms: float = 250.0
    drift_threshold: float = 0.25
    error_rate_threshold: float = 0.05


class DeploymentUpdateRequest(BaseModel):
    status: Optional[str] = None  # active | paused | stopped
    model_version_id: Optional[int] = None
    environment: Optional[str] = None
    latency_sla_ms: Optional[float] = None
    drift_threshold: Optional[float] = None
    error_rate_threshold: Optional[float] = None


class PredictRequest(BaseModel):
    features: Dict[str, Any]


class PredictBatchRequest(BaseModel):
    records: List[Dict[str, Any]] = Field(..., min_items=1, max_items=500)


# ---------- Automatic Retraining ----------
class RetrainingPolicyCreateRequest(BaseModel):
    project_id: int
    registered_model_id: int
    deployment_id: Optional[int] = None
    dataset_id: Optional[int] = None
    name: str = Field(..., min_length=1, max_length=128)
    enabled: bool = True
    drift_threshold: float = 0.25
    latency_threshold_ms: float = 300.0
    error_rate_threshold: float = 0.10
    min_predictions: int = 5
    max_model_age_days: int = 30
    auto_approve: bool = False
    auto_promote: bool = False


class RetrainingPolicyUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    dataset_id: Optional[int] = None
    drift_threshold: Optional[float] = None
    latency_threshold_ms: Optional[float] = None
    error_rate_threshold: Optional[float] = None
    min_predictions: Optional[int] = None
    max_model_age_days: Optional[int] = None
    auto_approve: Optional[bool] = None
    auto_promote: Optional[bool] = None


class RetrainingTriggerRequest(BaseModel):
    policy_id: Optional[int] = None
    registered_model_id: int
    deployment_id: Optional[int] = None
    dataset_id: Optional[int] = None
    trigger_reason: str = "Manual retraining trigger"
    auto_approve: bool = False
    auto_promote: bool = False


class RetrainingActionRequest(BaseModel):
    notes: str = ""
    dataset_id: Optional[int] = None
    promote_to_production: bool = True
