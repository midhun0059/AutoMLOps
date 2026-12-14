"""SQLAlchemy ORM models for the complete AutoMLOps lifecycle."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.database.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    full_name = Column(String(128), nullable=True)
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    role = Column(String(32), default="user", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    projects = relationship("Project", back_populates="owner", cascade="all, delete-orphan")


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    description = Column(Text, default="", nullable=False)
    status = Column(String(32), default="active", nullable=False)  # active, archived
    default_task_type = Column(String(64), nullable=True)
    tags_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    owner = relationship("User", back_populates="projects")
    datasets = relationship("Dataset", back_populates="project", cascade="all, delete-orphan")
    experiments = relationship("Experiment", back_populates="project", cascade="all, delete-orphan")
    registered_models = relationship("RegisteredModel", back_populates="project", cascade="all, delete-orphan")
    deployments = relationship("Deployment", back_populates="project", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(512), nullable=False)  # Portable relative path inside DATASETS_DIR
    file_format = Column(String(16), default="csv", nullable=False)
    file_size_bytes = Column(Integer, default=0, nullable=False)
    row_count = Column(Integer, default=0, nullable=False)
    column_count = Column(Integer, default=0, nullable=False)
    columns_json = Column(Text, default="[]", nullable=False)
    dtypes_json = Column(Text, default="{}", nullable=False)
    missing_values_count = Column(Integer, default=0, nullable=False)
    is_preprocessed = Column(Boolean, default=False, nullable=False)
    parent_dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    preprocessing_config_json = Column(Text, nullable=True)
    exploration_summary_json = Column(Text, nullable=True)
    checksum = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    project = relationship("Project", back_populates="datasets")


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    batch_id = Column(String(64), nullable=True, index=True)
    name = Column(String(160), nullable=False)
    task_type = Column(String(64), nullable=False)
    target_column = Column(String(128), nullable=True)
    feature_columns_json = Column(Text, default="[]", nullable=False)
    algorithm_key = Column(String(64), nullable=False, index=True)
    algorithm_name = Column(String(128), nullable=False)
    engine_used = Column(String(64), default="portable", nullable=False)
    hyperparameters_json = Column(Text, default="{}", nullable=False)
    preprocessing_config_json = Column(Text, default="{}", nullable=False)
    test_size = Column(Float, default=0.2, nullable=False)
    random_seed = Column(Integer, default=42, nullable=False)
    status = Column(String(32), default="pending", nullable=False)  # pending, running, completed, failed
    metrics_json = Column(Text, default="{}", nullable=False)
    primary_metric_name = Column(String(64), nullable=True)
    primary_metric_value = Column(Float, nullable=True)
    evaluation_details_json = Column(Text, default="{}", nullable=False)
    baseline_stats_json = Column(Text, default="{}", nullable=False)
    artifact_path = Column(String(512), nullable=True)
    duration_ms = Column(Float, default=0.0, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    project = relationship("Project", back_populates="experiments")


class RegisteredModel(Base):
    __tablename__ = "registered_models"
    __table_args__ = (
        UniqueConstraint("owner_id", "project_id", "name", name="uq_registered_model_name"),
    )

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    description = Column(Text, default="", nullable=False)
    task_type = Column(String(64), nullable=False)
    algorithm_key = Column(String(64), nullable=True)
    tags_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    project = relationship("Project", back_populates="registered_models")
    versions = relationship("ModelVersion", back_populates="registered_model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("registered_model_id", "version_number", name="uq_model_version_number"),
    )

    id = Column(Integer, primary_key=True, index=True)
    registered_model_id = Column(Integer, ForeignKey("registered_models.id", ondelete="CASCADE"), nullable=False, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True)
    version_number = Column(Integer, nullable=False)
    stage = Column(String(32), default="None", nullable=False)  # None, Staging, Production, Archived
    artifact_path = Column(String(512), nullable=False)
    artifact_checksum = Column(String(64), nullable=True)
    metrics_json = Column(Text, default="{}", nullable=False)
    primary_metric_name = Column(String(64), nullable=True)
    primary_metric_value = Column(Float, nullable=True)
    feature_schema_json = Column(Text, default="[]", nullable=False)
    target_column = Column(String(128), nullable=True)
    baseline_stats_json = Column(Text, default="{}", nullable=False)
    notes = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    promoted_at = Column(DateTime(timezone=True), nullable=True)

    registered_model = relationship("RegisteredModel", back_populates="versions")


class Deployment(Base):
    __tablename__ = "deployments"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    registered_model_id = Column(Integer, ForeignKey("registered_models.id", ondelete="CASCADE"), nullable=False)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(128), nullable=False)
    endpoint_slug = Column(String(128), unique=True, index=True, nullable=False)
    status = Column(String(32), default="active", nullable=False)  # active, paused, stopped
    environment = Column(String(32), default="production", nullable=False)  # staging, production
    latency_sla_ms = Column(Float, default=250.0, nullable=False)
    drift_threshold = Column(Float, default=0.25, nullable=False)
    error_rate_threshold = Column(Float, default=0.05, nullable=False)
    request_count = Column(Integer, default=0, nullable=False)
    error_count = Column(Integer, default=0, nullable=False)
    avg_latency_ms = Column(Float, default=0.0, nullable=False)
    last_predicted_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    project = relationship("Project", back_populates="deployments")


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    deployment_id = Column(Integer, ForeignKey("deployments.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    input_features_json = Column(Text, default="{}", nullable=False)
    prediction_output_json = Column(Text, default="{}", nullable=False)
    probabilities_json = Column(Text, nullable=True)
    latency_ms = Column(Float, default=0.0, nullable=False)
    status = Column(String(16), default="success", nullable=False)  # success, error
    error_message = Column(Text, nullable=True)
    drift_score = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class RetrainingPolicy(Base):
    __tablename__ = "retraining_policies"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id = Column(Integer, ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    registered_model_id = Column(Integer, ForeignKey("registered_models.id", ondelete="CASCADE"), nullable=False)
    deployment_id = Column(Integer, ForeignKey("deployments.id", ondelete="SET NULL"), nullable=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True)
    name = Column(String(128), nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    drift_threshold = Column(Float, default=0.25, nullable=False)
    latency_threshold_ms = Column(Float, default=300.0, nullable=False)
    error_rate_threshold = Column(Float, default=0.10, nullable=False)
    min_predictions = Column(Integer, default=5, nullable=False)
    max_model_age_days = Column(Integer, default=30, nullable=False)
    auto_approve = Column(Boolean, default=False, nullable=False)
    auto_promote = Column(Boolean, default=False, nullable=False)
    last_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class RetrainingJob(Base):
    __tablename__ = "retraining_jobs"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    policy_id = Column(Integer, ForeignKey("retraining_policies.id", ondelete="SET NULL"), nullable=True)
    registered_model_id = Column(Integer, ForeignKey("registered_models.id", ondelete="CASCADE"), nullable=False)
    deployment_id = Column(Integer, ForeignKey("deployments.id", ondelete="SET NULL"), nullable=True)
    source_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    new_experiment_id = Column(Integer, ForeignKey("experiments.id", ondelete="SET NULL"), nullable=True)
    new_version_id = Column(Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    trigger_reason = Column(String(255), nullable=False)
    trigger_metrics_json = Column(Text, default="{}", nullable=False)
    status = Column(String(32), default="pending_approval", nullable=False)
    approved_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    approval_notes = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
