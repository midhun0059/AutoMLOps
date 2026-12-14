"""Modules 15 & 16: Model Deployment, Live Inference, Latency Monitoring & Data Drift."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

import joblib
import numpy as np
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.ml_engine.evaluator import compute_population_drift, compute_sample_drift
from app.ml_engine.trainer import resolve_artifact_path
from app.models.db_models import (
    Deployment,
    ModelVersion,
    PredictionLog,
    RegisteredModel,
)


def serialize_deployment(db: Session, dep: Deployment) -> Dict[str, Any]:
    reg_model = db.query(RegisteredModel).filter(RegisteredModel.id == dep.registered_model_id).first()
    ver = db.query(ModelVersion).filter(ModelVersion.id == dep.model_version_id).first()
    error_rate = (dep.error_count / dep.request_count) if dep.request_count > 0 else 0.0
    return {
        "id": dep.id,
        "owner_id": dep.owner_id,
        "project_id": dep.project_id,
        "registered_model_id": dep.registered_model_id,
        "registered_model_name": reg_model.name if reg_model else None,
        "task_type": reg_model.task_type if reg_model else None,
        "model_version_id": dep.model_version_id,
        "version_number": ver.version_number if ver else None,
        "version_stage": ver.stage if ver else None,
        "feature_schema": json.loads(ver.feature_schema_json or "[]") if ver else [],
        "name": dep.name,
        "endpoint_slug": dep.endpoint_slug,
        "status": dep.status,
        "environment": dep.environment,
        "latency_sla_ms": dep.latency_sla_ms,
        "drift_threshold": dep.drift_threshold,
        "error_rate_threshold": dep.error_rate_threshold,
        "request_count": dep.request_count,
        "error_count": dep.error_count,
        "error_rate": round(error_rate, 4),
        "avg_latency_ms": round(dep.avg_latency_ms, 2),
        "last_predicted_at": dep.last_predicted_at.isoformat() if dep.last_predicted_at else None,
        "created_at": dep.created_at.isoformat() if dep.created_at else None,
        "updated_at": dep.updated_at.isoformat() if dep.updated_at else None,
    }


def create_deployment_record(
    db: Session,
    owner_id: int,
    project_id: int,
    reg_model: RegisteredModel,
    version: ModelVersion,
    name: str,
    environment: str = "production",
    latency_sla_ms: float = 250.0,
    drift_threshold: float = 0.25,
    error_rate_threshold: float = 0.05,
) -> Deployment:
    if version.registered_model_id != reg_model.id:
        raise HTTPException(
            status_code=400, detail="Model version does not belong to selected registered model"
        )
    artifact_path = resolve_artifact_path(version.artifact_path)
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail="Model version artifact missing on disk")

    slug_base = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-") or "model"
    slug = f"{slug_base[:40]}-{uuid4().hex[:8]}"

    dep = Deployment(
        owner_id=owner_id,
        project_id=project_id,
        registered_model_id=reg_model.id,
        model_version_id=version.id,
        name=name.strip(),
        endpoint_slug=slug,
        status="active",
        environment=environment,
        latency_sla_ms=latency_sla_ms,
        drift_threshold=drift_threshold,
        error_rate_threshold=error_rate_threshold,
    )
    db.add(dep)
    db.commit()
    db.refresh(dep)
    return dep


def run_prediction(
    db: Session,
    dep: Deployment,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute authenticated real-time inference for one or more records and log telemetry."""
    if dep.status != "active":
        raise HTTPException(
            status_code=409,
            detail=f"Deployment '{dep.name}' is currently '{dep.status}' and cannot serve predictions",
        )

    version = db.query(ModelVersion).filter(ModelVersion.id == dep.model_version_id).first()
    if not version:
        raise HTTPException(status_code=404, detail="Deployed model version not found")

    artifact_path = resolve_artifact_path(version.artifact_path)
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail="Model artifact missing on disk")

    t0 = time.perf_counter()
    try:
        bundle = joblib.load(artifact_path)
        preprocessor = bundle["preprocessor"]
        estimator = bundle["estimator"]
        task_type = bundle["task_type"]
        class_labels = bundle.get("class_labels", [])
        baseline_stats = bundle.get("baseline_stats", {})

        X_proc = preprocessor.transform_records(records)
        outputs: List[Any] = []
        probabilities_list: List[Optional[Dict[str, float]]] = []

        if task_type == "classification":
            preds_idx = estimator.predict(X_proc)
            probs = estimator.predict_proba(X_proc) if hasattr(estimator, "predict_proba") else None
            for i, p_idx in enumerate(preds_idx):
                lbl = class_labels[int(p_idx)] if int(p_idx) < len(class_labels) else str(p_idx)
                outputs.append(lbl)
                if probs is not None and i < len(probs):
                    probabilities_list.append(
                        {
                            str(class_labels[j] if j < len(class_labels) else j): round(float(probs[i, j]), 4)
                            for j in range(probs.shape[1])
                        }
                    )
                else:
                    probabilities_list.append(None)

        elif task_type == "regression":
            preds = estimator.predict(X_proc)
            outputs = [round(float(v), 6) for v in preds]
            probabilities_list = [None] * len(outputs)

        elif task_type == "clustering":
            preds = estimator.predict(X_proc)
            outputs = [int(v) for v in preds]
            probabilities_list = [None] * len(outputs)

        elif task_type in {"dimensionality_reduction", "feature_selection"}:
            transformed = estimator.transform(X_proc)
            outputs = [[round(float(val), 6) for val in row] for row in transformed]
            probabilities_list = [None] * len(outputs)

        else:
            raise ValueError(f"Unsupported serving task_type: {task_type}")

        total_latency_ms = (time.perf_counter() - t0) * 1000.0
        per_record_latency = round(total_latency_ms / max(1, len(records)), 3)

        drift_scores = []
        for rec, out, prob in zip(records, outputs, probabilities_list):
            ds = compute_sample_drift(baseline_stats, rec)
            drift_scores.append(ds)
            log_entry = PredictionLog(
                deployment_id=dep.id,
                model_version_id=version.id,
                owner_id=dep.owner_id,
                input_features_json=json.dumps(rec),
                prediction_output_json=json.dumps(out),
                probabilities_json=json.dumps(prob) if prob is not None else None,
                latency_ms=per_record_latency,
                status="success",
                drift_score=ds,
            )
            db.add(log_entry)

        # Update rolling deployment counters
        prev_count = dep.request_count
        new_count = prev_count + len(records)
        dep.avg_latency_ms = round(
            ((dep.avg_latency_ms * prev_count) + total_latency_ms) / max(1, new_count), 3
        )
        dep.request_count = new_count
        dep.last_predicted_at = datetime.now(timezone.utc)
        db.commit()

        return {
            "deployment_id": dep.id,
            "model_version_id": version.id,
            "version_number": version.version_number,
            "task_type": task_type,
            "predictions": [
                {
                    "prediction": out,
                    "probabilities": prob,
                    "drift_score": ds,
                }
                for out, prob, ds in zip(outputs, probabilities_list, drift_scores)
            ],
            "latency_ms": round(total_latency_ms, 2),
        }

    except HTTPException:
        raise
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        for rec in records:
            db.add(
                PredictionLog(
                    deployment_id=dep.id,
                    model_version_id=dep.model_version_id,
                    owner_id=dep.owner_id,
                    input_features_json=json.dumps(rec),
                    prediction_output_json="null",
                    latency_ms=latency_ms,
                    status="error",
                    error_message=str(exc),
                    drift_score=0.0,
                )
            )
        dep.request_count += len(records)
        dep.error_count += len(records)
        dep.last_predicted_at = datetime.now(timezone.utc)
        db.commit()
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


def get_deployment_monitoring(db: Session, dep: Deployment, window: int = 100) -> Dict[str, Any]:
    """Compute latency percentiles, error rate, time-series telemetry, and population Data Drift."""
    version = db.query(ModelVersion).filter(ModelVersion.id == dep.model_version_id).first()
    baseline_stats = json.loads(version.baseline_stats_json or "{}") if version else {}

    logs = (
        db.query(PredictionLog)
        .filter(PredictionLog.deployment_id == dep.id)
        .order_by(PredictionLog.created_at.desc())
        .limit(window)
        .all()
    )

    latencies = [float(l.latency_ms) for l in logs]
    success_logs = [l for l in logs if l.status == "success"]
    recent_inputs = []
    for l in success_logs:
        try:
            recent_inputs.append(json.loads(l.input_features_json or "{}"))
        except json.JSONDecodeError:
            pass

    drift_report = compute_population_drift(baseline_stats, recent_inputs)

    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    max_lat = float(np.max(latencies)) if latencies else 0.0
    avg_lat = float(np.mean(latencies)) if latencies else 0.0
    err_rate = (dep.error_count / dep.request_count) if dep.request_count > 0 else 0.0

    telemetry_series = [
        {
            "id": l.id,
            "latency_ms": round(l.latency_ms, 2),
            "drift_score": round(l.drift_score, 4),
            "status": l.status,
            "timestamp": l.created_at.isoformat() if l.created_at else None,
        }
        for l in reversed(logs[:40])
    ]

    alerts = []
    if drift_report["overall_drift_score"] >= dep.drift_threshold and len(recent_inputs) > 0:
        alerts.append(
            f"Data drift ({drift_report['overall_drift_score']}) exceeded threshold ({dep.drift_threshold})"
        )
    if p95 > dep.latency_sla_ms and len(latencies) > 0:
        alerts.append(
            f"p95 latency ({round(p95, 1)} ms) exceeded SLA ({dep.latency_sla_ms} ms)"
        )
    if err_rate > dep.error_rate_threshold and dep.request_count > 0:
        alerts.append(
            f"Error rate ({round(err_rate * 100, 1)}%) exceeded threshold ({round(dep.error_rate_threshold * 100, 1)}%)"
        )

    return {
        "deployment": serialize_deployment(db, dep),
        "latency_stats": {
            "avg_ms": round(avg_lat, 2),
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "max_ms": round(max_lat, 2),
            "sla_ms": dep.latency_sla_ms,
        },
        "error_stats": {
            "total_requests": dep.request_count,
            "error_count": dep.error_count,
            "error_rate": round(err_rate, 4),
            "threshold": dep.error_rate_threshold,
        },
        "drift_report": drift_report,
        "telemetry_series": telemetry_series,
        "alerts": alerts,
    }
