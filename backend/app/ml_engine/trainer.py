"""Module 9: End-to-end Training Pipeline & Reproducible Model Bundle Persistence."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml_engine.algorithms import ALGORITHM_MAP, instantiate_algorithm
from app.ml_engine.evaluator import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_dimensionality_reduction,
    evaluate_feature_selection,
    evaluate_regression,
)
from app.ml_engine.preprocessing import TabularPreprocessor
from app.models.db_models import Dataset, Experiment, Project
from app.services.dataset_service import load_dataframe


def _train_test_split_indices(
    n_samples: int,
    test_size: float,
    seed: int,
    stratify_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if stratify_labels is not None and len(np.unique(stratify_labels)) > 1:
        train_idx, test_idx = [], []
        for cls in np.unique(stratify_labels):
            cls_idx = np.where(stratify_labels == cls)[0]
            rng.shuffle(cls_idx)
            n_test = max(1, int(round(len(cls_idx) * test_size))) if len(cls_idx) > 2 else 0
            test_idx.extend(cls_idx[:n_test].tolist())
            train_idx.extend(cls_idx[n_test:].tolist())
        if len(train_idx) >= 2 and len(test_idx) >= 1:
            return np.array(train_idx), np.array(test_idx)

    perm = rng.permutation(n_samples)
    n_test = max(1, min(n_samples - 2, int(round(n_samples * test_size))))
    return perm[n_test:], perm[:n_test]


def run_training_experiment(
    db: Session,
    owner_id: int,
    project: Project,
    dataset: Dataset,
    task_type: str,
    algorithm_key: str,
    target_column: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
    hyperparameters: Optional[Dict[str, Any]] = None,
    preprocessing_config: Optional[Dict[str, Any]] = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    name: Optional[str] = None,
    batch_id: Optional[str] = None,
) -> Experiment:
    """Train a single algorithm end-to-end, evaluate, save joblib bundle, and persist Experiment."""
    if algorithm_key not in ALGORITHM_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown algorithm: {algorithm_key}")

    algo_meta = ALGORITHM_MAP[algorithm_key]
    if algo_meta["task_type"] != task_type:
        raise HTTPException(
            status_code=400,
            detail=f"Algorithm '{algo_meta['name']}' belongs to task '{algo_meta['task_type']}', not '{task_type}'",
        )

    df = load_dataframe(dataset)
    if algo_meta["requires_target"]:
        if not target_column or target_column not in df.columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column is required for {task_type} and must exist in dataset",
            )

    if feature_columns:
        feat_cols = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        feat_cols = [c for c in df.columns if c != target_column]

    if not feat_cols:
        raise HTTPException(status_code=400, detail="No feature columns available for training")

    prep_cfg = preprocessing_config or {}
    exp_name = (name or f"{algo_meta['name']} on {dataset.name}").strip()

    exp = Experiment(
        owner_id=owner_id,
        project_id=project.id,
        dataset_id=dataset.id,
        batch_id=batch_id,
        name=exp_name,
        task_type=task_type,
        target_column=target_column,
        feature_columns_json=json.dumps(feat_cols),
        algorithm_key=algorithm_key,
        algorithm_name=algo_meta["name"],
        engine_used="pending",
        hyperparameters_json=json.dumps(hyperparameters or {}),
        preprocessing_config_json=json.dumps(prep_cfg),
        test_size=test_size,
        random_seed=random_seed,
        status="running",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)

    t0 = time.perf_counter()
    try:
        work_df = df.copy()
        if target_column and target_column in work_df.columns:
            work_df = work_df.dropna(subset=[target_column]).reset_index(drop=True)

        if len(work_df) < 6:
            raise ValueError("Dataset has too few valid rows (minimum 6 required)")

        X_df = work_df[feat_cols].copy()
        preprocessor = TabularPreprocessor(
            missing_strategy=prep_cfg.get("missing_strategy", "median"),
            missing_fill_value=prep_cfg.get("missing_fill_value"),
            categorical_encoding=prep_cfg.get("categorical_encoding", "label_encode"),
            scaling=prep_cfg.get("scaling", "standard"),
            clip_outliers=bool(prep_cfg.get("clip_outliers", False)),
            outlier_iqr_factor=float(prep_cfg.get("outlier_iqr_factor", 1.5)),
        )

        class_labels: List[Any] = []
        if task_type == "classification":
            y_raw = work_df[target_column].to_numpy()
            uniq_classes, y_encoded = np.unique(y_raw.astype(str), return_inverse=True)
            class_labels = uniq_classes.tolist()
            train_idx, test_idx = _train_test_split_indices(
                len(work_df), test_size, random_seed, stratify_labels=y_encoded
            )
            X_train = preprocessor.fit_transform_df(X_df.iloc[train_idx])[0]
            X_test = preprocessor.transform_df(X_df.iloc[test_idx])
            y_train = y_encoded[train_idx]
            y_test = y_encoded[test_idx]

            est, resolved_hp, engine_used = instantiate_algorithm(
                algorithm_key, hyperparameters, random_seed, n_features=X_train.shape[1]
            )
            est.fit(X_train, y_train)
            y_pred_idx = est.predict(X_test)
            y_proba = est.predict_proba(X_test) if hasattr(est, "predict_proba") else None

            y_test_labels = np.array([class_labels[int(i)] for i in y_test])
            y_pred_labels = np.array([class_labels[int(i)] for i in y_pred_idx])
            eval_out = evaluate_classification(
                y_test_labels,
                y_pred_labels,
                y_proba,
                class_labels,
                preprocessor.output_feature_names_,
                est,
            )

        elif task_type == "regression":
            y_num = pd.to_numeric(work_df[target_column], errors="coerce").to_numpy(dtype=float)
            valid_y = ~np.isnan(y_num)
            X_df = X_df.loc[valid_y].reset_index(drop=True)
            y_num = y_num[valid_y]
            train_idx, test_idx = _train_test_split_indices(len(X_df), test_size, random_seed)
            X_train = preprocessor.fit_transform_df(X_df.iloc[train_idx])[0]
            X_test = preprocessor.transform_df(X_df.iloc[test_idx])
            y_train = y_num[train_idx]
            y_test = y_num[test_idx]

            est, resolved_hp, engine_used = instantiate_algorithm(
                algorithm_key, hyperparameters, random_seed, n_features=X_train.shape[1]
            )
            est.fit(X_train, y_train)
            y_pred = est.predict(X_test)
            eval_out = evaluate_regression(
                y_test, y_pred, X_train.shape[1], preprocessor.output_feature_names_, est
            )

        elif task_type == "clustering":
            X_all = preprocessor.fit_transform_df(X_df)[0]
            est, resolved_hp, engine_used = instantiate_algorithm(
                algorithm_key, hyperparameters, random_seed, n_features=X_all.shape[1]
            )
            labels = est.fit_predict(X_all) if hasattr(est, "fit_predict") else est.fit(X_all).labels_
            eval_out = evaluate_clustering(X_all, labels, est)

        elif task_type == "dimensionality_reduction":
            X_all = preprocessor.fit_transform_df(X_df)[0]
            est, resolved_hp, engine_used = instantiate_algorithm(
                algorithm_key, hyperparameters, random_seed, n_features=X_all.shape[1]
            )
            X_red = est.fit_transform(X_all)
            eval_out = evaluate_dimensionality_reduction(X_all, X_red, est)

        elif task_type == "feature_selection":
            X_all = preprocessor.fit_transform_df(X_df)[0]
            est, resolved_hp, engine_used = instantiate_algorithm(
                algorithm_key, hyperparameters, random_seed, n_features=X_all.shape[1]
            )
            y_fs = (
                work_df[target_column].to_numpy()
                if target_column and target_column in work_df.columns
                else None
            )
            est.fit_transform(X_all, y_fs)
            eval_out = evaluate_feature_selection(preprocessor.output_feature_names_, est)

        else:
            raise ValueError(f"Unsupported task type: {task_type}")

        # Save portable joblib artifact bundle
        rel_dir = Path(f"user_{owner_id}") / f"project_{project.id}"
        abs_dir = settings.MODEL_STORAGE_DIR / rel_dir
        abs_dir.mkdir(parents=True, exist_ok=True)
        rel_artifact = (rel_dir / f"exp_{exp.id}_{algorithm_key}_{uuid4().hex[:8]}.joblib").as_posix()
        abs_artifact = settings.MODEL_STORAGE_DIR / rel_artifact

        bundle = {
            "task_type": task_type,
            "algorithm_key": algorithm_key,
            "algorithm_name": algo_meta["name"],
            "engine_used": engine_used,
            "target_column": target_column,
            "raw_feature_columns": feat_cols,
            "feature_schema": [
                {
                    "name": col,
                    "kind": "numeric" if col in preprocessor.numeric_columns_ else "categorical",
                    "example": preprocessor.num_fill_values_.get(col)
                    if col in preprocessor.numeric_columns_
                    else preprocessor.cat_fill_values_.get(col, ""),
                    "categories": preprocessor.one_hot_categories_.get(col, []),
                }
                for col in feat_cols
            ],
            "class_labels": class_labels,
            "preprocessor": preprocessor,
            "estimator": est,
            "baseline_stats": preprocessor.baseline_stats_,
            "hyperparameters": resolved_hp,
        }
        joblib.dump(bundle, abs_artifact)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        exp.engine_used = engine_used
        exp.hyperparameters_json = json.dumps(resolved_hp)
        exp.status = "completed"
        exp.metrics_json = json.dumps(eval_out["metrics"])
        exp.primary_metric_name = eval_out["primary_metric_name"]
        exp.primary_metric_value = eval_out["primary_metric_value"]
        exp.evaluation_details_json = json.dumps(eval_out["details"])
        exp.baseline_stats_json = json.dumps(preprocessor.baseline_stats_)
        exp.artifact_path = rel_artifact
        exp.duration_ms = duration_ms
        exp.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(exp)
        return exp

    except Exception as exc:
        exp.status = "failed"
        exp.error_message = str(exc)
        exp.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        exp.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(exp)
        return exp


def resolve_artifact_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p.resolve() if p.is_absolute() else (settings.MODEL_STORAGE_DIR / p).resolve()


def compute_artifact_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()
