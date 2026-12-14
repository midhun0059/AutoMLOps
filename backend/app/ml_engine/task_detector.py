"""Module 7: Automatic ML Task Detection with manual override."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

VALID_TASKS = {
    "classification",
    "regression",
    "clustering",
    "dimensionality_reduction",
    "feature_selection",
}


def detect_ml_task(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    override_task_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Infer the most suitable ML task type from dataset shape and target column semantics."""
    n_rows, n_cols = df.shape
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    target_info: Dict[str, Any] = {}
    reasons = []

    if not target_column or target_column not in df.columns:
        if n_cols >= 8 and len(numeric_cols) >= 6:
            detected = "dimensionality_reduction"
            confidence = 0.72
            reasons.append(
                f"No target column provided and dataset has {n_cols} features ({len(numeric_cols)} numeric); dimensionality reduction or clustering is suitable."
            )
        else:
            detected = "clustering"
            confidence = 0.85
            reasons.append(
                "No target column selected; unsupervised clustering is recommended to discover natural segments."
            )
    else:
        ts = df[target_column].dropna()
        n_unique = int(ts.nunique())
        unique_ratio = (n_unique / len(ts)) if len(ts) > 0 else 0.0
        is_numeric = pd.api.types.is_numeric_dtype(ts)
        is_bool = pd.api.types.is_bool_dtype(ts)

        target_info = {
            "column": target_column,
            "dtype": str(df[target_column].dtype),
            "unique_values": n_unique,
            "unique_ratio": round(unique_ratio, 4),
            "missing_count": int(df[target_column].isna().sum()),
        }

        if is_bool or not is_numeric:
            detected = "classification"
            confidence = 0.96
            subtype = "binary" if n_unique <= 2 else "multiclass"
            target_info["classification_subtype"] = subtype
            reasons.append(
                f"Target '{target_column}' is non-numeric/categorical with {n_unique} unique classes ({subtype} classification)."
            )
        else:
            is_integer_like = bool(np.all(np.isclose(ts.to_numpy(dtype=float) % 1, 0)))
            if n_unique <= 2:
                detected = "classification"
                confidence = 0.94
                target_info["classification_subtype"] = "binary"
                reasons.append(
                    f"Numeric target '{target_column}' has only {n_unique} distinct values (binary classification)."
                )
            elif is_integer_like and n_unique <= 15 and unique_ratio <= 0.15:
                detected = "classification"
                confidence = 0.84
                target_info["classification_subtype"] = "multiclass"
                reasons.append(
                    f"Integer target '{target_column}' has low cardinality ({n_unique} unique values, {round(unique_ratio*100, 1)}% ratio), indicating multiclass classification."
                )
            else:
                detected = "regression"
                confidence = 0.93
                reasons.append(
                    f"Target '{target_column}' is continuous numeric with {n_unique} unique values (range {round(float(ts.min()), 2)} to {round(float(ts.max()), 2)})."
                )

    effective_task = detected
    is_overridden = False
    if override_task_type:
        ov = override_task_type.strip().lower()
        if ov in VALID_TASKS:
            effective_task = ov
            is_overridden = ov != detected
            if is_overridden:
                reasons.append(f"User manually overrode detected task '{detected}' to '{ov}'.")

    return {
        "detected_task_type": detected,
        "effective_task_type": effective_task,
        "is_overridden": is_overridden,
        "confidence": confidence,
        "reasons": reasons,
        "dataset_summary": {
            "rows": int(n_rows),
            "columns": int(n_cols),
            "numeric_columns": len(numeric_cols),
            "categorical_columns": len(categorical_cols),
        },
        "target_info": target_info,
        "available_tasks": sorted(VALID_TASKS),
    }
