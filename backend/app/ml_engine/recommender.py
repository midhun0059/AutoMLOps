"""Module 8: Dataset-aware Algorithm Recommendation Engine."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.ml_engine.algorithms import list_algorithms


def recommend_algorithms(
    df: pd.DataFrame,
    task_type: str,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Rank algorithms for a dataset and task type based on data characteristics."""
    n_rows, n_cols = df.shape
    feature_cols = [c for c in df.columns if c != target_column]
    n_features = len(feature_cols)
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    has_categoricals = len(numeric_cols) < n_features
    has_missing = int(df.isna().sum().sum()) > 0
    is_small = n_rows < 500
    is_wide = n_features > max(10, n_rows * 0.2)

    candidates = [a for a in list_algorithms() if a["task_type"] == task_type]
    recommendations: List[Dict[str, Any]] = []

    for algo in candidates:
        key = algo["key"]
        score = 70.0
        rationale: List[str] = []

        if task_type == "classification":
            if key == "random_forest_classifier":
                score += 22
                rationale.append("Strong non-linear baseline resilient to feature scaling and mixed distributions.")
            elif key == "gradient_boosting_classifier":
                score += 20
                rationale.append("High predictive accuracy on structured tabular classification data.")
            elif key == "xgboost_classifier":
                score += 21 if not is_small else 16
                rationale.append("Regularized second-order boosting excels on complex tabular patterns.")
            elif key == "logistic_regression":
                score += 15 if is_small or is_wide else 12
                rationale.append("Fast, interpretable linear baseline with calibrated class probabilities.")
            elif key == "svm":
                score += 17 if is_small and n_features <= 30 else 8
                rationale.append("Effective maximum-margin boundary on small-to-medium feature spaces.")
            elif key == "knn":
                score += 11 if is_small and not is_wide else 3
                rationale.append("Non-parametric instance-based learner suitable for compact low-dimensional datasets.")
            elif key == "decision_tree_classifier":
                score += 12
                rationale.append("Fully interpretable rule-based splits without distance assumptions.")
            elif key == "naive_bayes":
                score += 13 if is_wide or is_small else 7
                rationale.append("Very fast probabilistic baseline assuming conditional feature independence.")

        elif task_type == "regression":
            if key == "random_forest_regressor":
                score += 22
                rationale.append("Captures non-linear feature interactions reliably without heavy tuning.")
            elif key == "gradient_boosting_regressor":
                score += 21
                rationale.append("Sequential residual boosting achieves top tabular regression accuracy.")
            elif key == "xgboost_regressor":
                score += 20
                rationale.append("L2-regularized boosted trees minimize overfitting on noisy targets.")
            elif key == "ridge":
                score += 16 if is_wide else 13
                rationale.append("L2-regularized linear model prevents collinearity instability.")
            elif key == "lasso":
                score += 15 if is_wide else 10
                rationale.append("L1 penalty performs automatic sparse feature selection.")
            elif key == "linear_regression":
                score += 13 if not is_wide else 6
                rationale.append("Clean closed-form interpretable baseline.")
            elif key == "svr":
                score += 14 if is_small else 7
                rationale.append("Kernelized epsilon-insensitive regression for smooth non-linear curves.")
            elif key == "decision_tree_regressor":
                score += 11
                rationale.append("Piecewise constant interpretable regression splits.")

        elif task_type == "clustering":
            if key == "kmeans":
                score += 22
                rationale.append("Fast centroid-based partitioning with clear cluster centers for serving.")
            elif key == "agglomerative_clustering":
                score += 17 if n_rows <= 1500 else 8
                rationale.append("Hierarchical Ward linkage discovers nested cluster structures.")
            elif key == "dbscan":
                score += 16
                rationale.append("Density-based clustering detects arbitrary shapes and flags noise outliers.")
            elif key == "mean_shift":
                score += 14 if n_rows <= 1000 else 6
                rationale.append("Automatically determines cluster count from kernel density modes.")

        elif task_type == "dimensionality_reduction":
            if key == "pca":
                score += 24
                rationale.append("Maximizes orthogonal variance retention with exact explained-variance ratios.")
            elif key == "truncated_svd":
                score += 18
                rationale.append("Works directly without mean-centering; ideal for sparse or non-centered matrices.")

        elif task_type == "feature_selection":
            if key == "select_k_best":
                score += 25
                rationale.append("Univariate statistical scoring ranks top informative features with p-values.")

        if has_categoricals:
            rationale.append("Categorical features will be encoded automatically by the preprocessor.")
        if has_missing:
            rationale.append("Missing values will be imputed prior to model fitting.")

        recommendations.append(
            {
                "algorithm_key": key,
                "algorithm_name": algo["name"],
                "task_type": algo["task_type"],
                "score": round(min(99.0, score), 1),
                "available": algo["available"],
                "engine": algo["engine"],
                "rationale": " ".join(rationale),
                "default_hyperparameters": {
                    hp["name"]: hp["default"] for hp in algo["hyperparameters"]
                },
            }
        )

    recommendations.sort(key=lambda x: x["score"], reverse=True)
    return {
        "task_type": task_type,
        "dataset_shape": {"rows": int(n_rows), "features": int(n_features)},
        "recommendations": recommendations,
    }
