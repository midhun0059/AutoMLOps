"""Module 10 & 16: Task-specific Model Evaluation and Statistical Data Drift Calculation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from scipy.spatial.distance import cdist


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_labels: List[Any],
    feature_names: List[str],
    model: Any,
) -> Dict[str, Any]:
    labels_str = [str(c) for c in class_labels]
    y_t = np.array([str(v) for v in y_true])
    y_p = np.array([str(v) for v in y_pred])
    n = len(y_t)
    accuracy = float(np.mean(y_t == y_p)) if n > 0 else 0.0

    # Confusion matrix & per-class P/R/F1
    k = len(labels_str)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels_str)}
    cm = np.zeros((k, k), dtype=int)
    for t_val, p_val in zip(y_t, y_p):
        ti = label_to_idx.get(t_val)
        pi = label_to_idx.get(p_val)
        if ti is not None and pi is not None:
            cm[ti, pi] += 1

    per_class = []
    precisions, recalls, f1s, supports = [], [], [], []
    for i, lbl in enumerate(labels_str):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
        per_class.append(
            {
                "label": lbl,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "support": support,
            }
        )

    total_sup = max(1, sum(supports))
    macro_prec = float(np.mean(precisions)) if precisions else 0.0
    macro_rec = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup)

    roc_auc = _compute_roc_auc(y_t, y_proba, labels_str)

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(macro_prec, 4),
        "recall_macro": round(macro_rec, 4),
        "f1_macro": round(macro_f1, 4),
        "f1_weighted": round(weighted_f1, 4),
    }
    if roc_auc is not None:
        metrics["roc_auc"] = round(roc_auc, 4)

    details: Dict[str, Any] = {
        "confusion_matrix": {
            "labels": labels_str,
            "matrix": cm.tolist(),
        },
        "classification_report": per_class,
        "feature_importances": _extract_feature_importances(model, feature_names),
    }
    return {
        "metrics": metrics,
        "primary_metric_name": "accuracy",
        "primary_metric_value": metrics["accuracy"],
        "details": details,
    }


def _compute_roc_auc(
    y_true_str: np.ndarray, y_proba: Optional[np.ndarray], labels_str: List[str]
) -> Optional[float]:
    if y_proba is None or y_proba.ndim != 2 or len(labels_str) < 2:
        return None
    aucs = []
    for idx, lbl in enumerate(labels_str):
        if idx >= y_proba.shape[1]:
            continue
        y_bin = (y_true_str == lbl).astype(int)
        n_pos = int(y_bin.sum())
        n_neg = len(y_bin) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        scores = y_proba[:, idx]
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(scores) + 1)
        pos_rank_sum = ranks[y_bin == 1].sum()
        auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        aucs.append(float(auc))
        if len(labels_str) == 2:
            break
    return float(np.mean(aucs)) if aucs else None


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
    feature_names: List[str],
    model: Any,
) -> Dict[str, Any]:
    yt = y_true.astype(float)
    yp = y_pred.astype(float)
    residuals = yt - yp
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    n = len(yt)
    if n > n_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    else:
        adj_r2 = r2
    nonzero = np.abs(yt) > 1e-8
    mape = float(np.mean(np.abs(residuals[nonzero] / yt[nonzero])) * 100.0) if np.any(nonzero) else 0.0

    # Sample up to 60 points for actual vs predicted & residual chart
    step = max(1, len(yt) // 60)
    scatter = [
        {
            "actual": round(float(yt[i]), 4),
            "predicted": round(float(yp[i]), 4),
            "residual": round(float(residuals[i]), 4),
        }
        for i in range(0, len(yt), step)
    ][:60]

    metrics = {
        "r2_score": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4),
        "rmse": round(rmse, 4),
        "mse": round(mse, 4),
        "mae": round(mae, 4),
        "mape_pct": round(mape, 2),
    }
    return {
        "metrics": metrics,
        "primary_metric_name": "r2_score",
        "primary_metric_value": metrics["r2_score"],
        "details": {
            "actual_vs_predicted": scatter,
            "feature_importances": _extract_feature_importances(model, feature_names),
        },
    }


def evaluate_clustering(X: np.ndarray, labels: np.ndarray, model: Any) -> Dict[str, Any]:
    labels_arr = np.asarray(labels)
    unique_labels = [int(c) for c in np.unique(labels_arr) if int(c) != -1]
    noise_count = int(np.sum(labels_arr == -1))
    n_clusters = len(unique_labels)

    valid_mask = labels_arr != -1
    X_valid = X[valid_mask]
    y_valid = labels_arr[valid_mask]

    silhouette = _silhouette_score(X_valid, y_valid)
    davies_bouldin = _davies_bouldin_score(X_valid, y_valid)
    calinski = _calinski_harabasz_score(X_valid, y_valid)

    cluster_sizes = [
        {"cluster": f"Cluster {c}", "count": int(np.sum(labels_arr == c))}
        for c in unique_labels
    ]
    if noise_count > 0:
        cluster_sizes.append({"cluster": "Noise (-1)", "count": noise_count})

    # 2D PCA projection for scatter plot (up to 150 points)
    proj = _project_2d(X)
    step = max(1, len(X) // 150)
    scatter = [
        {
            "x": round(float(proj[i, 0]), 4),
            "y": round(float(proj[i, 1]), 4),
            "cluster": int(labels_arr[i]),
        }
        for i in range(0, len(X), step)
    ][:150]

    metrics: Dict[str, Any] = {
        "n_clusters": n_clusters,
        "silhouette_score": round(silhouette, 4),
        "davies_bouldin_index": round(davies_bouldin, 4),
        "calinski_harabasz_score": round(calinski, 2),
        "noise_points": noise_count,
    }
    if hasattr(model, "inertia_") and getattr(model, "inertia_", None) is not None:
        metrics["inertia"] = round(float(model.inertia_), 2)

    return {
        "metrics": metrics,
        "primary_metric_name": "silhouette_score",
        "primary_metric_value": metrics["silhouette_score"],
        "details": {
            "cluster_sizes": cluster_sizes,
            "projection_2d": scatter,
        },
    }


def evaluate_dimensionality_reduction(
    X: np.ndarray, X_reduced: np.ndarray, model: Any
) -> Dict[str, Any]:
    ev_ratio = getattr(model, "explained_variance_ratio_", None)
    if ev_ratio is None:
        var_red = np.var(X_reduced, axis=0)
        total_var = max(1e-12, float(np.sum(np.var(X, axis=0))))
        ev_ratio = var_red / total_var
    ev_list = [round(float(v), 4) for v in ev_ratio]
    cumulative = round(float(np.sum(ev_ratio)), 4)

    recon_mse = 0.0
    if hasattr(model, "inverse_transform"):
        try:
            X_rec = model.inverse_transform(X_reduced)
            recon_mse = float(np.mean((X - X_rec) ** 2))
        except Exception:
            recon_mse = 0.0

    step = max(1, len(X_reduced) // 150)
    points_2d = []
    for i in range(0, len(X_reduced), step):
        points_2d.append(
            {
                "pc1": round(float(X_reduced[i, 0]), 4) if X_reduced.shape[1] >= 1 else 0.0,
                "pc2": round(float(X_reduced[i, 1]), 4) if X_reduced.shape[1] >= 2 else 0.0,
            }
        )

    variance_chart = [
        {
            "component": f"Comp {i + 1}",
            "variance_ratio": ev_list[i],
            "cumulative_variance": round(float(sum(ev_list[: i + 1])), 4),
        }
        for i in range(len(ev_list))
    ]

    metrics = {
        "n_components": int(X_reduced.shape[1]),
        "cumulative_explained_variance": cumulative,
        "reconstruction_mse": round(recon_mse, 6),
    }
    return {
        "metrics": metrics,
        "primary_metric_name": "cumulative_explained_variance",
        "primary_metric_value": metrics["cumulative_explained_variance"],
        "details": {
            "variance_by_component": variance_chart,
            "projection_2d": points_2d[:150],
        },
    }


def evaluate_feature_selection(
    feature_names: List[str], model: Any
) -> Dict[str, Any]:
    scores = getattr(model, "scores_", np.zeros(len(feature_names)))
    pvalues = getattr(model, "pvalues_", np.ones(len(feature_names)))
    selected_idx = set(getattr(model, "selected_indices_", []))

    ranked = []
    for idx, fname in enumerate(feature_names):
        sc = float(scores[idx]) if idx < len(scores) and np.isfinite(scores[idx]) else 0.0
        pv = float(pvalues[idx]) if idx < len(pvalues) and np.isfinite(pvalues[idx]) else 1.0
        ranked.append(
            {
                "feature": fname,
                "score": round(sc, 4),
                "p_value": round(pv, 6),
                "selected": idx in selected_idx,
            }
        )
    ranked.sort(key=lambda r: r["score"], reverse=True)
    selected_features = [r["feature"] for r in ranked if r["selected"]]
    mean_selected_score = (
        float(np.mean([r["score"] for r in ranked if r["selected"]]))
        if selected_features
        else 0.0
    )

    metrics = {
        "k_selected": len(selected_features),
        "total_features": len(feature_names),
        "mean_selected_score": round(mean_selected_score, 4),
    }
    return {
        "metrics": metrics,
        "primary_metric_name": "mean_selected_score",
        "primary_metric_value": metrics["mean_selected_score"],
        "details": {
            "selected_features": selected_features,
            "feature_scores": ranked,
        },
    }


def _extract_feature_importances(model: Any, feature_names: List[str]) -> List[Dict[str, Any]]:
    imp = getattr(model, "feature_importances_", None)
    if imp is None and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    if imp is None:
        return []
    arr = np.asarray(imp, dtype=float).ravel()
    total = float(np.sum(np.abs(arr)))
    if total > 0:
        arr = np.abs(arr) / total
    items = [
        {"feature": feature_names[i], "importance": round(float(arr[i]), 4)}
        for i in range(min(len(feature_names), len(arr)))
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:20]


def _silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2 or len(X) <= len(unique):
        return 0.0
    # Subsample for speed on large datasets
    if len(X) > 400:
        idx = np.linspace(0, len(X) - 1, 400, dtype=int)
        X = X[idx]
        labels = labels[idx]
    dists = cdist(X, X, metric="euclidean")
    s_vals = []
    for i in range(len(X)):
        own = labels == labels[i]
        own_count = int(np.sum(own))
        a = float(np.sum(dists[i, own]) / max(1, own_count - 1)) if own_count > 1 else 0.0
        b = np.inf
        for c in unique:
            if c == labels[i]:
                continue
            mask = labels == c
            if np.any(mask):
                b = min(b, float(np.mean(dists[i, mask])))
        denom = max(a, b)
        s_vals.append((b - a) / denom if denom > 0 and np.isfinite(b) else 0.0)
    return float(np.mean(s_vals)) if s_vals else 0.0


def _davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0
    centroids = np.array([X[labels == c].mean(axis=0) for c in unique])
    scatters = np.array(
        [
            np.mean(np.linalg.norm(X[labels == c] - centroids[idx], axis=1))
            for idx, c in enumerate(unique)
        ]
    )
    c_dists = cdist(centroids, centroids, metric="euclidean")
    db_vals = []
    for i in range(len(unique)):
        ratios = []
        for j in range(len(unique)):
            if i != j and c_dists[i, j] > 1e-12:
                ratios.append((scatters[i] + scatters[j]) / c_dists[i, j])
        db_vals.append(max(ratios) if ratios else 0.0)
    return float(np.mean(db_vals)) if db_vals else 0.0


def _calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    k = len(unique)
    n = len(X)
    if k < 2 or n <= k:
        return 0.0
    overall_mean = X.mean(axis=0)
    bgss = 0.0
    wgss = 0.0
    for c in unique:
        pts = X[labels == c]
        center = pts.mean(axis=0)
        bgss += len(pts) * float(np.sum((center - overall_mean) ** 2))
        wgss += float(np.sum((pts - center) ** 2))
    if wgss <= 1e-12:
        return 0.0
    return float((bgss / (k - 1)) / (wgss / (n - k)))


def _project_2d(X: np.ndarray) -> np.ndarray:
    if X.shape[1] == 0:
        return np.zeros((len(X), 2))
    if X.shape[1] == 1:
        return np.hstack([X, np.zeros((len(X), 1))])
    Xc = X - np.mean(X, axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T


def compute_sample_drift(
    baseline_stats: Dict[str, Dict[str, Any]], input_features: Dict[str, Any]
) -> float:
    """Compute a normalized [0, 1+] drift score for a single incoming prediction sample."""
    if not baseline_stats:
        return 0.0
    z_scores = []
    for col, stats in baseline_stats.items():
        if col not in input_features or input_features[col] is None:
            continue
        if stats.get("kind") == "numeric":
            try:
                val = float(input_features[col])
            except (TypeError, ValueError):
                z_scores.append(1.0)
                continue
            std = max(float(stats.get("std", 1.0)), 1e-6)
            mean = float(stats.get("mean", 0.0))
            z = abs(val - mean) / std
            # Normalize: z <= 1.5 -> low drift, z >= 4 -> high drift
            z_scores.append(min(1.5, z / 4.0))
        else:
            val_str = str(input_features[col])
            cats = stats.get("categories", {})
            if val_str not in cats:
                z_scores.append(0.8)
            else:
                freq = cats[val_str]
                z_scores.append(max(0.0, 0.25 - freq) if freq < 0.1 else 0.0)
    return round(float(np.mean(z_scores)) if z_scores else 0.0, 4)


def compute_population_drift(
    baseline_stats: Dict[str, Dict[str, Any]], recent_inputs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Compute Population Stability Index (PSI) and mean shift across recent prediction logs."""
    if not baseline_stats or not recent_inputs:
        return {
            "overall_drift_score": 0.0,
            "severity": "healthy",
            "sample_count": len(recent_inputs),
            "feature_drift": [],
        }

    feature_drift = []
    scores = []
    for col, stats in baseline_stats.items():
        vals = [rec.get(col) for rec in recent_inputs if col in rec and rec.get(col) is not None]
        if not vals:
            continue
        if stats.get("kind") == "numeric":
            nums = []
            for v in vals:
                try:
                    nums.append(float(v))
                except (TypeError, ValueError):
                    pass
            if not nums:
                continue
            arr = np.array(nums, dtype=float)
            base_mean = float(stats.get("mean", 0.0))
            base_std = max(float(stats.get("std", 1.0)), 1e-6)
            cur_mean = float(np.mean(arr))
            mean_shift_z = abs(cur_mean - base_mean) / base_std

            # PSI across baseline histogram edges
            edges = stats.get("hist_edges")
            base_probs = stats.get("hist_probs")
            psi = 0.0
            if edges and base_probs and len(edges) >= 2:
                cur_counts, _ = np.histogram(arr, bins=np.array(edges, dtype=float))
                # Include out-of-range mass in edge bins
                below = int(np.sum(arr < edges[0]))
                above = int(np.sum(arr > edges[-1]))
                cur_counts[0] += below
                cur_counts[-1] += above
                cur_probs = np.maximum(cur_counts / max(1, len(arr)), 1e-4)
                exp_probs = np.maximum(np.array(base_probs, dtype=float), 1e-4)
                psi = float(np.sum((cur_probs - exp_probs) * np.log(cur_probs / exp_probs)))

            out_of_range = float(
                np.mean((arr < stats.get("min", -1e18)) | (arr > stats.get("max", 1e18)))
            )
            combined = max(psi, min(1.5, mean_shift_z / 4.0))
            scores.append(combined)
            feature_drift.append(
                {
                    "feature": col,
                    "kind": "numeric",
                    "psi": round(psi, 4),
                    "mean_shift_z": round(mean_shift_z, 4),
                    "baseline_mean": round(base_mean, 4),
                    "current_mean": round(cur_mean, 4),
                    "out_of_range_pct": round(out_of_range * 100.0, 2),
                    "drift_score": round(combined, 4),
                    "status": "critical" if combined >= 0.25 else ("warning" if combined >= 0.10 else "healthy"),
                }
            )
        else:
            cats = stats.get("categories", {})
            str_vals = [str(v) for v in vals]
            unseen_rate = sum(1 for v in str_vals if v not in cats) / len(str_vals)
            # Total variation distance on known categories
            tvd = 0.0
            for k, bp in cats.items():
                cp = sum(1 for v in str_vals if v == k) / len(str_vals)
                tvd += abs(cp - bp)
            combined = round(0.5 * tvd + unseen_rate, 4)
            scores.append(combined)
            feature_drift.append(
                {
                    "feature": col,
                    "kind": "categorical",
                    "psi": combined,
                    "unseen_category_pct": round(unseen_rate * 100.0, 2),
                    "drift_score": combined,
                    "status": "critical" if combined >= 0.25 else ("warning" if combined >= 0.10 else "healthy"),
                }
            )

    overall = round(float(np.mean(scores)) if scores else 0.0, 4)
    severity = "critical" if overall >= 0.25 else ("warning" if overall >= 0.10 else "healthy")
    feature_drift.sort(key=lambda x: x["drift_score"], reverse=True)
    return {
        "overall_drift_score": overall,
        "severity": severity,
        "sample_count": len(recent_inputs),
        "feature_drift": feature_drift,
    }
