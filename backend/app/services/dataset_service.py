"""Modules 4, 5, 6: Dataset upload, sample datasets, exploration, and preprocessing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.ml_engine.preprocessing import TabularPreprocessor
from app.models.db_models import Dataset, Project
from app.models.schemas import DatasetPreprocessRequest, DatasetResponse


def resolve_dataset_path(relative_or_abs: str) -> Path:
    """Resolve stored dataset path safely inside DATASETS_DIR."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p.resolve()
    return (settings.DATASETS_DIR / p).resolve()


def load_dataframe(dataset: Dataset) -> pd.DataFrame:
    """Load a Dataset ORM record into a pandas DataFrame."""
    path = resolve_dataset_path(dataset.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset file missing on storage")
    fmt = dataset.file_format.lower()
    if fmt == "csv":
        return pd.read_csv(path)
    if fmt == "tsv":
        return pd.read_csv(path, sep="\t")
    if fmt == "json":
        return pd.read_json(path)
    raise HTTPException(status_code=400, detail=f"Unsupported dataset format: {fmt}")


def _dataframe_metadata(df: pd.DataFrame) -> Tuple[List[str], Dict[str, str], int]:
    cols = [str(c) for c in df.columns.tolist()]
    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing = int(df.isna().sum().sum())
    return cols, dtypes, missing


def serialize_dataset(ds: Dataset) -> DatasetResponse:
    return DatasetResponse(
        id=ds.id,
        owner_id=ds.owner_id,
        project_id=ds.project_id,
        name=ds.name,
        original_filename=ds.original_filename,
        file_format=ds.file_format,
        file_size_bytes=ds.file_size_bytes,
        row_count=ds.row_count,
        column_count=ds.column_count,
        columns=json.loads(ds.columns_json or "[]"),
        dtypes=json.loads(ds.dtypes_json or "{}"),
        missing_values_count=ds.missing_values_count,
        is_preprocessed=ds.is_preprocessed,
        parent_dataset_id=ds.parent_dataset_id,
        preprocessing_config=json.loads(ds.preprocessing_config_json)
        if ds.preprocessing_config_json
        else None,
        created_at=ds.created_at,
    )


async def save_uploaded_dataset(
    db: Session,
    owner_id: int,
    project: Project,
    file: UploadFile,
    name: Optional[str] = None,
) -> Dataset:
    """Validate, persist, and inspect an uploaded CSV/TSV/JSON dataset."""
    filename = file.filename or "dataset.csv"
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in {"csv", "tsv", "json"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Please upload CSV, TSV, or JSON.",
        )

    content = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds maximum size of {settings.MAX_UPLOAD_MB} MB",
        )

    rel_dir = Path(f"user_{owner_id}") / f"project_{project.id}"
    abs_dir = settings.DATASETS_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex}_{Path(filename).name}"
    rel_path = (rel_dir / stored_name).as_posix()
    abs_path = settings.DATASETS_DIR / rel_path
    abs_path.write_bytes(content)

    try:
        if ext == "csv":
            df = pd.read_csv(abs_path)
        elif ext == "tsv":
            df = pd.read_csv(abs_path, sep="\t")
        else:
            df = pd.read_json(abs_path)
    except Exception as exc:
        abs_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400, detail=f"Failed to parse dataset file: {exc}"
        ) from exc

    if df.empty or len(df.columns) == 0:
        abs_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Dataset contains no rows or columns")

    cols, dtypes, missing = _dataframe_metadata(df)
    checksum = hashlib.sha256(content).hexdigest()
    dataset = Dataset(
        owner_id=owner_id,
        project_id=project.id,
        name=(name or Path(filename).stem).strip(),
        original_filename=filename,
        file_path=rel_path,
        file_format=ext,
        file_size_bytes=len(content),
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns_json=json.dumps(cols),
        dtypes_json=json.dumps(dtypes),
        missing_values_count=missing,
        is_preprocessed=False,
        checksum=checksum,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def create_sample_dataset(
    db: Session,
    owner_id: int,
    project: Project,
    sample_type: str,
    name: Optional[str] = None,
) -> Dataset:
    """Generate a realistic sample dataset for classification, regression, or clustering."""
    rng = np.random.default_rng(42)
    stype = sample_type.lower().strip()

    if stype == "classification":
        n = 180
        # 3-class customer churn / iris-style multi-feature dataset with a categorical feature
        c0 = rng.normal([5.0, 3.4, 1.5, 0.25], [0.35, 0.35, 0.20, 0.10], size=(60, 4))
        c1 = rng.normal([5.9, 2.8, 4.3, 1.35], [0.45, 0.32, 0.45, 0.20], size=(60, 4))
        c2 = rng.normal([6.6, 3.0, 5.5, 2.05], [0.50, 0.32, 0.50, 0.25], size=(60, 4))
        X = np.vstack([c0, c1, c2])
        labels = np.array(["class_alpha"] * 60 + ["class_beta"] * 60 + ["class_gamma"] * 60)
        idx = rng.permutation(n)
        df = pd.DataFrame(
            X[idx],
            columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
        ).round(3)
        df["region"] = rng.choice(["north", "south", "west"], size=n)
        df["species"] = labels[idx]
        default_name = "Sample Botanical Classification"
    elif stype == "regression":
        n = 200
        area = rng.uniform(600, 3800, size=n)
        bedrooms = rng.integers(1, 6, size=n)
        age = rng.uniform(0, 45, size=n)
        dist = rng.uniform(0.5, 25.0, size=n)
        neighborhood = rng.choice(["urban", "suburban", "rural"], size=n)
        nb_bonus = np.where(neighborhood == "urban", 45000, np.where(neighborhood == "suburban", 20000, 0))
        price = 55000 + area * 145 + bedrooms * 18000 - age * 1100 - dist * 2200 + nb_bonus + rng.normal(0, 14000, size=n)
        df = pd.DataFrame(
            {
                "area_sqft": np.round(area, 1),
                "bedrooms": bedrooms,
                "house_age": np.round(age, 1),
                "distance_km": np.round(dist, 2),
                "neighborhood": neighborhood,
                "price_usd": np.round(price, 2),
            }
        )
        default_name = "Sample Housing Regression"
    elif stype == "clustering":
        n_per = 55
        g1 = rng.normal([25, 220, 4.5], [4.0, 25.0, 0.7], size=(n_per, 3))
        g2 = rng.normal([45, 780, 8.2], [5.0, 40.0, 0.8], size=(n_per, 3))
        g3 = rng.normal([64, 430, 2.3], [4.5, 35.0, 0.6], size=(n_per, 3))
        X = np.vstack([g1, g2, g3])
        df = pd.DataFrame(
            np.round(X, 2),
            columns=["customer_age", "monthly_spend", "visit_frequency"],
        )
        df["tenure_months"] = rng.integers(3, 60, size=len(df))
        default_name = "Sample Customer Segmentation"
    else:
        raise HTTPException(
            status_code=400,
            detail="sample_type must be one of: classification, regression, clustering",
        )

    rel_dir = Path(f"user_{owner_id}") / f"project_{project.id}"
    abs_dir = settings.DATASETS_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)
    filename = f"sample_{stype}.csv"
    rel_path = (rel_dir / f"{uuid4().hex}_{filename}").as_posix()
    abs_path = settings.DATASETS_DIR / rel_path
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    abs_path.write_bytes(csv_bytes)

    cols, dtypes, missing = _dataframe_metadata(df)
    dataset = Dataset(
        owner_id=owner_id,
        project_id=project.id,
        name=(name or default_name).strip(),
        original_filename=filename,
        file_path=rel_path,
        file_format="csv",
        file_size_bytes=len(csv_bytes),
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns_json=json.dumps(cols),
        dtypes_json=json.dumps(dtypes),
        missing_values_count=missing,
        is_preprocessed=False,
        checksum=hashlib.sha256(csv_bytes).hexdigest(),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def preview_dataset(dataset: Dataset, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    df = load_dataframe(dataset)
    slice_df = df.iloc[offset : offset + limit]
    # Replace NaN/Inf safely for JSON serialization
    records = json.loads(slice_df.to_json(orient="records"))
    return {
        "dataset_id": dataset.id,
        "columns": [str(c) for c in df.columns.tolist()],
        "total_rows": int(len(df)),
        "offset": offset,
        "limit": limit,
        "rows": records,
    }


def explore_dataset(dataset: Dataset, target_column: Optional[str] = None) -> Dict[str, Any]:
    """Module 5: Comprehensive Data Exploration analytics."""
    df = load_dataframe(dataset)
    total_rows = int(len(df))
    duplicate_rows = int(df.duplicated().sum())
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    column_profiles = []
    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        unique_count = int(s.nunique(dropna=True))
        profile: Dict[str, Any] = {
            "column": str(col),
            "dtype": str(s.dtype),
            "kind": "numeric" if col in numeric_cols else "categorical",
            "non_null_count": total_rows - null_count,
            "null_count": null_count,
            "null_pct": round((null_count / total_rows * 100.0) if total_rows else 0.0, 2),
            "unique_count": unique_count,
        }
        if col in numeric_cols and s.dropna().shape[0] > 0:
            clean = s.dropna().astype(float)
            q1 = float(clean.quantile(0.25))
            q3 = float(clean.quantile(0.75))
            iqr = q3 - q1
            outliers = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
            hist_counts, hist_edges = np.histogram(clean, bins=min(10, max(3, unique_count)))
            profile.update(
                {
                    "mean": round(float(clean.mean()), 4),
                    "std": round(float(clean.std(ddof=1)) if len(clean) > 1 else 0.0, 4),
                    "min": round(float(clean.min()), 4),
                    "p25": round(q1, 4),
                    "median": round(float(clean.median()), 4),
                    "p75": round(q3, 4),
                    "max": round(float(clean.max()), 4),
                    "outliers_iqr": outliers,
                    "histogram": [
                        {
                            "bin": f"{round(float(hist_edges[i]), 2)}–{round(float(hist_edges[i + 1]), 2)}",
                            "count": int(hist_counts[i]),
                        }
                        for i in range(len(hist_counts))
                    ],
                }
            )
        else:
            vc = s.astype(str).value_counts().head(10)
            profile["top_values"] = [
                {"value": str(k), "count": int(v)} for k, v in vc.items()
            ]
        column_profiles.append(profile)

    # Correlation matrix for numeric columns (capped to 15 columns for readability)
    corr_cols = numeric_cols[:15]
    correlation_matrix: Dict[str, Dict[str, float]] = {}
    if len(corr_cols) >= 2:
        corr_df = df[corr_cols].corr().fillna(0.0)
        for c1 in corr_cols:
            correlation_matrix[str(c1)] = {
                str(c2): round(float(corr_df.loc[c1, c2]), 4) for c2 in corr_cols
            }

    missing_summary = [
        {
            "column": p["column"],
            "null_count": p["null_count"],
            "null_pct": p["null_pct"],
        }
        for p in column_profiles
        if p["null_count"] > 0
    ]

    target_distribution = None
    if target_column and target_column in df.columns:
        ts = df[target_column].dropna()
        if target_column in numeric_cols and ts.nunique() > 15:
            counts, edges = np.histogram(ts.astype(float), bins=10)
            target_distribution = [
                {"label": f"{round(float(edges[i]), 2)}–{round(float(edges[i+1]), 2)}", "count": int(counts[i])}
                for i in range(len(counts))
            ]
        else:
            vc = ts.astype(str).value_counts().head(20)
            target_distribution = [
                {"label": str(k), "count": int(v)} for k, v in vc.items()
            ]

    summary = {
        "dataset_id": dataset.id,
        "name": dataset.name,
        "row_count": total_rows,
        "column_count": int(len(df.columns)),
        "numeric_columns": [str(c) for c in numeric_cols],
        "categorical_columns": [str(c) for c in categorical_cols],
        "duplicate_rows": duplicate_rows,
        "total_missing_values": int(df.isna().sum().sum()),
        "column_profiles": column_profiles,
        "missing_summary": missing_summary,
        "correlation_matrix": correlation_matrix,
        "target_distribution": target_distribution,
    }
    return summary


def preprocess_and_save_dataset(
    db: Session,
    owner_id: int,
    dataset: Dataset,
    req: DatasetPreprocessRequest,
) -> Dataset:
    """Module 6: Apply configurable preprocessing and save a new preprocessed Dataset."""
    df = load_dataframe(dataset)
    work_df = df.copy()

    if req.drop_columns:
        to_drop = [c for c in req.drop_columns if c in work_df.columns and c != req.target_column]
        work_df = work_df.drop(columns=to_drop)

    if req.remove_duplicates:
        work_df = work_df.drop_duplicates().reset_index(drop=True)

    target_series = None
    feature_df = work_df
    if req.target_column and req.target_column in work_df.columns:
        if req.missing_strategy == "drop_rows":
            work_df = work_df.dropna().reset_index(drop=True)
        else:
            work_df = work_df.dropna(subset=[req.target_column]).reset_index(drop=True)
        target_series = work_df[req.target_column].copy()
        feature_df = work_df.drop(columns=[req.target_column])
    elif req.missing_strategy == "drop_rows":
        feature_df = feature_df.dropna().reset_index(drop=True)

    if feature_df.empty:
        raise HTTPException(
            status_code=400,
            detail="No rows remaining after preprocessing filters",
        )

    preprocessor = TabularPreprocessor(
        missing_strategy=req.missing_strategy,
        missing_fill_value=req.missing_fill_value,
        categorical_encoding=req.categorical_encoding,
        scaling=req.scaling,
        clip_outliers=req.clip_outliers,
        outlier_iqr_factor=req.outlier_iqr_factor,
    )
    transformed_X, feature_names = preprocessor.fit_transform_df(feature_df)
    out_df = pd.DataFrame(transformed_X, columns=feature_names)
    if target_series is not None:
        out_df[req.target_column] = target_series.values

    rel_dir = Path(f"user_{owner_id}") / f"project_{dataset.project_id}"
    abs_dir = settings.DATASETS_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)
    new_name = (req.name or f"{dataset.name} (Preprocessed)").strip()
    rel_path = (rel_dir / f"{uuid4().hex}_preprocessed.csv").as_posix()
    abs_path = settings.DATASETS_DIR / rel_path
    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    abs_path.write_bytes(csv_bytes)

    cols, dtypes, missing = _dataframe_metadata(out_df)
    new_ds = Dataset(
        owner_id=owner_id,
        project_id=dataset.project_id,
        name=new_name,
        original_filename=f"{dataset.name}_preprocessed.csv",
        file_path=rel_path,
        file_format="csv",
        file_size_bytes=len(csv_bytes),
        row_count=int(len(out_df)),
        column_count=int(len(out_df.columns)),
        columns_json=json.dumps(cols),
        dtypes_json=json.dumps(dtypes),
        missing_values_count=missing,
        is_preprocessed=True,
        parent_dataset_id=dataset.id,
        preprocessing_config_json=json.dumps(req.dict()),
        checksum=hashlib.sha256(csv_bytes).hexdigest(),
    )
    db.add(new_ds)
    db.commit()
    db.refresh(new_ds)
    return new_ds
