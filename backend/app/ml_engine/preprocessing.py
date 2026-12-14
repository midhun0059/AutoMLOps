"""Portable tabular preprocessor and baseline feature statistics for drift monitoring."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class TabularPreprocessor:
    """Fits and applies missing imputation, outlier clipping, encoding, and scaling."""

    def __init__(
        self,
        missing_strategy: str = "median",
        missing_fill_value: Optional[str] = None,
        categorical_encoding: str = "label_encode",
        scaling: str = "standard",
        clip_outliers: bool = False,
        outlier_iqr_factor: float = 1.5,
    ):
        self.missing_strategy = missing_strategy
        self.missing_fill_value = missing_fill_value
        self.categorical_encoding = categorical_encoding
        self.scaling = scaling
        self.clip_outliers = clip_outliers
        self.outlier_iqr_factor = outlier_iqr_factor

        self.input_columns_: List[str] = []
        self.numeric_columns_: List[str] = []
        self.categorical_columns_: List[str] = []
        self.num_fill_values_: Dict[str, float] = {}
        self.cat_fill_values_: Dict[str, str] = {}
        self.outlier_bounds_: Dict[str, Tuple[float, float]] = {}
        self.cat_mappings_: Dict[str, Dict[str, int]] = {}
        self.one_hot_categories_: Dict[str, List[str]] = {}
        self.output_feature_names_: List[str] = []
        self.scale_center_: Optional[np.ndarray] = None
        self.scale_div_: Optional[np.ndarray] = None
        self.baseline_stats_: Dict[str, Dict[str, Any]] = {}

    def fit_transform_df(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        self.fit(df)
        return self.transform_df(df), list(self.output_feature_names_)

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self.input_columns_ = [str(c) for c in df.columns.tolist()]
        self.numeric_columns_ = [
            str(c) for c in df.select_dtypes(include=[np.number]).columns.tolist()
        ]
        self.categorical_columns_ = [
            c for c in self.input_columns_ if c not in self.numeric_columns_
        ]

        # Compute raw baseline stats before scaling for drift detection on raw inference inputs
        self.baseline_stats_ = compute_baseline_stats(df)

        # Numeric imputation values & outlier bounds
        for col in self.numeric_columns_:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) == 0:
                fill_val = 0.0
            elif self.missing_strategy == "mean":
                fill_val = float(s.mean())
            elif self.missing_strategy == "constant":
                try:
                    fill_val = float(self.missing_fill_value or 0.0)
                except ValueError:
                    fill_val = 0.0
            else:
                fill_val = float(s.median())
            self.num_fill_values_[col] = fill_val

            if self.clip_outliers and len(s) > 3:
                q1 = float(s.quantile(0.25))
                q3 = float(s.quantile(0.75))
                iqr = q3 - q1
                self.outlier_bounds_[col] = (
                    q1 - self.outlier_iqr_factor * iqr,
                    q3 + self.outlier_iqr_factor * iqr,
                )

        # Categorical imputation values & encoder mappings
        for col in self.categorical_columns_:
            s = df[col].dropna().astype(str)
            mode_val = str(s.mode().iloc[0]) if len(s) > 0 else "missing"
            if self.missing_strategy == "constant" and self.missing_fill_value is not None:
                mode_val = str(self.missing_fill_value)
            self.cat_fill_values_[col] = mode_val
            cats = sorted(s.unique().tolist()) if len(s) > 0 else [mode_val]
            self.one_hot_categories_[col] = cats
            self.cat_mappings_[col] = {val: idx for idx, val in enumerate(cats)}

        # Encode once without scaling to fit scaler parameters
        encoded = self._encode_df(df)
        if self.scaling == "standard":
            mean = np.mean(encoded, axis=0)
            std = np.std(encoded, axis=0)
            std[std == 0] = 1.0
            self.scale_center_ = mean
            self.scale_div_ = std
        elif self.scaling == "minmax":
            mins = np.min(encoded, axis=0)
            span = np.max(encoded, axis=0) - mins
            span[span == 0] = 1.0
            self.scale_center_ = mins
            self.scale_div_ = span
        elif self.scaling == "robust":
            med = np.median(encoded, axis=0)
            q75 = np.percentile(encoded, 75, axis=0)
            q25 = np.percentile(encoded, 25, axis=0)
            iqr = q75 - q25
            iqr[iqr == 0] = 1.0
            self.scale_center_ = med
            self.scale_div_ = iqr
        else:
            self.scale_center_ = None
            self.scale_div_ = None

        return self

    def _encode_df(self, df: pd.DataFrame) -> np.ndarray:
        parts: List[np.ndarray] = []
        names: List[str] = []

        for col in self.input_columns_:
            if col in df.columns:
                raw_col = df[col]
            else:
                raw_col = pd.Series([np.nan] * len(df))

            if col in self.numeric_columns_:
                arr = pd.to_numeric(raw_col, errors="coerce").to_numpy(dtype=float)
                fill = self.num_fill_values_.get(col, 0.0)
                arr = np.where(np.isnan(arr) | np.isinf(arr), fill, arr)
                if col in self.outlier_bounds_:
                    lo, hi = self.outlier_bounds_[col]
                    arr = np.clip(arr, lo, hi)
                parts.append(arr.reshape(-1, 1))
                names.append(col)
            else:
                fill = self.cat_fill_values_.get(col, "missing")
                s = raw_col.fillna(fill).astype(str)
                if self.categorical_encoding == "one_hot":
                    cats = self.one_hot_categories_.get(col, [])
                    for cat in cats:
                        col_arr = (s == cat).to_numpy(dtype=float).reshape(-1, 1)
                        parts.append(col_arr)
                        names.append(f"{col}__{cat}")
                elif self.categorical_encoding == "none":
                    # Attempt numeric coercion fallback
                    arr = pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    parts.append(arr.reshape(-1, 1))
                    names.append(col)
                else:
                    mapping = self.cat_mappings_.get(col, {})
                    arr = np.array([float(mapping.get(v, -1)) for v in s], dtype=float)
                    parts.append(arr.reshape(-1, 1))
                    names.append(col)

        self.output_feature_names_ = names
        if not parts:
            return np.zeros((len(df), 0), dtype=float)
        return np.hstack(parts)

    def transform_df(self, df: pd.DataFrame) -> np.ndarray:
        encoded = self._encode_df(df)
        if encoded.shape[1] == 0:
            return encoded
        if self.scale_center_ is not None and self.scale_div_ is not None:
            return (encoded - self.scale_center_) / self.scale_div_
        return encoded

    def transform_records(self, records: List[Dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(records)
        for col in self.input_columns_:
            if col not in df.columns:
                df[col] = np.nan
        df = df[self.input_columns_]
        return self.transform_df(df)


def compute_baseline_stats(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Compute per-feature distribution baselines used for live Data Drift monitoring."""
    stats: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            clean = pd.to_numeric(s, errors="coerce").dropna().astype(float)
            if len(clean) == 0:
                continue
            hist_counts, hist_edges = np.histogram(clean, bins=10)
            total = max(1, int(hist_counts.sum()))
            stats[str(col)] = {
                "kind": "numeric",
                "mean": float(clean.mean()),
                "std": float(clean.std(ddof=1)) if len(clean) > 1 else 1e-6,
                "min": float(clean.min()),
                "max": float(clean.max()),
                "q25": float(clean.quantile(0.25)),
                "median": float(clean.median()),
                "q75": float(clean.quantile(0.75)),
                "hist_probs": [float(c / total) for c in hist_counts],
                "hist_edges": [float(e) for e in hist_edges],
            }
        else:
            vc = s.dropna().astype(str).value_counts(normalize=True).head(25)
            stats[str(col)] = {
                "kind": "categorical",
                "categories": {str(k): float(v) for k, v in vc.items()},
                "unique_count": int(s.nunique(dropna=True)),
            }
    return stats
