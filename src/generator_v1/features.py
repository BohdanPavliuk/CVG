"""Feature extraction and log1p-then-standardize scaler for parent clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def build_parent_features(parent_df: pd.DataFrame,
                          primary_key: str,
                          feature_cols: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Return a DataFrame with ``primary_key`` + ``feature_cols``; raise if any missing."""
    required = [primary_key, *feature_cols]
    missing = [c for c in required if c not in parent_df.columns]
    if missing:
        raise ValueError(f"parent_df is missing required columns: {missing}")
    return parent_df[required].copy()


def fit_scaler(X: np.ndarray) -> tuple[Pipeline, np.ndarray]:
    """Fit log1p -> StandardScaler pipeline; return pipeline and transformed X."""
    pipeline = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, validate=True)),
        ("scale", StandardScaler()),
    ])
    X_scaled = pipeline.fit_transform(X)
    return pipeline, X_scaled


def apply_scaler(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Transform X with the fitted pipeline."""
    return pipeline.transform(X)
