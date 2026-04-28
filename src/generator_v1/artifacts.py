"""Serialization helpers for the K-means bundle, vine bundles, and manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pyvinecopulib as pv
import yaml
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline


def save_kmeans_bundle(pipeline: Pipeline,
                       kmeans: KMeans,
                       feature_names: list[str],
                       path: Path) -> None:
    """Persist the scaler pipeline + fitted KMeans + feature names to one joblib file."""
    bundle = {
        "scaler_pipeline": pipeline,
        "kmeans": kmeans,
        "feature_names": list(feature_names),
    }
    joblib.dump(bundle, path)


def load_kmeans_bundle(path: Path) -> dict:
    """Load a bundle previously written by save_kmeans_bundle."""
    return joblib.load(path)


def _serialize_index_to_label(mapping: dict) -> dict[str, dict[str, Any]]:
    return {
        col: {str(int(idx)): label for idx, label in inner.items()}
        for col, inner in mapping.items()
    }


def _deserialize_index_to_label(payload: dict) -> dict[str, dict[int, Any]]:
    return {
        col: {int(idx): label for idx, label in inner.items()}
        for col, inner in payload.items()
    }


def save_vine_bundle(vine_dict: dict, path: Path) -> None:
    """Serialize a vine bundle (vine + PIT state + decoding metadata) as JSON."""
    feature_names = list(vine_dict["feature_names"])
    payload = {
        "vine_json": json.loads(vine_dict["vine"].to_json()),
        "feature_names": feature_names,
        "log_cols": list(vine_dict["log_cols"]),
        "discrete_cols": list(vine_dict.get("discrete_cols", [])),
        "categorical_cols": list(vine_dict.get("categorical_cols", [])),
        "datetime_cols": list(vine_dict.get("datetime_cols", [])),
        "datetime_output_names": dict(vine_dict.get("datetime_output_names", {})),
        "datetime_origin_iso": vine_dict.get("datetime_origin_iso"),
        "category_index_to_label": _serialize_index_to_label(
            vine_dict.get("category_index_to_label", {})
        ),
        "column_kind": dict(vine_dict["column_kind"]),
        "pit_methods": {name: vine_dict["pit_methods"][name] for name in feature_names},
        "x_sorted": {name: np.asarray(vine_dict["x_sorted"][name]).tolist()
                     for name in feature_names},
        "summary": vine_dict["summary"],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_vine_bundle(path: Path) -> dict:
    """Reconstruct a vine bundle from disk."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    feature_names = list(payload["feature_names"])
    vine = pv.Vinecop.from_json(json.dumps(payload["vine_json"]))
    x_sorted = {name: np.asarray(payload["x_sorted"][name], dtype=float)
                for name in feature_names}
    return {
        "vine": vine,
        "x_sorted": x_sorted,
        "feature_names": feature_names,
        "pit_methods": {name: payload["pit_methods"][name] for name in feature_names},
        "log_cols": list(payload["log_cols"]),
        "discrete_cols": list(payload.get("discrete_cols", [])),
        "categorical_cols": list(payload.get("categorical_cols", [])),
        "datetime_cols": list(payload.get("datetime_cols", [])),
        "datetime_output_names": dict(payload.get("datetime_output_names", {})),
        "datetime_origin_iso": payload.get("datetime_origin_iso"),
        "category_index_to_label": _deserialize_index_to_label(
            payload.get("category_index_to_label", {})
        ),
        "column_kind": dict(payload["column_kind"]),
        "summary": payload["summary"],
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Dump the manifest dict to YAML (insertion order preserved)."""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, default_flow_style=False)


def read_manifest(path: Path) -> dict[str, Any]:
    """Load a YAML manifest."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
