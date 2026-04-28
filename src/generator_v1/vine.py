"""Vine-copula fit/sample with first-class support for categorical and datetime columns.

Every modelled column flows through the vine: categoricals are dequantized
to floats, datetimes are converted to float days from a per-table origin,
and the inverse path returns a DataFrame in the user-facing output schema.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import pyvinecopulib as pv

from .pit import empirical_pit, inverse_empirical_pit

logger = logging.getLogger(__name__)


_FAMILY_MAP: dict[str, "pv.BicopFamily"] = {
    "gaussian": pv.BicopFamily.gaussian,
    "bb1": pv.BicopFamily.bb1,
}


def resolve_families(names: list[str] | tuple[str, ...]) -> list["pv.BicopFamily"]:
    """Map family name strings to ``pv.BicopFamily`` members."""
    out: list[pv.BicopFamily] = []
    unknown: list[str] = []
    for n in names:
        key = str(n).lower()
        if key not in _FAMILY_MAP:
            unknown.append(n)
            continue
        out.append(_FAMILY_MAP[key])
    if unknown:
        raise ValueError(
            f"vine.families: unknown family names {unknown}; "
            f"supported: {sorted(_FAMILY_MAP)}."
        )
    return out


def _classify_columns(
    feature_names: list[str],
    discrete_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> dict[str, str]:
    """Compute per-column kind: continuous | integer | categorical | datetime."""
    cat = set(categorical_cols)
    dt = set(datetime_cols)
    integer = set(discrete_cols) - cat
    kind: dict[str, str] = {}
    for name in feature_names:
        if name in cat:
            kind[name] = "categorical"
        elif name in dt:
            kind[name] = "datetime"
        elif name in integer:
            kind[name] = "integer"
        else:
            kind[name] = "continuous"
    return kind


def _build_categorical_maps(
    series: pd.Series,
) -> tuple[dict[Any, int], dict[int, Any]]:
    """Map categories to integer indices by frequency rank (ties: ascending label)."""
    counts = series.value_counts()
    sorted_labels = sorted(counts.index, key=lambda lbl: (-int(counts[lbl]), str(lbl)))
    label_to_index = {lbl: i for i, lbl in enumerate(sorted_labels)}
    index_to_label = {i: lbl for i, lbl in enumerate(sorted_labels)}
    return label_to_index, index_to_label


def fit_vine(
    df: pd.DataFrame,
    feature_names: list[str],
    log_cols: list[str],
    discrete_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
    datetime_origin: pd.Timestamp | None,
    datetime_output_names: dict[str, str] | None,
    families: list[str] | tuple[str, ...],
    selection_criterion: str = "mbicv",
    random_state: int = 42,
) -> dict:
    """Encode categorical/datetime/log columns, PIT, and fit a vine copula."""
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"fit_vine: feature columns missing from df: {missing}")
    cat_set = set(categorical_cols)
    dt_set = set(datetime_cols)
    if dt_set and datetime_origin is None:
        raise ValueError("fit_vine: datetime_origin is required when datetime_cols is non-empty.")
    datetime_output_names = dict(datetime_output_names or {})

    n = len(df)
    d = len(feature_names)
    X_work = np.empty((n, d), dtype=float)
    rng = np.random.default_rng(int(random_state))

    label_to_index: dict[str, dict[Any, int]] = {}
    index_to_label: dict[str, dict[int, Any]] = {}

    for i, name in enumerate(feature_names):
        col = df[name]
        if name in cat_set:
            l2i, i2l = _build_categorical_maps(col)
            label_to_index[name] = l2i
            index_to_label[name] = i2l
            idx = col.map(l2i)
            if idx.isna().any():
                bad = sorted(set(col[idx.isna()].astype(str).tolist()))
                raise ValueError(
                    f"fit_vine: categorical column {name!r} contains values "
                    f"absent from training labels: {bad[:5]}{'...' if len(bad) > 5 else ''}"
                )
            X_work[:, i] = idx.to_numpy(dtype=float) + rng.uniform(0.0, 1.0, size=n)
        elif name in dt_set:
            t = pd.to_datetime(col)
            X_work[:, i] = (t - datetime_origin).dt.total_seconds().to_numpy() / 86400.0
        else:
            X_work[:, i] = col.to_numpy(dtype=float)

    log_set = set(log_cols)
    for i, name in enumerate(feature_names):
        if name in log_set:
            X_work[:, i] = np.log1p(X_work[:, i])

    u = np.empty_like(X_work)
    x_sorted: dict[str, np.ndarray] = {}
    pit_methods: dict[str, str] = {}
    for i, name in enumerate(feature_names):
        u_col, xs_col = empirical_pit(X_work[:, i])
        u[:, i] = u_col
        x_sorted[name] = xs_col
        if name in cat_set or name in dt_set:
            pit_methods[name] = "linear"
        elif name in discrete_cols:
            pit_methods[name] = "nearest"
        else:
            pit_methods[name] = "linear"

    controls = pv.FitControlsVinecop(
        family_set=resolve_families(families),
        selection_criterion=selection_criterion,
        num_threads=1,
    )
    vine = pv.Vinecop(d=d)
    vine.select(data=u, controls=controls)
    summary = str(vine)
    logger.info("Fitted vine: d=%d n=%d features=%s", d, n, feature_names)

    column_kind = _classify_columns(
        feature_names=feature_names,
        discrete_cols=list(discrete_cols),
        categorical_cols=list(categorical_cols),
        datetime_cols=list(datetime_cols),
    )

    return {
        "vine": vine,
        "u_data": u,
        "x_sorted": x_sorted,
        "feature_names": list(feature_names),
        "pit_methods": pit_methods,
        "log_cols": list(log_cols),
        "discrete_cols": list(discrete_cols),
        "categorical_cols": list(categorical_cols),
        "datetime_cols": list(datetime_cols),
        "datetime_output_names": datetime_output_names,
        "datetime_origin_iso": (
            pd.Timestamp(datetime_origin).isoformat()
            if datetime_origin is not None else None
        ),
        "category_index_to_label": index_to_label,
        "column_kind": column_kind,
        "summary": summary,
    }


def sample_to_output_frame(
    bundle: dict,
    n: int,
    base_seed: int,
) -> pd.DataFrame:
    """Simulate ``n`` rows and decode to a DataFrame in the output schema.

    Categorical columns are decoded to label values; datetime columns are
    converted back to ``pd.Timestamp`` and renamed to their declared output
    names. Continuous and plain integer columns retain their modelled names.
    """
    feature_names = list(bundle["feature_names"])
    d = len(feature_names)
    seeds = [int(base_seed) + i for i in range(max(d, 1))]
    u = np.asarray(bundle["vine"].simulate(n=int(n), seeds=seeds), dtype=float)

    log_cols = set(bundle["log_cols"])
    column_kind: dict[str, str] = bundle["column_kind"]
    cat_to_label: dict[str, dict[int, Any]] = bundle.get("category_index_to_label", {})
    dt_output_names: dict[str, str] = dict(bundle.get("datetime_output_names", {}))
    origin_iso = bundle.get("datetime_origin_iso")
    datetime_origin = pd.Timestamp(origin_iso) if origin_iso else None

    out: dict[str, Any] = {}
    for i, name in enumerate(feature_names):
        raw = inverse_empirical_pit(
            u[:, i], bundle["x_sorted"][name], method=bundle["pit_methods"][name],
        )
        if name in log_cols:
            raw = np.expm1(raw)
        kind = column_kind[name]
        if kind == "categorical":
            mapping = cat_to_label[name]
            n_labels = len(mapping)
            idx = np.floor(raw).astype(int)
            out_of_range = (idx < 0) | (idx >= n_labels)
            idx = np.where(out_of_range, 0, idx)
            decoded = np.array([mapping[int(j)] for j in idx], dtype=object)
            out[name] = decoded
        elif kind == "datetime":
            if datetime_origin is None:
                raise RuntimeError(
                    f"sample_to_output_frame: datetime column {name!r} "
                    f"has no datetime_origin_iso in bundle."
                )
            days = np.maximum(raw, 0.0)
            decoded_ts = datetime_origin + pd.to_timedelta(days, unit="D")
            output_name = dt_output_names.get(name, name)
            out[output_name] = decoded_ts
        elif kind == "integer":
            out[name] = np.round(raw).astype(float)
        else:
            out[name] = raw

    return pd.DataFrame(out)
