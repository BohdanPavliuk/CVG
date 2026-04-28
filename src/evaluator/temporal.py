"""Level 1 temporal-fidelity metrics for datetime columns.

Day-of-week (7 buckets) and month (12 buckets) TVD plus context stats,
returned as a long-form (table, column) DataFrame.
"""

from __future__ import annotations

import logging

import pandas as pd

from .marginals import tvd_categorical

logger = logging.getLogger(__name__)


def temporal_distributions(real: pd.Series, syn: pd.Series) -> dict:
    """Day-of-week (7 buckets) and month (12 buckets) TVD plus context stats.

    Both inputs must be datetime-typed pandas Series. Returns a flat dict with
    ``tvd_dow``, ``tvd_month``, sample sizes, and per-side min/max timestamps.
    """
    real_dt = pd.to_datetime(real).dropna()
    syn_dt = pd.to_datetime(syn).dropna()
    tvd_dow = tvd_categorical(
        real_dt.dt.dayofweek.astype(str), syn_dt.dt.dayofweek.astype(str))
    tvd_month = tvd_categorical(
        real_dt.dt.month.astype(str), syn_dt.dt.month.astype(str))
    return {
        "tvd_dow": tvd_dow,
        "tvd_month": tvd_month,
        "n_real": int(len(real_dt)),
        "n_syn": int(len(syn_dt)),
        "min_real": real_dt.min() if len(real_dt) else pd.NaT,
        "max_real": real_dt.max() if len(real_dt) else pd.NaT,
        "min_syn": syn_dt.min() if len(syn_dt) else pd.NaT,
        "max_syn": syn_dt.max() if len(syn_dt) else pd.NaT,
    }


def evaluate_temporal(
    real_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    table_name: str,
    datetime_cols: list[str],
) -> pd.DataFrame:
    """Return a long-form DataFrame with one row per (table, datetime column)."""
    rows: list[dict] = []
    for col in datetime_cols:
        if col not in real_df.columns or col not in syn_df.columns:
            logger.warning(
                "evaluate_temporal: column %r missing on table %s; skipping.",
                col, table_name)
            continue
        stats = temporal_distributions(real_df[col], syn_df[col])
        rows.append({"table": table_name, "column": col, **stats})
    return pd.DataFrame(rows)
