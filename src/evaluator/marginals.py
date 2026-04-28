"""Level 1 marginal-fidelity metrics: KS, Wasserstein, TVD."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

logger = logging.getLogger(__name__)


def ks_statistic(real: np.ndarray, syn: np.ndarray) -> float:
    """Two-sample KS statistic (no p-value)."""
    return float(ks_2samp(np.asarray(real), np.asarray(syn)).statistic)


def wasserstein(real: np.ndarray, syn: np.ndarray) -> float:
    """1-Wasserstein distance between real and syn (1D)."""
    return float(wasserstein_distance(np.asarray(real), np.asarray(syn)))


def tvd_integer(real: np.ndarray, syn: np.ndarray,
                clip_percentile: float = 99.0) -> dict:
    """Total variation distance on an integer support.

    The support is clipped at the given percentile of the real data;
    counts above the clip are lumped into a single bucket (clip_at + 1).
    """
    real_i = np.asarray(real).astype(int)
    syn_i = np.asarray(syn).astype(int)
    clip_at = int(np.percentile(real_i, clip_percentile))
    n_clipped_real = int((real_i > clip_at).sum())
    n_clipped_syn = int((syn_i > clip_at).sum())
    if n_clipped_real or n_clipped_syn:
        logger.info("TVD integer clip at %d (real %d / syn %d lumped)",
                    clip_at, n_clipped_real, n_clipped_syn)
    real_c = np.minimum(real_i, clip_at + 1)
    syn_c = np.minimum(syn_i, clip_at + 1)
    support = np.arange(real_c.min(), clip_at + 2)
    p_real = np.array([(real_c == v).mean() for v in support])
    p_syn = np.array([(syn_c == v).mean() for v in support])
    tvd = 0.5 * float(np.abs(p_real - p_syn).sum())
    return {
        "tvd": tvd,
        "clip_at": clip_at,
        "n_clipped_real": n_clipped_real,
        "n_clipped_syn": n_clipped_syn,
    }


def tvd_categorical(real: pd.Series, syn: pd.Series) -> float:
    """TVD between two empirical categorical distributions."""
    r = real.value_counts(normalize=True)
    s = syn.value_counts(normalize=True)
    all_keys = r.index.union(s.index)
    r = r.reindex(all_keys, fill_value=0.0)
    s = s.reindex(all_keys, fill_value=0.0)
    return 0.5 * float(np.abs(r.to_numpy() - s.to_numpy()).sum())


def evaluate_marginals(
    real_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    table_name: str,
    modeled_cols: list[str],
    derived_cols: list[str],
    integer_cols: list[str],
    categorical_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Return a long-form DataFrame with KS/Wasserstein/TVD per column."""
    categorical_cols = categorical_cols or []
    rows: list[dict] = []
    for col in modeled_cols:
        r = real_df[col].to_numpy()
        s = syn_df[col].to_numpy()
        row = {
            "table": table_name, "column": col, "modeled": True,
            "ks": ks_statistic(r, s),
            "wasserstein": wasserstein(r, s),
            "tvd": float("nan"),
        }
        if col in integer_cols:
            row["tvd"] = tvd_integer(r, s)["tvd"]
        rows.append(row)
    for col in derived_cols:
        r = real_df[col].to_numpy()
        s = syn_df[col].to_numpy()
        rows.append({
            "table": table_name, "column": col, "modeled": False,
            "ks": ks_statistic(r, s),
            "wasserstein": wasserstein(r, s),
            "tvd": float("nan"),
        })
    for col in categorical_cols:
        rows.append({
            "table": table_name, "column": col, "modeled": False,
            "ks": float("nan"),
            "wasserstein": float("nan"),
            "tvd": tvd_categorical(real_df[col], syn_df[col]),
        })
    return pd.DataFrame(rows)
