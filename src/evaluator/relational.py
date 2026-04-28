"""Level 3 relational-fidelity metrics: cardinality + cross-table aggregate consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def child_rows_per_parent(child: pd.DataFrame,
                          foreign_key_col: str) -> pd.Series:
    """Count child rows per parent (by foreign-key column)."""
    return child.groupby(foreign_key_col).size()


def cardinality_stats(real_card: pd.Series, syn_card: pd.Series) -> dict:
    """KS + mean/median for two cardinality series."""
    ks = float(ks_2samp(real_card.to_numpy(), syn_card.to_numpy()).statistic)
    return {
        "cardinality_ks": ks,
        "cardinality_mean_real": float(real_card.mean()),
        "cardinality_mean_syn": float(syn_card.mean()),
        "cardinality_median_real": float(real_card.median()),
        "cardinality_median_syn": float(syn_card.median()),
    }


def aggregate_inconsistency(
    parent: pd.DataFrame,
    child: pd.DataFrame,
    col: str,
    customer_id_col: str,
) -> dict:
    """|parent[col] - sum(child[col])| / |parent[col]| statistics.

    ``customer_id_col`` names both the parent primary key and the child
    foreign key (metadata guarantees they match).
    """
    c = parent.set_index(customer_id_col)[col].astype(float)
    a = child.groupby(customer_id_col)[col].sum().astype(float)
    all_ids = c.index.union(a.index)
    c = c.reindex(all_ids).fillna(0.0)
    a = a.reindex(all_ids).fillna(0.0)
    delta = (c - a).abs()
    denom = c.abs().replace(0.0, np.nan)
    rel = (delta / denom).dropna()
    if len(rel) == 0:
        return {"mean_abs_rel_error": float("nan"),
                "median_abs_rel_error": float("nan"),
                "frac_over_10pct": float("nan")}
    return {
        "mean_abs_rel_error": float(rel.mean()),
        "median_abs_rel_error": float(rel.median()),
        "frac_over_10pct": float((rel > 0.1).mean()),
    }
