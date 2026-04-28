"""Level 2 bivariate-fidelity metrics: correlation matrix + tail dependence."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def spearman_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Spearman correlation matrix on the given columns."""
    return df[cols].corr(method="spearman")


def corr_diff_stats(real_corr: pd.DataFrame, syn_corr: pd.DataFrame) -> dict:
    """Upper-triangle Frobenius norm + max-abs-diff stats between two corr matrices."""
    cols = list(real_corr.columns)
    r = real_corr.to_numpy()
    s = syn_corr.to_numpy()
    diff = r - s
    triu_mask = np.triu(np.ones_like(diff, dtype=bool), k=1)
    upper = diff[triu_mask]
    frob = float(np.sqrt((upper ** 2).sum()))
    max_idx = np.argmax(np.abs(upper))
    pairs = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
    return {
        "frobenius_upper": frob,
        "max_abs_diff": float(np.abs(upper).max()),
        "max_pair": pairs[max_idx],
    }


def corr_long_form(real_corr: pd.DataFrame, syn_corr: pd.DataFrame,
                   table_name: str) -> pd.DataFrame:
    """Flatten upper triangle of two corr matrices into a long-form DF."""
    cols = list(real_corr.columns)
    rows: list[dict] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            rho_r = float(real_corr.iat[i, j])
            rho_s = float(syn_corr.iat[i, j])
            rows.append({
                "table": table_name, "col_a": a, "col_b": b,
                "rho_real": rho_r, "rho_syn": rho_s,
                "abs_diff": abs(rho_r - rho_s),
            })
    return pd.DataFrame(rows)


def _ranks(x: np.ndarray) -> np.ndarray:
    n = len(x)
    return pd.Series(x).rank(method="average").to_numpy() / (n + 1)


def tail_dependence(x: np.ndarray, y: np.ndarray, q: float,
                    side: str) -> tuple[float, int, int]:
    """Non-parametric tail-dependence coefficient at quantile q.

    Returns (lambda_hat, n_marg_exceedances, n_joint_exceedances).
    side ∈ {"upper","lower"}; upper uses q (e.g. 0.95), lower uses q (e.g. 0.05).
    """
    u = _ranks(np.asarray(x, dtype=float))
    v = _ranks(np.asarray(y, dtype=float))
    if side == "upper":
        marg = u > q
        joint = marg & (v > q)
    elif side == "lower":
        marg = u < q
        joint = marg & (v < q)
    else:
        raise ValueError(f"side must be 'upper' or 'lower', got {side!r}")
    m = int(marg.sum())
    j = int(joint.sum())
    lam = float(j) / m if m > 0 else float("nan")
    return lam, m, j


def tail_dependence_pairs(
    real_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    table_name: str,
    pairs: list[tuple[str, str]],
    q_lower: float = 0.05,
    q_upper: float = 0.95,
    min_joint_warn: int = 50,
) -> pd.DataFrame:
    """Lower/upper tail dependence for each pair, real and synthetic side-by-side."""
    rows: list[dict] = []
    for a, b in pairs:
        rl = real_df[a].to_numpy(); sl = syn_df[a].to_numpy()
        rr = real_df[b].to_numpy(); sr = syn_df[b].to_numpy()
        lam_lo_real, _, j_lo_real = tail_dependence(rl, rr, q_lower, "lower")
        lam_lo_syn, _, j_lo_syn = tail_dependence(sl, sr, q_lower, "lower")
        lam_up_real, _, j_up_real = tail_dependence(rl, rr, q_upper, "upper")
        lam_up_syn, _, j_up_syn = tail_dependence(sl, sr, q_upper, "upper")
        min_j = min(j_lo_real, j_lo_syn, j_up_real, j_up_syn)
        if min_j < min_joint_warn:
            logger.warning("%s %s-%s: tail estimate with only %d joint exceedances",
                           table_name, a, b, min_j)
        rows.append({
            "table": table_name, "col_a": a, "col_b": b,
            "lambda_lower_real": lam_lo_real, "lambda_lower_syn": lam_lo_syn,
            "ratio_lower": (lam_lo_syn / lam_lo_real) if lam_lo_real > 0 else float("nan"),
            "lambda_upper_real": lam_up_real, "lambda_upper_syn": lam_up_syn,
            "ratio_upper": (lam_up_syn / lam_up_real) if lam_up_real > 0 else float("nan"),
            "n_joint_lower_real": j_lo_real, "n_joint_lower_syn": j_lo_syn,
            "n_joint_upper_real": j_up_real, "n_joint_upper_syn": j_up_syn,
        })
    return pd.DataFrame(rows)
