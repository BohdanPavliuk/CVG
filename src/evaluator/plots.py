"""PNG figures for the evaluation report (matplotlib only)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)


def plot_marginals(
    tables: list[tuple[str, pd.DataFrame, pd.DataFrame, list[str]]],
    ks_by_col: dict[tuple[str, str], float],
    heavy_tail_log_y: Iterable[str],
    path: Path,
    dataset_name: str | None = None,
    method_name: str | None = None,
) -> None:
    """Grid of histogram overlays of modeled columns, one row per table.

    ``tables`` is a list of ``(table_name, real_df, syn_df, cols)`` tuples.
    """
    if not tables:
        raise ValueError("plot_marginals: tables must be non-empty")
    heavy_tail = set(heavy_tail_log_y or ())
    n_rows = len(tables)
    n_cols = max(len(cols) for _, _, _, cols in tables) or 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 4 * n_rows),
                             squeeze=False)
    for i, (name, real_df, syn_df, cols) in enumerate(tables):
        for j in range(n_cols):
            ax = axes[i, j]
            if j < len(cols):
                col = cols[j]
                _overlay_hist(ax, real_df[col], syn_df[col], col, name,
                              ks_by_col.get((name, col)),
                              heavy_tail=col in heavy_tail)
            else:
                ax.axis("off")
    level_title = "Level 1 — Marginal overlays (real vs synthetic)"
    if dataset_name and method_name:
        fig.suptitle(f"{dataset_name} — {method_name}\n{level_title}",
                     fontsize=11, color="#444", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
    else:
        fig.suptitle(level_title, fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _overlay_hist(ax, real, syn, col, table, ks, *, heavy_tail: bool = False) -> None:
    real_a = np.asarray(real, dtype=float)
    syn_a = np.asarray(syn, dtype=float)
    lo = min(real_a.min(), syn_a.min())
    hi = max(real_a.max(), syn_a.max())
    bins = np.linspace(lo, hi, 31) if hi > lo else 30
    ax.hist(real_a, bins=bins, alpha=0.6, color="C0", label="real")
    ax.hist(syn_a, bins=bins, alpha=0.6, color="C1", label="synthetic")
    if heavy_tail:
        ax.set_yscale("log")
    title = f"{table}.{col}"
    if ks is not None:
        title += f"  (KS={ks:.3f})"
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


def plot_correlation_heatmaps(
    tables: list[tuple[str, pd.DataFrame, pd.DataFrame]],
    path: Path,
    dataset_name: str | None = None,
    method_name: str | None = None,
) -> None:
    """Heatmap grid: one row per table × (real, synthetic, diff)."""
    if not tables:
        raise ValueError("plot_correlation_heatmaps: tables must be non-empty")
    n_rows = len(tables)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, 5 * n_rows), squeeze=False)
    for row, (name, real_corr, syn_corr) in enumerate(tables):
        diff = real_corr - syn_corr
        _heat(axes[row, 0], real_corr, f"{name} — real",      cmap="viridis", vmin=-1, vmax=1)
        _heat(axes[row, 1], syn_corr, f"{name} — synthetic", cmap="viridis", vmin=-1, vmax=1)
        _heat(axes[row, 2], diff, f"{name} — diff",    cmap="coolwarm", vmin=-0.5, vmax=0.5)
    level_title = "Level 2 — Spearman correlation (real / synthetic / difference)"
    if dataset_name and method_name:
        fig.suptitle(f"{dataset_name} — {method_name}\n{level_title}",
                     fontsize=11, color="#444", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
    else:
        fig.suptitle(level_title, fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _heat(ax, mat: pd.DataFrame, title: str, cmap: str, vmin: float, vmax: float) -> None:
    im = ax.imshow(mat.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_yticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(mat.columns, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(mat.iat[i, j]) > 0.5 else "black")
    ax.set_title(title, fontsize=11)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_temporal_marginals(
    tables: list[tuple[str, pd.DataFrame, pd.DataFrame, list[str]]],
    tvd_by_col: dict[tuple[str, str], tuple[float, float]],
    path: Path,
    dataset_name: str | None = None,
    method_name: str | None = None,
) -> None:
    """2-row grid of overlaid bar histograms (DoW top, Month bottom).

    ``tables`` is ``(table_name, real_df, syn_df, datetime_cols)``. Columns
    with fewer than 30 real or synthetic non-null rows are skipped. Each
    subplot's title carries the corresponding TVD value (DoW or Month).
    """
    panels: list[tuple[str, str, pd.Series, pd.Series]] = []
    for name, real_df, syn_df, cols in tables:
        for col in cols:
            real_dt = pd.to_datetime(real_df[col]).dropna()
            syn_dt = pd.to_datetime(syn_df[col]).dropna()
            if len(real_dt) < 30 or len(syn_dt) < 30:
                logger.warning(
                    "plot_temporal_marginals: skipping %s.%s "
                    "(real=%d, syn=%d, need >=30).",
                    name, col, len(real_dt), len(syn_dt))
                continue
            panels.append((name, col, real_dt, syn_dt))

    if not panels:
        logger.info("plot_temporal_marginals: no panels to draw; skipping.")
        return

    n_cols = len(panels)
    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8), squeeze=False)
    for j, (name, col, real_dt, syn_dt) in enumerate(panels):
        tvd_dow, tvd_month = tvd_by_col.get((name, col), (None, None))
        _overlay_bars(axes[0, j], real_dt.dt.dayofweek, syn_dt.dt.dayofweek,
                      buckets=range(7),
                      title=f"{name}.{col} — DoW" + (
                          f"  (TVD={tvd_dow:.3f})" if tvd_dow is not None else ""),
                      xlabel="day of week (0=Mon)")
        _overlay_bars(axes[1, j], real_dt.dt.month, syn_dt.dt.month,
                      buckets=range(1, 13),
                      title=f"{name}.{col} — Month" + (
                          f"  (TVD={tvd_month:.3f})" if tvd_month is not None else ""),
                      xlabel="month")
    level_title = "Level 1 — Temporal marginal overlays (real vs synthetic)"
    if dataset_name and method_name:
        fig.suptitle(f"{dataset_name} — {method_name}\n{level_title}",
                     fontsize=11, color="#444", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
    else:
        fig.suptitle(level_title, fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _overlay_bars(ax, real: pd.Series, syn: pd.Series, buckets, title: str,
                  xlabel: str) -> None:
    bucket_list = list(buckets)
    p_real = np.array([(real == b).mean() for b in bucket_list])
    p_syn = np.array([(syn == b).mean() for b in bucket_list])
    x = np.arange(len(bucket_list))
    width = 0.4
    ax.bar(x - width / 2, p_real, width, color="C0", alpha=0.7, label="real")
    ax.bar(x + width / 2, p_syn, width, color="C1", alpha=0.7, label="synthetic")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in bucket_list], fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)


def plot_cardinality(real_card: pd.Series, syn_card: pd.Series,
                     ks: float, path: Path,
                     parent_name: str, child_name: str,
                     dataset_name: str | None = None,
                     method_name: str | None = None) -> None:
    """Single-panel overlay histogram of child-rows-per-parent (log x)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    lo = max(1, int(min(real_card.min(), syn_card.min())))
    hi = int(max(real_card.max(), syn_card.max()))
    bins = np.logspace(np.log10(lo), np.log10(max(hi, lo + 1)), 30)
    ax.hist(real_card.to_numpy(), bins=bins, alpha=0.6, color="C0", label="real")
    ax.hist(syn_card.to_numpy(), bins=bins, alpha=0.6, color="C1", label="synthetic")
    ax.set_xscale("log")
    ax.set_xlabel(f"{child_name} per {parent_name}")
    ax.set_ylabel(f"count of {parent_name}")
    ax.set_title(f"Level 3 — Cardinality overlay (KS={ks:.3f})")
    ax.legend()
    if dataset_name and method_name:
        fig.suptitle(f"{dataset_name} — {method_name}",
                     fontsize=11, color="#444", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
