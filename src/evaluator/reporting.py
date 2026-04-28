"""Markdown report + CSV writers for the evaluator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .metadata import EvaluatorMetadata


def _df_to_md(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Minimal Markdown-table renderer (pandas to_markdown needs tabulate)."""
    if df.empty:
        return "_(empty)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_csvs(results: dict, metrics_dir: Path) -> None:
    """Write the per-level CSVs."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    results["level_1_marginals"]["per_column"].to_csv(
        metrics_dir / "level_1_marginals.csv", index=False)
    results["level_1_temporal"]["per_column"].to_csv(
        metrics_dir / "level_1_temporal.csv", index=False)
    results["level_2_bivariate"]["correlations"].to_csv(
        metrics_dir / "level_2_correlations.csv", index=False)
    results["level_2_bivariate"]["tail_dependence"].to_csv(
        metrics_dir / "level_2_tail_dependence.csv", index=False)
    results["level_3_relational"]["per_metric"].to_csv(
        metrics_dir / "level_3_relational.csv", index=False)


def write_markdown_report(results: dict, metadata: EvaluatorMetadata,
                          report_path: Path,
                          figures_rel: str = "figures") -> None:
    """Render the Markdown report; references PNGs in figures_rel/."""
    p_name = metadata.parent.name
    c_name = metadata.child.name
    m = results["method_name"]
    s = results["summary"]
    shapes = results["shapes"]

    lines: list[str] = []
    lines.append(f"# Synthetic Data Evaluation: {m}\n")
    lines.append(f"Dataset: {metadata.dataset_name}\n")
    lines.append(f"Generated: {results['timestamp']}\n")
    lines.append(f"Real data: {shapes[f'n_{p_name}_real']} {p_name}, "
                 f"{shapes[f'n_{c_name}_real']} {c_name}\n")
    lines.append(f"Synthetic data: {shapes[f'n_{p_name}_syn']} {p_name}, "
                 f"{shapes[f'n_{c_name}_syn']} {c_name}\n")

    lines.append("\n## Summary\n")
    summary_rows: list[tuple[str, str, float]] = [
        ("L1 Marginals", f"Mean KS ({p_name})", s[f"l1_mean_ks_{p_name}"]),
        ("L1 Marginals", f"Mean KS ({c_name})", s[f"l1_mean_ks_{c_name}"]),
    ]
    for col in metadata.parent.categorical_columns:
        summary_rows.append(("L1 Categorical",
                             f"TVD ({col}, {p_name})",
                             s[f"l1_tvd_{col}_{p_name}"]))
    for col in metadata.child.categorical_columns:
        summary_rows.append(("L1 Categorical",
                             f"TVD ({col}, {c_name})",
                             s[f"l1_tvd_{col}_{c_name}"]))
    for col in metadata.parent.datetime_columns:
        summary_rows.append(("L1 Temporal",
                             f"DoW TVD ({col}, {p_name})",
                             s[f"l1_dow_tvd_{col}_{p_name}"]))
        summary_rows.append(("L1 Temporal",
                             f"Month TVD ({col}, {p_name})",
                             s[f"l1_month_tvd_{col}_{p_name}"]))
    for col in metadata.child.datetime_columns:
        summary_rows.append(("L1 Temporal",
                             f"DoW TVD ({col}, {c_name})",
                             s[f"l1_dow_tvd_{col}_{c_name}"]))
        summary_rows.append(("L1 Temporal",
                             f"Month TVD ({col}, {c_name})",
                             s[f"l1_month_tvd_{col}_{c_name}"]))
    summary_rows += [
        ("L2 Bivariate", f"Frobenius norm ({p_name}, upper tri)", s[f"l2_frobenius_{p_name}"]),
        ("L2 Bivariate", f"Frobenius norm ({c_name}, upper tri)", s[f"l2_frobenius_{c_name}"]),
        ("L2 Tail", f"Mean upper-tail fidelity ratio ({p_name})", s[f"l2_mean_upper_ratio_{p_name}"]),
        ("L2 Tail", f"Mean upper-tail fidelity ratio ({c_name})", s[f"l2_mean_upper_ratio_{c_name}"]),
        ("L3 Relational", "Cardinality KS", s["l3_cardinality_ks"]),
    ]
    for col in metadata.aggregate_consistency.columns:
        summary_rows.append(("L3 Relational",
                             f"Median aggregate inconsistency ({col})",
                             s[f"l3_median_agg_inconsistency_{col}"]))
        summary_rows.append(("L3 Relational",
                             f"Fraction >10% inconsistent ({col})",
                             s[f"l3_frac_over_10pct_{col}"]))
    summary_df = pd.DataFrame(summary_rows, columns=["Level", "Metric", "Value"])
    lines.append(_df_to_md(summary_df))

    lines.append("\n## Level 1 — Marginals\n")
    l1 = results["level_1_marginals"]["per_column"]
    categorical_mask = l1["ks"].isna()
    modeled_mask = l1["modeled"] & ~categorical_mask
    derived_mask = ~l1["modeled"] & ~categorical_mask
    lines.append("### Modeled columns\n")
    lines.append(_df_to_md(l1[modeled_mask].reset_index(drop=True)))
    lines.append("\n### Derived columns (numerically evaluated, listed separately for traceability)\n")
    lines.append(_df_to_md(l1[derived_mask].reset_index(drop=True)))
    lines.append("\n### Categorical columns (TVD only)\n")
    lines.append(_df_to_md(
        l1[categorical_mask][["table", "column", "tvd"]].reset_index(drop=True)))
    lines.append(f"\n![Level 1 marginals]({figures_rel}/level_1_marginals.png)\n")

    lines.append("\n## Level 1 — Temporal fidelity\n")
    l1_temp = results["level_1_temporal"]["per_column"]
    lines.append(_df_to_md(l1_temp))
    lines.append(f"\n![Level 1 temporal]({figures_rel}/level_1_temporal.png)\n")

    lines.append("\n## Level 2 — Bivariate fidelity\n")
    lines.append("### Correlation matrices\n")
    stats_p = results["level_2_bivariate"]["corr_stats"][p_name]
    stats_c = results["level_2_bivariate"]["corr_stats"][c_name]
    lines.append(f"- Frobenius norm (upper triangle): {p_name} = {stats_p['frobenius_upper']:.4f}, "
                 f"{c_name} = {stats_c['frobenius_upper']:.4f}\n")
    lines.append(f"- Max |ρ_real − ρ_syn|: {p_name} = {stats_p['max_abs_diff']:.4f} "
                 f"(pair: {stats_p['max_pair'][0]} vs {stats_p['max_pair'][1]}), "
                 f"{c_name} = {stats_c['max_abs_diff']:.4f} "
                 f"(pair: {stats_c['max_pair'][0]} vs {stats_c['max_pair'][1]})\n")
    lines.append(f"\n![Correlation heatmaps]({figures_rel}/level_2_correlation_heatmap.png)\n")

    lines.append("\n### Tail dependence\n")
    lines.append(_df_to_md(results["level_2_bivariate"]["tail_dependence"]))

    lines.append("\n## Level 3 — Relational fidelity\n")
    lines.append(_df_to_md(results["level_3_relational"]["per_metric"]))
    lines.append(f"\n![Cardinality overlay]({figures_rel}/level_3_cardinality.png)\n")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
