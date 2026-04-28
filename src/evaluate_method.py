"""Step 3 CLI — evaluates ONE synthetic method against real data.

The schema is read from an evaluator metadata YAML (see
``evaluator.metadata``); filenames and column roles are resolved from it.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from evaluator import Evaluator, load_metadata
from evaluator.metadata import EvaluatorMetadata, TableSpec


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a synthetic two-table dataset.")
    p.add_argument("--real-data-dir", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path,
                   help="Path to evaluator metadata YAML.")
    p.add_argument("--synthetic-dir", required=True, type=Path)
    p.add_argument("--method-name", required=True, type=str)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


def build_logger(report_path: Path) -> logging.Logger:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(report_path, mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        root.addHandler(h)
    return root


def _read_table(csv_path: Path, spec: TableSpec) -> pd.DataFrame:
    parse_dates = list(spec.datetime_columns) or None
    return pd.read_csv(csv_path, parse_dates=parse_dates)


def main() -> None:
    args = parse_args()
    method_dir = args.output_dir / args.method_name
    method_dir.mkdir(parents=True, exist_ok=True)
    log = build_logger(method_dir / "evaluate_report.txt")

    t0 = time.time()
    metadata: EvaluatorMetadata = load_metadata(args.metadata)
    p_name = metadata.parent.name
    c_name = metadata.child.name
    log.info("Loaded metadata: dataset=%s parent=%s child=%s",
             metadata.dataset_name, p_name, c_name)

    real_parent = _read_table(args.real_data_dir / f"{p_name}.csv", metadata.parent)
    real_child = _read_table(args.real_data_dir / f"{c_name}.csv", metadata.child)
    syn_parent = _read_table(args.synthetic_dir / f"synthetic_{p_name}.csv", metadata.parent)
    syn_child = _read_table(args.synthetic_dir / f"synthetic_{c_name}.csv", metadata.child)
    log.info("Loaded real %s=%d / %s=%d, synthetic %s=%d / %s=%d",
             p_name, len(real_parent), c_name, len(real_child),
             p_name, len(syn_parent), c_name, len(syn_child))

    ev = Evaluator(real_parent, real_child, metadata, random_state=args.random_state)
    ev.evaluate(syn_parent, syn_child, method_name=args.method_name)
    ev.write_report(args.output_dir)
    s = ev.results["summary"]
    wall = time.time() - t0

    lines = ["", f"=== Evaluation: {args.method_name} ===",
             f"Dataset: {metadata.dataset_name}",
             f"Real:      {len(real_parent)} {p_name}, {len(real_child)} {c_name}",
             f"Synthetic: {len(syn_parent)} {p_name}, {len(syn_child)} {c_name}",
             "",
             "Level 1 — Marginals (mean KS over modeled + derived):",
             f"  {p_name}: {s[f'l1_mean_ks_{p_name}']:.4f}",
             f"  {c_name}: {s[f'l1_mean_ks_{c_name}']:.4f}"]
    cat_p = list(metadata.parent.categorical_columns)
    cat_c = list(metadata.child.categorical_columns)
    if cat_p or cat_c:
        lines += ["", "Level 1 — Categorical TVD:"]
        for col in cat_p:
            lines.append(f"  {p_name}.{col}: {s[f'l1_tvd_{col}_{p_name}']:.4f}")
        for col in cat_c:
            lines.append(f"  {c_name}.{col}: {s[f'l1_tvd_{col}_{c_name}']:.4f}")
    dt_p = list(metadata.parent.datetime_columns)
    dt_c = list(metadata.child.datetime_columns)
    if dt_p or dt_c:
        lines += ["", "Level 1 — Temporal fidelity (DoW / Month TVD):"]
        for col in dt_p:
            lines.append(
                f"  {p_name}.{col}: DoW={s[f'l1_dow_tvd_{col}_{p_name}']:.4f}  "
                f"Month={s[f'l1_month_tvd_{col}_{p_name}']:.4f}")
        for col in dt_c:
            lines.append(
                f"  {c_name}.{col}: DoW={s[f'l1_dow_tvd_{col}_{c_name}']:.4f}  "
                f"Month={s[f'l1_month_tvd_{col}_{c_name}']:.4f}")
    lines += ["",
              "Level 2 — Correlation Frobenius norm (upper triangle):",
              f"  {p_name}: {s[f'l2_frobenius_{p_name}']:.4f}",
              f"  {c_name}: {s[f'l2_frobenius_{c_name}']:.4f}",
              "",
              "Level 2 — Tail dependence (mean upper-tail ratio):",
              f"  {p_name}: {s[f'l2_mean_upper_ratio_{p_name}']:.4f}",
              f"  {c_name}: {s[f'l2_mean_upper_ratio_{c_name}']:.4f}",
              "",
              "Level 3 — Relational:",
              f"  Cardinality KS: {s['l3_cardinality_ks']:.4f}"]
    for col in metadata.aggregate_consistency.columns:
        lines.append(f"  Median aggregate inconsistency ({col}): "
                     f"{s[f'l3_median_agg_inconsistency_{col}']:.4f}")
        lines.append(f"  Fraction >10% inconsistent ({col}): "
                     f"{s[f'l3_frac_over_10pct_{col}']:.4f}")
    lines += ["",
              "Wrote:",
              f"  {method_dir / 'report.md'}",
              f"  {method_dir / 'metrics'}/*.csv",
              f"  {method_dir / 'figures'}/*.png",
              f"Wall-clock: {wall:.1f}s"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
