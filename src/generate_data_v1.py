"""Step 2 CLI (v1) — samples synthetic parent + child tables from a fitted v1 generator."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from generator_v1 import Generator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate synthetic two-table data from fitted v1 artifacts."
    )
    p.add_argument("--artifacts-dir", required=True, type=Path)
    p.add_argument("--real-data-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--n-parent", type=int, default=None)
    size.add_argument("--scale", type=float, default=None)
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()
    if args.n_parent is None and args.scale is None:
        args.scale = 1.0
    return args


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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = build_logger(args.output_dir / "generate_report.txt")

    t0 = time.time()
    gen = Generator.load(args.artifacts_dir)
    md = gen.metadata
    p_name, c_name = md.parent.name, md.child.name
    p_pk = md.parent.primary_key
    c_fk = md.child.foreign_key

    real_parent_path = args.real_data_dir / f"{p_name}.csv"
    real_child_path = args.real_data_dir / f"{c_name}.csv"
    parse_dates_parent = [d.column for d in md.parent.datetime_columns] or None
    parse_dates_child = [d.column for d in md.child.datetime_columns] or None
    real_parent = pd.read_csv(real_parent_path, parse_dates=parse_dates_parent)
    real_child = pd.read_csv(real_child_path, parse_dates=parse_dates_child)
    log.info("Loaded real %s=%d %s=%d",
             p_name, len(real_parent), c_name, len(real_child))

    syn_parent, syn_child = gen.generate(
        n_parent=args.n_parent, scale=args.scale,
        real_parent=real_parent, real_child=real_child,
        random_state=args.random_state,
    )

    syn_parent = syn_parent.sort_values(p_pk).reset_index(drop=True)
    child_dt_outputs = [d.output_name for d in md.child.datetime_columns
                        if d.output_name in syn_child.columns]
    sort_cols = [c_fk] + child_dt_outputs
    syn_child = syn_child.sort_values(sort_cols).reset_index(drop=True)
    parent_out_path = args.output_dir / f"synthetic_{p_name}.csv"
    child_out_path = args.output_dir / f"synthetic_{c_name}.csv"
    syn_parent.to_csv(parent_out_path, index=False)
    syn_child.to_csv(child_out_path, index=False)

    size_desc = (f"scale={args.scale}" if args.scale is not None
                 else f"n_parent={args.n_parent}")
    syn_labels = gen.kmeans.predict(
        gen.scaler_pipeline.transform(
            syn_parent[list(md.parent.clustering_features)].to_numpy(float)
        )
    )
    wall = time.time() - t0

    lines = ["", "=== Step 2 (v1) summary ==="]
    lines.append(f"Requested: {len(syn_parent)} synthetic {p_name} ({size_desc})")
    lines.append(
        f"Generated: {len(syn_parent)} {p_name}, {len(syn_child)} {c_name} "
        f"(real had {len(real_child)})"
    )
    lines.append(f"Cluster distribution (real / synthetic counts):")
    for k in sorted(set(gen.cluster_sizes_parent) | set(syn_labels.tolist())):
        lines.append(
            f"  cluster {k}: {gen.cluster_sizes_parent.get(k, 0)} / "
            f"{int((syn_labels == k).sum())}"
        )
    lines.append("Wrote:")
    lines.append(f"  {parent_out_path} ({len(syn_parent)} rows)")
    lines.append(f"  {child_out_path} ({len(syn_child)} rows)")
    lines.append(f"  {args.output_dir / 'generate_report.txt'}")
    lines.append(f"Wall-clock: {wall:.1f}s")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
