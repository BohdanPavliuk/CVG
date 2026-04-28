"""Step 1 CLI (v1) — fits the fully-modelled three-artifact generator and saves it."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from generator_v1 import Generator, load_generator_metadata


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fit the fully-modelled two-table three-artifact vine generator (v1)."
    )
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--metadata", required=True, type=Path)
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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = build_logger(args.output_dir / "fit_report.txt")

    t0 = time.time()
    metadata = load_generator_metadata(args.metadata)
    log.info("Loaded metadata: dataset=%s parent=%s child=%s",
             metadata.dataset_name, metadata.parent.name, metadata.child.name)

    parent_path = args.data_dir / f"{metadata.parent.name}.csv"
    child_path = args.data_dir / f"{metadata.child.name}.csv"
    log.info("Loading prepared tables: %s, %s", parent_path, child_path)
    parse_dates_parent = [d.column for d in metadata.parent.datetime_columns] or None
    parse_dates_child = [d.column for d in metadata.child.datetime_columns] or None
    parent = pd.read_csv(parent_path, parse_dates=parse_dates_parent)
    child = pd.read_csv(child_path, parse_dates=parse_dates_child)
    log.info("Loaded %s=%d %s=%d",
             metadata.parent.name, len(parent),
             metadata.child.name, len(child))

    gen = Generator(metadata=metadata, random_state=args.random_state).fit(parent, child)
    gen.save(args.output_dir)

    reloaded = Generator.load(args.output_dir)
    assert reloaded.is_fitted() and reloaded.best_k == gen.best_k
    assert set(reloaded.copula_per_cluster) == set(gen.copula_per_cluster)
    assert sum(gen.cluster_sizes_parent.values()) == len(parent)
    assert sum(gen.cluster_sizes_child.values()) == len(child)
    for k, vd in gen.copula_per_cluster.items():
        assert len(vd["x_sorted"]) == len(vd["feature_names"])
        assert vd["vine"].dim == len(vd["feature_names"])

    p_a, c_a = gen.generate(n_parent=10, random_state=args.random_state)
    p_b, c_b = reloaded.generate(n_parent=10, random_state=args.random_state)
    assert p_a.shape == p_b.shape and c_a.shape == c_b.shape, "round-trip shape mismatch"
    for col in p_a.columns:
        if pd.api.types.is_numeric_dtype(p_a[col]):
            assert np.allclose(p_a[col].to_numpy(), p_b[col].to_numpy(),
                               equal_nan=True), f"round-trip mismatch in {col}"
        else:
            assert (p_a[col].astype(str).to_numpy()
                    == p_b[col].astype(str).to_numpy()).all(), f"round-trip mismatch in {col}"
    log.info("Validation: round-trip + integrity OK")

    wall = time.time() - t0
    lines = ["", "=== Step 1 (v1) summary ==="]
    lines.append(
        f"Chosen K: {gen.best_k} "
        f"(silhouette={gen.silhouette_scores[gen.best_k]:.4f})"
    )
    lines.append(f"Per-cluster sizes ({metadata.parent.name} / {metadata.child.name}):")
    for k in sorted(gen.cluster_sizes_parent):
        tag = "" if k in gen.copula_per_cluster else "  [skipped — below min]"
        lines.append(f"  cluster {k}: {gen.cluster_sizes_parent[k]:>6d}  /  "
                     f"{gen.cluster_sizes_child[k]:>7d}{tag}")
    for name in ("kmeans.joblib", "copula_parent.json",
                 "copula_per_cluster/cluster_*.json",
                 "artifact_manifest.yml", "fit_report.txt"):
        lines.append(f"  {args.output_dir / name}")
    lines.append(f"Wall-clock: {wall:.1f}s")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
