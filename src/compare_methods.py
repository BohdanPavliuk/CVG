"""Step 3 comparison stub — joins per-method metrics CSVs into comparison CSVs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

_METRIC_FILES = [
    "level_1_marginals.csv",
    "level_1_temporal.csv",
    "level_2_correlations.csv",
    "level_2_tail_dependence.csv",
    "level_3_relational.csv",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Join per-method evaluation CSVs.")
    p.add_argument("--methods-dir", required=True, type=Path,
                   help="Directory containing one subdir per method, each with metrics/*.csv")
    return p.parse_args()


def _discover_methods(methods_dir: Path) -> list[Path]:
    return sorted(p for p in methods_dir.iterdir()
                  if p.is_dir() and (p / "metrics").is_dir() and p.name != "comparison")


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    args = parse_args()
    methods = _discover_methods(args.methods_dir)
    if not methods:
        logging.error("No method subdirs with metrics/ found under %s", args.methods_dir)
        sys.exit(1)
    if len(methods) < 2:
        logging.info("Only one method present (%s); multi-method comparison requires "
                     ">= 2 methods — run evaluate_method.py for additional methods first. "
                     "Writing single-method CSVs unchanged.", methods[0].name)

    out_dir = args.methods_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in _METRIC_FILES:
        frames: list[pd.DataFrame] = []
        for mdir in methods:
            fp = mdir / "metrics" / fname
            if not fp.exists():
                logging.warning("Missing %s for method %s", fname, mdir.name)
                continue
            df = pd.read_csv(fp)
            df.insert(0, "method_name", mdir.name)
            frames.append(df)
        if not frames:
            continue
        combined = pd.concat(frames, ignore_index=True)
        out_path = out_dir / fname
        combined.to_csv(out_path, index=False)
        logging.info("Wrote %s (%d rows across %d methods)",
                     out_path, len(combined), len({df['method_name'].iloc[0] for df in frames}))

    logging.info("Comparison CSVs in %s", out_dir)


if __name__ == "__main__":
    main()
