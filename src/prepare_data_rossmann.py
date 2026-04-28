"""Step 0 — Data Preparation for the Rossmann Store Sales dataset
(SyntheRela-style two-month subsample).

Turns the raw store-level and historical CSVs into two relational tables
(stores, sales) plus a YAML relation-metadata file. Single-file, reproducible.

The historical CSV is the full Kaggle file (2013-01-01..2015-07-31, 1M+ rows);
this script restricts it to the SyntheRela evaluation window
2014-07-31..2014-09-30 before any other cleaning so the resulting shapes
match the SyntheRela subsample (~57,970 raw rows, ~49,659 after open-day
cleaning, ~934 stores).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


WINDOW_START = "2014-07-31"
WINDOW_END   = "2014-09-30"


def build_logger(report_path: Path) -> logging.Logger:
    """Configure a logger that writes to both stdout and the prep report."""
    logger = logging.getLogger("prepare_data_rossmann")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(report_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.propagate = False
    return logger


def load_raw_store(path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Read the raw store-level CSV."""
    logger.info("Loading raw store CSV from %s", path)
    df = pd.read_csv(path)
    logger.info("Raw store rows: %d | columns: %s", len(df), list(df.columns))
    return df


def load_raw_historical(path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Read the raw historical CSV."""
    logger.info("Loading raw historical CSV from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Raw historical rows: %d | columns: %s", len(df), list(df.columns))
    return df


def clean_historical(df: pd.DataFrame,
                     logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply cleaning filters in the required order; return cleaned df + drop counts."""
    drops: dict[str, int] = {}
    n0 = len(df)
    logger.info("Cleaning historical start | rows: %d", n0)

    df = df.copy()

    # 1. Drop the Id column (leftover from Kaggle test/submission structure).
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
        logger.info("Dropped Id column")

    # 2. Parse Date.
    df["Date"] = pd.to_datetime(df["Date"])
    logger.info("Parsed Date as datetime")

    # 3. Restrict to the SyntheRela evaluation window.
    before = len(df)
    mask = (df["Date"] >= WINDOW_START) & (df["Date"] <= WINDOW_END)
    df = df[mask].reset_index(drop=True)
    drops["outside_window"] = before - len(df)
    logger.info("After restrict to %s..%s: %d (dropped %d)",
                WINDOW_START, WINDOW_END, len(df), drops["outside_window"])

    # 4. Drop closed days, then drop the Open column.
    before = len(df)
    df = df[df["Open"] == 1].reset_index(drop=True)
    drops["closed_days"] = before - len(df)
    df = df.drop(columns=["Open"])
    logger.info("After drop closed days: %d (dropped %d) | dropped Open column",
                len(df), drops["closed_days"])

    # 5. Drop the 8 anomalous open-day-with-no-customers rows.
    before = len(df)
    df = df[df["Customers"] > 0].reset_index(drop=True)
    drops["zero_customers_open"] = before - len(df)
    logger.info("After drop Customers==0 (with Open==1): %d (dropped %d)",
                len(df), drops["zero_customers_open"])

    # 6. Drop StateHoliday (constant in this window — all '0').
    if "StateHoliday" in df.columns:
        n_unique = df["StateHoliday"].nunique()
        df = df.drop(columns=["StateHoliday"])
        logger.info("Dropped StateHoliday column (unique values in window: %d)",
                    int(n_unique))

    # 7. Cast Store to int.
    df["Store"] = df["Store"].astype(int)
    logger.info("Cast Store to int")

    # 8. Composite single-column primary key (evaluator expects a single PK).
    df["Store_Date"] = (df["Store"].astype(str) + "_"
                        + df["Date"].dt.strftime("%Y-%m-%d"))
    logger.info("Built composite key Store_Date")

    logger.info("Cleaning historical done | rows: %d (total dropped %d)",
                len(df), n0 - len(df))
    return df, drops


def clean_store(df: pd.DataFrame,
                kept_store_ids: set[int],
                logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop unused/sparse store columns, impute, filter to active stores."""
    drops: dict[str, int] = {}
    n0 = len(df)
    logger.info("Cleaning store start | rows: %d", n0)

    df = df.copy()

    drop_cols = ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
                 "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    logger.info("Dropped sparse columns: %s", drop_cols)

    n_nan = int(df["CompetitionDistance"].isna().sum())
    median_cd = float(df["CompetitionDistance"].median())
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(median_cd)
    logger.info("Imputed CompetitionDistance NaNs (%d) with median %.1f",
                n_nan, median_cd)

    df["Promo2"] = df["Promo2"].astype(int)
    logger.info("Cast Promo2 to int (0/1)")

    df["Store"] = df["Store"].astype(int)
    logger.info("Cast Store to int")

    before = len(df)
    df = df[df["Store"].isin(kept_store_ids)].reset_index(drop=True)
    drops["stores_no_active_days"] = before - len(df)
    logger.info("After filter to stores with >=1 active day: %d (dropped %d)",
                len(df), drops["stores_no_active_days"])

    return df, drops


def aggregate_stores(historical_window: pd.DataFrame,
                     window_max_date: pd.Timestamp,
                     logger: logging.Logger) -> pd.DataFrame:
    """Per-store aggregates over the cleaned historical window.

    Mirrors UCI's ``aggregate_customers``: the notebook re-derives this from
    the train and test halves of the historical split using a SHARED
    ``window_max_date`` so ``recency_days`` is on the same scale on both sides.
    """
    logger.info("Aggregating stores (window_max_date: %s)", window_max_date)
    aggs = (
        historical_window.groupby("Store", as_index=False)
                          .agg(n_open_days=("Customers", "count"),
                               total_customers=("Customers", "sum"),
                               avg_daily_customers=("Customers", "mean"),
                               total_promo_days=("Promo", "sum"),
                               first_active_date=("Date", "min"),
                               last_active_date=("Date", "max"))
    )
    aggs["recency_days"] = (window_max_date - aggs["last_active_date"]).dt.days
    aggs["tenure_days"]  = (aggs["last_active_date"] - aggs["first_active_date"]).dt.days
    aggs["total_promo_days"] = aggs["total_promo_days"].astype(int)
    logger.info("Per-store aggregate rows: %d", len(aggs))
    return aggs


def build_metadata() -> dict[str, Any]:
    """Hand-built relational schema matching the written tables."""
    return {
        "tables": {
            "stores": {
                "path": "stores.csv",
                "primary_key": "Store",
                "columns": {
                    "Store":               {"dtype": "int",         "role": "id"},
                    "StoreType":           {"dtype": "categorical", "role": "feature"},
                    "Assortment":          {"dtype": "categorical", "role": "feature"},
                    "CompetitionDistance": {"dtype": "float",       "role": "feature"},
                    "Promo2":              {"dtype": "categorical", "role": "feature"},
                    "n_open_days":         {"dtype": "int",         "role": "feature"},
                    "total_customers":     {"dtype": "int",         "role": "feature"},
                    "avg_daily_customers": {"dtype": "float",       "role": "feature"},
                    "total_promo_days":    {"dtype": "int",         "role": "feature"},
                    "first_active_date":   {"dtype": "datetime",    "role": "datetime"},
                    "last_active_date":    {"dtype": "datetime",    "role": "datetime"},
                    "recency_days":        {"dtype": "int",         "role": "feature"},
                    "tenure_days":         {"dtype": "int",         "role": "feature"},
                },
            },
            "sales": {
                "path": "sales.csv",
                "primary_key": "Store_Date",
                "foreign_keys": [
                    {"column": "Store", "references": "stores.Store"},
                ],
                "columns": {
                    "Store_Date":    {"dtype": "str",      "role": "id"},
                    "Store":         {"dtype": "int",      "role": "id"},
                    "Date":          {"dtype": "datetime", "role": "datetime"},
                    "DayOfWeek":     {"dtype": "int",      "role": "categorical"},
                    "Customers":     {"dtype": "int",      "role": "feature"},
                    "Promo":         {"dtype": "int",      "role": "categorical"},
                    "SchoolHoliday": {"dtype": "int",      "role": "categorical"},
                },
            },
        },
        "relationships": [
            {
                "parent": "stores",
                "child": "sales",
                "parent_key": "Store",
                "child_key": "Store",
                "cardinality": "one_to_many",
            },
        ],
        "window": {"start": WINDOW_START, "end": WINDOW_END},
    }


def write_metadata(path: Path, metadata: dict[str, Any], logger: logging.Logger) -> None:
    """Dump the metadata dict to YAML."""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(metadata, f, sort_keys=False, default_flow_style=False)
    logger.info("Wrote metadata to %s", path)


def validate(stores: pd.DataFrame,
             sales: pd.DataFrame,
             logger: logging.Logger) -> None:
    """Integrity and consistency checks before declaring success."""
    logger.info("Running validation checks")

    # FK integrity.
    orphan = set(sales["Store"]) - set(stores["Store"])
    assert not orphan, f"FK violation: {len(orphan)} Stores in sales missing from stores"
    logger.info("  FK integrity: OK")

    # PK uniqueness.
    assert stores["Store"].is_unique, "Duplicate Store IDs in stores.csv"
    assert sales["Store_Date"].is_unique, "Duplicate Store_Date keys in sales.csv"
    logger.info("  PK uniqueness: OK")

    # Aggregation consistency: parent.n_open_days == count(child rows per Store).
    recomputed_count = sales.groupby("Store").size().rename("recomputed_count")
    recomputed_sum   = sales.groupby("Store")["Customers"].sum().rename("recomputed_sum")
    merged = stores.set_index("Store")[["n_open_days", "total_customers"]].join(
        [recomputed_count, recomputed_sum])
    mismatched_count = (merged["n_open_days"] != merged["recomputed_count"]).sum()
    mismatched_sum   = (merged["total_customers"] != merged["recomputed_sum"]).sum()
    assert mismatched_count == 0, \
        f"n_open_days inconsistent for {mismatched_count} stores"
    assert mismatched_sum == 0, \
        f"total_customers inconsistent for {mismatched_sum} stores"
    logger.info("  Aggregation consistency: OK")

    # No NaNs.
    assert not stores.isna().any().any(), "NaNs found in stores.csv"
    assert not sales.isna().any().any(), "NaNs found in sales.csv"
    logger.info("  NaN check: OK")

    # Positivity.
    for col in ("n_open_days", "total_customers", "avg_daily_customers",
                "CompetitionDistance"):
        assert (stores[col] >= 0).all(), f"Negative values in stores.{col}"
    assert (stores["n_open_days"] >= 1).all(), \
        "Some stores have zero open days (should have been filtered out)"
    assert (sales["Customers"] > 0).all(), "Non-positive Customers in sales.csv"
    logger.info("  Positivity check: OK")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare Rossmann Store Sales into relational tables.")
    p.add_argument("--input-store", required=True, type=Path,
                   help="Path to raw store.csv")
    p.add_argument("--input-historical", required=True, type=Path,
                   help="Path to raw historical.csv (full Kaggle range; will "
                        "be window-filtered internally)")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Directory for stores.csv, sales.csv, metadata.yml, "
                        "prep_report.txt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "prep_report.txt"
    logger = build_logger(report_path)

    raw_hist  = load_raw_historical(args.input_historical, logger)
    raw_store = load_raw_store(args.input_store, logger)

    cleaned_hist, hist_drops = clean_historical(raw_hist, logger)

    window_max_date = cleaned_hist["Date"].max()
    logger.info("window_max_date: %s", window_max_date)

    kept_store_ids = set(cleaned_hist["Store"].unique())
    logger.info("Stores with >=1 active day in cleaned historical: %d",
                len(kept_store_ids))

    cleaned_store, store_drops = clean_store(raw_store, kept_store_ids, logger)

    aggs = aggregate_stores(cleaned_hist, window_max_date, logger)
    stores = (cleaned_store.merge(aggs, how="left", on="Store")
                            .sort_values("Store").reset_index(drop=True))

    sales = (cleaned_hist[["Store_Date", "Store", "Date", "DayOfWeek",
                           "Customers", "Promo", "SchoolHoliday"]]
             .sort_values(["Store", "Date"]).reset_index(drop=True))

    validate(stores, sales, logger)

    stores_path  = args.output_dir / "stores.csv"
    sales_path   = args.output_dir / "sales.csv"
    metadata_path = args.output_dir / "metadata.yml"

    stores.to_csv(stores_path, index=False)
    sales.to_csv(sales_path, index=False)
    logger.info("Wrote %s (%d rows)", stores_path, len(stores))
    logger.info("Wrote %s (%d rows)", sales_path, len(sales))

    write_metadata(metadata_path, build_metadata(), logger)

    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("  stores.csv: %d rows x %d cols", len(stores), stores.shape[1])
    logger.info("  sales.csv:  %d rows x %d cols", len(sales), sales.shape[1])
    logger.info("  window: %s..%s  | window_max_date: %s",
                WINDOW_START, WINDOW_END, window_max_date)
    logger.info("  Dropped at each historical-cleaning step:")
    for step, n in hist_drops.items():
        logger.info("    %-28s %d", step, n)
    logger.info("  Dropped at each store-cleaning step:")
    for step, n in store_drops.items():
        logger.info("    %-28s %d", step, n)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
