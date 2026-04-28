"""Step 0 — Data Preparation for the UCI Online Retail dataset.

Turns the raw CSV into two relational tables (customers, purchases)
plus a YAML relation-metadata file. Single-file, reproducible.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def build_logger(report_path: Path) -> logging.Logger:
    """Configure a logger that writes to both stdout and the prep report."""
    logger = logging.getLogger("prepare_data_uci")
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


def load_raw(path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Read the raw UCI Online Retail CSV."""
    logger.info("Loading raw CSV from %s", path)
    df = pd.read_csv(path, encoding="ISO-8859-1", dtype={"InvoiceNo": str,
                                                         "StockCode": str})
    logger.info("Raw rows: %d | columns: %s", len(df), list(df.columns))
    return df


def clean(df: pd.DataFrame, logger: logging.Logger) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply cleaning filters in the required order; return cleaned df + drop counts."""
    drops: dict[str, int] = {}
    n0 = len(df)
    logger.info("Cleaning start | rows: %d", n0)

    # 1. Drop rows with missing CustomerID.
    before = len(df)
    df = df.dropna(subset=["CustomerID"])
    drops["missing_customer_id"] = before - len(df)
    logger.info("After drop missing CustomerID: %d (dropped %d)",
                len(df), drops["missing_customer_id"])

    # 2. Drop cancellations (InvoiceNo starts with 'C').
    before = len(df)
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    drops["cancellations"] = before - len(df)
    logger.info("After drop cancellations: %d (dropped %d)",
                len(df), drops["cancellations"])

    # 3. Drop non-product StockCodes (codes not starting with a digit).
    before = len(df)
    df = df[df["StockCode"].astype(str).str[0].str.isdigit().fillna(False)]
    drops["non_product_stockcodes"] = before - len(df)
    logger.info("After drop non-product StockCodes: %d (dropped %d)",
                len(df), drops["non_product_stockcodes"])

    # 4. Drop non-positive quantities and prices.
    before = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    drops["non_positive_qty_or_price"] = before - len(df)
    logger.info("After drop non-positive Quantity/UnitPrice: %d (dropped %d)",
                len(df), drops["non_positive_qty_or_price"])

    # 5. Parse InvoiceDate.
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="%m/%d/%Y %H:%M")
    logger.info("Parsed InvoiceDate as datetime")

    # 6. Cast CustomerID to int.
    df["CustomerID"] = df["CustomerID"].astype(int)
    logger.info("Cast CustomerID to int")

    # 7. Row-level revenue.
    df["revenue"] = df["Quantity"] * df["UnitPrice"]
    logger.info("Added revenue = Quantity * UnitPrice")

    logger.info("Cleaning done | rows: %d (total dropped %d)", len(df), n0 - len(df))
    return df, drops


def aggregate_purchases(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """One row per (CustomerID, InvoiceNo)."""
    logger.info("Aggregating purchases (grain: CustomerID x InvoiceNo)")
    multi_country = (df.groupby("CustomerID")["Country"].nunique() > 1).sum()
    logger.info("Customers appearing under multiple countries: %d (Country=first used)",
                int(multi_country))
    purchases = (
        df.groupby(["CustomerID", "InvoiceNo"], as_index=False)
          .agg(InvoiceDate=("InvoiceDate", "first"),
               n_items=("StockCode", "count"),
               total_quantity=("Quantity", "sum"),
               total_revenue=("revenue", "sum"),
               avg_unit_price=("UnitPrice", "mean"),
               Country=("Country", "first"))
    )
    logger.info("Purchases rows: %d", len(purchases))
    return purchases


def aggregate_customers(purchases: pd.DataFrame,
                        dataset_max_date: pd.Timestamp,
                        logger: logging.Logger) -> pd.DataFrame:
    """One row per CustomerID, derived from the purchases table (not raw)."""
    logger.info("Aggregating customers from purchases (snapshot date: %s)",
                dataset_max_date)
    customers = (
        purchases.groupby("CustomerID", as_index=False)
                 .agg(Country=("Country", "first"),
                      n_purchases=("InvoiceNo", "count"),
                      total_revenue=("total_revenue", "sum"),
                      total_quantity=("total_quantity", "sum"),
                      avg_basket_revenue=("total_revenue", "mean"),
                      avg_basket_size=("n_items", "mean"),
                      first_purchase_date=("InvoiceDate", "min"),
                      last_purchase_date=("InvoiceDate", "max"))
    )
    customers["tenure_days"] = (
        customers["last_purchase_date"] - customers["first_purchase_date"]
    ).dt.days
    customers["recency_days"] = (
        dataset_max_date - customers["last_purchase_date"]
    ).dt.days
    n_single_purchase = int((customers["n_purchases"] == 1).sum())
    n_zero_tenure    = int((customers["tenure_days"] == 0).sum())
    logger.info("Single-purchase customers: %d / %d (%.1f%%)",
                n_single_purchase, len(customers),
                100.0 * n_single_purchase / len(customers))
    logger.info("Zero-tenure customers:    %d / %d (%.1f%%)",
                n_zero_tenure, len(customers),
                100.0 * n_zero_tenure / len(customers))
    logger.info("Customers rows: %d", len(customers))
    return customers


def build_metadata() -> dict[str, Any]:
    """Hand-built relational schema matching the written tables."""
    return {
        "tables": {
            "customers": {
                "path": "customers.csv",
                "primary_key": "CustomerID",
                "columns": {
                    "CustomerID":          {"dtype": "int",         "role": "id"},
                    "Country":             {"dtype": "categorical", "role": "feature"},
                    "n_purchases":         {"dtype": "int",         "role": "feature"},
                    "total_revenue":       {"dtype": "float",       "role": "feature"},
                    "total_quantity":      {"dtype": "int",         "role": "feature"},
                    "avg_basket_revenue":  {"dtype": "float",       "role": "feature"},
                    "avg_basket_size":     {"dtype": "float",       "role": "feature"},
                    "first_purchase_date": {"dtype": "datetime",    "role": "datetime"},
                    "last_purchase_date":  {"dtype": "datetime",    "role": "datetime"},
                    "tenure_days":         {"dtype": "int",         "role": "feature"},
                    "recency_days":        {"dtype": "int",         "role": "feature"},
                },
            },
            "purchases": {
                "path": "purchases.csv",
                "primary_key": ["CustomerID", "InvoiceNo"],
                "foreign_keys": [
                    {"column": "CustomerID", "references": "customers.CustomerID"},
                ],
                "columns": {
                    "CustomerID":        {"dtype": "int",         "role": "id"},
                    "InvoiceNo":         {"dtype": "str",         "role": "id"},
                    "InvoiceDate":       {"dtype": "datetime",    "role": "datetime"},
                    "n_items":           {"dtype": "int",         "role": "feature"},
                    "total_quantity":    {"dtype": "int",         "role": "feature"},
                    "total_revenue":     {"dtype": "float",       "role": "feature"},
                    "avg_unit_price":    {"dtype": "float",       "role": "feature"},
                    "Country":           {"dtype": "categorical", "role": "feature"},
                },
            },
        },
        "relationships": [
            {
                "parent": "customers",
                "child": "purchases",
                "parent_key": "CustomerID",
                "child_key": "CustomerID",
                "cardinality": "one_to_many",
            },
        ],
    }


def write_metadata(path: Path, metadata: dict[str, Any], logger: logging.Logger) -> None:
    """Dump the metadata dict to YAML."""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(metadata, f, sort_keys=False, default_flow_style=False)
    logger.info("Wrote metadata to %s", path)


def validate(customers: pd.DataFrame,
             purchases: pd.DataFrame,
             logger: logging.Logger) -> None:
    """Integrity and consistency checks before declaring success."""
    logger.info("Running validation checks")

    # FK integrity.
    orphan = set(purchases["CustomerID"]) - set(customers["CustomerID"])
    assert not orphan, f"FK violation: {len(orphan)} CustomerIDs in purchases missing from customers"
    logger.info("  FK integrity: OK")

    # Aggregation consistency.
    recomputed = purchases.groupby("CustomerID").size().rename("recomputed")
    merged = customers.set_index("CustomerID")[["n_purchases"]].join(recomputed)
    mismatched = (merged["n_purchases"] != merged["recomputed"]).sum()
    assert mismatched == 0, f"n_purchases inconsistent for {mismatched} customers"
    logger.info("  Aggregation consistency: OK")

    # No NaNs.
    assert not customers.isna().any().any(), "NaNs found in customers.csv"
    assert not purchases.isna().any().any(), "NaNs found in purchases.csv"
    logger.info("  NaN check: OK")

    # Positivity.
    for col in ("total_revenue", "total_quantity", "avg_basket_revenue", "avg_basket_size"):
        assert (customers[col] > 0).all(), f"Non-positive values in customers.{col}"
    for col in ("total_revenue", "total_quantity", "avg_unit_price", "n_items"):
        assert (purchases[col] > 0).all(), f"Non-positive values in purchases.{col}"
    logger.info("  Positivity check: OK")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare UCI Online Retail into relational tables.")
    p.add_argument("--input", required=True, type=Path,
                   help="Path to raw online_retail.csv")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Directory for customers.csv, purchases.csv, metadata.yml, prep_report.txt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "prep_report.txt"
    logger = build_logger(report_path)

    raw = load_raw(args.input, logger)
    cleaned, drops = clean(raw, logger)

    dataset_max_date = cleaned["InvoiceDate"].max()
    logger.info("Dataset snapshot max date: %s", dataset_max_date)

    purchases = aggregate_purchases(cleaned, logger)
    customers = aggregate_customers(purchases, dataset_max_date, logger)

    customers = customers.sort_values("CustomerID").reset_index(drop=True)
    purchases = purchases.sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)

    validate(customers, purchases, logger)

    customers_path = args.output_dir / "customers.csv"
    purchases_path = args.output_dir / "purchases.csv"
    metadata_path  = args.output_dir / "metadata.yml"

    customers.to_csv(customers_path, index=False)
    purchases.to_csv(purchases_path, index=False)
    logger.info("Wrote %s (%d rows)", customers_path, len(customers))
    logger.info("Wrote %s (%d rows)", purchases_path, len(purchases))

    write_metadata(metadata_path, build_metadata(), logger)

    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("  customers.csv: %d rows x %d cols", len(customers), customers.shape[1])
    logger.info("  purchases.csv: %d rows x %d cols", len(purchases), purchases.shape[1])
    logger.info("  dataset_max_date (snapshot): %s", dataset_max_date)
    logger.info("  Dropped at each cleaning step:")
    for step, n in drops.items():
        logger.info("    %-28s %d", step, n)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
