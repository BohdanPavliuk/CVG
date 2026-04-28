"""Schema-driven aggregator for relational transaction data, configured via YAML.

The YAML config controls:
- Key column names (customer_id, purchase_id, date)
- Row-level derived columns computed before any groupby  (pre_row_derived)
- Customer-level aggregations and post/pre-groupby derived features
- Transaction-level aggregations
- Feature columns fed to the vine copulas
"""

import logging
import re
from pathlib import Path

import pandas as pd
import yaml

_log = logging.getLogger(__name__)
_EPOCH = pd.Timestamp("1970-01-01")

# Only arithmetic operators, identifiers, digits, dots, parentheses, whitespace.
_SAFE_EXPR_RE = re.compile(r"^[a-zA-Z0-9_\s\+\-\*\/\(\)\.]+$")
_IDENT_RE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b")


def _validate_arithmetic_expr(expr: str) -> None:
    """Raise ValueError if *expr* contains anything beyond arithmetic ops."""
    if not _SAFE_EXPR_RE.match(expr):
        raise ValueError(
            f"Expression '{expr}' contains disallowed characters. "
            "Only arithmetic operations (+, -, *, /) are permitted."
        )


def _identifiers(expr: str) -> list[str]:
    """Return all identifier-like tokens in an arithmetic expression."""
    return _IDENT_RE.findall(expr)


class DataAggregator:
    """Aggregate raw transaction data to customer- and invoice-level features.

    All schema decisions (column names, aggregations, derived features) are
    driven by a YAML config file; no hard-wired column names live here.

    Parameters
    ----------
    config_path:
        Path to the YAML config file.
    """

    def __init__(self, config_path: str | Path) -> None:
        config_path = Path(config_path)
        self._config_path = config_path
        with open(config_path) as fh:
            cfg = yaml.safe_load(fh)

        keys = cfg.get("keys", {})
        self._customer_id_col: str = keys["customer_id_col"]
        self._purchase_id_col: str = keys["purchase_id_col"]
        self._date_col: str = keys.get("date_col", "")

        self._pre_row_derived: dict[str, str] = cfg.get("pre_row_derived", {})
        self._customer_aggregations: dict[str, dict] = cfg.get("customer_aggregations", {})
        self._derived_customer_features: dict[str, str] = cfg.get("derived_customer_features", {})
        self._customer_feature_cols: list[str] = cfg.get("customer_feature_cols", [])
        self._transaction_aggregations: dict[str, dict] = cfg.get("transaction_aggregations", {})
        self._transaction_feature_cols: list[str] = cfg.get("transaction_feature_cols", [])

        _log.info("DataAggregator loaded from '%s'", config_path)

    # ── read-only properties ──────────────────────────────────────────────────

    @property
    def config_path(self) -> Path:
        return self._config_path

    @property
    def customer_id_col(self) -> str:
        return self._customer_id_col

    @property
    def purchase_id_col(self) -> str:
        return self._purchase_id_col

    @property
    def date_col(self) -> str:
        return self._date_col

    @property
    def customer_feature_cols(self) -> list[str]:
        return list(self._customer_feature_cols)

    @property
    def transaction_feature_cols(self) -> list[str]:
        return list(self._transaction_feature_cols)

    # ── internal helpers ──────────────────────────────────────────────────────

    def _apply_pre_row_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute row-level derived columns and add them to *df*."""
        if not self._pre_row_derived:
            return df
        df = df.copy()
        for col_name, expr in self._pre_row_derived.items():
            _validate_arithmetic_expr(expr)
            df[col_name] = df.eval(expr)
            _log.debug("pre_row_derived: %s = %s", col_name, expr)
        return df

    @staticmethod
    def _convert_date_ordinal(df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Convert *col* (date) to integer days since 1970-01-01 stored as <col>_ord."""
        df[col] = pd.to_datetime(df[col])
        df[f"{col}_ord"] = (df[col] - _EPOCH).dt.days.astype(int)
        return df

    def _apply_derived_customer_features(
        self,
        agg_df: pd.DataFrame,
        raw_tx: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply derived customer feature expressions.

        Each expression is evaluated in the post-aggregation frame when all
        referenced identifiers are present there. Otherwise the expression is
        evaluated per-row on *raw_tx* (pre_row_derived columns already
        applied) and the per-customer mean is merged into *agg_df*.
        """
        for feat_name, expr in self._derived_customer_features.items():
            _validate_arithmetic_expr(expr)

            refs = _identifiers(expr)
            if all(r in agg_df.columns for r in refs):
                agg_df[feat_name] = agg_df.eval(expr)
                _log.debug("derived_customer_feature (post-agg): %s = %s", feat_name, expr)
            else:
                missing_in_agg = [r for r in refs if r not in agg_df.columns]
                missing_in_raw = [r for r in refs if r not in raw_tx.columns]
                if missing_in_raw:
                    raise ValueError(
                        f"derived_customer_feature '{feat_name}': expression '{expr}' "
                        f"references columns absent from raw transactions: {missing_in_raw}"
                    )
                _log.debug(
                    "derived_customer_feature (pre-row mean): %s = %s "
                    "(not in agg frame: %s)",
                    feat_name, expr, missing_in_agg,
                )
                per_row = raw_tx.eval(expr)
                per_cust = (
                    raw_tx[[self._customer_id_col]]
                    .assign(**{feat_name: per_row})
                    .groupby(self._customer_id_col)[feat_name]
                    .mean()
                    .reset_index()
                )
                agg_df = agg_df.merge(per_cust, on=self._customer_id_col, how="left")

        return agg_df

    def _validate_columns(
        self, df: pd.DataFrame, required: set[str], context: str
    ) -> None:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{context}: missing columns in DataFrame: {sorted(missing)}"
            )

    # ── public API ────────────────────────────────────────────────────────────

    def aggregate_customers(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Aggregate invoice rows to one summary row per customer.

        Steps:
        1. Apply ``pre_row_derived`` expressions per row.
        2. Group by ``customer_id_col`` using ``customer_aggregations``.
        3. Convert ``date_ordinal`` columns → ``<name>_ord`` integer days.
        4. Apply ``derived_customer_features`` (post-agg when possible, else
           per-row mean).

        Returns
        -------
        pd.DataFrame
            One row per customer containing ``customer_id_col`` and every
            column listed in ``customer_feature_cols``.
        """
        tx = transactions.copy()
        if self._date_col:
            tx[self._date_col] = pd.to_datetime(tx[self._date_col])
        tx = self._apply_pre_row_derived(tx)

        required_agg_cols = {spec["col"] for spec in self._customer_aggregations.values()}
        self._validate_columns(tx, required_agg_cols, "aggregate_customers")

        named_aggs: dict[str, pd.NamedAgg] = {}
        date_ordinal_results: list[str] = []

        for result_name, spec in self._customer_aggregations.items():
            named_aggs[result_name] = pd.NamedAgg(
                column=spec["col"], aggfunc=spec["agg"]
            )
            if spec.get("type") == "date_ordinal":
                date_ordinal_results.append(result_name)

        agg_df = (
            tx.groupby(self._customer_id_col)
            .agg(**named_aggs)
            .reset_index()
        )

        for col in date_ordinal_results:
            agg_df = self._convert_date_ordinal(agg_df, col)

        agg_df = self._apply_derived_customer_features(agg_df, tx)

        missing_feats = [c for c in self._customer_feature_cols if c not in agg_df.columns]
        if missing_feats:
            raise ValueError(
                f"aggregate_customers: customer_feature_cols absent after "
                f"aggregation: {missing_feats}"
            )

        return agg_df

    def aggregate_transactions(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Aggregate invoice line items to one row per (customer, invoice).

        Steps:
        1. Apply ``pre_row_derived`` expressions per row.
        2. Group by ``[customer_id_col, purchase_id_col]`` using
           ``transaction_aggregations``.
        3. Convert ``date_ordinal`` columns → ``<name>_ord`` integer days.

        Returns
        -------
        pd.DataFrame
            One row per invoice containing ``customer_id_col``,
            ``purchase_id_col``, and every column in
            ``transaction_feature_cols``.
        """
        tx = transactions.copy()
        tx = self._apply_pre_row_derived(tx)

        required_agg_cols = {spec["col"] for spec in self._transaction_aggregations.values()}
        self._validate_columns(tx, required_agg_cols, "aggregate_transactions")

        named_aggs: dict[str, pd.NamedAgg] = {}
        date_ordinal_results: list[str] = []

        for result_name, spec in self._transaction_aggregations.items():
            named_aggs[result_name] = pd.NamedAgg(
                column=spec["col"], aggfunc=spec["agg"]
            )
            if spec.get("type") == "date_ordinal":
                date_ordinal_results.append(result_name)

        agg_df = (
            tx.groupby([self._customer_id_col, self._purchase_id_col])
            .agg(**named_aggs)
            .reset_index()
        )

        for col in date_ordinal_results:
            agg_df = self._convert_date_ordinal(agg_df, col)

        missing_feats = [c for c in self._transaction_feature_cols if c not in agg_df.columns]
        if missing_feats:
            raise ValueError(
                f"aggregate_transactions: transaction_feature_cols absent after "
                f"aggregation: {missing_feats}"
            )

        return agg_df
