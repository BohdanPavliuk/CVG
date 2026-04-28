"""Evaluator class — orchestrates Level 1/2/3 fidelity metrics + reporting.

Schema-agnostic two-table evaluator. The schema (column roles, tail pairs,
aggregate-consistency targets) is declared in an ``EvaluatorMetadata``
object loaded from YAML — see ``evaluator.metadata``.

Limitations (intentional, per project scope):
  - Exactly two tables: one parent and one child related by a single FK.
  - Level-3 aggregate consistency supports ``sum`` aggregation only.
"""

from __future__ import annotations

import datetime as _dt
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from . import bivariate as _biv
from . import marginals as _marg
from . import plots as _plots
from . import relational as _rel
from . import reporting as _rep
from . import temporal as _temp
from .metadata import EvaluatorMetadata, TableSpec

logger = logging.getLogger(__name__)


class Evaluator:
    """Relational synthetic-data fidelity evaluator, metadata-driven.

    Evaluates a single synthetic method against real data across three levels:
      Level 1 — Marginals (per-column KS / Wasserstein / TVD)
      Level 2 — Bivariate fidelity (correlation matrices, tail dependence)
      Level 3 — Relational fidelity (cross-table aggregate consistency,
                cardinality distribution)
    """

    def __init__(
        self,
        real_parent: pd.DataFrame,
        real_child: pd.DataFrame,
        metadata: EvaluatorMetadata,
        random_state: int = 42,
    ) -> None:
        if not isinstance(metadata, EvaluatorMetadata):
            raise TypeError(
                "metadata must be an EvaluatorMetadata instance "
                "(use evaluator.metadata.load_metadata)."
            )
        self.metadata = metadata
        self._validate_schema(real_parent, real_child, label="real")
        self.real_parent = self._with_datetimes_parsed(real_parent, metadata.parent)
        self.real_child = self._with_datetimes_parsed(real_child, metadata.child)
        self.random_state = int(random_state)
        self.results: Optional[dict] = None

    @staticmethod
    def _with_datetimes_parsed(df: pd.DataFrame, spec: TableSpec) -> pd.DataFrame:
        out = df.copy()
        for col in spec.datetime_columns:
            if col in out.columns:
                out[col] = pd.to_datetime(out[col])
        return out

    def _validate_schema(self, parent_df: pd.DataFrame, child_df: pd.DataFrame,
                         label: str) -> None:
        p_spec = self.metadata.parent
        c_spec = self.metadata.child
        required_p = [p_spec.primary_key,
                      *p_spec.modeled_columns, *p_spec.derived_columns,
                      *p_spec.categorical_columns]
        required_c = [c_spec.primary_key, c_spec.foreign_key,
                      *c_spec.modeled_columns, *c_spec.derived_columns,
                      *c_spec.categorical_columns]
        missing_p = [c for c in required_p if c and c not in parent_df.columns]
        missing_c = [c for c in required_c if c and c not in child_df.columns]
        if missing_p or missing_c:
            raise ValueError(
                f"{label} data schema mismatch against metadata "
                f"{self.metadata.dataset_name!r}. "
                f"Missing columns in parent table {p_spec.name!r}: {missing_p}; "
                f"in child table {c_spec.name!r}: {missing_c}."
            )
        logger.info("Schema OK (%s): parent=%s [%d cols], child=%s [%d cols]",
                    label, p_spec.name, len(parent_df.columns),
                    c_spec.name, len(child_df.columns))

    def evaluate(self, synthetic_parent: pd.DataFrame,
                 synthetic_child: pd.DataFrame,
                 method_name: str) -> dict:
        """Run all three levels; store and return the nested result dict."""
        self._validate_schema(synthetic_parent, synthetic_child, label="synthetic")
        syn_p = self._with_datetimes_parsed(synthetic_parent, self.metadata.parent)
        syn_c = self._with_datetimes_parsed(synthetic_child, self.metadata.child)

        p_name = self.metadata.parent.name
        c_name = self.metadata.child.name
        logger.info("Evaluating method=%s | real %s=%d / %s=%d, syn %s=%d / %s=%d",
                    method_name,
                    p_name, len(self.real_parent), c_name, len(self.real_child),
                    p_name, len(syn_p), c_name, len(syn_c))

        l1 = self._evaluate_level_1(syn_p, syn_c)
        l1_temp = self._evaluate_temporal(syn_p, syn_c)
        l2 = self._evaluate_level_2(syn_p, syn_c)
        l3 = self._evaluate_level_3(syn_p, syn_c)
        summary = self._build_summary(l1, l1_temp, l2, l3)

        self.results = {
            "method_name": method_name,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "shapes": {
                f"n_{p_name}_real": len(self.real_parent),
                f"n_{c_name}_real": len(self.real_child),
                f"n_{p_name}_syn": len(syn_p),
                f"n_{c_name}_syn": len(syn_c),
            },
            "level_1_marginals": l1,
            "level_1_temporal": l1_temp,
            "level_2_bivariate": l2,
            "level_3_relational": l3,
            "summary": summary,
            "_syn_parent": syn_p,
            "_syn_child": syn_c,
        }
        return self.results

    def _evaluate_level_1(self, syn_p: pd.DataFrame, syn_c: pd.DataFrame) -> dict:
        p_spec = self.metadata.parent
        c_spec = self.metadata.child
        parent_marg = _marg.evaluate_marginals(
            self.real_parent, syn_p, p_spec.name,
            modeled_cols=list(p_spec.modeled_columns),
            derived_cols=list(p_spec.derived_columns),
            integer_cols=list(p_spec.integer_columns),
            categorical_cols=list(p_spec.categorical_columns),
        )
        child_marg = _marg.evaluate_marginals(
            self.real_child, syn_c, c_spec.name,
            modeled_cols=list(c_spec.modeled_columns),
            derived_cols=list(c_spec.derived_columns),
            integer_cols=list(c_spec.integer_columns),
            categorical_cols=list(c_spec.categorical_columns),
        )
        per_column = pd.concat([parent_marg, child_marg], ignore_index=True)
        per_column = per_column.sort_values(["table", "modeled", "column"],
                                            ascending=[True, False, True]).reset_index(drop=True)
        return {"per_column": per_column}

    def _evaluate_temporal(self, syn_p: pd.DataFrame, syn_c: pd.DataFrame) -> dict:
        p_spec = self.metadata.parent
        c_spec = self.metadata.child
        parent_temp = _temp.evaluate_temporal(
            self.real_parent, syn_p, p_spec.name, list(p_spec.datetime_columns))
        child_temp = _temp.evaluate_temporal(
            self.real_child, syn_c, c_spec.name, list(c_spec.datetime_columns))
        per_column = pd.concat([parent_temp, child_temp], ignore_index=True)
        return {"per_column": per_column}

    def _evaluate_level_2(self, syn_p: pd.DataFrame, syn_c: pd.DataFrame) -> dict:
        p_spec = self.metadata.parent
        c_spec = self.metadata.child
        p_cols = _dedupe_preserving_order(
            list(p_spec.modeled_columns) + list(p_spec.derived_columns))
        c_cols = _dedupe_preserving_order(
            list(c_spec.modeled_columns) + list(c_spec.derived_columns))

        real_parent_corr = _biv.spearman_matrix(self.real_parent, p_cols)
        syn_parent_corr = _biv.spearman_matrix(syn_p, p_cols)
        real_child_corr = _biv.spearman_matrix(self.real_child, c_cols)
        syn_child_corr = _biv.spearman_matrix(syn_c, c_cols)

        corr_stats = {
            p_spec.name: _biv.corr_diff_stats(real_parent_corr, syn_parent_corr),
            c_spec.name: _biv.corr_diff_stats(real_child_corr, syn_child_corr),
        }
        corr_long = pd.concat([
            _biv.corr_long_form(real_parent_corr, syn_parent_corr, p_spec.name),
            _biv.corr_long_form(real_child_corr, syn_child_corr, c_spec.name),
        ], ignore_index=True).sort_values(["table", "col_a", "col_b"]).reset_index(drop=True)

        tail_frames: list[pd.DataFrame] = []
        if self.metadata.parent_tail_pairs:
            tail_frames.append(_biv.tail_dependence_pairs(
                self.real_parent, syn_p, p_spec.name,
                [tuple(pair) for pair in self.metadata.parent_tail_pairs]))
        else:
            logger.info("Skipping Level-2 tail dependence for table %s: "
                        "no pairs declared in metadata.", p_spec.name)
        if self.metadata.child_tail_pairs:
            tail_frames.append(_biv.tail_dependence_pairs(
                self.real_child, syn_c, c_spec.name,
                [tuple(pair) for pair in self.metadata.child_tail_pairs]))
        else:
            logger.info("Skipping Level-2 tail dependence for table %s: "
                        "no pairs declared in metadata.", c_spec.name)
        tail = (pd.concat(tail_frames, ignore_index=True)
                if tail_frames else _empty_tail_dependence_df())

        return {
            "real_corr_parent": real_parent_corr, "syn_corr_parent": syn_parent_corr,
            "real_corr_child": real_child_corr, "syn_corr_child": syn_child_corr,
            "corr_stats": corr_stats,
            "correlations": corr_long,
            "tail_dependence": tail,
        }

    def _evaluate_level_3(self, syn_p: pd.DataFrame, syn_c: pd.DataFrame) -> dict:
        fk = self.metadata.child.foreign_key
        real_card = _rel.child_rows_per_parent(self.real_child, fk)
        syn_card = _rel.child_rows_per_parent(syn_c, fk)
        card = _rel.cardinality_stats(real_card, syn_card)

        metrics: list[tuple[str, float]] = [
            ("cardinality_ks", card["cardinality_ks"]),
            ("cardinality_mean_real", card["cardinality_mean_real"]),
            ("cardinality_mean_syn", card["cardinality_mean_syn"]),
            ("cardinality_median_real", card["cardinality_median_real"]),
            ("cardinality_median_syn", card["cardinality_median_syn"]),
        ]
        agg_cols = list(self.metadata.aggregate_consistency.columns)
        if not agg_cols:
            logger.info("Skipping Level-3 aggregate consistency: "
                        "no columns declared in metadata.")
        for col in agg_cols:
            real_stats = _rel.aggregate_inconsistency(
                self.real_parent, self.real_child, col, customer_id_col=fk)
            syn_stats = _rel.aggregate_inconsistency(
                syn_p, syn_c, col, customer_id_col=fk)
            for k, v in real_stats.items():
                metrics.append((f"agg_{k}_{col}_real", v))
            for k, v in syn_stats.items():
                metrics.append((f"agg_{k}_{col}_syn", v))
        per_metric = (pd.DataFrame(metrics, columns=["metric", "value"])
                      .sort_values("metric").reset_index(drop=True))
        return {
            "per_metric": per_metric,
            "real_cardinality": real_card,
            "syn_cardinality": syn_card,
        }

    def _build_summary(self, l1: dict, l1_temp: dict, l2: dict, l3: dict) -> dict:
        p_name = self.metadata.parent.name
        c_name = self.metadata.child.name

        per_col = l1["per_column"]
        ks_rows = per_col.dropna(subset=["ks"])
        mean_ks_p = float(ks_rows[ks_rows["table"] == p_name]["ks"].mean())
        mean_ks_c = float(ks_rows[ks_rows["table"] == c_name]["ks"].mean())

        td = l2["tail_dependence"]
        if len(td) and "ratio_upper" in td.columns:
            mean_up_p = float(td[td["table"] == p_name]["ratio_upper"].mean())
            mean_up_c = float(td[td["table"] == c_name]["ratio_upper"].mean())
        else:
            mean_up_p = float("nan")
            mean_up_c = float("nan")

        per_metric = l3["per_metric"].set_index("metric")["value"].to_dict()
        summary: dict[str, float] = {
            f"l1_mean_ks_{p_name}": mean_ks_p,
            f"l1_mean_ks_{c_name}": mean_ks_c,
            f"l2_frobenius_{p_name}": l2["corr_stats"][p_name]["frobenius_upper"],
            f"l2_frobenius_{c_name}": l2["corr_stats"][c_name]["frobenius_upper"],
            f"l2_mean_upper_ratio_{p_name}": mean_up_p,
            f"l2_mean_upper_ratio_{c_name}": mean_up_c,
            "l3_cardinality_ks": per_metric["cardinality_ks"],
        }
        for col in self.metadata.aggregate_consistency.columns:
            summary[f"l3_median_agg_inconsistency_{col}"] = per_metric.get(
                f"agg_median_abs_rel_error_{col}_syn", float("nan"))
            summary[f"l3_frac_over_10pct_{col}"] = per_metric.get(
                f"agg_frac_over_10pct_{col}_syn", float("nan"))

        for table_name, cols in (
            (p_name, self.metadata.parent.categorical_columns),
            (c_name, self.metadata.child.categorical_columns),
        ):
            for col in cols:
                row = per_col[(per_col["table"] == table_name)
                              & (per_col["column"] == col)]
                summary[f"l1_tvd_{col}_{table_name}"] = (
                    float(row["tvd"].iloc[0]) if not row.empty else float("nan"))

        temp_per_col = l1_temp["per_column"]
        for table_name, cols in (
            (p_name, self.metadata.parent.datetime_columns),
            (c_name, self.metadata.child.datetime_columns),
        ):
            for col in cols:
                row = temp_per_col[(temp_per_col["table"] == table_name)
                                   & (temp_per_col["column"] == col)]
                summary[f"l1_dow_tvd_{col}_{table_name}"] = (
                    float(row["tvd_dow"].iloc[0]) if not row.empty else float("nan"))
                summary[f"l1_month_tvd_{col}_{table_name}"] = (
                    float(row["tvd_month"].iloc[0]) if not row.empty else float("nan"))
        return summary

    def write_report(self, output_dir: Path) -> None:
        """Write CSVs + PNG figures + Markdown report, namespaced by method name."""
        if self.results is None:
            raise RuntimeError("Evaluator.write_report: call .evaluate() first")
        method_dir = Path(output_dir) / self.results["method_name"]
        metrics_dir = method_dir / "metrics"
        figures_dir = method_dir / "figures"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        _rep.write_csvs(self.results, metrics_dir)

        per_col = self.results["level_1_marginals"]["per_column"]
        ks_by_col = {(r.table, r.column): r.ks for r in per_col.itertuples()
                     if r.modeled and pd.notna(r.ks)}
        syn_p = self.results["_syn_parent"]
        syn_c = self.results["_syn_child"]

        dataset_name = self.metadata.dataset_name
        method_name = self.results.get("display_method_name") \
            or self.results.get("method_name")

        p_spec = self.metadata.parent
        c_spec = self.metadata.child
        _plots.plot_marginals(
            tables=[
                (p_spec.name, self.real_parent, syn_p, list(p_spec.modeled_columns)),
                (c_spec.name, self.real_child, syn_c, list(c_spec.modeled_columns)),
            ],
            ks_by_col=ks_by_col,
            heavy_tail_log_y=set(self.metadata.plots.heavy_tail_log_y),
            path=figures_dir / "level_1_marginals.png",
            dataset_name=dataset_name,
            method_name=method_name,
        )
        temp_per_col = self.results["level_1_temporal"]["per_column"]
        tvd_by_col = {(r.table, r.column): (r.tvd_dow, r.tvd_month)
                      for r in temp_per_col.itertuples()}
        _plots.plot_temporal_marginals(
            tables=[
                (p_spec.name, self.real_parent, syn_p, list(p_spec.datetime_columns)),
                (c_spec.name, self.real_child, syn_c, list(c_spec.datetime_columns)),
            ],
            tvd_by_col=tvd_by_col,
            path=figures_dir / "level_1_temporal.png",
            dataset_name=dataset_name,
            method_name=method_name,
        )
        l2 = self.results["level_2_bivariate"]
        _plots.plot_correlation_heatmaps(
            tables=[
                (p_spec.name, l2["real_corr_parent"], l2["syn_corr_parent"]),
                (c_spec.name, l2["real_corr_child"], l2["syn_corr_child"]),
            ],
            path=figures_dir / "level_2_correlation_heatmap.png",
            dataset_name=dataset_name,
            method_name=method_name,
        )
        _plots.plot_cardinality(
            self.results["level_3_relational"]["real_cardinality"],
            self.results["level_3_relational"]["syn_cardinality"],
            self.results["summary"]["l3_cardinality_ks"],
            figures_dir / "level_3_cardinality.png",
            parent_name=p_spec.name,
            child_name=c_spec.name,
            dataset_name=dataset_name,
            method_name=method_name,
        )

        _rep.write_markdown_report(self.results, self.metadata,
                                   method_dir / "report.md")
        logger.info("Evaluator.write_report: wrote %s", method_dir)


def _dedupe_preserving_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _empty_tail_dependence_df() -> pd.DataFrame:
    cols = [
        "table", "col_a", "col_b",
        "lambda_lower_real", "lambda_lower_syn", "ratio_lower",
        "lambda_upper_real", "lambda_upper_syn", "ratio_upper",
        "n_joint_lower_real", "n_joint_lower_syn",
        "n_joint_upper_real", "n_joint_upper_syn",
    ]
    return pd.DataFrame({c: [] for c in cols})
