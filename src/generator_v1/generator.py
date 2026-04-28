"""Metadata-driven two-table vine-copula generator.

Three-artifact pipeline:
  Artifact 1 — parent-level vine over the declared ``modeled_columns``.
  Artifact 2 — log1p + StandardScaler + K-means on the declared
               ``clustering_features`` (a strict subset of modeled_columns).
  Artifact 3 — one child-level vine per parent cluster, on the declared
               child ``modeled_columns``.

Every column declared in ``modeled_columns`` flows through the vine.
Categorical columns are dequantized to floats (frequency-rank encoded
index plus U(0,1) noise) before PIT and decoded back to labels after
inverse PIT. Datetime columns are converted to float days from a per-
table origin and decoded back to ``pd.Timestamp`` after sampling.
"""

from __future__ import annotations

import datetime as _dt
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyvinecopulib as pv

from . import artifacts as _artifacts
from . import clustering as _clustering
from . import features as _features
from . import vine as _vine
from .metadata import (
    ConstraintSpec,
    GeneratorMetadata,
    TableSpec,
    load_generator_metadata,
    metadata_to_dict,
)

logger = logging.getLogger(__name__)


def _vine_discrete_cols(table: TableSpec) -> list[str]:
    """Plain integer columns (excluding categoricals) inside the vine feature set."""
    vine_features = set(table.vine_feature_columns)
    cat = set(table.categorical_column_names)
    return [c for c in table.integer_columns if c in vine_features and c not in cat]


def _table_datetime_origin(df: pd.DataFrame, table: TableSpec) -> Optional[pd.Timestamp]:
    """Per-table date origin: minimum across all ``datetime_columns`` on the table."""
    if not table.datetime_columns:
        return None
    mins: list[pd.Timestamp] = []
    for dt in table.datetime_columns:
        col = pd.to_datetime(df[dt.column])
        mins.append(col.min())
    return min(mins)


def _apply_constraints(df: pd.DataFrame,
                       cols: tuple[str, ...],
                       specs: tuple[ConstraintSpec, ...]) -> None:
    """Apply per-column physical constraints in place: round first, then clip."""
    for col, spec in zip(cols, specs):
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if spec.round_to_int:
            df[col] = np.round(df[col])
        if spec.min is not None:
            df[col] = df[col].clip(lower=spec.min)
        if spec.round_to_int:
            df[col] = df[col].astype(int)


class Generator:
    """Metadata-driven three-artifact vine-copula generator."""

    def __init__(self, metadata: GeneratorMetadata, random_state: int = 42) -> None:
        self.metadata = metadata
        self.random_state = int(random_state)

        self.scaler_pipeline = None
        self.kmeans = None
        self.best_k: Optional[int] = None
        self.silhouette_scores: Optional[dict[int, float]] = None
        self.copula_parent: Optional[dict] = None
        self.copula_per_cluster: Optional[dict[int, dict]] = None
        self.cluster_sizes_parent: Optional[dict[int, int]] = None
        self.cluster_sizes_child: Optional[dict[int, int]] = None
        self.cluster_profiles: Optional[dict[int, dict[str, float]]] = None
        self.fit_timestamp_utc: Optional[str] = None

    def is_fitted(self) -> bool:
        """Return True iff all three artifacts have been fit."""
        return (self.kmeans is not None
                and self.copula_parent is not None
                and self.copula_per_cluster is not None)

    def _validate_input_schema(self,
                               parent: Optional[pd.DataFrame],
                               child: Optional[pd.DataFrame],
                               context: str) -> None:
        """Check input DataFrames contain the columns the metadata requires."""
        p_meta = self.metadata.parent
        c_meta = self.metadata.child

        required_parent = [p_meta.primary_key, *p_meta.modeled_columns]
        if parent is not None:
            missing_p = [c for c in required_parent if c not in parent.columns]
            if missing_p:
                raise ValueError(
                    f"{context}: parent DataFrame missing required columns "
                    f"(declared in metadata for {p_meta.name!r}): {missing_p}. "
                    f"Got columns: {list(parent.columns)}."
                )

        required_child = [c_meta.foreign_key, *c_meta.modeled_columns]
        if child is not None:
            missing_c = [c for c in required_child if c not in child.columns]
            if missing_c:
                raise ValueError(
                    f"{context}: child DataFrame missing required columns "
                    f"(declared in metadata for {c_meta.name!r}): {missing_c}. "
                    f"Got columns: {list(child.columns)}."
                )

    def fit(self, parent: pd.DataFrame, child: pd.DataFrame) -> "Generator":
        """Fit Artifact 2, Artifact 1, Artifact 3 from real parent/child frames."""
        self._validate_input_schema(parent, child, context="fit")
        p = self.metadata.parent
        c = self.metadata.child
        logger.info(
            "Schema: parent=%s (pk=%s), child=%s (pk=%s, fk=%s), row_count=%s",
            p.name, p.primary_key, c.name, c.primary_key,
            c.foreign_key, p.row_count_column,
        )
        logger.info("Generator.fit: %d %s, %d %s",
                    len(parent), p.name, len(child), c.name)

        parent_origin = _table_datetime_origin(parent, p)
        child_origin = _table_datetime_origin(child, c)
        if parent_origin is not None:
            logger.info("Parent datetime origin: %s", parent_origin)
        if child_origin is not None:
            logger.info("Child datetime origin: %s", child_origin)

        X_cluster = parent[list(p.clustering_features)].to_numpy(dtype=float)

        logger.info("Fitting Artifact 2: scaler + K-means (k_range=%s)",
                    self.metadata.clustering.k_range)
        self.scaler_pipeline, X_scaled = _features.fit_scaler(X_cluster)
        k_low, k_high = self.metadata.clustering.k_range
        km_res = _clustering.fit_kmeans_with_silhouette(
            X_scaled,
            range(k_low, k_high + 1),
            self.random_state,
            silhouette_sample_size=self.metadata.clustering.silhouette_sample_size,
        )
        self.kmeans = km_res["best_model"]
        self.best_k = km_res["best_k"]
        self.silhouette_scores = km_res["silhouette_scores"]
        parent_labels = km_res["labels"]

        logger.info("Fitting Artifact 1: %s vine on modeled_columns", p.name)
        self.copula_parent = _vine.fit_vine(
            df=parent[list(p.modeled_columns)].copy(),
            feature_names=list(p.modeled_columns),
            log_cols=list(p.log_transform_columns),
            discrete_cols=_vine_discrete_cols(p),
            categorical_cols=list(p.categorical_column_names),
            datetime_cols=list(p.datetime_column_names),
            datetime_origin=parent_origin,
            datetime_output_names=p.datetime_output_names,
            families=self.metadata.vine.families,
            selection_criterion=self.metadata.vine.selection_criterion,
            random_state=self.random_state,
        )

        label_by_parent = pd.Series(
            parent_labels,
            index=parent[p.primary_key].to_numpy(),
            name="cluster",
        )
        merged = child.merge(
            label_by_parent.rename("cluster"),
            left_on=c.foreign_key, right_index=True, how="left",
        )

        self.cluster_sizes_parent = {
            int(k): int((parent_labels == k).sum())
            for k in sorted(set(parent_labels))
        }
        self.cluster_sizes_child = {
            int(k): int((merged["cluster"] == k).sum())
            for k in sorted(set(parent_labels))
        }

        logger.info("Fitting Artifact 3: per-cluster %s vines", c.name)
        self.copula_per_cluster = {}
        min_rows = self.metadata.clustering.min_cluster_rows
        child_discrete = _vine_discrete_cols(c)
        for k in sorted(self.cluster_sizes_parent):
            sub_idx = merged["cluster"] == k
            sub = merged.loc[sub_idx, list(c.modeled_columns)]
            n = len(sub)
            if n < min_rows:
                logger.warning(
                    "Cluster %d: only %d %s rows (< min_cluster_rows=%d) — skipping",
                    k, n, c.name, min_rows,
                )
                continue
            logger.info("Cluster %d: fitting vine on %d %s rows", k, n, c.name)
            self.copula_per_cluster[int(k)] = _vine.fit_vine(
                df=sub,
                feature_names=list(c.modeled_columns),
                log_cols=list(c.log_transform_columns),
                discrete_cols=child_discrete,
                categorical_cols=list(c.categorical_column_names),
                datetime_cols=list(c.datetime_column_names),
                datetime_origin=child_origin,
                datetime_output_names=c.datetime_output_names,
                families=self.metadata.vine.families,
                selection_criterion=self.metadata.vine.selection_criterion,
                random_state=self.random_state + int(k) + 1,
            )

        cluster_profile_df = parent[[p.primary_key, *p.clustering_features]].copy()
        cluster_profile_df["cluster"] = parent_labels
        self.cluster_profiles = {
            int(k): {col: float(cluster_profile_df.loc[cluster_profile_df["cluster"] == k, col].mean())
                     for col in p.clustering_features}
            for k in sorted(set(parent_labels))
        }
        for k in sorted(self.cluster_profiles):
            prof = self.cluster_profiles[k]
            logger.info("Cluster %d profile (n=%d %s): %s",
                        k, self.cluster_sizes_parent[k], p.name,
                        ", ".join(f"{col}={v:.1f}" for col, v in prof.items()))

        self.fit_timestamp_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        logger.info("Generator.fit: done at %s", self.fit_timestamp_utc)
        return self

    def _build_manifest(self) -> dict:
        """Assemble the manifest dict (does not write)."""
        return {
            "fit_timestamp_utc": self.fit_timestamp_utc,
            "random_state": self.random_state,
            "pyvinecopulib_version": pv.__version__,
            "metadata": metadata_to_dict(self.metadata),
            "parent_vine": {
                "feature_names": list(self.copula_parent["feature_names"]),
                "log_cols": list(self.copula_parent["log_cols"]),
                "categorical_cols": list(self.copula_parent["categorical_cols"]),
                "datetime_cols": list(self.copula_parent["datetime_cols"]),
                "datetime_origin_iso": self.copula_parent["datetime_origin_iso"],
                "summary": self.copula_parent["summary"],
            },
            "clustering_fit": {
                "best_k": int(self.best_k),
                "silhouette_scores": {int(k): float(v)
                                      for k, v in self.silhouette_scores.items()},
                "cluster_sizes_parent": {int(k): int(v)
                                         for k, v in self.cluster_sizes_parent.items()},
                "cluster_sizes_child": {int(k): int(v)
                                        for k, v in self.cluster_sizes_child.items()},
                "cluster_profiles": {
                    int(k): {col: float(v) for col, v in prof.items()}
                    for k, prof in self.cluster_profiles.items()
                },
            },
            "per_cluster_vines": {
                int(k): {
                    "n_rows_fit": int(self.cluster_sizes_child[int(k)]),
                    "feature_names": list(self.copula_per_cluster[k]["feature_names"]),
                    "categorical_cols": list(self.copula_per_cluster[k]["categorical_cols"]),
                    "datetime_cols": list(self.copula_per_cluster[k]["datetime_cols"]),
                    "datetime_origin_iso": self.copula_per_cluster[k]["datetime_origin_iso"],
                    "summary": self.copula_per_cluster[k]["summary"],
                }
                for k in sorted(self.copula_per_cluster)
            },
        }

    def save(self, output_dir: Path) -> None:
        """Persist scaler+kmeans, parent vine, per-cluster vines, and manifest."""
        if not self.is_fitted():
            raise RuntimeError("Generator.save: not fitted — call .fit() first")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        _artifacts.save_kmeans_bundle(
            self.scaler_pipeline, self.kmeans,
            list(self.metadata.parent.clustering_features),
            output_dir / "kmeans.joblib",
        )
        _artifacts.save_vine_bundle(self.copula_parent,
                                    output_dir / "copula_parent.json")

        per_cluster_dir = output_dir / "copula_per_cluster"
        per_cluster_dir.mkdir(parents=True, exist_ok=True)
        for k in sorted(self.copula_per_cluster):
            _artifacts.save_vine_bundle(
                self.copula_per_cluster[k],
                per_cluster_dir / f"cluster_{int(k)}.json",
            )

        _artifacts.write_manifest(output_dir / "artifact_manifest.yml",
                                  self._build_manifest())
        logger.info("Generator.save: wrote artifacts to %s", output_dir)

    @classmethod
    def load(cls, input_dir: Path) -> "Generator":
        """Reconstruct a fitted Generator from a directory saved by .save()."""
        input_dir = Path(input_dir)
        manifest = _artifacts.read_manifest(input_dir / "artifact_manifest.yml")

        md_dict = manifest.get("metadata")
        if md_dict is None:
            raise ValueError(
                f"{input_dir / 'artifact_manifest.yml'}: missing 'metadata' key."
            )
        tmp_yaml = input_dir / "_loaded_metadata.yml"
        _artifacts.write_manifest(tmp_yaml, md_dict)
        try:
            md = load_generator_metadata(tmp_yaml)
        finally:
            tmp_yaml.unlink(missing_ok=True)

        gen = cls(metadata=md, random_state=int(manifest["random_state"]))

        km_bundle = _artifacts.load_kmeans_bundle(input_dir / "kmeans.joblib")
        gen.scaler_pipeline = km_bundle["scaler_pipeline"]
        gen.kmeans = km_bundle["kmeans"]

        cf = manifest["clustering_fit"]
        gen.best_k = int(cf["best_k"])
        gen.silhouette_scores = {int(k): float(v)
                                 for k, v in cf["silhouette_scores"].items()}
        gen.cluster_sizes_parent = {int(k): int(v)
                                    for k, v in cf["cluster_sizes_parent"].items()}
        gen.cluster_sizes_child = {int(k): int(v)
                                   for k, v in cf["cluster_sizes_child"].items()}
        gen.cluster_profiles = {
            int(k): {col: float(v) for col, v in prof.items()}
            for k, prof in cf["cluster_profiles"].items()
        }
        gen.fit_timestamp_utc = manifest["fit_timestamp_utc"]

        gen.copula_parent = _artifacts.load_vine_bundle(
            input_dir / "copula_parent.json"
        )

        gen.copula_per_cluster = {}
        per_cluster_dir = input_dir / "copula_per_cluster"
        for k in sorted(manifest["per_cluster_vines"]):
            gen.copula_per_cluster[int(k)] = _artifacts.load_vine_bundle(
                per_cluster_dir / f"cluster_{int(k)}.json"
            )

        logger.info("Generator.load: restored fitted generator from %s", input_dir)
        return gen

    def generate(self,
                 n_parent: Optional[int] = None,
                 scale: Optional[float] = None,
                 real_parent: Optional[pd.DataFrame] = None,
                 real_child: Optional[pd.DataFrame] = None,
                 random_state: int = 42,
                 synthetic_pk_start: int = 100_000) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate synthetic (parent, child) tables from the fitted artifacts.

        Note: categorical and datetime columns are modelled independently in
        the parent and child vines. Synthetic transactions under a synthetic
        parent may therefore have categorical values or aggregate-style
        values that do not agree at the level of individual synthetic parent
        rows. This is an intentional consequence of the "every column goes
        through the vine" design: cross-table consistency at the row level
        is sacrificed in exchange for a fully copula-modelled dependence
        structure. SDV's HMA baseline makes analogous compromises through
        its RCPA extended-column parameterization. Both pipelines are
        evaluated on marginal and pairwise fidelity metrics (KS, Spearman,
        Frobenius, tail-fidelity, TVD), not on per-row identity
        preservation.
        """
        if not self.is_fitted():
            raise RuntimeError(
                "Generator.generate: not fitted — call .fit() or .load() first"
            )
        if n_parent is not None and scale is not None:
            raise ValueError("pass only one of n_parent / scale")
        if n_parent is None and scale is None:
            scale = 1.0
        if n_parent is not None:
            n = int(n_parent)
        else:
            if real_parent is None:
                raise ValueError("scale= requires real_parent for sizing")
            n = int(round(float(scale) * len(real_parent)))

        p = self.metadata.parent
        c = self.metadata.child
        logger.info(
            "Schema: parent=%s (pk=%s), child=%s (pk=%s, fk=%s), row_count=%s",
            p.name, p.primary_key, c.name, c.primary_key,
            c.foreign_key, p.row_count_column,
        )
        logger.info("Generating %d synthetic %s rows (n_parent=%s, scale=%s)",
                    n, p.name, n_parent, scale)

        p_df = _vine.sample_to_output_frame(
            self.copula_parent, n=n, base_seed=int(random_state),
        )
        _apply_constraints(p_df, p.constraint_columns, p.constraints)

        cluster_input = p_df[list(p.clustering_features)].to_numpy(dtype=float)
        X_scaled = self.scaler_pipeline.transform(cluster_input)
        syn_labels = self.kmeans.predict(X_scaled).astype(int)

        all_clusters = sorted(set(self.cluster_sizes_parent) | set(syn_labels.tolist()))
        for k in all_clusters:
            real_n = int(self.cluster_sizes_parent.get(k, 0))
            syn_n = int((syn_labels == k).sum())
            logger.info("Cluster %d: real=%d, synthetic=%d", k, real_n, syn_n)

        syn_parent_ids = np.arange(n, dtype=int) + int(synthetic_pk_start)
        p_df.insert(0, p.primary_key, syn_parent_ids)
        p_df["_cluster"] = syn_labels

        if p.row_count_column is None:
            raise RuntimeError(
                "metadata.parent.row_count_column is required for generation "
                "but was not declared."
            )

        child_frames: list[pd.DataFrame] = []
        for k in sorted(set(syn_labels.tolist())):
            mask = syn_labels == k
            if k not in self.copula_per_cluster:
                raise RuntimeError(
                    f"Synthetic cluster {k} has {int(mask.sum())} {p.name} rows but "
                    f"no fitted {c.name} vine exists for it (was skipped at fit time)."
                )
            n_per = p_df.loc[mask, p.row_count_column].to_numpy()
            total_rows = int(n_per.sum())
            if total_rows == 0:
                continue
            cdf = _vine.sample_to_output_frame(
                self.copula_per_cluster[k],
                n=total_rows,
                base_seed=int(random_state) + 1000 * (int(k) + 1),
            )
            _apply_constraints(cdf, c.constraint_columns, c.constraints)
            cdf[c.foreign_key] = np.repeat(
                p_df.loc[mask, p.primary_key].to_numpy(), n_per
            )
            child_frames.append(cdf)

        child_df = pd.concat(child_frames, ignore_index=True)

        if c.primary_key_format is not None:
            child_df[c.primary_key] = [
                c.primary_key_format.format(i=i) for i in range(len(child_df))
            ]

        missing_parent_out = [col for col in p.output_columns if col not in p_df.columns]
        missing_child_out = [col for col in c.output_columns if col not in child_df.columns]
        if missing_parent_out:
            raise RuntimeError(
                f"generate: parent output_columns not produced by pipeline: "
                f"{missing_parent_out}. Available: {sorted(p_df.columns)}."
            )
        if missing_child_out:
            raise RuntimeError(
                f"generate: child output_columns not produced by pipeline: "
                f"{missing_child_out}. Available: {sorted(child_df.columns)}."
            )

        parent_out = p_df[list(p.output_columns)].copy()
        child_out = child_df[list(c.output_columns)].copy()

        parent_ids = set(parent_out[p.primary_key].tolist())
        orphan = set(child_out[c.foreign_key].tolist()) - parent_ids
        assert not orphan, (
            f"FK violation: {len(orphan)} orphan {c.foreign_key} in synthetic {c.name}"
        )
        assert len(parent_out) == n, (
            f"{p.name} count mismatch: {len(parent_out)} != {n}"
        )
        assert int(p_df[p.row_count_column].sum()) == len(child_out), (
            f"{p.row_count_column}.sum() != len(synthetic_{c.name})"
        )
        assert not parent_out.isna().any().any(), f"NaNs in synthetic {p.name}"
        assert not child_out.isna().any().any(), f"NaNs in synthetic {c.name}"

        for col, spec in zip(p.constraint_columns, p.constraints):
            if (spec.min is not None and spec.min > 0
                    and col in parent_out.columns
                    and pd.api.types.is_numeric_dtype(parent_out[col])):
                assert (parent_out[col] > 0).all(), (
                    f"non-positive values in {p.name}.{col}"
                )
        for col, spec in zip(c.constraint_columns, c.constraints):
            if (spec.min is not None and spec.min > 0
                    and col in child_out.columns
                    and pd.api.types.is_numeric_dtype(child_out[col])):
                assert (child_out[col] > 0).all(), (
                    f"non-positive values in {c.name}.{col}"
                )
        logger.info("Generate validation: FK, sizes, NaN, positivity — OK")

        return parent_out, child_out


__all__ = ["Generator", "GeneratorMetadata", "load_generator_metadata"]
