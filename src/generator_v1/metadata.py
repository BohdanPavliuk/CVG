"""Metadata schema for the fully-modelled two-table vine-copula generator.

Declares a parent/child schema, per-column preprocessing flags, physical
constraints, and per-column kind hints (categorical, datetime). Every
declared modeled column flows through the vine; there is no broadcast,
empirical-sample, or post-vine derivation step. Validation raises
``ValueError`` naming the offending field on any failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


_SUPPORTED_CATEGORICAL_ENCODINGS: tuple[str, ...] = ("frequency_rank",)


@dataclass(frozen=True)
class ConstraintSpec:
    min: float | None = None
    round_to_int: bool = False


@dataclass(frozen=True)
class CategoricalSpec:
    column: str
    encoding: str


@dataclass(frozen=True)
class DatetimeSpec:
    column: str
    output_name: str


@dataclass(frozen=True)
class TableSpec:
    role: str
    name: str
    primary_key: str
    foreign_key: str | None
    clustering_features: tuple[str, ...]
    modeled_columns: tuple[str, ...]
    log_transform_columns: tuple[str, ...]
    integer_columns: tuple[str, ...]
    constraints: tuple[ConstraintSpec, ...]
    constraint_columns: tuple[str, ...]
    row_count_column: str | None
    categorical_columns: tuple[CategoricalSpec, ...]
    datetime_columns: tuple[DatetimeSpec, ...]
    primary_key_format: str | None
    output_columns: tuple[str, ...]

    @property
    def vine_feature_columns(self) -> tuple[str, ...]:
        """Columns the vine fits on this table — always ``modeled_columns``."""
        return self.modeled_columns

    @property
    def categorical_column_names(self) -> tuple[str, ...]:
        return tuple(c.column for c in self.categorical_columns)

    @property
    def datetime_column_names(self) -> tuple[str, ...]:
        return tuple(d.column for d in self.datetime_columns)

    @property
    def datetime_output_names(self) -> dict[str, str]:
        return {d.column: d.output_name for d in self.datetime_columns}

    @property
    def declared_columns(self) -> tuple[str, ...]:
        """Union of all column names declared for this table (modelled + decoded outputs)."""
        seen: list[str] = []
        candidates: list[str] = [self.primary_key]
        if self.foreign_key:
            candidates.append(self.foreign_key)
        candidates.extend(self.modeled_columns)
        for d in self.datetime_columns:
            candidates.append(d.output_name)
        for c in candidates:
            if c and c not in seen:
                seen.append(c)
        return tuple(seen)


@dataclass(frozen=True)
class ClusteringSpec:
    k_range: tuple[int, int]
    min_cluster_rows: int
    silhouette_sample_size: int | None = None


@dataclass(frozen=True)
class VineSpec:
    families: tuple[str, ...]
    selection_criterion: str


@dataclass(frozen=True)
class GeneratorMetadata:
    dataset_name: str
    parent: TableSpec
    child: TableSpec
    clustering: ClusteringSpec
    vine: VineSpec


def _as_tuple_of_str(xs: Any, field_name: str) -> tuple[str, ...]:
    if xs is None:
        return ()
    if not isinstance(xs, list):
        raise ValueError(f"{field_name}: expected list, got {type(xs).__name__}")
    return tuple(str(x) for x in xs)


def _parse_constraints(raw: Any, field_name: str) -> tuple[tuple[str, ConstraintSpec], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name}: expected mapping, got {type(raw).__name__}")
    out: list[tuple[str, ConstraintSpec]] = []
    for col, spec in raw.items():
        if not isinstance(spec, dict):
            raise ValueError(f"{field_name}.{col}: expected mapping with 'min' / 'round_to_int'")
        unknown_keys = set(spec) - {"min", "round_to_int"}
        if unknown_keys:
            raise ValueError(
                f"{field_name}.{col}: unknown keys {sorted(unknown_keys)}; "
                f"only 'min' and 'round_to_int' are supported."
            )
        min_val = spec.get("min")
        round_to_int = bool(spec.get("round_to_int", False))
        out.append((str(col), ConstraintSpec(
            min=(float(min_val) if min_val is not None else None),
            round_to_int=round_to_int,
        )))
    return tuple(out)


def _parse_categorical_columns(raw: Any, field_name: str) -> tuple[CategoricalSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{field_name}: expected list, got {type(raw).__name__}")
    out: list[CategoricalSpec] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{field_name}[{i}]: expected mapping with 'column' and 'encoding'")
        column = item.get("column")
        encoding = item.get("encoding")
        if column is None or encoding is None:
            raise ValueError(f"{field_name}[{i}]: 'column' and 'encoding' are required")
        encoding = str(encoding)
        if encoding not in _SUPPORTED_CATEGORICAL_ENCODINGS:
            raise ValueError(
                f"{field_name}[{i}].encoding: unsupported {encoding!r}; "
                f"supported: {list(_SUPPORTED_CATEGORICAL_ENCODINGS)}."
            )
        out.append(CategoricalSpec(column=str(column), encoding=encoding))
    return tuple(out)


def _parse_datetime_columns(raw: Any, field_name: str) -> tuple[DatetimeSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{field_name}: expected list, got {type(raw).__name__}")
    out: list[DatetimeSpec] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{field_name}[{i}]: expected mapping with 'column' and 'output_name'")
        column = item.get("column")
        output_name = item.get("output_name")
        if column is None or output_name is None:
            raise ValueError(f"{field_name}[{i}]: 'column' and 'output_name' are required")
        out.append(DatetimeSpec(column=str(column), output_name=str(output_name)))
    return tuple(out)


def _parse_table(raw: dict, role: str) -> TableSpec:
    if raw is None:
        raise ValueError(f"tables.{role}: missing")
    required = ["name", "primary_key", "modeled_columns", "output_columns"]
    if role == "parent":
        required.append("clustering_features")
    else:
        required.append("foreign_key")
    missing = [k for k in required if raw.get(k) is None]
    if missing:
        raise ValueError(f"tables.{role}: missing required fields: {missing}")

    prefix = f"tables.{role}"
    constraints = _parse_constraints(raw.get("constraints"), f"{prefix}.constraints")

    return TableSpec(
        role=role,
        name=str(raw["name"]),
        primary_key=str(raw["primary_key"]),
        foreign_key=(str(raw["foreign_key"]) if raw.get("foreign_key") else None),
        clustering_features=_as_tuple_of_str(
            raw.get("clustering_features"), f"{prefix}.clustering_features"),
        modeled_columns=_as_tuple_of_str(
            raw.get("modeled_columns"), f"{prefix}.modeled_columns"),
        log_transform_columns=_as_tuple_of_str(
            raw.get("log_transform_columns"), f"{prefix}.log_transform_columns"),
        integer_columns=_as_tuple_of_str(
            raw.get("integer_columns"), f"{prefix}.integer_columns"),
        constraints=tuple(c for _, c in constraints),
        constraint_columns=tuple(k for k, _ in constraints),
        row_count_column=(str(raw["row_count_column"])
                          if raw.get("row_count_column") else None),
        categorical_columns=_parse_categorical_columns(
            raw.get("categorical_columns"), f"{prefix}.categorical_columns"),
        datetime_columns=_parse_datetime_columns(
            raw.get("datetime_columns"), f"{prefix}.datetime_columns"),
        primary_key_format=(str(raw["primary_key_format"])
                            if raw.get("primary_key_format") else None),
        output_columns=_as_tuple_of_str(
            raw.get("output_columns"), f"{prefix}.output_columns"),
    )


def _parse_clustering(raw: Any) -> ClusteringSpec:
    if raw is None:
        raise ValueError("clustering: required")
    k_range_raw = raw.get("k_range")
    if (not isinstance(k_range_raw, (list, tuple)) or len(k_range_raw) != 2):
        raise ValueError("clustering.k_range: expected [low, high]")
    low, high = int(k_range_raw[0]), int(k_range_raw[1])
    if low < 2 or high < low:
        raise ValueError(f"clustering.k_range: invalid range [{low}, {high}]")
    min_cluster_rows = int(raw.get("min_cluster_rows", 50))
    sil_sample = raw.get("silhouette_sample_size")
    if sil_sample is not None:
        sil_sample = int(sil_sample)
        if sil_sample < 2:
            raise ValueError(
                f"clustering.silhouette_sample_size: must be >= 2, got {sil_sample}"
            )
    return ClusteringSpec(
        k_range=(low, high),
        min_cluster_rows=min_cluster_rows,
        silhouette_sample_size=sil_sample,
    )


def _parse_vine(raw: Any) -> VineSpec:
    if raw is None:
        raise ValueError("vine: required")
    families = _as_tuple_of_str(raw.get("families"), "vine.families")
    if not families:
        raise ValueError("vine.families: must list at least one family")
    selection_criterion = str(raw.get("selection_criterion", "mbicv"))
    return VineSpec(families=families, selection_criterion=selection_criterion)


def _validate_table(table: TableSpec) -> None:
    prefix = f"tables.{table.role}"
    declared = set(table.declared_columns)
    modeled = set(table.modeled_columns)
    cat_names = set(table.categorical_column_names)
    dt_names = set(table.datetime_column_names)
    int_names = set(table.integer_columns)

    # parent: clustering_features ⊆ modeled_columns
    if table.role == "parent":
        unknown_cf = [c for c in table.clustering_features if c not in modeled]
        if unknown_cf:
            raise ValueError(
                f"{prefix}.clustering_features: columns not in modeled_columns: "
                f"{unknown_cf}."
            )

    # log_transform_columns ⊆ modeled_columns
    unknown_log = [c for c in table.log_transform_columns if c not in modeled]
    if unknown_log:
        raise ValueError(
            f"{prefix}.log_transform_columns: columns not in modeled_columns: "
            f"{unknown_log}."
        )

    # integer_columns ⊆ declared
    unknown_int = [c for c in table.integer_columns if c not in declared]
    if unknown_int:
        raise ValueError(
            f"{prefix}.integer_columns: columns not declared on table: {unknown_int}."
        )

    # constraints reference declared columns
    unknown_con = [c for c in table.constraint_columns if c not in declared]
    if unknown_con:
        raise ValueError(
            f"{prefix}.constraints: columns not declared on table: {unknown_con}."
        )

    # row_count_column must be in integer_columns (parent only)
    if table.role == "parent" and table.row_count_column is not None:
        if table.row_count_column not in table.integer_columns:
            raise ValueError(
                f"{prefix}.row_count_column: must be listed in integer_columns; "
                f"got {table.row_count_column!r}, integer_columns="
                f"{list(table.integer_columns)}."
            )

    # categorical_columns: each column must be in modeled_columns and integer_columns
    for cat in table.categorical_columns:
        if cat.column not in modeled:
            raise ValueError(
                f"{prefix}.categorical_columns: {cat.column!r} not in modeled_columns."
            )
        if cat.column not in int_names:
            raise ValueError(
                f"{prefix}.categorical_columns: {cat.column!r} must also appear "
                f"in integer_columns (after dequantization-and-floor it is integer-valued)."
            )

    # datetime_columns: each column must be in modeled_columns
    for dt in table.datetime_columns:
        if dt.column not in modeled:
            raise ValueError(
                f"{prefix}.datetime_columns: {dt.column!r} not in modeled_columns."
            )

    # disjoint categorical/datetime
    overlap = cat_names & dt_names
    if overlap:
        raise ValueError(
            f"{prefix}: columns appear in both categorical_columns and "
            f"datetime_columns: {sorted(overlap)}."
        )

    # output_columns ⊆ declared
    unknown_out = [c for c in table.output_columns if c not in declared]
    if unknown_out:
        raise ValueError(
            f"{prefix}.output_columns: columns not declared on table: "
            f"{unknown_out}. Declared: {sorted(declared)}."
        )


def _validate_cross_table(parent: TableSpec, child: TableSpec) -> None:
    if child.foreign_key is None:
        raise ValueError("tables.child.foreign_key: required")
    if child.foreign_key != parent.primary_key:
        raise ValueError(
            f"tables.child.foreign_key ({child.foreign_key!r}) must equal "
            f"tables.parent.primary_key ({parent.primary_key!r})."
        )


def load_generator_metadata(path: Path) -> GeneratorMetadata:
    """Parse and validate the v1 generator metadata YAML at ``path``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"metadata {path}: top-level must be a mapping")

    dataset_name = raw.get("dataset_name")
    if not dataset_name:
        raise ValueError("dataset_name: required.")

    tables = raw.get("tables")
    if not isinstance(tables, dict):
        raise ValueError("tables: required mapping with 'parent' and 'child' entries.")
    missing_roles = [r for r in ("parent", "child") if r not in tables]
    if missing_roles:
        raise ValueError(
            f"tables: missing roles {missing_roles}; both 'parent' and 'child' required."
        )

    parent = _parse_table(tables["parent"], "parent")
    child = _parse_table(tables["child"], "child")

    _validate_cross_table(parent, child)
    _validate_table(parent)
    _validate_table(child)

    clustering = _parse_clustering(raw.get("clustering"))
    vine = _parse_vine(raw.get("vine"))

    return GeneratorMetadata(
        dataset_name=str(dataset_name),
        parent=parent,
        child=child,
        clustering=clustering,
        vine=vine,
    )


def metadata_to_dict(md: GeneratorMetadata) -> dict[str, Any]:
    """Serialise a ``GeneratorMetadata`` to a plain-dict form for YAML dump/reload."""

    def _table(t: TableSpec) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": t.name,
            "primary_key": t.primary_key,
        }
        if t.foreign_key is not None:
            d["foreign_key"] = t.foreign_key
        if t.clustering_features:
            d["clustering_features"] = list(t.clustering_features)
        if t.modeled_columns:
            d["modeled_columns"] = list(t.modeled_columns)
        if t.log_transform_columns:
            d["log_transform_columns"] = list(t.log_transform_columns)
        if t.integer_columns:
            d["integer_columns"] = list(t.integer_columns)
        if t.constraint_columns:
            d["constraints"] = {
                col: {k: v for k, v in (
                    ("min", c.min), ("round_to_int", c.round_to_int)
                ) if v is not None and v is not False}
                for col, c in zip(t.constraint_columns, t.constraints)
            }
        if t.row_count_column is not None:
            d["row_count_column"] = t.row_count_column
        if t.categorical_columns:
            d["categorical_columns"] = [
                {"column": c.column, "encoding": c.encoding}
                for c in t.categorical_columns
            ]
        if t.datetime_columns:
            d["datetime_columns"] = [
                {"column": x.column, "output_name": x.output_name}
                for x in t.datetime_columns
            ]
        if t.primary_key_format is not None:
            d["primary_key_format"] = t.primary_key_format
        d["output_columns"] = list(t.output_columns)
        return d

    return {
        "dataset_name": md.dataset_name,
        "tables": {
            "parent": _table(md.parent),
            "child": _table(md.child),
        },
        "clustering": {
            "k_range": list(md.clustering.k_range),
            "min_cluster_rows": md.clustering.min_cluster_rows,
            **({"silhouette_sample_size": md.clustering.silhouette_sample_size}
               if md.clustering.silhouette_sample_size is not None else {}),
        },
        "vine": {
            "families": list(md.vine.families),
            "selection_criterion": md.vine.selection_criterion,
        },
    }
