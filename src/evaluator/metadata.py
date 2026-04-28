"""Metadata schema for the schema-agnostic two-table evaluator.

Parses a YAML file declaring a parent table and a child table, the columns
to evaluate on each, and the column pairs / aggregation targets used by
Level-2 tail dependence and Level-3 aggregate consistency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TableSpec:
    name: str
    primary_key: str
    modeled_columns: tuple[str, ...]
    derived_columns: tuple[str, ...]
    integer_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    datetime_columns: tuple[str, ...]
    foreign_key: str | None = None

    @property
    def all_numeric_columns(self) -> tuple[str, ...]:
        seen: list[str] = []
        for c in (*self.modeled_columns, *self.derived_columns, *self.integer_columns):
            if c not in seen:
                seen.append(c)
        return tuple(seen)

    @property
    def declared_columns(self) -> tuple[str, ...]:
        """Union of all columns declared for this table (used for validation)."""
        seen: list[str] = []
        for c in (self.primary_key, *(self.foreign_key and [self.foreign_key] or []),
                  *self.modeled_columns, *self.derived_columns,
                  *self.integer_columns, *self.categorical_columns,
                  *self.datetime_columns):
            if c and c not in seen:
                seen.append(c)
        return tuple(seen)


@dataclass(frozen=True)
class AggregateConsistencySpec:
    columns: tuple[str, ...]
    aggregation: str = "sum"


@dataclass(frozen=True)
class PlotsSpec:
    heavy_tail_log_y: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluatorMetadata:
    dataset_name: str
    parent: TableSpec
    child: TableSpec
    parent_tail_pairs: tuple[tuple[str, str], ...]
    child_tail_pairs: tuple[tuple[str, str], ...]
    aggregate_consistency: AggregateConsistencySpec
    plots: PlotsSpec = field(default_factory=PlotsSpec)


def _as_tuple_of_str(xs: Any, field_name: str) -> tuple[str, ...]:
    if xs is None:
        return ()
    if not isinstance(xs, list):
        raise ValueError(f"{field_name}: expected list, got {type(xs).__name__}")
    return tuple(str(x) for x in xs)


def _parse_table(raw: dict, role: str) -> TableSpec:
    if raw is None:
        raise ValueError(f"tables.{role}: missing")
    required = ["name", "primary_key", "modeled_columns"]
    missing = [k for k in required if raw.get(k) is None]
    if missing:
        raise ValueError(f"tables.{role}: missing required fields: {missing}")
    return TableSpec(
        name=str(raw["name"]),
        primary_key=str(raw["primary_key"]),
        foreign_key=(str(raw["foreign_key"]) if raw.get("foreign_key") else None),
        modeled_columns=_as_tuple_of_str(raw.get("modeled_columns"), f"tables.{role}.modeled_columns"),
        derived_columns=_as_tuple_of_str(raw.get("derived_columns"), f"tables.{role}.derived_columns"),
        integer_columns=_as_tuple_of_str(raw.get("integer_columns"), f"tables.{role}.integer_columns"),
        categorical_columns=_as_tuple_of_str(raw.get("categorical_columns"), f"tables.{role}.categorical_columns"),
        datetime_columns=_as_tuple_of_str(raw.get("datetime_columns"), f"tables.{role}.datetime_columns"),
    )


def _parse_tail_pairs(raw: Any, role: str, table: TableSpec) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"tail_pairs.{role}: expected list of [a, b] pairs")
    valid = set(table.all_numeric_columns)
    pairs: list[tuple[str, str]] = []
    unknown: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"tail_pairs.{role}: each entry must be a 2-element list, got {item!r}")
        a, b = str(item[0]), str(item[1])
        if a not in valid or b not in valid:
            unknown.append((a, b))
        pairs.append((a, b))
    if unknown:
        raise ValueError(
            f"tail_pairs.{role}: references columns not declared in "
            f"table {table.name!r}: {unknown}. Declared numeric columns: "
            f"{list(valid)}."
        )
    return tuple(pairs)


def _parse_aggregate_consistency(raw: Any,
                                 parent: TableSpec,
                                 child: TableSpec) -> AggregateConsistencySpec:
    if raw is None:
        return AggregateConsistencySpec(columns=(), aggregation="sum")
    columns = _as_tuple_of_str(raw.get("columns"), "aggregate_consistency.columns")
    aggregation = str(raw.get("aggregation", "sum"))
    if aggregation != "sum":
        raise ValueError(
            f"aggregate_consistency.aggregation: only 'sum' is supported, "
            f"got {aggregation!r}."
        )
    parent_valid = set(parent.all_numeric_columns)
    child_valid = set(child.all_numeric_columns)
    missing_in_child = [c for c in columns if c not in child_valid]
    missing_in_parent = [c for c in columns if c not in parent_valid]
    if missing_in_child or missing_in_parent:
        raise ValueError(
            "aggregate_consistency.columns: each column must be declared on "
            "BOTH tables (parent stores the pre-aggregated value; child "
            "stores the atomic values summed). "
            f"Missing on parent {parent.name!r}: {missing_in_parent}; "
            f"missing on child {child.name!r}: {missing_in_child}. "
            f"Parent numeric columns: {sorted(parent_valid)}; "
            f"child numeric columns: {sorted(child_valid)}."
        )
    return AggregateConsistencySpec(columns=columns, aggregation=aggregation)


def _parse_plots(raw: Any, parent: TableSpec, child: TableSpec) -> PlotsSpec:
    if raw is None:
        return PlotsSpec()
    heavy = _as_tuple_of_str(raw.get("heavy_tail_log_y"), "plots.heavy_tail_log_y")
    valid = set(parent.all_numeric_columns) | set(child.all_numeric_columns)
    unknown = [c for c in heavy if c not in valid]
    if unknown:
        raise ValueError(
            f"plots.heavy_tail_log_y: columns not declared in either table: {unknown}. "
            f"Declared numeric columns (union): {sorted(valid)}."
        )
    return PlotsSpec(heavy_tail_log_y=heavy)


def _validate_cross_table(parent: TableSpec, child: TableSpec) -> None:
    if child.foreign_key is None:
        raise ValueError("tables.child.foreign_key: required (must reference parent.primary_key).")
    if child.foreign_key != parent.primary_key:
        raise ValueError(
            f"tables.child.foreign_key ({child.foreign_key!r}) must equal "
            f"tables.parent.primary_key ({parent.primary_key!r})."
        )


def load_metadata(path: Path) -> EvaluatorMetadata:
    """Parse and validate the evaluator metadata YAML at `path`."""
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
        raise ValueError(f"tables: missing roles {missing_roles}; both 'parent' and 'child' required.")

    parent = _parse_table(tables["parent"], "parent")
    child = _parse_table(tables["child"], "child")
    _validate_cross_table(parent, child)

    tail_raw = raw.get("tail_pairs") or {}
    if not isinstance(tail_raw, dict):
        raise ValueError("tail_pairs: expected mapping with 'parent' and/or 'child' keys.")
    parent_tail = _parse_tail_pairs(tail_raw.get("parent"), "parent", parent)
    child_tail = _parse_tail_pairs(tail_raw.get("child"), "child", child)

    agg = _parse_aggregate_consistency(raw.get("aggregate_consistency"), parent, child)
    plots = _parse_plots(raw.get("plots"), parent, child)

    return EvaluatorMetadata(
        dataset_name=str(dataset_name),
        parent=parent,
        child=child,
        parent_tail_pairs=parent_tail,
        child_tail_pairs=child_tail,
        aggregate_consistency=agg,
        plots=plots,
    )
