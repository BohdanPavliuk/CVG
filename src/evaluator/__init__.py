"""Schema-agnostic two-table relational synthetic-data fidelity evaluator."""

from .evaluator import Evaluator
from .metadata import (
    AggregateConsistencySpec,
    EvaluatorMetadata,
    PlotsSpec,
    TableSpec,
    load_metadata,
)

__all__ = [
    "Evaluator",
    "EvaluatorMetadata",
    "TableSpec",
    "AggregateConsistencySpec",
    "PlotsSpec",
    "load_metadata",
]
