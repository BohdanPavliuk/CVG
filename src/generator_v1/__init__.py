"""Fully-modelled metadata-driven two-table vine-copula generator (v1)."""

from .generator import Generator
from .metadata import GeneratorMetadata, load_generator_metadata

__all__ = ["Generator", "GeneratorMetadata", "load_generator_metadata"]
