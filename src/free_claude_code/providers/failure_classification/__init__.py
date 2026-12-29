"""Classify raw upstream exceptions into one provider failure verdict."""

from .classifier import classify
from .evidence import error_mappings
from .verdict import FailureVerdict

__all__ = ["FailureVerdict", "classify", "error_mappings"]
