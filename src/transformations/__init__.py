"""
Graph transformations for FX-based model optimization.

Re-exports the Optimum FX transformation classes and provides a helper
to instantiate transformations by name from configuration.
"""

from optimum.fx.optimization import (
    ChangeTrueDivToMulByInverse,
    FuseBatchNorm1dInLinear,
    FuseBatchNorm2dInConv2d,
    FuseBiasInLinear,
    MergeLinears,
    ReversibleTransformation,
    Transformation,
    compose,
)

from .registry import build_transformation, build_pipeline, TRANSFORMATION_REGISTRY

__all__ = [
    "ChangeTrueDivToMulByInverse",
    "FuseBatchNorm1dInLinear",
    "FuseBatchNorm2dInConv2d",
    "FuseBiasInLinear",
    "MergeLinears",
    "ReversibleTransformation",
    "Transformation",
    "compose",
    "build_transformation",
    "build_pipeline",
    "TRANSFORMATION_REGISTRY",
]
