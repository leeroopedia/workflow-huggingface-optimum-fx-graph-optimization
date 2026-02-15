"""Tests for the transformation registry."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transformations.registry import (
    TRANSFORMATION_REGISTRY,
    build_transformation,
    build_pipeline,
)
from optimum.fx.optimization import (
    MergeLinears,
    FuseBiasInLinear,
    ChangeTrueDivToMulByInverse,
    FuseBatchNorm2dInConv2d,
    FuseBatchNorm1dInLinear,
    Transformation,
    ReversibleTransformation,
)


class TestRegistry:
    def test_all_transformations_registered(self):
        expected = {
            "MergeLinears",
            "FuseBiasInLinear",
            "ChangeTrueDivToMulByInverse",
            "FuseBatchNorm2dInConv2d",
            "FuseBatchNorm1dInLinear",
        }
        assert set(TRANSFORMATION_REGISTRY.keys()) == expected

    def test_build_transformation_valid(self):
        for name in TRANSFORMATION_REGISTRY:
            t = build_transformation(name)
            assert isinstance(t, Transformation)

    def test_build_transformation_invalid(self):
        with pytest.raises(ValueError, match="Unknown transformation"):
            build_transformation("NonExistentTransformation")

    def test_build_pipeline_compose(self):
        pipeline = build_pipeline(
            ["ChangeTrueDivToMulByInverse", "MergeLinears"],
            use_compose=True,
        )
        assert callable(pipeline)
        assert isinstance(pipeline, Transformation)

    def test_build_pipeline_no_compose(self):
        result = build_pipeline(
            ["ChangeTrueDivToMulByInverse", "MergeLinears"],
            use_compose=False,
        )
        assert isinstance(result, list)
        assert len(result) == 2

    def test_build_pipeline_single(self):
        pipeline = build_pipeline(["MergeLinears"], use_compose=True)
        assert isinstance(pipeline, MergeLinears)

    def test_reversible_transformations(self):
        reversible_names = ["MergeLinears", "FuseBiasInLinear", "ChangeTrueDivToMulByInverse"]
        for name in reversible_names:
            t = build_transformation(name)
            assert isinstance(t, ReversibleTransformation), f"{name} should be reversible"

    def test_irreversible_transformations(self):
        irreversible_names = ["FuseBatchNorm2dInConv2d", "FuseBatchNorm1dInLinear"]
        for name in irreversible_names:
            t = build_transformation(name)
            assert not isinstance(t, ReversibleTransformation), f"{name} should not be reversible"
