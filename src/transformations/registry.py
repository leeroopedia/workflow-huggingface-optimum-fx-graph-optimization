"""
Transformation registry for config-driven pipeline construction.

Maps string names (as used in YAML config files) to the corresponding
Optimum transformation classes, and provides helpers for building
single transformations or composed pipelines from a list of names.
"""

import logging
from typing import Dict, List, Type, Union

from optimum.fx.optimization import (
    ChangeTrueDivToMulByInverse,
    FuseBatchNorm1dInLinear,
    FuseBatchNorm2dInConv2d,
    FuseBiasInLinear,
    MergeLinears,
    Transformation,
    compose,
)

logger = logging.getLogger(__name__)

TRANSFORMATION_REGISTRY: Dict[str, Type[Transformation]] = {
    "MergeLinears": MergeLinears,
    "FuseBiasInLinear": FuseBiasInLinear,
    "ChangeTrueDivToMulByInverse": ChangeTrueDivToMulByInverse,
    "FuseBatchNorm2dInConv2d": FuseBatchNorm2dInConv2d,
    "FuseBatchNorm1dInLinear": FuseBatchNorm1dInLinear,
}


def build_transformation(name: str) -> Transformation:
    """
    Instantiate a transformation by its string name.

    Args:
        name: The class name of the transformation (e.g. ``"MergeLinears"``).

    Returns:
        An instance of the requested transformation.

    Raises:
        ValueError: If the name is not found in the registry.
    """
    if name not in TRANSFORMATION_REGISTRY:
        available = ", ".join(sorted(TRANSFORMATION_REGISTRY.keys()))
        raise ValueError(
            f"Unknown transformation '{name}'. Available: {available}"
        )
    cls = TRANSFORMATION_REGISTRY[name]
    logger.debug("Instantiating transformation: %s", name)
    return cls()


def build_pipeline(
    names: List[str],
    use_compose: bool = True,
    inplace: bool = True,
) -> Union[Transformation, List[Transformation]]:
    """
    Build an optimization pipeline from a list of transformation names.

    Args:
        names: Ordered list of transformation class names.
        use_compose: If True, compose all transformations into a single
            callable using ``optimum.fx.optimization.compose``.
            If False, return the list of individual transformations.
        inplace: When composing, whether the composed transformation
            should operate in-place on the graph module.

    Returns:
        A single composed ``Transformation`` (if ``use_compose=True``),
        or a list of ``Transformation`` instances.

    Example::

        pipeline = build_pipeline(
            ["ChangeTrueDivToMulByInverse", "MergeLinears"],
            use_compose=True,
        )
        optimized = pipeline(traced_model)
    """
    transformations = [build_transformation(name) for name in names]
    logger.info(
        "Built pipeline with %d transformations: %s",
        len(transformations),
        ", ".join(names),
    )

    if use_compose and len(transformations) > 1:
        return compose(*transformations, inplace=inplace)
    elif len(transformations) == 1:
        return transformations[0]
    else:
        return transformations
