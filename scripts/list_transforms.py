#!/usr/bin/env python3
"""
List all available FX graph transformations.

Prints each transformation name, whether it is reversible, and whether
it preserves computation.

Usage:
    python scripts/list_transforms.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from optimum.fx.optimization import ReversibleTransformation
from src.transformations.registry import TRANSFORMATION_REGISTRY


def main():
    print(f"{'Transformation':<35} {'Reversible':<12} {'Preserves Computation'}")
    print("-" * 70)
    for name, cls in sorted(TRANSFORMATION_REGISTRY.items()):
        instance = cls()
        reversible = issubclass(cls, ReversibleTransformation)
        preserves = instance.preserves_computation
        print(f"{name:<35} {'Yes':<12 if reversible else 'No':<12} {'Yes' if preserves else 'No'}")


if __name__ == "__main__":
    main()
