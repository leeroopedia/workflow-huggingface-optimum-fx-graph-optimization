#!/usr/bin/env python3
"""
Demonstrate reversible transformations on a model.

Applies a reversible transformation, then reverses it, and verifies
that the restored model produces identical outputs to the original.

Usage:
    python scripts/reverse.py --model bert-base-uncased --transform MergeLinears
    python scripts/reverse.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from optimum.fx.optimization import ReversibleTransformation
from src.tracing.tracer import load_and_trace
from src.transformations.registry import build_transformation
from src.validation import validate_transformation, compare_outputs
from src.utils.inputs import generate_dummy_inputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bert-base-uncased",
        help="Hugging Face model name or path.",
    )
    parser.add_argument(
        "--input-names",
        type=str,
        nargs="+",
        default=["input_ids", "attention_mask", "token_type_ids"],
        help="Model input names for tracing.",
    )
    parser.add_argument(
        "--transform",
        type=str,
        default="MergeLinears",
        help="Reversible transformation to demonstrate.",
    )
    parser.add_argument(
        "--sample-text",
        type=str,
        default="The quick brown fox jumps over the lazy dog.",
        help="Sample text for validation.",
    )
    args = parser.parse_args()

    transformation = build_transformation(args.transform)
    if not isinstance(transformation, ReversibleTransformation):
        logger.error(
            "'%s' is not a reversible transformation. "
            "Reversible transforms: MergeLinears, FuseBiasInLinear, ChangeTrueDivToMulByInverse",
            args.transform,
        )
        sys.exit(1)

    # Step 1: Load and trace
    logger.info("Loading and tracing model '%s'", args.model)
    model, traced = load_and_trace(
        model_name_or_path=args.model,
        input_names=args.input_names,
    )

    inputs = generate_dummy_inputs(
        model_name_or_path=args.model,
        input_names=args.input_names,
        sample_text=args.sample_text,
    )

    # Step 2: Apply transformation
    logger.info("Applying %s", args.transform)
    transformed = transformation(traced)

    # Step 3: Validate forward transformation
    logger.info("Validating transformed model")
    validate_transformation(model, transformed, inputs)

    # Step 4: Reverse
    logger.info("Reversing %s", args.transform)
    restored = transformation(transformed, reverse=True)

    # Step 5: Validate reversal
    logger.info("Validating restored model matches original")
    validate_transformation(model, restored, inputs)

    logger.info("Round-trip successful: original -> transform -> reverse -> identical outputs")


if __name__ == "__main__":
    main()
