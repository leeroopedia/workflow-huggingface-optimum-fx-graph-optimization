#!/usr/bin/env python3
"""
Apply FX graph optimizations to a Hugging Face model.

This is the main entry point for the optimization workflow. It loads
a model, traces it into an FX graph, applies the configured
transformations, validates the result, and optionally saves the
optimized model.

Usage:
    python scripts/optimize.py --config config/default.yaml
    python scripts/optimize.py --model bert-base-uncased --transforms MergeLinears ChangeTrueDivToMulByInverse
    python scripts/optimize.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tracing import trace_model
from src.tracing.tracer import load_and_trace
from src.transformations import build_pipeline, compose
from src.transformations.registry import TRANSFORMATION_REGISTRY
from src.validation import validate_transformation
from src.utils.config import load_config
from src.utils.inputs import generate_dummy_inputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_from_config(config_path: str) -> None:
    """Run the full optimization pipeline from a YAML config file."""
    config = load_config(config_path)

    model_cfg = config["model"]
    transform_names = config["transformations"]
    val_cfg = config.get("validation", {})
    use_compose = config.get("compose", True)
    inplace = config.get("inplace", True)

    # Step 1: Load and trace
    logger.info("Step 1: Loading and tracing model '%s'", model_cfg["name_or_path"])
    model, traced = load_and_trace(
        model_name_or_path=model_cfg["name_or_path"],
        input_names=model_cfg["input_names"],
        disable_check=model_cfg.get("disable_trace_check", False),
    )

    # Step 2 & 3: Build and apply transformations
    logger.info("Step 2-3: Applying transformations: %s", transform_names)
    pipeline = build_pipeline(transform_names, use_compose=use_compose, inplace=inplace)

    if callable(pipeline):
        optimized = pipeline(traced)
    else:
        # List of individual transformations
        optimized = traced
        for t in pipeline:
            optimized = t(optimized)

    # Step 4: Validate
    if val_cfg.get("enabled", True):
        logger.info("Step 4: Validating optimized model")
        inputs = generate_dummy_inputs(
            model_name_or_path=model_cfg["name_or_path"],
            input_names=model_cfg["input_names"],
            sample_text=val_cfg.get("sample_text"),
        )
        preserves = getattr(pipeline, "preserves_computation", True) if callable(pipeline) else True
        validate_transformation(
            original_model=model,
            transformed_model=optimized,
            inputs=inputs,
            preserves_computation=preserves,
            atol=val_cfg.get("atol", 1e-5),
        )
    else:
        logger.info("Step 4: Validation skipped (disabled in config)")

    logger.info("Optimization complete.")
    _print_summary(traced, optimized, transform_names)


def run_from_args(
    model_name: str,
    input_names: list,
    transform_names: list,
    disable_check: bool,
    validate: bool,
    sample_text: str,
) -> None:
    """Run the optimization pipeline from CLI arguments."""
    # Step 1: Load and trace
    logger.info("Step 1: Loading and tracing model '%s'", model_name)
    model, traced = load_and_trace(
        model_name_or_path=model_name,
        input_names=input_names,
        disable_check=disable_check,
    )

    # Step 2 & 3: Build and apply transformations
    logger.info("Step 2-3: Applying transformations: %s", transform_names)
    pipeline = build_pipeline(transform_names, use_compose=True)
    optimized = pipeline(traced) if callable(pipeline) else traced

    # Step 4: Validate
    if validate:
        logger.info("Step 4: Validating optimized model")
        inputs = generate_dummy_inputs(
            model_name_or_path=model_name,
            input_names=input_names,
            sample_text=sample_text,
        )
        preserves = getattr(pipeline, "preserves_computation", True)
        validate_transformation(
            original_model=model,
            transformed_model=optimized,
            inputs=inputs,
            preserves_computation=preserves,
        )

    logger.info("Optimization complete.")
    _print_summary(traced, optimized, transform_names)


def _print_summary(traced, optimized, transform_names):
    """Print a summary of the optimization results."""
    orig_nodes = len(list(traced.graph.nodes))
    opt_nodes = len(list(optimized.graph.nodes))
    delta = orig_nodes - opt_nodes
    logger.info("--- Summary ---")
    logger.info("Transformations applied: %s", ", ".join(transform_names))
    logger.info("Original graph nodes:    %d", orig_nodes)
    logger.info("Optimized graph nodes:   %d", opt_nodes)
    logger.info("Node reduction:          %d (%+.1f%%)", delta, -100 * delta / orig_nodes if orig_nodes else 0)


def main():
    available = ", ".join(sorted(TRANSFORMATION_REGISTRY.keys()))
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file. If provided, other arguments are ignored.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bert-base-uncased",
        help="Hugging Face model name or path (default: bert-base-uncased).",
    )
    parser.add_argument(
        "--input-names",
        type=str,
        nargs="+",
        default=["input_ids", "attention_mask", "token_type_ids"],
        help="Model input names for tracing.",
    )
    parser.add_argument(
        "--transforms",
        type=str,
        nargs="+",
        default=["ChangeTrueDivToMulByInverse", "MergeLinears"],
        help=f"Transformations to apply. Available: {available}",
    )
    parser.add_argument(
        "--disable-check",
        action="store_true",
        help="Disable output consistency check during tracing.",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip output validation after optimization.",
    )
    parser.add_argument(
        "--sample-text",
        type=str,
        default="The quick brown fox jumps over the lazy dog.",
        help="Sample text for generating validation inputs (NLP models).",
    )
    args = parser.parse_args()

    if args.config:
        run_from_config(args.config)
    else:
        run_from_args(
            model_name=args.model,
            input_names=args.input_names,
            transform_names=args.transforms,
            disable_check=args.disable_check,
            validate=not args.no_validate,
            sample_text=args.sample_text,
        )


if __name__ == "__main__":
    main()
