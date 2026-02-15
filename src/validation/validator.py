"""
Output validation for transformed models.

Compares the outputs of the original and transformed models to verify
that computation-preserving transformations produce numerically
identical results within a specified tolerance.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.fx import GraphModule

logger = logging.getLogger(__name__)


def _flatten_output(output: Any) -> List[torch.Tensor]:
    """Recursively flatten nested model outputs into a list of tensors."""
    flat = []
    if isinstance(output, torch.Tensor):
        flat.append(output)
    elif isinstance(output, (tuple, list)):
        for item in output:
            flat.extend(_flatten_output(item))
    elif isinstance(output, dict):
        for value in output.values():
            flat.extend(_flatten_output(value))
    elif hasattr(output, "values"):
        # Handle ModelOutput-like objects from transformers
        for value in output.values():
            flat.extend(_flatten_output(value))
    return flat


def compare_outputs(
    original_output: Any,
    transformed_output: Any,
    atol: float = 1e-5,
) -> Tuple[bool, List[str]]:
    """
    Compare original and transformed model outputs element-wise.

    Args:
        original_output: Output from the original (or traced) model.
        transformed_output: Output from the transformed model.
        atol: Absolute tolerance for ``torch.allclose``.

    Returns:
        A tuple of ``(all_match, messages)`` where ``all_match`` is True
        if every output tensor matches within tolerance, and ``messages``
        is a list of human-readable comparison results.
    """
    orig_tensors = _flatten_output(original_output)
    trans_tensors = _flatten_output(transformed_output)

    messages = []
    all_match = True

    if len(orig_tensors) != len(trans_tensors):
        msg = (
            f"Output count mismatch: original has {len(orig_tensors)} tensors, "
            f"transformed has {len(trans_tensors)} tensors"
        )
        messages.append(msg)
        return False, messages

    for i, (orig, trans) in enumerate(zip(orig_tensors, trans_tensors)):
        if orig.shape != trans.shape:
            msg = f"Output {i}: shape mismatch ({orig.shape} vs {trans.shape})"
            messages.append(msg)
            all_match = False
            continue

        match = torch.allclose(orig, trans, atol=atol)
        max_diff = (orig - trans).abs().max().item()
        if match:
            messages.append(f"Output {i}: PASS (max_diff={max_diff:.2e})")
        else:
            messages.append(f"Output {i}: FAIL (max_diff={max_diff:.2e}, atol={atol:.2e})")
            all_match = False

    return all_match, messages


def validate_transformation(
    original_model: Union[torch.nn.Module, GraphModule],
    transformed_model: GraphModule,
    inputs: Dict[str, torch.Tensor],
    preserves_computation: bool = True,
    atol: float = 1e-5,
) -> bool:
    """
    Validate that a transformation produces correct outputs.

    Runs both models on the same inputs and compares the results.
    For computation-preserving transformations, outputs must match
    within the specified tolerance. For non-preserving transformations,
    only shape agreement is checked.

    Args:
        original_model: The original (untransformed) model or traced graph.
        transformed_model: The transformed GraphModule.
        inputs: Dictionary of input tensors to feed to both models.
        preserves_computation: Whether the transformation is expected to
            preserve numerical outputs.
        atol: Absolute tolerance for numerical comparison.

    Returns:
        True if validation passes.

    Raises:
        AssertionError: If validation fails with a descriptive message.
    """
    logger.info("Running validation (preserves_computation=%s, atol=%s)", preserves_computation, atol)

    with torch.no_grad():
        original_output = original_model(**inputs)
        transformed_output = transformed_model(**inputs)

    if preserves_computation:
        all_match, messages = compare_outputs(original_output, transformed_output, atol=atol)
        for msg in messages:
            logger.info("  %s", msg)
        if not all_match:
            detail = "\n".join(messages)
            raise AssertionError(
                f"Transformed model outputs do not match original:\n{detail}"
            )
        logger.info("Validation PASSED: all outputs match within atol=%s", atol)
    else:
        orig_tensors = _flatten_output(original_output)
        trans_tensors = _flatten_output(transformed_output)
        if len(orig_tensors) != len(trans_tensors):
            raise AssertionError(
                f"Output count mismatch: {len(orig_tensors)} vs {len(trans_tensors)}"
            )
        for i, (orig, trans) in enumerate(zip(orig_tensors, trans_tensors)):
            if orig.shape != trans.shape:
                raise AssertionError(
                    f"Output {i} shape mismatch: {orig.shape} vs {trans.shape}"
                )
        logger.info("Validation PASSED: output shapes match (non-preserving transformation)")

    return True
