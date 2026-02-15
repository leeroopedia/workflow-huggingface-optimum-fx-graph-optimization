"""
Symbolic tracing for Hugging Face models.

Wraps the transformers symbolic_trace utility to produce a torch.fx
GraphModule from a PreTrainedModel. The GraphModule contains an FX
intermediate representation (IR) that can be analyzed and rewritten
by graph transformations.
"""

import logging
from typing import List, Optional

import torch
from transformers import AutoModel, AutoModelForImageClassification, PreTrainedModel
from transformers.utils.fx import symbolic_trace

logger = logging.getLogger(__name__)

# Mapping from short aliases to AutoModel classes for convenience
_MODEL_CLASS_MAP = {
    "auto": AutoModel,
    "image-classification": AutoModelForImageClassification,
}


def trace_model(
    model: PreTrainedModel,
    input_names: List[str],
    disable_check: bool = False,
) -> torch.fx.GraphModule:
    """
    Symbolically trace a Hugging Face model into an FX GraphModule.

    The resulting GraphModule captures the forward computation as a
    graph of Node objects that can be inspected and transformed.

    Args:
        model: A Hugging Face PreTrainedModel instance (must be in eval mode).
        input_names: Names of the model inputs to include in the trace
            (e.g. ``["input_ids", "attention_mask", "token_type_ids"]``).
        disable_check: If True, skip the output consistency check after
            tracing. Required for some vision models.

    Returns:
        A ``torch.fx.GraphModule`` containing the traced computation graph.

    Raises:
        ImportError: If the installed transformers version does not
            support FX tracing.
        RuntimeError: If the model contains unsupported dynamic control flow.

    Example::

        from transformers import BertModel
        from src.tracing import trace_model

        model = BertModel.from_pretrained("bert-base-uncased")
        model.eval()
        traced = trace_model(
            model,
            input_names=["input_ids", "attention_mask", "token_type_ids"],
        )
        print(traced.graph)
    """
    logger.info(
        "Tracing model %s with input_names=%s (disable_check=%s)",
        type(model).__name__,
        input_names,
        disable_check,
    )
    graph_module = symbolic_trace(
        model,
        input_names=input_names,
        disable_check=disable_check,
    )
    num_nodes = len(list(graph_module.graph.nodes))
    logger.info("Tracing complete: %d nodes in the FX graph", num_nodes)
    return graph_module


def load_and_trace(
    model_name_or_path: str,
    input_names: List[str],
    model_class: str = "auto",
    disable_check: bool = False,
    attn_implementation: Optional[str] = "eager",
) -> tuple:
    """
    Load a pretrained model and trace it in one step.

    Args:
        model_name_or_path: Hugging Face Hub model ID or local path.
        input_names: Names of the model inputs to trace.
        model_class: Short alias for the AutoModel class to use.
            One of ``"auto"`` or ``"image-classification"``.
        disable_check: If True, skip the output consistency check.
        attn_implementation: Attention implementation to use. Defaults to
            ``"eager"`` for maximum tracing compatibility.

    Returns:
        A tuple of ``(model, graph_module)`` where ``model`` is the
        original PreTrainedModel and ``graph_module`` is the traced
        GraphModule.
    """
    cls = _MODEL_CLASS_MAP.get(model_class, AutoModel)
    logger.info("Loading model '%s' using %s", model_name_or_path, cls.__name__)

    kwargs = {}
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation

    model = cls.from_pretrained(model_name_or_path, **kwargs)
    model.eval()

    graph_module = trace_model(model, input_names, disable_check=disable_check)
    return model, graph_module
