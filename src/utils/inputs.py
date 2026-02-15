"""
Dummy input generation for model tracing and validation.

Provides utilities for creating sample inputs suitable for different
model architectures (NLP text models, vision models).
"""

import logging
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def generate_dummy_inputs(
    model_name_or_path: str,
    input_names: List[str],
    sample_text: Optional[str] = "The quick brown fox jumps over the lazy dog.",
    image_size: int = 224,
    batch_size: int = 1,
) -> Dict[str, torch.Tensor]:
    """
    Generate dummy inputs for a model based on its expected input names.

    For text models (inputs containing ``input_ids``), a tokenizer is used.
    For vision models (inputs containing ``pixel_values``), random tensors
    are generated.

    Args:
        model_name_or_path: The Hugging Face model ID, used to load the
            correct tokenizer for text models.
        input_names: List of model input names.
        sample_text: Text to tokenize for NLP models.
        image_size: Spatial size of generated pixel values.
        batch_size: Batch size for the dummy inputs.

    Returns:
        A dictionary mapping input names to tensors.
    """
    inputs: Dict[str, torch.Tensor] = {}

    if "pixel_values" in input_names:
        logger.info("Generating random pixel_values (%dx%d, batch=%d)", image_size, image_size, batch_size)
        inputs["pixel_values"] = torch.rand(batch_size, 3, image_size, image_size)

    if "input_ids" in input_names:
        logger.info("Tokenizing sample text for input generation")
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        encoded = tokenizer(sample_text, return_tensors="pt", padding=True)
        for name in input_names:
            if name in encoded:
                inputs[name] = encoded[name]

    return inputs
