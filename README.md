# Hugging Face Optimum FX Graph Optimization

> Apply graph-level transformations to PyTorch models for faster inference through operator fusion, precision reduction, and structural simplification.

## Overview

### What is this?

This workflow optimizes PyTorch models by rewriting their computation graphs. Instead of changing the model's source code, it operates on a symbolic representation of the model's forward pass (an FX graph) and applies transformations like merging parallel linear layers or folding batch normalization into convolutions. The result is a functionally equivalent but more efficient model.

### Why use this?

Modern deep learning models contain structural patterns that are suboptimal for inference. For example, a Transformer attention layer typically has separate Q, K, and V linear projections that process the same input -- these can be merged into a single larger matrix multiplication, reducing kernel launch overhead and improving GPU utilization. Similarly, batch normalization layers can be algebraically absorbed into preceding convolutions, eliminating extra computation at inference time.

Without this workflow, achieving these optimizations requires manual code changes for each model architecture. This framework provides a library of reusable, composable transformations that work across any traceable Hugging Face model.

### When to use this?

Use this workflow when:

- You are deploying a Hugging Face model for inference and want to reduce latency
- Your model contains patterns amenable to fusion (attention layers, conv-batchnorm pairs)
- You want to experiment with graph optimizations without modifying model code
- You need reversible optimizations for A/B testing or debugging

**Example use cases:**

- Merging Q/K/V projections in BERT-family models before ONNX export
- Fusing BatchNorm into Conv2d for vision models (ResNet, EfficientNet)
- Replacing division by constants with multiplication for attention scaling
- Building custom optimization pipelines for specific deployment targets

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- Transformers 4.20+
- Hugging Face Optimum 1.12+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-optimum-fx-graph-optimization.git
cd workflow-huggingface-optimum-fx-graph-optimization
pip install -r requirements.txt
```

### Basic Usage

```bash
# Optimize a BERT model with default transformations
python scripts/optimize.py --model bert-base-uncased

# Use a YAML config file
python scripts/optimize.py --config config/default.yaml

# Choose specific transformations
python scripts/optimize.py --model bert-base-uncased \
    --transforms MergeLinears ChangeTrueDivToMulByInverse

# List all available transformations
python scripts/list_transforms.py
```

---

## Project Structure

```
workflow-huggingface-optimum-fx-graph-optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default NLP model config
│   └── vision_example.yaml       # Vision model config example
├── src/
│   ├── __init__.py
│   ├── tracing/                  # Step 1: Model symbolic tracing
│   │   ├── __init__.py
│   │   └── tracer.py             # Load models and produce FX graphs
│   ├── transformations/          # Steps 2-3: Selection and application
│   │   ├── __init__.py
│   │   └── registry.py           # Name-to-class mapping, pipeline builder
│   ├── validation/               # Step 4: Output correctness checks
│   │   ├── __init__.py
│   │   └── validator.py          # Compare original vs. transformed outputs
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── inputs.py             # Dummy input generation
├── scripts/
│   ├── optimize.py               # Main entry point
│   ├── list_transforms.py        # Print available transformations
│   └── reverse.py                # Demo reversible transformations
└── tests/
    ├── test_registry.py          # Registry and pipeline tests
    ├── test_config.py            # Config loading tests
    └── test_validation.py        # Validator unit tests
```

**Why this structure?** The workflow has five distinct steps (trace, select, apply, validate, reverse), which map naturally to the `tracing/`, `transformations/`, and `validation/` modules. The `scripts/` directory provides clear entry points for each use case. Configuration is separated into `config/` so users can create experiment-specific YAML files without touching code. This is a standard layout for ML optimization tooling where the pipeline stages are the primary organizational axis.

---

## Configuration

Optimization runs can be configured via YAML files or CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name_or_path` | Hugging Face model ID or local path | `bert-base-uncased` |
| `model.input_names` | Input tensor names for FX tracing | `[input_ids, attention_mask, token_type_ids]` |
| `model.disable_trace_check` | Skip tracing output check | `false` |
| `transformations` | Ordered list of transformation names | `[ChangeTrueDivToMulByInverse, MergeLinears]` |
| `validation.enabled` | Run output validation after optimization | `true` |
| `validation.atol` | Absolute tolerance for output comparison | `1e-5` |
| `compose` | Compose transformations into a single pass | `true` |
| `inplace` | Operate on the graph in-place (vs. deep copy) | `true` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Model Symbolic Tracing

The first step converts a PyTorch model into an FX `GraphModule` -- a symbolic representation of its forward pass that can be inspected and rewritten.

```python
from transformers import BertModel
from src.tracing import trace_model

model = BertModel.from_pretrained("bert-base-uncased")
model.eval()
traced = trace_model(
    model,
    input_names=["input_ids", "attention_mask", "token_type_ids"],
)
print(traced.graph)  # View the FX IR
```

**Requirement:** The model must be traceable -- it cannot contain data-dependent control flow (e.g., `if x.sum() > 0`).

#### 2. Transformation Selection

Choose from the built-in transformations:

| Transformation | What it does | Reversible |
|---------------|-------------|------------|
| `MergeLinears` | Merges parallel linear layers sharing the same input (e.g., Q/K/V) | Yes |
| `FuseBiasInLinear` | Folds bias into the weight matrix | Yes |
| `ChangeTrueDivToMulByInverse` | Replaces `x / c` with `x * (1/c)` for constants | Yes |
| `FuseBatchNorm2dInConv2d` | Folds BatchNorm2d into preceding Conv2d | No |
| `FuseBatchNorm1dInLinear` | Folds BatchNorm1d into adjacent Linear | No |

All built-in transformations are computation-preserving (outputs are numerically identical).

#### 3. Transformation Application

Apply transformations individually or compose them into a pipeline:

```python
from src.transformations import build_pipeline

# Composed pipeline (single pass, more efficient)
pipeline = build_pipeline(
    ["ChangeTrueDivToMulByInverse", "MergeLinears"],
    use_compose=True,
)
optimized = pipeline(traced)

# Or apply individually
from optimum.fx.optimization import MergeLinears, ChangeTrueDivToMulByInverse

optimized = ChangeTrueDivToMulByInverse()(traced)
optimized = MergeLinears()(optimized)
```

#### 4. Validation

Verify the optimized model produces correct outputs:

```python
from src.validation import validate_transformation
from src.utils.inputs import generate_dummy_inputs

inputs = generate_dummy_inputs(
    "bert-base-uncased",
    input_names=["input_ids", "attention_mask", "token_type_ids"],
)
validate_transformation(model, optimized, inputs, preserves_computation=True)
```

#### 5. Reversal (Optional)

Reversible transformations can be undone to restore the original graph:

```python
# Undo the optimization
restored = pipeline(optimized, reverse=True)
```

Or use the dedicated script:

```bash
python scripts/reverse.py --model bert-base-uncased --transform MergeLinears
```

### Advanced Options

```bash
# Optimize a vision model
python scripts/optimize.py --config config/vision_example.yaml

# Skip validation for faster iteration
python scripts/optimize.py --model bert-base-uncased --no-validate

# Disable the tracing output check (needed for some models)
python scripts/optimize.py --model microsoft/resnet-50 \
    --input-names pixel_values \
    --transforms FuseBatchNorm2dInConv2d \
    --disable-check
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions. Use type hints and docstrings on public APIs.

---

## References

- [Hugging Face Optimum](https://github.com/huggingface/optimum) -- Source implementation of the FX optimization framework
- [Optimum Documentation](https://huggingface.co/docs/optimum) -- Official docs
- [torch.fx Overview](https://pytorch.org/docs/stable/fx.html) -- PyTorch FX documentation
- [FX Graph Mode Quantization](https://pytorch.org/tutorials/prototype/fx_graph_mode_quant_guide.html) -- Related FX-based optimization tutorial

---

## License

This project is licensed under the Apache License 2.0 -- see the [Hugging Face Optimum license](https://github.com/huggingface/optimum/blob/main/LICENSE) for details.
