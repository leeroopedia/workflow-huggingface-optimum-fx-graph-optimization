"""Tests for the validation module."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validation.validator import compare_outputs, _flatten_output


class TestFlattenOutput:
    def test_single_tensor(self):
        t = torch.randn(2, 3)
        result = _flatten_output(t)
        assert len(result) == 1
        assert torch.equal(result[0], t)

    def test_tuple_of_tensors(self):
        tensors = (torch.randn(2, 3), torch.randn(4, 5))
        result = _flatten_output(tensors)
        assert len(result) == 2

    def test_nested_tuple(self):
        tensors = ((torch.randn(2, 3), torch.randn(4, 5)), torch.randn(1, 1))
        result = _flatten_output(tensors)
        assert len(result) == 3

    def test_dict_output(self):
        output = {"logits": torch.randn(2, 3), "hidden": torch.randn(2, 4)}
        result = _flatten_output(output)
        assert len(result) == 2


class TestCompareOutputs:
    def test_identical_outputs(self):
        t = torch.randn(2, 3)
        match, messages = compare_outputs(t, t.clone())
        assert match is True

    def test_different_outputs(self):
        t1 = torch.zeros(2, 3)
        t2 = torch.ones(2, 3)
        match, messages = compare_outputs(t1, t2, atol=1e-5)
        assert match is False

    def test_close_outputs(self):
        t1 = torch.zeros(2, 3)
        t2 = t1 + 1e-7
        match, messages = compare_outputs(t1, t2, atol=1e-5)
        assert match is True

    def test_shape_mismatch(self):
        t1 = torch.randn(2, 3)
        t2 = torch.randn(2, 4)
        match, messages = compare_outputs(t1, t2)
        assert match is False
        assert any("shape mismatch" in m for m in messages)

    def test_count_mismatch(self):
        t1 = (torch.randn(2, 3), torch.randn(2, 3))
        t2 = (torch.randn(2, 3),)
        match, messages = compare_outputs(t1, t2)
        assert match is False
        assert any("count mismatch" in m.lower() for m in messages)
