"""Tests for configuration loading."""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config


class TestConfig:
    def test_load_default_config(self):
        config = load_config()
        assert "model" in config
        assert "transformations" in config
        assert "validation" in config
        assert isinstance(config["transformations"], list)

    def test_load_vision_config(self):
        config_path = str(Path(__file__).resolve().parent.parent / "config" / "vision_example.yaml")
        config = load_config(config_path)
        assert config["model"]["name_or_path"] == "microsoft/resnet-50"
        assert "FuseBatchNorm2dInConv2d" in config["transformations"]

    def test_load_nonexistent_config(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_default_config_values(self):
        config = load_config()
        assert config["model"]["name_or_path"] == "bert-base-uncased"
        assert config["validation"]["enabled"] is True
        assert config["compose"] is True
