"""
Configuration loading from YAML files.

Reads a YAML config and returns a plain dictionary. No custom config
classes -- the structure is defined by the YAML schema in
``config/default.yaml``.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load an optimization configuration from a YAML file.

    Args:
        config_path: Path to the YAML file. If None, loads the default
            configuration from ``config/default.yaml``.

    Returns:
        A dictionary with the parsed configuration.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    logger.info("Loading config from %s", path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config
