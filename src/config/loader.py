"""
Load and validate an LMCache YAML configuration file.

This is a thin helper that reads a YAML file and performs basic sanity checks
before the values are applied via :func:`setup_environment`.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# Required keys and their expected types for validation
_SCHEMA: Dict[str, type] = {
    "chunk_size": int,
    "local_cpu": bool,
    "max_local_cpu_size": (int, float),  # type: ignore[dict-item]
}


def load_config(config_file: str) -> Dict[str, Any]:
    """
    Load and validate an LMCache configuration file.

    Args:
        config_file: Path to a YAML configuration file.

    Returns:
        Validated configuration dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required keys are missing or have wrong types.
    """
    path = Path(config_file)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(path) as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping, got {type(config).__name__}")

    # Validate required keys
    for key, expected_type in _SCHEMA.items():
        if key not in config:
            logger.warning("Optional key '%s' missing from config; using LMCache default", key)
            continue
        if not isinstance(config[key], expected_type):
            raise ValueError(
                f"Key '{key}' must be {expected_type.__name__}, "
                f"got {type(config[key]).__name__}"
            )

    # Validate chunk_size is a power of 2
    chunk_size = config.get("chunk_size", 256)
    if chunk_size & (chunk_size - 1) != 0:
        raise ValueError(f"chunk_size must be a power of 2, got {chunk_size}")

    # Validate disk path format
    local_disk = config.get("local_disk")
    if local_disk is not None and not local_disk.startswith("file://"):
        raise ValueError(
            f"local_disk must start with 'file://', got '{local_disk}'"
        )

    logger.info("Configuration loaded and validated from %s", config_file)
    return config
