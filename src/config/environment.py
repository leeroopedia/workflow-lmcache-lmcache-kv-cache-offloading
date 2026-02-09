"""
Set LMCache-related environment variables from a config dictionary or YAML file.

LMCache reads its configuration from ``LMCACHE_*`` environment variables or
from a YAML file pointed to by ``LMCACHE_CONFIG_FILE``.  This module provides
helpers that translate a plain Python dict (or a YAML path) into the correct
env-var layout so the rest of the stack picks up the settings automatically.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# Environment variable prefix used by LMCache
_ENV_PREFIX = "LMCACHE_"

# Mapping from YAML config keys to LMCache environment variable names
_KEY_TO_ENV: Dict[str, str] = {
    "chunk_size": "LMCACHE_CHUNK_SIZE",
    "local_cpu": "LMCACHE_LOCAL_CPU",
    "max_local_cpu_size": "LMCACHE_MAX_LOCAL_CPU_SIZE",
    "local_disk": "LMCACHE_LOCAL_DISK",
    "max_local_disk_size": "LMCACHE_MAX_LOCAL_DISK_SIZE",
}


def _set_env(key: str, value: Any) -> None:
    """Set a single env var, converting booleans/None appropriately."""
    if value is None:
        return
    str_value = str(value)
    if isinstance(value, bool):
        str_value = str(value)  # "True" / "False"
    os.environ[key] = str_value
    logger.debug("  %s = %s", key, str_value)


def setup_environment(
    config: Optional[Dict[str, Any]] = None,
    config_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Configure LMCache environment variables.

    Either provide *config* (a plain dict) or *config_file* (path to a YAML
    file).  If both are given, *config* takes precedence.

    Args:
        config: Dictionary of LMCache configuration values.
        config_file: Path to a YAML configuration file.

    Returns:
        The resolved configuration dictionary.
    """
    if config is None and config_file is not None:
        path = Path(config_file)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")
        with open(path) as fh:
            config = yaml.safe_load(fh)
        logger.info("Loaded config from %s", config_file)
        # Also point LMCache at the file directly
        os.environ["LMCACHE_CONFIG_FILE"] = str(path.resolve())
    elif config is None:
        # Provide sensible defaults (CPU offload)
        config = {
            "chunk_size": 256,
            "local_cpu": True,
            "max_local_cpu_size": 5,
        }
        logger.info("Using default CPU-offload configuration")

    logger.info("Setting LMCache environment variables:")
    for key, env_name in _KEY_TO_ENV.items():
        if key in config:
            _set_env(env_name, config[key])

    return config
