"""
Information about LMCache storage backends used for KV cache offloading.

LMCache supports multiple storage tiers.  This module documents the backends
relevant to single-instance KV cache offloading and provides helper functions
to inspect which backends are active based on environment variables.

Storage tiers (in order of retrieval speed):
    1. **GPU** — vLLM's native paged-attention KV buffer (not managed by LMCache).
    2. **CPU RAM** — ``LocalCPUBackend``.  Fast retrieval (~ms), limited by host
       memory.  Enabled by ``LMCACHE_LOCAL_CPU=True``.
    3. **Local Disk** — ``LocalDiskBackend``.  Larger capacity, higher latency.
       Enabled by setting ``LMCACHE_LOCAL_DISK=file://<path>``.

Both CPU and disk backends are managed by ``StorageManager``, which
orchestrates chunked store/retrieve operations across tiers.
"""

import logging
import os
from typing import Dict

logger = logging.getLogger(__name__)


def get_active_backends() -> Dict[str, bool]:
    """
    Inspect environment variables and return which storage backends are enabled.

    Returns:
        Dictionary mapping backend names to their enabled status.
    """
    cpu_enabled = os.environ.get("LMCACHE_LOCAL_CPU", "True").lower() in (
        "true",
        "1",
        "yes",
    )
    disk_path = os.environ.get("LMCACHE_LOCAL_DISK")
    disk_enabled = disk_path is not None and disk_path != ""

    backends = {
        "cpu": cpu_enabled,
        "disk": disk_enabled,
    }

    logger.info("Active LMCache backends: %s", backends)
    if disk_enabled:
        logger.info("Disk backend path: %s", disk_path)

    return backends


def log_backend_summary() -> None:
    """Log a human-readable summary of active storage backends."""
    backends = get_active_backends()
    cpu_size = os.environ.get("LMCACHE_MAX_LOCAL_CPU_SIZE", "5")
    disk_size = os.environ.get("LMCACHE_MAX_LOCAL_DISK_SIZE", "0")

    lines = ["LMCache Storage Backend Summary:"]
    if backends["cpu"]:
        lines.append(f"  CPU RAM : enabled (max {cpu_size} GB)")
    else:
        lines.append("  CPU RAM : disabled")

    if backends["disk"]:
        disk_path = os.environ.get("LMCACHE_LOCAL_DISK", "")
        lines.append(f"  Disk    : enabled at {disk_path} (max {disk_size} GB)")
    else:
        lines.append("  Disk    : disabled")

    logger.info("\n".join(lines))
