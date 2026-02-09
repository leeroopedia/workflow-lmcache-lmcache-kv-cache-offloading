"""
Online serving utilities for vLLM + LMCache.

When vLLM runs as an OpenAI-compatible API server (``vllm serve``),
LMCache is activated via the ``--kv-transfer-config`` CLI flag.  This module
provides helper functions to construct the correct ``vllm serve`` command and
to build a benchmark client that measures TTFT improvements from cache hits.
"""

import json
import logging
import subprocess
import sys
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def build_vllm_serve_command(
    model: str,
    port: int = 8000,
    host: str = "0.0.0.0",
    max_model_len: int = 8000,
    gpu_memory_utilization: float = 0.8,
    connector_class: str = "LMCacheConnectorV1",
    kv_role: str = "kv_both",
    tensor_parallel_size: int = 1,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """
    Build a ``vllm serve`` command list ready for :func:`subprocess.run`.

    Args:
        model: HuggingFace model name or path.
        port: Port for the OpenAI-compatible API.
        host: Bind address.
        max_model_len: Maximum sequence length.
        gpu_memory_utilization: Fraction of GPU memory to use.
        connector_class: LMCache connector class.
        kv_role: Connector role.
        tensor_parallel_size: Number of GPUs.
        extra_args: Additional CLI arguments.

    Returns:
        Command list suitable for ``subprocess.Popen``.
    """
    kv_config = json.dumps({
        "kv_connector": connector_class,
        "kv_role": kv_role,
    })

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--port", str(port),
        "--host", host,
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--kv-transfer-config", kv_config,
    ]

    if extra_args:
        cmd.extend(extra_args)

    logger.info("Built vllm serve command: %s", " ".join(cmd))
    return cmd


def launch_vllm_server(
    model: str,
    port: int = 8000,
    config_file: Optional[str] = None,
    **kwargs,
) -> subprocess.Popen:
    """
    Launch a vLLM OpenAI-compatible server with LMCache enabled.

    Sets ``LMCACHE_CONFIG_FILE`` if *config_file* is provided, then starts
    the server as a subprocess.

    Args:
        model: HuggingFace model name or path.
        port: API port.
        config_file: Path to LMCache YAML config (sets env var).
        **kwargs: Forwarded to :func:`build_vllm_serve_command`.

    Returns:
        The running subprocess.
    """
    import os

    env = os.environ.copy()
    if config_file:
        env["LMCACHE_CONFIG_FILE"] = config_file

    cmd = build_vllm_serve_command(model=model, port=port, **kwargs)

    logger.info("Launching vLLM server on port %d ...", port)
    process = subprocess.Popen(cmd, env=env)
    return process
