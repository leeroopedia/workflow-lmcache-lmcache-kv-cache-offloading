"""
Build a vLLM ``LLM`` instance with the LMCache KV-transfer connector.

The connector integrates transparently with vLLM's inference pipeline,
intercepting KV cache tensors after prefill and storing/retrieving them
through LMCache's storage manager.
"""

import contextlib
import logging
from dataclasses import asdict
from typing import Generator, Optional

from vllm import LLM
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs

from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.cache_engine import LMCacheEngineBuilder

logger = logging.getLogger(__name__)

# Default engine parameters
DEFAULT_MAX_MODEL_LEN = 8000
DEFAULT_GPU_MEM_UTIL = 0.8


@contextlib.contextmanager
def build_llm_with_lmcache(
    model: str,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    gpu_memory_utilization: float = DEFAULT_GPU_MEM_UTIL,
    connector_class: str = "LMCacheConnectorV1",
    kv_role: str = "kv_both",
    tensor_parallel_size: int = 1,
    extra_engine_args: Optional[dict] = None,
) -> Generator[LLM, None, None]:
    """
    Context manager that creates a vLLM engine with LMCache and cleans up on exit.

    Args:
        model: HuggingFace model name or path.
        max_model_len: Maximum sequence length for the model.
        gpu_memory_utilization: Fraction of GPU memory to use (0.0–1.0).
        connector_class: LMCache connector class name.
        kv_role: KV connector role — ``"kv_both"`` for single-instance offloading.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        extra_engine_args: Additional keyword arguments forwarded to ``EngineArgs``.

    Yields:
        A configured ``vllm.LLM`` instance with LMCache offloading enabled.
    """
    kv_transfer_config = KVTransferConfig(
        kv_connector=connector_class,
        kv_role=kv_role,
    )

    engine_kwargs = dict(
        model=model,
        kv_transfer_config=kv_transfer_config,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
    )
    if extra_engine_args:
        engine_kwargs.update(extra_engine_args)

    engine_args = EngineArgs(**engine_kwargs)

    logger.info(
        "Initializing vLLM with LMCache connector (model=%s, max_len=%d, gpu_util=%.2f)",
        model,
        max_model_len,
        gpu_memory_utilization,
    )

    llm = LLM(**asdict(engine_args))
    try:
        yield llm
    finally:
        logger.info("Destroying LMCache engine '%s'", ENGINE_NAME)
        LMCacheEngineBuilder.destroy(ENGINE_NAME)
