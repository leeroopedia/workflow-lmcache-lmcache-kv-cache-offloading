"""
Benchmarking utilities for measuring TTFT improvements from KV cache reuse.

TTFT (Time To First Token) is the primary metric for KV cache offloading:
cached prefix retrieval is dramatically faster than full GPU recomputation.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def measure_generation_time(
    llm: Any,
    prompts: List[str],
    sampling_params: Any,
    label: str = "",
) -> float:
    """
    Measure wall-clock time for a batch of generations.

    Args:
        llm: A ``vllm.LLM`` instance.
        prompts: List of prompt strings.
        sampling_params: vLLM ``SamplingParams`` instance.
        label: Human-readable label for logging.

    Returns:
        Elapsed time in seconds.
    """
    start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.time() - start

    for output in outputs:
        generated_text = output.outputs[0].text
        logger.info("[%s] Generated: %s", label, repr(generated_text[:100]))

    logger.info("[%s] Generation took %.2f seconds", label, elapsed)
    return elapsed


def log_benchmark_result(
    output_path: str,
    run_index: int,
    elapsed: float,
    num_tokens: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Append a benchmark result as a JSON line.

    Args:
        output_path: Path to JSONL output file.
        run_index: 1-based run index.
        elapsed: Elapsed time in seconds.
        num_tokens: Number of tokens in the prompt prefix.
        extra: Additional fields to include.
    """
    record: Dict[str, Any] = {
        "run_index": run_index,
        "elapsed_seconds": round(elapsed, 4),
    }
    if num_tokens is not None:
        record["prefix_tokens"] = num_tokens
    if extra:
        record.update(extra)

    path = Path(output_path)
    with path.open("a") as fh:
        json.dump(record, fh)
        fh.write("\n")

    logger.debug("Logged benchmark result to %s: %s", output_path, record)
