#!/usr/bin/env python3
"""
KV Cache Offloading — Offline (batch) demo.

Runs two inference requests that share a long prompt prefix through a single
vLLM instance with LMCache enabled.  The first request populates the cache;
the second request retrieves cached KV tensors and should complete noticeably
faster.

Usage:
    # CPU offload (default)
    python scripts/run_offload.py

    # CPU offload with explicit config
    python scripts/run_offload.py --config config/offload_cpu.yaml

    # Disk offload
    python scripts/run_offload.py --config config/offload_disk.yaml

    # Custom model
    python scripts/run_offload.py --model meta-llama/Meta-Llama-3.1-8B-Instruct

    # Show all options
    python scripts/run_offload.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path so ``src`` is importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.environment import setup_environment
from src.config.loader import load_config
from src.engine.builder import build_llm_with_lmcache
from src.storage.backends import log_backend_summary
from src.utils.benchmark import log_benchmark_result, measure_generation_time
from src.utils.prompts import build_shared_prefix_prompts, build_repeated_text_prefix

# Third-party (imported after path setup to allow clearer error messages)
from vllm import SamplingParams

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_PREFIX_TEXT = "Hello, how are you?"
DEFAULT_PREFIX_REPS = 1000
DEFAULT_MAX_TOKENS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to LMCache YAML config file (default: use CPU offload env vars).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"HuggingFace model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=8000,
        help="Maximum sequence length (default: 8000).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="Fraction of GPU memory to use (default: 0.8).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Max new tokens to generate per request (default: 10).",
    )
    parser.add_argument(
        "--prefix-reps",
        type=int,
        default=DEFAULT_PREFIX_REPS,
        help="Number of times to repeat the short prefix text (default: 1000).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark.jsonl",
        help="Path to JSONL benchmark output file (default: benchmark.jsonl).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Step 1: Configure LMCache ─────────────────────────────────────────
    logger.info("Step 1/5: Configuring LMCache environment")
    if args.config:
        config = load_config(args.config)
        setup_environment(config_file=args.config)
    else:
        setup_environment()  # defaults to CPU offload

    log_backend_summary()

    # ── Step 2: Initialize vLLM with LMCache connector ────────────────────
    logger.info("Step 2/5: Initializing vLLM with LMCache connector")
    with build_llm_with_lmcache(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    ) as llm:
        # ── Build prompts with shared prefix ──────────────────────────────
        shared_prefix = build_repeated_text_prefix(DEFAULT_PREFIX_TEXT, args.prefix_reps)
        first_prompt, second_prompt = build_shared_prefix_prompts(
            shared_prefix=shared_prefix,
            suffixes=["Hello, my name is", "Tell me a very long story"],
        )

        sampling_params = SamplingParams(
            temperature=0,
            top_p=0.95,
            max_tokens=args.max_tokens,
        )

        # ── Step 3: First request — populate cache ────────────────────────
        logger.info("Step 3/5: Processing initial request (populating cache)")
        elapsed_1 = measure_generation_time(
            llm, [first_prompt], sampling_params, label="request-1-populate"
        )
        log_benchmark_result(args.output, run_index=1, elapsed=elapsed_1)

        # Brief pause to let async cache storage finish
        time.sleep(1)

        # ── Step 4: Second request — cache hit ────────────────────────────
        logger.info("Step 4/5: Processing second request (expecting cache hit)")
        elapsed_2 = measure_generation_time(
            llm, [second_prompt], sampling_params, label="request-2-cached"
        )
        log_benchmark_result(args.output, run_index=2, elapsed=elapsed_2)

        # ── Summary ───────────────────────────────────────────────────────
        speedup = elapsed_1 / elapsed_2 if elapsed_2 > 0 else float("inf")
        logger.info(
            "Results: request-1=%.2fs, request-2=%.2fs, speedup=%.1fx",
            elapsed_1,
            elapsed_2,
            speedup,
        )

    # ── Step 5: Cleanup (handled by context manager) ──────────────────────
    logger.info("Step 5/5: Resources cleaned up")
    logger.info("Benchmark results written to %s", args.output)


if __name__ == "__main__":
    main()
