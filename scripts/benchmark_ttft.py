#!/usr/bin/env python3
"""
TTFT benchmark client for an already-running vLLM + LMCache server.

Sends repeated requests with a shared document prefix and measures
Time-To-First-Token (TTFT) to quantify the benefit of KV cache offloading.

Usage:
    # Against a running server on port 8000
    python scripts/benchmark_ttft.py

    # Custom endpoint and document
    python scripts/benchmark_ttft.py --api-base http://localhost:8080/v1 --context-file my_doc.txt

    # Multiple follow-up runs
    python scripts/benchmark_ttft.py --num-runs 5

    # Show all options
    python scripts/benchmark_ttft.py --help
"""

import argparse
import json
import logging
import random
import string
import sys
import time
from io import StringIO
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.prompts import build_chat_messages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_PROMPT = "Summarize this text"
DEFAULT_FILLER_CHARS = 100_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default="http://localhost:8000/v1",
        help="Base URL for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="EMPTY",
        help="API key (default: EMPTY for local vLLM).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default: auto-detect from server).",
    )
    parser.add_argument(
        "--context-file",
        type=str,
        default=None,
        help="Path to a text file to use as shared document context. "
             "If omitted, random text is generated.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help=f"User question after the document (default: '{DEFAULT_PROMPT}').",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Total number of requests to send (default: 3).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Max tokens to generate per response (default: 1024).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark.jsonl",
        help="Path to JSONL output file (default: benchmark.jsonl).",
    )
    return parser.parse_args()


def _random_text(length: int) -> str:
    """Generate random ASCII text of given length."""
    return "".join(random.choices(string.ascii_letters + string.digits + " ", k=length))


def _ttft_stream(client, model: str, messages: list) -> tuple:
    """
    Send a streaming chat completion and measure TTFT.

    Returns:
        (ttft_seconds, generated_text)
    """
    start = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        stream=True,
        max_tokens=1024,
    )

    first_token_time = None
    buf = StringIO()

    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            buf.write(delta.content)

    if first_token_time is None:
        raise RuntimeError("No tokens returned from the server")

    ttft = first_token_time - start
    return ttft, buf.getvalue()


def main() -> None:
    # Import here so --help works without openai installed
    from openai import OpenAI

    args = parse_args()

    client = OpenAI(api_key=args.api_key, base_url=args.api_base)

    # Auto-detect model
    model_id = args.model
    if model_id is None:
        model_id = client.models.list().data[0].id
        logger.info("Auto-detected model: %s", model_id)

    # Build document context
    if args.context_file:
        document = Path(args.context_file).read_text(encoding="utf-8")
        logger.info("Loaded context from %s (%d chars)", args.context_file, len(document))
    else:
        document = _random_text(DEFAULT_FILLER_CHARS)
        logger.info("Generated random context (%d chars)", len(document))

    messages = build_chat_messages(document, args.prompt)

    # Clear output file
    output_path = Path(args.output)
    output_path.write_text("", encoding="utf-8")

    # Run benchmark
    for run_idx in range(1, args.num_runs + 1):
        label = "baseline" if run_idx == 1 else "cached"
        logger.info("=== Run %d/%d (%s) ===", run_idx, args.num_runs, label)

        ttft, text = _ttft_stream(client, model_id, messages)
        logger.info("TTFT = %.3fs | Generated %d chars", ttft, len(text))

        record = {
            "run_index": run_idx,
            "ttft_seconds": round(ttft, 4),
            "label": label,
        }
        with output_path.open("a") as fh:
            json.dump(record, fh)
            fh.write("\n")

        if run_idx < args.num_runs:
            time.sleep(2)

    # Summary
    logger.info("Benchmark complete. Results written to %s", args.output)


if __name__ == "__main__":
    main()
