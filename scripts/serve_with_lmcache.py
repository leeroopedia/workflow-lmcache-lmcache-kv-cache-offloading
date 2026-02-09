#!/usr/bin/env python3
"""
Launch a vLLM OpenAI-compatible API server with LMCache KV offloading.

This script configures LMCache environment variables and then starts vLLM
in server mode.  Once running, any client (e.g. the OpenAI Python SDK) can
send requests to the server.  Requests that share prompt prefixes will
benefit from KV cache reuse.

Usage:
    # Default (CPU offload, Llama-3.1-8B-Instruct)
    python scripts/serve_with_lmcache.py

    # With disk offload config
    python scripts/serve_with_lmcache.py --config config/offload_disk.yaml

    # Custom model and port
    python scripts/serve_with_lmcache.py --model meta-llama/Meta-Llama-3.1-8B-Instruct --port 8080

    # Show all options
    python scripts/serve_with_lmcache.py --help
"""

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.environment import setup_environment
from src.config.loader import load_config
from src.integration.serving import launch_vllm_server
from src.storage.backends import log_backend_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to LMCache YAML config file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"HuggingFace model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the OpenAI-compatible API server (default: 8000).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Bind address for the server (default: 0.0.0.0).",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Configure LMCache
    logger.info("Configuring LMCache environment")
    if args.config:
        config = load_config(args.config)
        setup_environment(config_file=args.config)
    else:
        setup_environment()

    log_backend_summary()

    # Launch server
    process = launch_vllm_server(
        model=args.model,
        port=args.port,
        host=args.host,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        config_file=args.config,
    )

    # Forward signals for graceful shutdown
    def _signal_handler(signum, frame):
        logger.info("Received signal %d, shutting down server...", signum)
        process.terminate()
        process.wait(timeout=30)
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    logger.info("vLLM server running on http://%s:%d", args.host, args.port)
    logger.info("Press Ctrl+C to stop")

    # Wait for the server process
    return_code = process.wait()
    sys.exit(return_code)


if __name__ == "__main__":
    main()
