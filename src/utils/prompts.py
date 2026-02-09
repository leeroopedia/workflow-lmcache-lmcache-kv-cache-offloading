"""
Prompt construction utilities for KV cache offloading demos.

The key idea behind KV cache offloading is *prefix reuse*: when multiple
requests share the same prompt prefix, the KV cache computed during the
first request can be stored and retrieved for subsequent requests.

This module provides helpers to construct prompts with shared prefixes,
which is the primary usage pattern for this workflow.
"""

import logging
from typing import List

logger = logging.getLogger(__name__)


def build_shared_prefix_prompts(
    shared_prefix: str,
    suffixes: List[str],
) -> List[str]:
    """
    Build a list of prompts that share a common prefix.

    Args:
        shared_prefix: The text common to all prompts (e.g., a system prompt
            or document context).
        suffixes: Per-request suffixes appended after the shared prefix.

    Returns:
        List of full prompts, each being ``shared_prefix + suffix``.
    """
    prompts = [shared_prefix + suffix for suffix in suffixes]
    logger.info(
        "Built %d prompts with shared prefix length %d chars",
        len(prompts),
        len(shared_prefix),
    )
    return prompts


def build_repeated_text_prefix(text: str, repetitions: int = 1000) -> str:
    """
    Create a long shared prefix by repeating a short text.

    This is useful for demos and benchmarks where a realistic long document
    is not available.

    Args:
        text: Short text to repeat.
        repetitions: Number of times to repeat.

    Returns:
        The repeated text string.
    """
    return text * repetitions


def build_chat_messages(
    document: str,
    user_question: str,
) -> List[dict]:
    """
    Build OpenAI-compatible chat messages with a document context.

    This format is suitable for RAG-style workloads where the document
    constitutes the shared prefix across requests.

    Args:
        document: The context document.
        user_question: The user's query about the document.

    Returns:
        List of chat message dicts.
    """
    return [
        {"role": "user", "content": f"I've got a document:\n```\n{document}\n```"},
        {"role": "assistant", "content": "I've got your document."},
        {"role": "user", "content": user_question},
    ]
