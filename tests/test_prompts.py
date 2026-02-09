"""Tests for prompt construction utilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.prompts import (
    build_chat_messages,
    build_repeated_text_prefix,
    build_shared_prefix_prompts,
)


def test_shared_prefix_prompts():
    prefix = "Hello world "
    suffixes = ["suffix1", "suffix2"]
    prompts = build_shared_prefix_prompts(prefix, suffixes)
    assert len(prompts) == 2
    assert prompts[0] == "Hello world suffix1"
    assert prompts[1] == "Hello world suffix2"


def test_repeated_text_prefix():
    text = "abc"
    result = build_repeated_text_prefix(text, 3)
    assert result == "abcabcabc"


def test_chat_messages_structure():
    messages = build_chat_messages("my document", "what is it?")
    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert "my document" in messages[0]["content"]
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    assert messages[2]["content"] == "what is it?"
