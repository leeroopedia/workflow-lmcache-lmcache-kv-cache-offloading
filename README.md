# LMCache KV Cache Offloading

> Offload KV caches from GPU to CPU RAM or local disk within a single vLLM instance, slashing Time-To-First-Token for requests that share prompt prefixes.

## Overview

### What is this?

When you serve a large language model, every request must compute a KV (key-value) cache during the "prefill" phase before the first token is generated. If many requests share the same prompt prefix — a system prompt, a RAG document, or a chat history — that computation is repeated wastefully. LMCache intercepts these KV tensors after the first computation, stores them in CPU memory or on disk, and transparently loads them back for subsequent requests that share the same prefix, skipping the expensive GPU recomputation.

### Why use this?

Without KV cache offloading, every request pays the full prefill cost regardless of whether the prefix has been seen before. For long prompts (thousands of tokens), prefill can take several seconds. By caching and reusing these tensors, the Time-To-First-Token (TTFT) for repeated prefixes drops dramatically — often by 5-10x — freeing GPU cycles for new work.

### When to use this?

Use this workflow when you have a vLLM-based serving deployment and your workload has repeated prompt prefixes. Common scenarios include:

- **RAG pipelines** — many queries against the same retrieved document context
- **Multi-turn chat** — the conversation history grows but the shared prefix stays the same
- **Batch evaluation** — running multiple questions against the same long system prompt
- **Shared system prompts** — all users see the same lengthy instructions

This is the simplest LMCache deployment (single GPU, single vLLM instance) and a good starting point before scaling to disaggregated prefill or P2P cache sharing.

---

## Quick Start

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU with at least 24 GB VRAM (e.g., A10, L4, A40, A100)
- A HuggingFace model accessible from the machine (e.g., `meta-llama/Meta-Llama-3.1-8B-Instruct`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lmcache-lmcache-kv-cache-offloading.git
cd workflow-lmcache-lmcache-kv-cache-offloading
pip install -r requirements.txt
```

### Basic Usage

**Offline (batch) demo** — runs two requests with a shared prefix and shows the speedup:

```bash
python scripts/run_offload.py
```

**Online server** — starts a vLLM OpenAI-compatible API with KV offloading enabled:

```bash
python scripts/serve_with_lmcache.py
# In another terminal:
python scripts/benchmark_ttft.py
```

---

## Project Structure

```
workflow-lmcache-lmcache-kv-cache-offloading/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── offload_cpu.yaml          # CPU RAM offload config
│   └── offload_disk.yaml         # Local disk offload config
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── environment.py        # Set LMCACHE_* env vars from config
│   │   └── loader.py             # Load and validate YAML config
│   ├── engine/
│   │   ├── __init__.py
│   │   └── builder.py            # Build vLLM LLM with LMCache connector
│   ├── storage/
│   │   ├── __init__.py
│   │   └── backends.py           # Inspect active storage backends
│   ├── integration/
│   │   ├── __init__.py
│   │   └── serving.py            # Build/launch vLLM serve commands
│   └── utils/
│       ├── __init__.py
│       ├── prompts.py            # Shared-prefix prompt construction
│       └── benchmark.py          # TTFT measurement helpers
├── scripts/
│   ├── run_offload.py            # Offline batch demo (main entry point)
│   ├── serve_with_lmcache.py     # Launch vLLM server with LMCache
│   └── benchmark_ttft.py         # TTFT benchmark client
└── tests/
    ├── __init__.py
    ├── test_config.py            # Config loading/validation tests
    └── test_prompts.py           # Prompt utility tests
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the concerns of that domain: configuration management, engine initialization, storage backend selection, and vLLM integration. Scripts provide clear entry points for the two main usage patterns (offline batch and online serving).

---

## Configuration

LMCache reads settings from environment variables (`LMCACHE_*`) or a YAML config file. This project provides two pre-built configs:

### CPU Offload (`config/offload_cpu.yaml`)

Stores KV cache in host CPU RAM. Fastest retrieval but limited by system memory.

### Disk Offload (`config/offload_disk.yaml`)

Stores KV cache on local disk. Higher capacity but increased latency.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `chunk_size` | Tokens per cache chunk (must be power of 2) | `256` |
| `local_cpu` | Enable CPU RAM backend | `true` |
| `max_local_cpu_size` | Max CPU cache size in GB | `5.0` |
| `local_disk` | Disk backend path (e.g. `file://local_disk/`) | `null` |
| `max_local_disk_size` | Max disk cache size in GB | `0` |

You can override any setting with environment variables:

```bash
export LMCACHE_CHUNK_SIZE=512
export LMCACHE_LOCAL_CPU=True
export LMCACHE_MAX_LOCAL_CPU_SIZE=10
```

Or pass a YAML file:

```bash
python scripts/run_offload.py --config config/offload_cpu.yaml
```

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

1. **Configure LMCache** — Set chunk size, storage backend, and memory limits.
2. **Initialize vLLM with LMCache connector** — Create a `vllm.LLM` instance with `KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")`.
3. **Process first request (populate cache)** — The first request computes KV tensors on GPU. LMCache stores them asynchronously to CPU/disk.
4. **Serve subsequent requests (cache hits)** — Requests sharing the same prefix retrieve cached KV tensors instead of recomputing. TTFT drops significantly.
5. **Clean up** — `LMCacheEngineBuilder.destroy()` releases CPU/disk resources.

### Offline Batch Demo

```bash
# CPU offload with default Llama-3.1-8B model
python scripts/run_offload.py

# Disk offload
python scripts/run_offload.py --config config/offload_disk.yaml

# Custom model with longer prefix
python scripts/run_offload.py --model mistralai/Mistral-7B-Instruct-v0.2 --prefix-reps 2000

# All options
python scripts/run_offload.py --help
```

### Online Serving + Benchmark

```bash
# Terminal 1: Start server
python scripts/serve_with_lmcache.py --config config/offload_cpu.yaml

# Terminal 2: Run TTFT benchmark (once server is ready)
python scripts/benchmark_ttft.py --num-runs 5

# With a real document as context
python scripts/benchmark_ttft.py --context-file my_document.txt --prompt "What are the key findings?"
```

### Advanced Options

| Script | Flag | Description |
|--------|------|-------------|
| `run_offload.py` | `--max-model-len` | Max sequence length |
| `run_offload.py` | `--gpu-memory-utilization` | GPU memory fraction (0-1) |
| `run_offload.py` | `--prefix-reps` | How many times to repeat prefix text |
| `serve_with_lmcache.py` | `--port` | API server port |
| `benchmark_ttft.py` | `--context-file` | Use a real document as shared prefix |
| `benchmark_ttft.py` | `--num-runs` | Number of repeated requests |

---

## Development

### Running Tests

```bash
pip install pytest pyyaml
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile scripts/run_offload.py
python -m py_compile scripts/serve_with_lmcache.py
python -m py_compile scripts/benchmark_ttft.py
```

---

## References

- [LMCache GitHub Repository](https://github.com/LMCache/LMCache)
- [LMCache Documentation](https://docs.lmcache.ai)
- [Offload KV Cache Quickstart](https://docs.lmcache.ai/getting_started/quickstart/offload_kv_cache)
- [vLLM Documentation](https://docs.vllm.ai)

---

## License

Apache-2.0 — see the [LMCache license](https://github.com/LMCache/LMCache/blob/main/LICENSE) for the upstream project.
