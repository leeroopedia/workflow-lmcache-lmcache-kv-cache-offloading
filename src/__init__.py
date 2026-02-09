"""
LMCache KV Cache Offloading workflow.

Offload KV caches from GPU to CPU RAM or local disk within a single
vLLM instance for prefix-based cache reuse, reducing TTFT on repeated
prompt prefixes.
"""
