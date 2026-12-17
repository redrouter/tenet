"""Tenet steering inside vLLM: a thin out-of-tree plugin on one pinned upstream release."""

# Newest upstream release with a CUDA 12 wheel (0.32.0+cu129) and a ``qwen3_5`` model;
# 0.33-0.35 ship CUDA 13 only, which needs driver 580 or newer. See docs/serve.md.
VLLM_VERSION = "0.32.0"
