#!/bin/bash
# Qwen4-35B-A3B production serving profile (5 Dec 2026): one GPU per replica, the vLLM project's Qwen4 image
# (vllm/vllm-openai@sha256:5db74326..., vLLM f247de72b, Python 3.14) with nothing added to the engine.
#
# Native precision throughout: BF16 weights, BF16 conversation memory (KV cache), BF16 indexer cache, the model's own
# state dtypes. No FP8 KV, no host-memory tier, no speculative decoding, no plugins.
# The arguments are the ones checked inside a GPU enclave on 5 Dec 2026 (fleet slot r01, debug enclave):
#   950,761 tokens of conversation memory = 7.25 users at 128K per GPU; 7 users x 126K-token prompts at once, all
#   finished, no preemption; 7/7 known-answer prompts right.
# The PLE table (about 38 GiB) stays in vLLM's default CPU offload. In an enclave the GPU cannot read host memory
# directly, so vLLM copies the rows it needs from enclave memory to the GPU each step ("staging the CPU-offloaded PLE
# rows from host RAM"): the table never leaves enclave memory.
# Fleet requirements:
#   (a) cache_salt: vLLM puts it in the hash of a conversation's first block, and every later block chains from it,
#       so the prefix cache is keyed per salt (vllm/v1/core/kv_cache_utils.py)
#   (b) no conversation memory outside the GPU (no host tier)
#   (c) no request/prompt logging (vLLM default; never pass --enable-log-requests), uvicorn access log off,
#       VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, HF_HUB_OFFLINE=1
#   (d) in an enclave the model is the measured disk; elsewhere set MODEL (and MODEL_REV for a Hugging Face repository)
# Usage: MODEL=<dir or repo> serve.sh
# Overrides: GPU, PORT, HOST, NAMES, MODEL, MODEL_REV
set -euo pipefail
MODEL=${MODEL:?set MODEL to the model (a directory or Hugging Face repository)}
MODEL_REV=${MODEL_REV:-}
REV=(); [ -n "$MODEL_REV" ] && REV=(--revision "$MODEL_REV")
NAMES=${NAMES:-qwen4-35b-a3b qwen/qwen4-35b-a3b Qwen/Qwen4-35B-A3B}   # first = name reported by /v1/models; others accepted as aliases
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec vllm serve "$MODEL" ${REV[@]+"${REV[@]}"} --served-model-name $NAMES \
  --host "$HOST" --port "$PORT" --disable-uvicorn-access-log \
  --trust-remote-code \
  --max-model-len 131072 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  "$@"
