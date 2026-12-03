#!/bin/bash
# Qwen3.8-27B production serving profile (2 Dec 2026) — one GPU per replica, vLLM 0.34 (~/qwen38-bench/venv build).
# One mode since 2 Dec 2026 (validated 08:42-09:12 UTC on GPU 3): the DFlash2 helper AND the host-memory tier together. vLLM's offload connector looked up
# DFlash2's draft memory group like a plain sliding window (3 chunks below the hit; a conversation stores 2), so every tier
# hit was 0. site/vtldflashoff.py (VLLM_DFLASH_OFFLOAD_FIX=1) applies vLLM's own DFlash hit rule to that group instead.
#
#   default (SPEC=4):  DFlash2 helper, 4 guesses + layer grouping fix (groups of 8) + host-memory tier (private process
#                      memory, 96 GiB) + prefill chunk 2048
#   SPEC=0:            no helper (plain) + the same tier: 17.1 users at 128K (fallback, measured 1-2 Dec)
#
# In both modes:
#   TileLang paged-attention kernel on FP8 conversation memory (VLLM_TL_ATTN=1)    prompt reading 1.31-1.36x
#   --prefix-match-unit 64                                                         4K follow-up turn 0.94 -> 0.77 s
#   BF16 GDN state (--mamba-ssm-cache-dtype bfloat16)                              +0.7 users, quality checked
#   Embedding table in CPU memory (VLLM_EMBED_UVA=1; bare metal only)              +0.56 users
# Fleet requirements:
#   (a) cache_salt is hashed into block 0 and every later block chains from it; GPU prefix cache and host tier are keyed by
#       that hash (salt_check.py: other salt / no salt miss in GPU and tier, same salt hits)
#   (b) VLLM_OFFLOAD_PRIVATE_REGION=1: tier = per-process pinned allocation, no /dev/shm, memfd, SysV or file
#   (c) no request/prompt logging (vLLM default; never pass --enable-log-requests), uvicorn access log off,
#       VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, HF_HUB_OFFLINE=1
#   (d) helper pinned to a commit SHA (DRAFT_REV); in an enclave the main model is the
#       measured disk, elsewhere set MODEL (and MODEL_REV for a Hugging Face repository)
# Usage: serve.sh                  bare metal, DFlash2 + tier
#        SPEC=0 serve.sh           bare metal, plain + tier
#        MODE=cc [SPEC=0] serve.sh inside a GPU TD (embedding stays on GPU, so the KV budget is smaller by its 2.36 GiB)
# Overrides: GPU, PORT, HOST, TIER_GIB, KV_BYTES, NAMES, MODEL, MODEL_REV, DRAFT, DRAFT_REV, SPEC, VENV, CUDAHOME
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
MODE=${MODE:-bm}
VENV=${VENV:-$HOME/qwen38-bench/venv}
CUDAHOME=${CUDAHOME:-$HOME/qwen38-vllm-pp/cudahome}
MODEL=${MODEL:?set MODEL to the main model (a directory or Hugging Face repository)}
MODEL_REV=${MODEL_REV:-}
REV=(); [ -n "$MODEL_REV" ] && REV=(--revision "$MODEL_REV")
DRAFT=${DRAFT:-z-lab/Qwen3.8-27B-DFlash2}
DRAFT_REV=${DRAFT_REV:-50307d4c4cde6860d4eee73e2547cd786fe8e8a4}
SPEC=${SPEC:-4}
NAMES=${NAMES:-qwen3.8-27b qwen/qwen3.8-27b Qwen/Qwen3.8-27B}   # first = name reported by /v1/models; others accepted as aliases
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
EMBED_BYTES=2535456768             # embedding table, moved to CPU on bare metal only
BATCH=2048                         # halves prefill working memory so the tier's GPU buffers fit
TIER_GIB=${TIER_GIB:-96}           # ~22 conversations at 128K of host RAM per replica
MODEARGS=(--kv-offloading-backend native --kv-offloading-size "$TIER_GIB")
export VLLM_OFFLOAD_PRIVATE_REGION=1
if [ "$SPEC" = 0 ]; then
  KV_BM=77763426816                # plain, measured 17.08 users + tier with chunk 2048 (1-2 Dec p2 run)
else
  KV_BM=71386204672                # DFlash2, vLLM suggestion -1.5 GiB (graphs); +1 GiB OOMs on the 14th 127K prompt
  MODEARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"revision\":\"$DRAFT_REV\",\"num_speculative_tokens\":$SPEC}")
  export VLLM_KV_GROUP_SIZE=8      # layer grouping fix (11.1 -> 14.0 users)
  export VLLM_DFLASH_OFFLOAD_FIX=1 # tier serves DFlash2 conversations back (site/vtldflashoff.py)
fi
if [ "$MODE" = cc ]; then
  KV_BYTES=${KV_BYTES:-$((KV_BM - EMBED_BYTES))}; EMBED=0
else
  KV_BYTES=${KV_BYTES:-$KV_BM}; EMBED=1
fi
export CUDA_HOME=$CUDAHOME PATH=$VENV/bin:$CUDAHOME/bin:$PATH
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONPATH=$P/site${PYTHONPATH:+:$PYTHONPATH}
export VLLM_TL_ATTN=1 VLLM_TL_ATTN_KERNEL=$P/v4v.py VLLM_TL_ATTN_LOG_EVERY=${VLLM_TL_ATTN_LOG_EVERY:-20000}
export VLLM_EMBED_UVA=$EMBED
exec "$VENV/bin/vllm" serve "$MODEL" ${REV[@]+"${REV[@]}"} --served-model-name $NAMES \
  --host "$HOST" --port "$PORT" --disable-uvicorn-access-log \
  --quantization modelopt --trust-remote-code \
  --kv-cache-dtype fp8 --max-model-len 131072 --max-num-seqs 32 \
  --max-num-batched-tokens "$BATCH" \
  --gpu-memory-utilization 0.96 --kv-cache-memory="$KV_BYTES" \
  --enable-prefix-caching --prefix-match-unit 64 --mamba-ssm-cache-dtype bfloat16 \
  "${MODEARGS[@]}" \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  "$@"
