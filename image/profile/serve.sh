#!/bin/bash
# Muse Glimmer 1.5 (30B, NVFP4; Meta, Apache-2.0) production serving profile: one GPU per replica, the vLLM project's
# nightly image (vllm/vllm-openai@sha256:4e7e3f07..., vLLM 5abeebdb5 of 21 Dec 2026, Python 3.14), which serves the
# model natively (vllm-project/vllm#75696). vLLM is not patched.
#
# Weights and conversation memory as the model's makers ship and recommend them: NVFP4 weights; NVFP4 KV cache for
# the full-attention layers and FP8 for the sliding-window layers (nvfp4_swa_fp8). Speculative decoding with the
# makers' own drafter (Muse-Glimmer-1.5-30B-NVFP4-assistant, DFlash), on its own measured disk at /m/draft: up to 15
# draft tokens, 5 at every batch size the replica runs, drafter KV in NVFP4. Images and video stay on.
# Attention kernels (Dec 2026; source in image/kernels, the vLLM plugin that routes to them in image/plugins, both on
# the software disk at /usr/local/lib/vpc-kernels and in the Python packages). The plugin (mg_kern) sends the
# full-attention layers' calls inside the kernels' contract to them and everything else (the sliding-window layers,
# the drafter) to vLLM's own kernels:
#   decode   muse_decode_a13.py: reads the 4-bit pages as stored, 16-bit query, no 8-bit step (within the stock
#            kernel's own error); one split pass over all users' pages + a fixed-order merge, CUDA-graph safe
#   prompt   muse_prefill_q5.py: the two multiplies in 8-bit on the tensor cores; the stored cache is untouched.
#            In-model check against stock at 190K: perplexity -0.05% (+-0.14), retrieval and media scores unchanged
# Measured at a full house (51 users x 190K, 5 drafts, one card): decode step 131.0 -> 103.3 ms (-21%), first token
# -26%, the KV cache unchanged.
# Structured outputs: the plugin mg_schema starts a request's grammar at the answer channel (vLLM issues 52594 and
# 75779: without it a JSON schema is silently ignored for this model).
# 512K context per user; the number of users at once (--max-num-seqs) is the largest whose full 512K fits in the KV
# cache. Prompt chunks of 2,048 tokens: 4,096 costs one user and 8,192 three. Captured graphs stop at 192 tokens (31
# users x 6 = 186), which frees 0.6 GiB for the cache.
# Order of the waiting line: a request whose conversation is still in the KV cache goes before one that must be read
# from the start (--cache-aware-admission-window, over the whole line; threshold 0 because usage counts only running
# requests, so the default 0.5 would never engage here). Measured with 31 users x 480K, all busy: first token of a
# returning user 847 -> 30 s (median), 2,338 -> 80 s (worst). New prompts are still read in order of arrival, about
# 79 s each; the longest wait for one went from 2,468 to 2,521 s. A prompt being read is never overtaken.
# The engine keeps an idle connection for 120 s, longer than the enclave's proxy does (90 s): with vLLM's 5 s a request
# could reuse a connection in the moment the engine closes it.
# Fleet requirements:
#   (a) cache_salt: vLLM puts it in the hash of a conversation's first block, and every later block chains from it,
#       so the prefix cache is keyed per salt (vllm/v1/core/kv_cache_utils.py)
#   (b) conversation memory stays in the GPU; never on a disk or the host (no KV offload or connector)
#   (c) no request/prompt logging (vLLM default; never pass --enable-log-requests), uvicorn access log off,
#       VLLM_NO_USAGE_STATS=1, DO_NOT_TRACK=1, HF_HUB_OFFLINE=1
#   (d) in an enclave the model and the drafter are the measured disks; elsewhere set MODEL and DRAFT (and MODEL_REV
#       for a Hugging Face repository)
# Usage: MODEL=<dir or repo> DRAFT=<dir or repo> serve.sh
# Overrides: GPU, PORT, HOST, NAMES, MODEL, MODEL_REV, DRAFT
set -euo pipefail
MODEL=${MODEL:?set MODEL to the model (a directory or Hugging Face repository)}
DRAFT=${DRAFT:?set DRAFT to the drafter (a directory or Hugging Face repository)}
MODEL_REV=${MODEL_REV:-}
REV=(); [ -n "$MODEL_REV" ] && REV=(--revision "$MODEL_REV")
NAMES=${NAMES:-muse-glimmer-1.5 meta-models/Muse-Glimmer-1.5-30B meta-models/muse-glimmer-1.5-30b}   # first = name reported by /v1/models; others accepted as aliases
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SEATS=31
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120
K=/usr/local/lib/vpc-kernels
export MG_KERN_DECODE=$K/muse_decode_a13.py MG_KERN_PREFILL=$K/muse_prefill_q5.py
SPEC="{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":15,\"kv_cache_dtype\":\"nvfp4\",\"num_speculative_tokens_per_batch_size\":[[1,64,5]]}"
exec vllm serve "$MODEL" ${REV[@]+"${REV[@]}"} --served-model-name $NAMES \
  --host "$HOST" --port "$PORT" --disable-uvicorn-access-log \
  --max-model-len 524288 --max-num-seqs $SEATS --max-num-batched-tokens 2048 \
  --cache-aware-admission-window 32 --cache-aware-admission-threshold 0 \
  --max-cudagraph-capture-size 192 \
  --gpu-memory-utilization 0.99 --kv-cache-dtype nvfp4_swa_fp8 \
  --speculative-config "$SPEC" \
  --mm-processor-cache-gb 0.5 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer \
  "$@"
