#!/bin/bash
# Qwen4-35B-A3B production serving profile (6 Dec 2026): one GPU per replica, the vLLM project's Qwen4 image
# (vllm/vllm-openai@sha256:5db74326..., vLLM f247de72b, Python 3.14) with two reviewed patches
# (image/vllm-cc-fixes.patch, image/vllm-hisparse-cc.patch) on the software disk.
#
# Native precision throughout: BF16 weights, BF16 conversation memory (KV cache), BF16 indexer cache, the model's own
# state dtypes. No FP8 KV, no speculative decoding.
# Prompt-step kernels (13 Dec 2026; source in image/kernels, the vLLM plugins that route to them in image/plugins,
# both on the software disk at /usr/local/lib/vpc-kernels and in the Python packages). The plugins send only the
# prompt rows of a step to these kernels; decode steps (CUDA graphs) keep vLLM's own path, except the MoE tile table:
#   MoE experts       --moe-backend triton with the tile table tuned on this card (moe-configs/); prompt batches of
#                     65..8192 rows run moe_prefill_k14a.py (moe_candidate)
#   sparse attention  the prompt-chunk rows of HiSparse's QSA call run qsa_prefill_b20p.py (qsa_candidate), which
#                     addresses vLLM's whole KV buffer (QSA_FULL_KV)
#   HC boundary       vLLM's own fused HC up projection + gate mix, which vLLM enables only on sm_90 (hc_fused), and
#                     the prompt-step combine-and-mix runs hc_boundary_h10.py (hc_candidate)
#   GDN               vLLM's own fused GDN prompt conv also for steps that mix decode and prompt rows (gdn_conv)
# 20 users at 256K context per GPU. HiSparse keeps each conversation's full KV in a fixed 101 GiB pool in enclave
# memory and copies the rows each step needs to the GPU, so 20 x 256K conversations fit where the GPU alone holds
# about 7 x 128K. Under CC the GPU cannot read enclave memory directly: the bespoke CC backend
# (vllm/v1/hisparse/cc_backend.py) gathers the rows on the CPU and copies them through a fixed 20 GiB ring of pinned
# chunks (VLLM_HISPARSE_CC_RING_GB), so pinned memory never grows with load.
# The arguments are the ones checked inside a GPU enclave of the production size (184 GiB, 32 vCPUs) on 6 Dec 2026:
# worst-case mixed load (20 users at once with new 250K conversations, no pauses, 1,024-token answers, images):
# 100/100 long messages finished, 0 preemptions, 52/54 returns reused the saved conversation, enclave memory peak
# 168.7 of 179.9 GiB, GPU peak 89.8 of 97.9 GiB.
# The PLE table (about 38 GiB) stays in vLLM's default CPU offload. In an enclave the GPU cannot read host memory
# directly, so vLLM copies the rows it needs from enclave memory to the GPU each step ("staging the CPU-offloaded PLE
# rows from host RAM"): the table never leaves enclave memory.
# Fleet requirements:
#   (a) cache_salt: vLLM puts it in the hash of a conversation's first block, and every later block chains from it,
#       so the prefix cache is keyed per salt (vllm/v1/core/kv_cache_utils.py); the HiSparse pool holds the same
#       blocks under the same hashes
#   (b) conversation memory stays in the GPU and in enclave memory (the HiSparse pool); never on a disk or the host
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
export CUDA_VISIBLE_DEVICES=${GPU:-0} HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HISPARSE_CC_RING_GB=20
K=/usr/local/lib/vpc-kernels
export VLLM_TUNED_CONFIG_FOLDER=$K/moe-configs \
  MOE_CANDIDATE=$K/moe_prefill_k14a.py MOE_CANDIDATE_MIN_N=65 MOE_CANDIDATE_MAX_N=8192 \
  QSA_CANDIDATE=$K/qsa_prefill_b20p.py QSA_FULL_KV=1 \
  HC_FUSED=1 HC_CANDIDATE=$K/hc_boundary_h10.py GDN_CONV=1
HS='{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":101}}'
exec vllm serve "$MODEL" ${REV[@]+"${REV[@]}"} --served-model-name $NAMES \
  --host "$HOST" --port "$PORT" --disable-uvicorn-access-log \
  --trust-remote-code \
  --max-model-len 262144 --max-num-seqs 20 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.855 --kv-cache-dtype bfloat16 --max-cudagraph-capture-size 64 \
  --moe-backend triton \
  --kv-transfer-config "$HS" --attention-config '{"hisparse_config":{"device_buffer_size":2051}}' \
  --mm-processor-cache-gb 0.5 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  "$@"
