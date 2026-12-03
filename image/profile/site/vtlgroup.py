"""KV-cache group size override for vLLM 0.34's hybrid allocator (uniform page size path).

Why: vLLM groups hybrid layers so every group has the same number of layer slots, and picks the
SMALLEST attention-type bucket as that size (kv_cache_planning._get_kv_cache_groups_uniform_page_size,
see its FIXME: "Need a better strategy ... 20 full + 30 sw, where the group size should be 10").
Qwen3.8-27B + DFlash2 has buckets full=16, GDN=48, drafter sliding=5, so the size becomes 5:
the 16 full-attention layers take 4 groups x 5 = 20 slots (25% padding on the layer type that
holds every token). Size 16 pads only the drafter group (tail-only, ~7 blocks per request).

Same algorithm as vLLM (layers[i::num_groups] split, padding of the last group), only the size
is taken from VLLM_KV_GROUP_SIZE. Off unless that env var is set.
"""
import os
import sys


def _log(msg):
    print(f"[vtlgroup pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def install():
    gs = os.environ.get("VLLM_KV_GROUP_SIZE")
    if not gs:
        return
    gs = int(gs)
    from vllm.v1.core import kv_cache_planning as kp
    KVCacheGroup = kp.KVCacheGroup
    from vllm.utils.math_utils import cdiv
    if getattr(kp._get_kv_cache_groups_uniform_page_size, "_vtlgroup", False):
        return

    def grouped(layer_configs):
        buckets = [list(b) for b in kp._bucket_layers(layer_configs)]
        out = []
        for layers in buckets:
            n = cdiv(len(layers), gs)
            out += [layers[i::n] for i in range(n)]
        _log(f"group size {gs}: buckets {[len(b) for b in buckets]} -> {len(out)} groups, "
             f"padding {[cdiv(len(b), gs) * gs - len(b) for b in buckets]}")
        return [KVCacheGroup.from_layers({k: layer_configs[k] for k in names}) for names in out]

    grouped._vtlgroup = True
    kp._get_kv_cache_groups_uniform_page_size = grouped
    _log(f"installed (VLLM_KV_GROUP_SIZE={gs})")
