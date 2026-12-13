"""vLLM general plugin: run a candidate MoE kernel file for a range of batch sizes inside the real server.

vLLM loads every `vllm.general_plugins` entry point in each of its processes (API server, engine core, workers); this
directory carries a minimal .dist-info so that mounting it on PYTHONPATH is enough, with no package install.

With MOE_CANDIDATE=<kernel.py> set, register() wraps TritonExperts.apply (the unquantized MoE experts used with
--moe-backend triton). A call is sent to the candidate's Model when every condition of the operator contract holds:
  - MOE_CANDIDATE_MIN_N <= n <= MOE_CANDIDATE_MAX_N rows (defaults 1 and 64: config P's decode CUDA graphs; a
    prefill candidate uses 65 and 8192, config P's max-num-batched-tokens)
  - BF16 activations and weights, w13 (256, 1024, 2048) gate-then-up, w2 (256, 2048, 512), top-8, SiLU-gated
  - no expert map (no expert parallelism), no LoRA, router weights applied after the experts
Everything else runs vLLM's own Triton path unchanged. The candidate writes its own output
tensor and the wrapper copies it into vLLM's output buffer (one small copy per layer, counted in the measurement).

Every decision is logged once per (n, route) at INFO through vLLM's logger ("vllm.moe_candidate"), so the server log shows which batch
sizes ran the candidate, including the CUDA-graph capture sizes. Without MOE_CANDIDATE the plugin does nothing.
"""
import importlib.util
import os

_SEEN = set()
logger = None


def _once(key, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info(msg, *args)


def _load(path):
    spec = importlib.util.spec_from_file_location("moe_candidate_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model()


def register():
    global logger
    path = os.environ.get("MOE_CANDIDATE")
    if not path:
        return
    import torch
    from vllm.logger import init_logger
    logger = init_logger("vllm.moe_candidate")
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    if getattr(triton_moe.TritonExperts.apply, "_moe_candidate", False):
        return
    min_n = int(os.environ.get("MOE_CANDIDATE_MIN_N", "1"))
    max_n = int(os.environ.get("MOE_CANDIDATE_MAX_N", "64"))
    original = triton_moe.TritonExperts.apply
    state = {"model": None}

    def why_not(self, hidden_states, w1, w2, topk_ids, activation, expert_map, apply_router_weight_on_input):
        n = hidden_states.shape[0]
        if n == 0 or n < min_n or n > max_n:
            return f"n={n} outside {min_n}..{max_n}"
        if expert_map is not None:
            return "expert map (EP)"
        if getattr(self, "_lora_context", None) is not None:
            return "LoRA"
        if apply_router_weight_on_input:
            return "router weight on input"
        if activation != MoEActivation.SILU:
            return f"activation {activation}"
        if hidden_states.dtype != torch.bfloat16 or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            return f"dtype {hidden_states.dtype}/{w1.dtype}/{w2.dtype}"
        if tuple(w1.shape) != (256, 1024, 2048) or tuple(w2.shape) != (256, 2048, 512) or topk_ids.shape[1] != 8:
            return f"shape w1 {tuple(w1.shape)} w2 {tuple(w2.shape)} topk {topk_ids.shape[1]}"
        return None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        n = hidden_states.shape[0]
        reason = why_not(self, hidden_states, w1, w2, topk_ids, activation, expert_map, apply_router_weight_on_input)
        if reason is not None:
            _once((n, reason), "n=%d -> vLLM Triton (%s)", n, reason)
            return original(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                            global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
                            expert_tokens_meta, apply_router_weight_on_input)
        if state["model"] is None:
            state["model"] = _load(path)
            logger.info("loaded candidate %s", path)
        ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
        _once((n, "candidate"), "n=%d -> candidate (topk_ids %s, topk_weights %s)", n, topk_ids.dtype,
              topk_weights.dtype)
        output.copy_(state["model"](hidden_states, w1, w2, wts, ids))

    apply._moe_candidate = True
    triton_moe.TritonExperts.apply = apply
    logger.info("MoE candidate %s active for %d <= n <= %d (TritonExperts.apply wrapped)", path, min_n, max_n)
