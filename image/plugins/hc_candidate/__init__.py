"""vLLM general plugin: run a candidate kernel for the hyper-connection (HC) boundary of prompt steps inside the real
server (the qwen4_hc_boundary operator, bench/op/qwen4_hc_boundary).

A boundary is GatedResidual.combine_and_mix (models/qwen4_exp/nvidia/hyperconnection.py): combine the pending block
output into the 4-stream residual, grouped Gemma RMSNorm, down + inject GEMM, SiLU, up GEMM + gated stream mean.
vLLM runs it as hc_combine_norm -> down GEMM (+ SiLU) -> up GEMM + gate mix (or hc_up_gate_mix_triton with
bench/e2e/plugin/hc_fused). With HC_CANDIDATE=<kernel.py> set, register() wraps combine_and_mix and sends a call to
the candidate's Model when every condition of the operator contract holds:
  - HC_CANDIDATE_MIN_N <= n <= 8192 rows (default 65: config P's decode steps, n <= 64, run in CUDA graphs and keep
    vLLM's path; prompt steps hold the prompt chunk plus the decoding users)
  - not inside a CUDA-graph capture, no LoRA, a combining module with 4 streams of 2048, low rank 256, the merged
    [272, 8192] down + inject weight, a per-stream norm weight of 8192, eps 1e-6, all BF16
  - an injection from the previous boundary (the first boundary has none: vLLM's path)
  - the block output is a [n, 2048] tensor (attention) or a GatedSharedMoEOutput (MoE: routed + gated shared expert)
Everything else runs vLLM's original method unchanged. The candidate allocates its three outputs, as vLLM's path
does, so no copy is added: (new residual, block input, injection logits) are returned as they come.
Every decision is logged once per (bucket, route) through vLLM's logger ("vllm.hc_candidate").

HC_CANDIDATE_CHECK=<N> (correctness runs only, never timing runs): on N routed calls spread over the run (every
HC_CANDIDATE_CHECK_EVERY-th, default 97), also run vLLM's own method and the fp32 reference
(bench/op/qwen4_hc_boundary/reference.py, with bench/ mounted at /moe/bench) on the same inputs and write one JSON
line per call to HC_CANDIDATE_CHECK_OUT: the errors of both against the reference (bench/hc_bench.py's metrics and
gate), and whether the candidate's outputs equal vLLM's bitwise.
Loaded like bench/e2e/plugin/moe_candidate (a minimal .dist-info on PYTHONPATH). Without HC_CANDIDATE it does nothing.
"""
import importlib.util
import json
import os
import sys

_done = False


def _bench_import(name):
    """Import bench/<name>.py; hc_bench and gdn_bench each import their op's own `input` / `reference` modules, so
    those names are cleared before and restored after, letting both checks run in one server."""
    import importlib
    sys.path.insert(0, "/moe/bench")
    keep = {k: sys.modules.pop(k) for k in ("input", "reference") if k in sys.modules}
    try:
        return importlib.import_module(name)
    finally:
        for k in ("input", "reference"):
            sys.modules.pop(k, None)
        sys.modules.update(keep)


def _load(path):
    spec = importlib.util.spec_from_file_location("hc_candidate_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model()


def register():
    global _done
    path = os.environ.get("HC_CANDIDATE")
    if _done or not path:
        return
    _done = True
    import torch
    from vllm.logger import init_logger
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hcmod
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    logger = init_logger("vllm.hc_candidate")
    Cls = hcmod.GatedResidual
    if getattr(Cls.combine_and_mix, "_hc_candidate", False):
        return
    min_n = int(os.environ.get("HC_CANDIDATE_MIN_N", "65"))
    check_n = int(os.environ.get("HC_CANDIDATE_CHECK", "0"))
    check_every = int(os.environ.get("HC_CANDIDATE_CHECK_EVERY", "97"))
    check_out = os.environ.get("HC_CANDIDATE_CHECK_OUT", "/moe/check/hc.jsonl")
    orig = Cls.combine_and_mix
    st = {"model": None, "routed": 0, "checked": 0, "bench": None}
    seen = set()
    empty = {}

    def note(key, msg, *a):
        if key not in seen:
            seen.add(key)
            logger.info(msg, *a)

    def bucket(n):
        return "<=64" if n <= 64 else ("<=512" if n <= 512 else ("<=8192" if n <= 8192 else ">8192"))

    def why_not(self, h, blk, inj):
        n = h.shape[0]
        if n < min_n or n > 8192:
            return "n outside %d..8192" % min_n
        if torch.cuda.is_current_stream_capturing():
            return "CUDA-graph capture"
        if not self.use_combine or inj is None:
            return "no combine" if not self.use_combine else "no injection (first boundary)"
        if not isinstance(self.input_mix_weight_up, ReplicatedLinear) or \
                not isinstance(self.input_mix_weight_down_block_inject, MergedColumnParallelLinear):
            return "LoRA or other linear"
        wd, wu, nw = self.input_mix_weight_down_block_inject.weight, self.input_mix_weight_up.weight, self.hc_norm.weight
        if (self.hc_count, self.hidden_size, self.hc_lowrank) != (4, 2048, 256) or tuple(wd.shape) != (272, 8192) \
                or tuple(wu.shape) != (8192, 256) or nw.numel() != 8192 or abs(self.config.rms_norm_eps - 1e-6) > 1e-12:
            return "shape or eps"
        if isinstance(blk, GatedSharedMoEOutput):
            ts = (blk.routed, blk.shared, blk.shared_gate)
            if blk.routed.shape != (n, 2048) or blk.shared.shape != (n, 2048) or blk.shared_gate.shape != (n, 1):
                return "MoE block shape"
        elif isinstance(blk, torch.Tensor):
            ts = (blk,)
            if blk.shape != (n, 2048):
                return "block shape"
        else:
            return "block type %s" % type(blk).__name__
        if any(t.dtype != torch.bfloat16 for t in (h, wd, wu, nw, inj) + ts):
            return "dtype"
        if h.shape != (n, 8192) or h.stride(1) != 1 or inj.shape != (n, 4) or inj.stride(1) != 1:
            return "residual or injection layout"
        return None

    def run(self, h, blk, inj):
        if st["model"] is None:
            st["model"] = _load(path)
            logger.info("hc_candidate: loaded %s", path)
        wd, wu, nw = self.input_mix_weight_down_block_inject.weight, self.input_mix_weight_up.weight, self.hc_norm.weight
        if isinstance(blk, GatedSharedMoEOutput):
            args = (h, blk.routed, blk.shared, blk.shared_gate, inj, nw, wd, wu)
        else:
            if h.device not in empty:
                empty[h.device] = (torch.empty(0, 2048, dtype=torch.bfloat16, device=h.device),
                                   torch.empty(0, 1, dtype=torch.bfloat16, device=h.device))
            args = (h, blk) + empty[h.device] + (inj, nw, wd, wu)
        r = st["model"](*args)
        return (r["new_res"], r["out"], r["inj_out"]), args

    def check(self, h, blk, inj, outs, args):
        if st["bench"] is None:
            hb = _bench_import("hc_bench")
            st["bench"] = (hb, hb.href.Model())
        hb, ref = st["bench"]
        torch.cuda.synchronize()
        v = orig(self, h, blk, inj)
        rf = ref(*args)
        ec, ev = hb.errors(list(outs), rf), hb.errors(list(v), rf)
        rec = {"call": st["routed"], "prefix": getattr(self, "_hc_cand_prefix", ""), "n": h.shape[0],
               "kind": "after_moe" if isinstance(blk, GatedSharedMoEOutput) else "after_attn",
               "candidate": ec, "vllm": ev, "candidate_pass": hb.passes(ec), "vllm_pass": hb.passes(ev),
               "bitwise_equal_vllm": {k: bool(torch.equal(a, b)) for k, a, b in zip(hb.OUTS, outs, v)}}
        with open(check_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info("hc_candidate check %d: %s", st["checked"], json.dumps(rec))

    orig_init = Cls.__init__

    def __init__(self, *a, **k):
        orig_init(self, *a, **k)
        self._hc_cand_prefix = k.get("prefix", a[2] if len(a) > 2 else "")

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        n = hidden_states.shape[0]
        reason = why_not(self, hidden_states, prev_block_output, prev_injection)
        if reason is not None:
            note((bucket(n), reason), "hc_candidate: n %s -> vLLM (%s)", bucket(n), reason)
            return orig(self, hidden_states, prev_block_output, prev_injection)
        note((bucket(n), "cand"), "hc_candidate: n %s -> candidate", bucket(n))
        outs, args = run(self, hidden_states, prev_block_output, prev_injection)
        st["routed"] += 1
        if check_n and st["checked"] < check_n and st["routed"] % check_every == 1:
            st["checked"] += 1
            check(self, hidden_states, prev_block_output, prev_injection, outs, args)
        return outs

    combine_and_mix._hc_candidate = True
    Cls.__init__, Cls.combine_and_mix = __init__, combine_and_mix
    logger.info("hc_candidate: %s runs GatedResidual.combine_and_mix for %d <= n <= 8192 (check %d calls)", path,
                min_n, check_n)
