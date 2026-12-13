"""vLLM general plugin: on sm_120, run the hyper-connection (HC) up projection + gate mix with vLLM's own fused
Triton kernel (ops.hc.hc_up_gate_mix_triton) instead of the up GEMM followed by hc_gate_mix.

What vLLM does today (models/qwen4_exp/nvidia/hyperconnection.py, GatedResidual._up_gate_mix):
  sm_100   tcgen05 fused kernel (small-M CuTe kernel up to 32 tokens)
  sm_90    small-M CuTe kernel up to 16 tokens, the Triton fused kernel from 512 tokens
  other    (sm_120 included) up GEMM writes the [M, 4x2048] gate, hc_gate_mix reads it back
This plugin adds one branch for sm_120 only, with the same LoRA and support checks as the sm_90 branch:
  not LoRA, compute capability family 12x, hc_up_gate_mix_triton supported, num_tokens > HC_FUSED_MIN_M
  -> hc_up_gate_mix_triton(lowrank, xn, w_up)
Everything else falls through to vLLM's original method unchanged. The fused kernel rounds the gate to bf16 before
the sigmoid, as the GEMM output does, so it gives the same bits (bench/study/hc_fusion.py: max_abs 0 at M = 7646).

Loaded like bench/e2e/plugin/moe_candidate (a minimal .dist-info, so mounting this directory on PYTHONPATH is
enough). Without HC_FUSED=1 it does nothing.
  HC_FUSED=1            turn the branch on
  HC_FUSED_MIN_M=<n>    fused when num_tokens > n (default 32, the threshold of the proposed upstream change)
The plugin logs, once per token-count bucket, which path a call took ("hc_fused" lines in docker logs).
"""
import os

_done = False


def register():
    global _done
    if _done or os.environ.get("HC_FUSED", "0") != "1":
        return
    _done = True
    import torch
    from vllm.logger import init_logger
    from vllm.platforms import current_platform
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hcmod
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_up_gate_mix_triton

    logger = init_logger("vllm.hc_fused")
    min_m = int(os.environ.get("HC_FUSED_MIN_M", "32"))
    Cls = hcmod.GatedResidual
    if getattr(Cls._up_gate_mix, "_hc_fused", False):
        return
    orig = Cls._up_gate_mix
    seen = set()

    def bucket(n):
        return "<=%d" % min_m if n <= min_m else ("<=512" if n <= 512 else ">512")

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        n = xn.shape[0]
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        fused = (not lora and n > min_m and self._use_hc_up_gate_mix_triton
                 and current_platform.is_device_capability_family(120))
        b = (bucket(n), fused)
        if b not in seen:
            seen.add(b)
            logger.info("hc_fused: num_tokens %s -> %s", b[0], "hc_up_gate_mix_triton" if fused else "vLLM default")
        if fused:
            return hc_up_gate_mix_triton(lowrank, xn, self.input_mix_weight_up.weight)
        return orig(self, lowrank, xn)

    _up_gate_mix._hc_fused = True
    Cls._up_gate_mix = _up_gate_mix
    logger.info("hc_fused: GatedResidual._up_gate_mix uses hc_up_gate_mix_triton on sm_120 above %d tokens", min_m)
