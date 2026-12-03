"""Input-embedding table in pinned CPU memory, read by the GPU through UVA (zero-copy), for vLLM 0.34.

Why: Qwen3.8-27B's embed_tokens is 248,320 x 5,120 BF16 = 2.37 GiB, but each step reads only the rows of the
tokens in that step (10 KiB per token). vLLM's own UVA offloader (--cpu-offload-gb / --cpu-offload-params) uses
exactly this mechanism, but it only wraps decoder layers (make_layers) and vision towers, so embed_tokens can't be
selected with a flag. This applies vLLM's UVAOffloader._maybe_offload_to_cpu to that one module, inside the
runner's model-load memory measurement, so vLLM's KV sizing sees the freed memory.

Bare metal only: vLLM's is_uva_available() is False under NVIDIA Confidential Computing (pinned memory isn't
coherent there); the table then stays on the GPU and a log line says so.

Env: VLLM_EMBED_UVA=1 enables it (off by default).
"""
import os
import sys


def _log(msg):
    print(f"[vtlembed pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def install():
    if os.environ.get("VLLM_EMBED_UVA", "0") != "1":
        return
    from vllm.model_executor.model_loader import base_loader as bl
    if getattr(bl.BaseModelLoader.load_model, "_embed_uva", False):
        return
    orig = bl.BaseModelLoader.load_model

    def load_model(self, vllm_config, model_config, prefix=""):
        model = orig(self, vllm_config, model_config, prefix)
        import torch
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
        from vllm.model_executor.offloader.uva import UVAOffloader
        from vllm.utils.platform_utils import is_uva_available
        if not is_uva_available():
            _log("UVA unavailable (CC or no pinned memory): embedding table stays on the GPU")
            return model
        off = UVAOffloader(1 << 62, {"weight"})
        if not off.uva_offloading:
            _log("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA set: embedding table stays on the GPU")
            return model
        hits = 0
        for name, m in model.named_modules():
            if (name.rsplit(".", 1)[-1] == "embed_tokens" and isinstance(m, VocabParallelEmbedding)
                    and not isinstance(m, ParallelLMHead)):
                before = off.cpu_offload_bytes
                off._maybe_offload_to_cpu(m, f"{name}.")  # prefix ends in "." like wrap_modules passes
                got = off.cpu_offload_bytes - before
                if got:
                    hits += 1
                    _log(f"{name}.weight {tuple(m.weight.shape)} -> pinned CPU via UVA ({got / 2**30:.2f} GiB)")
        if not hits:
            _log("no embed_tokens weight offloaded: nothing moved")
        torch.accelerator.empty_cache()
        return model

    load_model._embed_uva = True
    bl.BaseModelLoader.load_model = load_model
    _log("model-loader hook installed")
