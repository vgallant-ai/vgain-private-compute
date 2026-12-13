"""vLLM general plugin: run the GDN prefill causal conv1d + post-conv prep with vLLM's own fused kernel
(ops.gdn_prefill_conv, csrc/mamba/gdn_prefill_conv.cu) in batches that mix decoding users with a prompt chunk.

What vLLM does today (model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py, _forward_core):
  pure prefill step (no decodes)   gdn_prefill_conv: conv + split + l2norm + gating in one kernel
  mixed step (decodes + prefill)   causal_conv1d_fn over every row, then fused_post_conv_prep on the prompt rows
A config P prefill step always holds ~30 decoding users, so the fused kernel never runs there. This plugin takes
the mixed step apart the same way vLLM's own branches do:
  decode rows   causal_conv1d_update (vLLM's decode-step conv), into a fresh output buffer
  prompt rows   gdn_prefill_conv, with the same arguments vLLM's pure-prefill branch passes
Conditions (else vLLM's original path, unchanged): no speculative decodes, one token per decode, no conv bias, SiLU,
gdn_prefill_conv_supported(). Both pieces update their own conv-state slots in place, as the original does.
Numerics: decode rows and conv states are bitwise equal to the original; q, k, v differ by at most one bf16 ulp
and g, beta by fp32 ulps (bench/study/gdn_conv_bench.py), the same as vLLM's pure-prefill steps already differ.

Mechanism: the module-level names causal_conv1d_fn and fused_post_conv_prep in qwen_gdn_linear_attn are wrapped.
The conv wrapper runs the decode conv and remembers the prompt rows; the prep wrapper, called next on exactly those
rows, runs gdn_prefill_conv (it needs a, b, A_log, dt_bias, which only the prep call receives).
Loaded like the other plugins in image/plugins (a minimal .dist-info on PYTHONPATH). Without GDN_CONV=1 it does nothing.
The plugin logs once which path the first mixed step took ("gdn_conv" lines in docker logs).
"""
import os

_done = False


def register():
    global _done
    if _done or os.environ.get("GDN_CONV", "0") != "1":
        return
    _done = True
    import torch
    from vllm.logger import init_logger
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gmod
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import gdn_prefill_conv, gdn_prefill_conv_supported

    logger = init_logger("vllm.gdn_conv")
    if getattr(gmod.causal_conv1d_fn, "_gdn_conv", False):
        return
    orig_conv, orig_prep = gmod.causal_conv1d_fn, gmod.fused_post_conv_prep
    pending = {}
    logged = set()

    def note(key, msg, *a):
        if key not in logged:
            logged.add(key)
            logger.info(msg, *a)

    def causal_conv1d_fn(x, weight, bias, conv_states, query_start_loc, cache_indices=None, has_initial_state=None,
                         activation="silu", *args, metadata=None, **kw):
        md = metadata
        xt = x.transpose(0, 1)  # caller passes (dim, tokens) views of a (tokens, dim) tensor
        nd = getattr(md, "num_decode_tokens", 0) or 0
        ndec = getattr(md, "num_decodes", 0) or 0
        ok = (md is not None and not args and not kw and getattr(md, "spec_sequence_masks", 1) is None
              and getattr(md, "num_prefills", 0) > 0 and ndec > 0 and nd == ndec and bias is None
              and activation in ("silu", "swish") and cache_indices is not None and has_initial_state is not None
              and gdn_prefill_conv_supported(xt[nd:], weight, conv_states, 128, 128))
        if not ok:
            return orig_conv(x, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state,
                             activation, *args, metadata=metadata, **kw)
        out = torch.empty(xt.shape, dtype=xt.dtype, device=xt.device)
        causal_conv1d_update(xt[:nd], conv_states, weight, None, activation, conv_state_indices=cache_indices[:ndec],
                             out=out[:nd])
        pending.clear()
        pending.update(ptr=out[nd:].data_ptr(), rows=xt.shape[0] - nd, x=xt[nd:], weight=weight,
                       conv_states=conv_states, qsl=query_start_loc[ndec:] - nd, idx=cache_indices[ndec:],
                       hi=has_initial_state[ndec:])
        note("mixed", "gdn_conv: mixed step (%d decodes + %d prompt rows) -> causal_conv1d_update + gdn_prefill_conv",
             ndec, xt.shape[0] - nd)
        return out.transpose(0, 1)

    def fused_post_conv_prep(conv_output, a, b, A_log, dt_bias, num_k_heads, head_k_dim, head_v_dim,
                             apply_l2norm=True, output_g_exp=False, beta_scale=1.0):
        p = pending.copy()
        pending.clear()
        if (p and conv_output.data_ptr() == p["ptr"] and conv_output.shape[0] == p["rows"] and apply_l2norm
                and head_k_dim == head_v_dim):
            return gdn_prefill_conv(p["x"], p["weight"], p["conv_states"], p["qsl"], p["idx"], p["hi"], a, b, A_log,
                                    dt_bias, num_k_heads, head_k_dim, output_g_exp=output_g_exp,
                                    beta_scale=beta_scale)
        if p:
            raise RuntimeError("gdn_conv: prep call did not match the pending prompt rows")
        return orig_prep(conv_output, a, b, A_log, dt_bias, num_k_heads, head_k_dim, head_v_dim,
                         apply_l2norm=apply_l2norm, output_g_exp=output_g_exp, beta_scale=beta_scale)

    causal_conv1d_fn._gdn_conv = True
    gmod.causal_conv1d_fn, gmod.fused_post_conv_prep = causal_conv1d_fn, fused_post_conv_prep
    logger.info("gdn_conv: mixed decode+prefill GDN steps use gdn_prefill_conv for the prompt rows")
