"""vLLM general plugin (entry point group vllm.general_plugins) that routes eligible FlashInfer paged-prefill runs to
the TileLang GQA extend kernel (v4v.py: the SGLang v4 kernel re-addressed for vLLM's cache layout).

Install: put this directory on PYTHONPATH (it holds this module plus a .dist-info with the entry point). vLLM's
load_general_plugins() calls install() in every process. Nothing changes unless VLLM_TL_ATTN=1.

Routing: FlashInfer BatchPrefillWithPagedKVCacheWrapper.plan()/run() are wrapped. The original plan() always runs,
so FlashInfer FA2 stays ready as the fallback. A run goes to TileLang only when every condition of the shape the
kernel was built and validated for holds: 24 Q / 4 KV heads, head_dim 256, BF16 Q and output, FP8 e4m3 KV with
scale 1 (q/k/v scale None or 1.0), causal, sm_scale 1/16, no soft cap / window / custom mask / sinks / LSE / FP4
scale factors, NHD (vLLM 0.34 default, LBNHC) or HND (LBHNC) pages with K|V packed in one 512-byte row per
(token, head), and a page size that is a multiple of 64. Anything else falls through to FA2 unchanged. CUDA-graph wrappers are never routed (vLLM runs prefill
attention eagerly between piecewise graphs).

Plan: vLLM plans with page_size = its attention block size (1600 tokens for this model) and block ids. Each
request's blocks are expanded to 64-token sub-page ids (block * page_size/64 + j), which is the v4 page metadata.

Env:
  VLLM_TL_ATTN=1|0            enable routing (0 = stock FA2)
  VLLM_TL_ATTN_KERNEL=path    kernel file exposing class Model (default: v4v.py next to this directory)
  VLLM_TL_ATTN_CUDA_HOME=path CUDA toolkit TileLang compiles with (scoped to the kernel build only)
  VLLM_TL_ATTN_LOG_EVERY=N    log routing counters every N run() calls (default 4000)
"""
import importlib.util
import inspect
import os
import sys

_ON = os.environ.get("VLLM_TL_ATTN", "0") == "1"
_KPATH = os.environ.get("VLLM_TL_ATTN_KERNEL",
                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4v.py"))
_TL_CUDA = os.environ.get("VLLM_TL_ATTN_CUDA_HOME")
_LOG_EVERY = int(os.environ.get("VLLM_TL_ATTN_LOG_EVERY", "4000"))
_H_Q, _H_KV, _D, _SUB = 24, 4, 256, 64
_SCALE = _D ** -0.5


def _log(msg):
    print(f"[vtlattn pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _install():
    import torch
    import flashinfer.prefill as fp

    W = fp.BatchPrefillWithPagedKVCacheWrapper
    if getattr(W, "_tl_patched", False):
        return
    orig_plan, orig_run = W.plan, W.run
    plan_sig = inspect.signature(orig_plan)
    st = {"model": None, "tl": 0, "fa2": 0, "why": {}, "run_why": {}, "calls": 0}
    BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn

    def count(d, reason):
        d[reason] = d.get(reason, 0) + 1

    def model():
        if st["model"] is not None:
            return st["model"]
        saved = {k: os.environ.get(k) for k in ("CUDA_HOME", "PATH")}
        try:
            if _TL_CUDA:
                if "tilelang" in sys.modules:
                    raise RuntimeError("tilelang imported before the scoped CUDA_HOME could apply")
                os.environ["CUDA_HOME"] = _TL_CUDA
                os.environ["PATH"] = f"{_TL_CUDA}/bin:" + os.environ.get("PATH", "")
            spec = importlib.util.spec_from_file_location("vtl_kernel", _KPATH)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            st["model"] = mod.Model()
            import tilelang.env as tle
            _log(f"kernel {_KPATH} built (TileLang CUDA_HOME={tle.CUDA_HOME})")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return st["model"]

    def why_not_plan(self, a):
        if "plan" in self.__dict__ or "run" in self.__dict__:
            return "instance-override"
        if getattr(self, "is_cuda_graph_enabled", False):
            return "cuda-graph-wrapper"
        if getattr(self, "_kv_layout", None) not in ("NHD", "HND"):
            return "layout"
        if getattr(self, "_backend", "fa2") not in ("fa2", "auto"):
            return "backend"
        if (a["num_qo_heads"], a["num_kv_heads"], a["head_dim_qk"]) != (_H_Q, _H_KV, _D):
            return "heads"
        if a["head_dim_vo"] not in (None, _D):
            return "head_dim_vo"
        if a["page_size"] % _SUB != 0:
            return "page_size"
        if not a["causal"]:
            return "not-causal"
        for k in ("custom_mask", "packed_custom_mask", "prefix_len_ptr", "token_pos_in_items_ptr",
                  "max_item_len_ptr", "seq_lens_q", "block_tables", "rope_scale", "rope_theta"):
            if a.get(k) is not None:
                return k
        if a["use_fp16_qk_reduction"] or a.get("use_token_head_sf"):
            return "qk-reduction-or-sf"
        if a["window_left"] is not None and a["window_left"] >= 0:
            return "window"
        if a["logits_soft_cap"]:
            return "soft_cap"
        if a["pos_encoding_mode"] != "NONE":
            return "pos_encoding"
        if a["sm_scale"] is not None and abs(a["sm_scale"] - _SCALE) > 1e-12:
            return "sm_scale"
        if a["q_data_type"] not in (BF16, "bfloat16"):
            return "q_dtype"
        if a["kv_data_type"] not in (FP8, "float8_e4m3fn", "fp8_e4m3"):
            return "kv_dtype"
        if a["o_data_type"] not in (None, BF16, "bfloat16"):
            return "o_dtype"
        return None

    def sub_pages(self, a):
        """Expand vLLM block lists to 64-token sub-page ids (v4 page metadata). indptr may start above 0."""
        P = a["page_size"]
        nsub = P // _SUB
        idx = a["paged_kv_indices"]
        dev = idx.device
        kv_h = a["paged_kv_indptr"].to("cpu", torch.int64)
        last = a["paged_kv_last_page_len"].to("cpu", torch.int64)
        qo_h = a["qo_indptr"].to("cpu", torch.int64)
        nblk = kv_h[1:] - kv_h[:-1]
        if nblk.numel() == 0 or int(nblk.min()) <= 0:
            return None, "empty-request"
        L = (nblk - 1) * P + last
        nq = qo_h[1:] - qo_h[:-1]
        if int(L.min()) <= 0 or bool((nq > L).any()) or bool((last > P).any()) or bool((last <= 0).any()):
            return None, "bad-lengths"
        nsp = (L + _SUB - 1) // _SUB
        sp_h = torch.zeros(nsp.numel() + 1, dtype=torch.int64)
        sp_h[1:] = torch.cumsum(nsp, 0)
        total = int(sp_h[-1])
        req = torch.repeat_interleave(torch.arange(nsp.numel()), nsp)
        c = torch.arange(total) - sp_h[:-1][req]
        blkpos = (kv_h[:-1][req] + c // nsub).to(dev, non_blocking=True)
        j = (c % nsub).to(dev, non_blocking=True)
        pages = (idx[blkpos].to(torch.int64) * nsub + j).to(torch.int32)
        lastsub = (L - (nsp - 1) * _SUB).to(torch.int32)
        return ((qo_h - qo_h[0]).to(torch.int32).to(dev, non_blocking=True),
                sp_h.to(torch.int32).to(dev, non_blocking=True), pages,
                lastsub.to(dev, non_blocking=True), int(qo_h[-1] - qo_h[0]), P, self._kv_layout), None

    def plan(self, *args, **kwargs):
        self._tl_meta = None
        out = orig_plan(self, *args, **kwargs)
        try:
            a = plan_sig.bind(self, *args, **kwargs)
            a.apply_defaults()
            a = a.arguments
            reason = why_not_plan(self, a)
            if reason is None:
                self._tl_meta, reason = sub_pages(self, a)
            if reason is not None:
                count(st["why"], reason)
        except Exception as e:  # never break serving: FA2 is already planned
            self._tl_meta = None
            count(st["why"], "plan-error")
            _log(f"plan error, FA2 fallback: {e!r}")
        return out

    def packed_kv(paged_kv_cache, P, layout):
        """The (blocks, P, 4, 512) [NHD] or (blocks, 4, P, 512) [HND] FP8 tensor behind vLLM's K / V views, or a
        reason string."""
        if not isinstance(paged_kv_cache, (tuple, list)) or len(paged_kv_cache) != 2:
            return "kv-not-tuple"
        k, v = paged_kv_cache
        mid = (_H_KV, P) if layout == "HND" else (P, _H_KV)
        if k.dtype != FP8 or v.dtype != FP8 or k.dim() != 4 or tuple(k.shape[1:]) != (*mid, _D) \
                or k.shape != v.shape:
            return "kv-shape"
        want = (_H_KV * P * 2 * _D, mid[1] * 2 * _D, 2 * _D, 1)
        if tuple(k.stride()) != want or tuple(v.stride()) != want:
            return "kv-stride"
        if v.data_ptr() != k.data_ptr() + _D:
            return "kv-not-packed"
        kv = k.as_strided((k.shape[0], *mid, 2 * _D), want, k.storage_offset())
        if layout == "NHD":  # a P-token NHD block is P/64 contiguous 64-token pages: address sub-pages directly
            kv = kv.view(k.shape[0] * (P // _SUB), _SUB, _H_KV, 2 * _D)
        return kv

    def run(self, q, paged_kv_cache, *args, q_scale=None, k_scale=None, v_scale=None, out=None, lse=None,
            return_lse=False, window_left=None, sinks=None, kv_cache_sf=None, **kw):
        m = getattr(self, "_tl_meta", None)
        st["calls"] += 1
        reason = None
        if m is None:
            reason = "no-plan"
        elif args or return_lse or lse is not None or sinks is not None or kv_cache_sf is not None:
            reason = "run-args"
        elif any(kw.get(k) for k in ("skip_softmax_threshold_scale_factor", "use_fp16_softmax", "uses_spcompress")):
            reason = "run-flags"
        elif any(s not in (None, 1.0) for s in (q_scale, k_scale, v_scale)):
            reason = "scales"
        elif window_left is not None and window_left >= 0:
            reason = "window"
        elif q.dtype != BF16 or q.dim() != 3 or tuple(q.shape[1:]) != (_H_Q, _D) or not q.is_contiguous() \
                or q.shape[0] != m[4]:
            reason = "q"
        kv = None
        if reason is None:
            kv = packed_kv(paged_kv_cache, m[5], m[6])
            if isinstance(kv, str):
                reason, kv = kv, None
        o3 = None
        if reason is None and out is not None:
            if out.dtype != BF16 or out.numel() != q.numel() or not out.is_contiguous():
                reason = "out"
            else:
                o3 = out.view(q.shape)
        if reason is None:
            qo, sp, pages, lastsub = m[:4]
            o = model()(q, kv, qo, sp, pages, lastsub, out=o3, layout=m[6])
            st["tl"] += 1
            res = out if out is not None else o
        else:
            if m is not None:
                count(st["run_why"], reason)
            res = orig_run(self, q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
                           out=out, lse=lse, return_lse=return_lse, window_left=window_left, sinks=sinks,
                           kv_cache_sf=kv_cache_sf, **kw)
            st["fa2"] += 1
        if st["calls"] % _LOG_EVERY == 0:
            _log(f"routing tl={st['tl']} fa2={st['fa2']} plan-fallback={st['why']} run-fallback={st['run_why']}")
        return res

    W.plan = plan
    W.begin_forward = plan
    W.run = run
    W._tl_patched = True
    W._tl_stats = st
    _log(f"patched FlashInfer paged prefill run (kernel={_KPATH})")


def install():
    try:  # optional: input-embedding table in pinned CPU memory via UVA (off unless VLLM_EMBED_UVA=1)
        import vtlembed
        vtlembed.install()
    except Exception as e:  # never block the attention plugin
        _log(f"vtlembed install failed: {e!r}")
    try:  # optional: KV-cache group size override (off unless VLLM_KV_GROUP_SIZE is set)
        import vtlgroup
        vtlgroup.install()
    except Exception as e:
        _log(f"vtlgroup install failed: {e!r}")
    try:  # optional: DFlash drafter groups in native KV offloading (off unless VLLM_DFLASH_OFFLOAD_FIX=1)
        import vtldflashoff
        vtldflashoff.install()
    except Exception as e:
        _log(f"vtldflashoff install failed: {e!r}")
    if _ON:
        _install()
    else:
        _log("VLLM_TL_ATTN!=1: plugin loaded, FlashInfer untouched")
