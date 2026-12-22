"""vLLM general plugin: Muse Glimmer 1.5's long-context attention layers (full attention over the NVFP4 KV cache)
on two kernel files (image/kernels).

  MG_KERN_DECODE  = <kernel.py>   replaces the server's FlashInfer XQA decode call
                                  (vllm.v1.attention.backends.flashinfer.flashinfer_xqa_batch_decode_with_kv_cache)
  MG_KERN_PREFILL = <kernel.py>   replaces the server's FlashInfer FA2 paged prefill
                                  (BatchPrefillWithPagedKVCacheWrapper.plan/run)

A kernel file gives Model().forward(q, kv_pages, block table(s), lengths) and returns the [rows, 32, 128] bf16 output.
kv_pages is the server's own KV page buffer [pages, 18432] uint8 (one page = K data, K scales, V data, V scales back to
back), handed over in place and read through the server's own block tables: no copy, no second cache, so conversation
memory stays where vLLM keeps it (the GPU).

A call goes to a kernel only inside its contract: 32 query heads x 128, 2 KV heads, NHD pages of 64 tokens, no sliding
window, no sinks, score scale 128 ** -0.5, value scale 1, the page layout above. Decode: any number of requests, any
tokens per request (the causal draft block). Prefill: causal, each request of the batch is one kernel call. Anything
else (the sliding-window layers, the drafter's layers) goes to the stock kernel untouched. Each routing decision is
logged once per (route, reason) through the vLLM logger "vllm.mg_kern" (no request content). Without the two
variables the plugin does nothing.

Source: the Muse Glimmer kernel project (Dec 2026); this is its measured routing with the bench-only verify, timing
and debug hooks removed.
"""
import importlib.util
import os

_done = False
QH, D, KVH, PAGE = 32, 128, 2, 64
SM = 128 ** -0.5


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Model().cuda().eval()


def register():
    global _done
    dsel, psel = os.environ.get("MG_KERN_DECODE"), os.environ.get("MG_KERN_PREFILL")
    if _done or not (dsel or psel):
        return
    _done = True
    import inspect
    import torch
    from vllm.logger import init_logger
    import vllm.v1.attention.backends.flashinfer as fib
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper as PW

    log = init_logger("vllm.mg_kern")
    kern, said = {}, set()
    u8 = torch.uint8

    def say(route, why):
        if (route, why) not in said:
            said.add((route, why))
            log.info("mg_kern: %s: %s", route, why)

    def model(route, path):
        if route not in kern:   # loaded at the first routed call (the device exists by then)
            kern[route] = _load(path, "mg_kern_" + route)
            log.info("mg_kern: %s kernel loaded from %s", route, path)
        return kern[route]

    def pages_of(kd, ks, vd, vs):
        """The server's page buffer [pages, 18432] behind the four NVFP4 views (no copy), or None if the cache is not
        laid out as the kernels expect (one page = K data, K scales, V data, V scales, dense)."""
        b = kd.data_ptr()
        if (kd.stride() != (18432, 128, 64, 1) or vd.stride() != (18432, 128, 64, 1)
                or ks.stride() != (18432, 16, 8, 1) or vs.stride() != (18432, 16, 8, 1)
                or (ks.data_ptr() - b, vd.data_ptr() - b, vs.data_ptr() - b) != (8192, 9216, 17408)):
            return None
        return kd.as_strided((kd.shape[0], 18432), (18432, 1))

    def is_sm(v):
        return not isinstance(v, torch.Tensor) and v is not None and abs(float(v) - SM) < 1e-9

    def is_one(v):
        return v is None or (not isinstance(v, torch.Tensor) and float(v) == 1.0)

    # ---- decode (XQA)
    if dsel:
        orig_xqa = fib.flashinfer_xqa_batch_decode_with_kv_cache

        # the keyword arguments the server passes (flashinfer.py, the XQA call); anything else goes to stock.
        # mask: vLLM's draft-block mask, causal for the target model (the drafter's non-causal attention does
        # not use XQA in this server); the kernel applies the same causal draft block.
        DECODE_KW = {"query", "kv_cache", "kv_cache_sf", "workspace_buffer", "block_tables", "seq_lens",
                     "max_seq_len", "bmm1_scale", "bmm2_scale", "window_left", "out", "sinks", "kv_layout",
                     "q_len_per_req", "mask", "q_cu_seq_lens"}

        def in_decode_contract(k):
            extra = set(k) - DECODE_KW
            if extra:
                return f"arguments {sorted(extra)}"
            kv, sf, q = k.get("kv_cache"), k.get("kv_cache_sf"), k.get("query")
            if sf is None or not isinstance(kv, (tuple, list)) or q is None or q.dim() != 3:
                return "not an NVFP4 KV call"
            if q.shape[1] != QH or q.shape[2] != D or q.dtype != torch.bfloat16:
                return f"query {tuple(q.shape)} {q.dtype}"
            if k.get("kv_layout") != "NHD" or tuple(kv[0].shape[1:]) != (PAGE, KVH, D // 2):
                return f"KV layout {k.get('kv_layout')} {tuple(kv[0].shape)}"
            if k.get("window_left", -1) >= 0:
                return "sliding window"
            if k.get("sinks") is not None or k.get("q_cu_seq_lens") is not None:
                return "sinks or ragged query lengths"
            if not is_sm(k.get("bmm1_scale")) or not is_one(k.get("bmm2_scale")):
                return f"scales {k.get('bmm1_scale')} {k.get('bmm2_scale')}"
            bt, sl, out = k.get("block_tables"), k.get("seq_lens"), k.get("out")
            if bt is None or sl is None or out is None:
                return "no block table, lengths or output"
            if out.dtype != torch.bfloat16 or tuple(out.shape) != tuple(q.shape):
                return f"output {tuple(out.shape)} {out.dtype}"
            T, B = k.get("q_len_per_req") or 1, bt.shape[0]
            if q.shape[0] != B * T:
                return f"rows {q.shape[0]} != {B} requests x {T}"
            return None

        def xqa_w(*a, **k):
            if a:
                return orig_xqa(*a, **k)
            try:
                why = in_decode_contract(k)
            except Exception as e:  # noqa: BLE001
                why = f"arguments not understood: {type(e).__name__}"
            if why is not None:
                say("decode", "stock kernel: " + why)
                return orig_xqa(**k)
            kv, sf = k["kv_cache"], k["kv_cache_sf"]
            pages = pages_of(kv[0].view(u8), sf[0].view(u8), kv[1].view(u8), sf[1].view(u8))
            if pages is None:
                say("decode", f"stock kernel: KV page layout {kv[0].stride()} {sf[0].stride()}")
                return orig_xqa(**k)
            m = model("decode", dsel)
            say("decode", f"kernel {os.path.basename(dsel)}")
            bt, sl = k["block_tables"], k["seq_lens"]
            if bt.dtype != torch.int32:
                bt = bt.to(torch.int32)
            if sl.dtype != torch.int32:
                sl = sl.to(torch.int32)
            k["out"].copy_(m(k["query"], pages, bt, sl))
            return None

        fib.flashinfer_xqa_batch_decode_with_kv_cache = xqa_w

    # ---- prefill (FA2 paged)
    if psel:
        p_plan, p_run = PW.plan, PW.run
        plan_sig = inspect.signature(p_plan)

        def in_prefill_contract(b):
            if b.get("num_qo_heads") != QH or b.get("num_kv_heads") != KVH or b.get("head_dim_qk") != D:
                return f"heads {b.get('num_qo_heads')}/{b.get('num_kv_heads')} x {b.get('head_dim_qk')}"
            if b.get("page_size") != PAGE or not b.get("causal") or b.get("window_left", -1) >= 0:
                return f"page {b.get('page_size')} causal {b.get('causal')} window {b.get('window_left')}"
            if not is_sm(b.get("sm_scale")) or b.get("logits_soft_cap"):
                return f"scale {b.get('sm_scale')} soft cap {b.get('logits_soft_cap')}"
            if b.get("kv_data_type") not in (u8, "uint8") or b.get("q_data_type") not in (torch.bfloat16, "bfloat16"):
                return f"types q {b.get('q_data_type')} kv {b.get('kv_data_type')}"
            if b.get("o_data_type") not in (None, torch.bfloat16, "bfloat16") or b.get("head_dim_vo") not in (None, D):
                return f"output {b.get('o_data_type')} x {b.get('head_dim_vo')}"
            if b.get("custom_mask") is not None or b.get("packed_custom_mask") is not None:
                return "custom mask"
            if b.get("pos_encoding_mode", "NONE") != "NONE":
                return f"position encoding {b.get('pos_encoding_mode')}"
            if b.get("v_sf_swizzled") or b.get("use_token_head_sf") or b.get("has_sinks") or b.get("prefix_len_ptr") is not None:
                return "swizzled or per-token scales, sinks or prefix items"
            return None

        def plan_w(self, *a, **k):
            self._mgk, self._mgk_plan = None, None
            try:
                bs = plan_sig.bind(self, *a, **k)
                bs.apply_defaults()
                b = bs.arguments
                why = in_prefill_contract(b)
                if why is None:
                    qo, ip = b["qo_indptr"].tolist(), b["paged_kv_indptr"].tolist()
                    last = b["paged_kv_last_page_len"].tolist()
                    # a copy, as the stock plan makes: the server may refill its index buffer for the next step
                    idx = b["paged_kv_indices"].to(dtype=torch.int32, copy=True)
            except Exception as e:  # noqa: BLE001
                b, why = None, f"plan arguments not understood: {type(e).__name__}"
            if why is not None:
                say("prefill", "stock kernel: " + why)
                return p_plan(self, *a, **k)
            self._mgk = {"qo": qo, "ip": ip, "idx": idx,
                         "kv_len": [(ip[i + 1] - ip[i] - 1) * PAGE + last[i] for i in range(len(qo) - 1)]}
            self._mgk_plan = (a, k)       # the stock plan runs only if a call falls back
            # the server checks these four on the wrapper after plan(); set them as the stock plan would
            self._causal, self._window_left = b.get("causal"), b.get("window_left", -1)
            self._sm_scale, self._logits_soft_cap = b.get("sm_scale"), b.get("logits_soft_cap") or 0.0
            return None

        def stock_run(self, q, kvc, a, k):
            if self._mgk_plan is not None:
                pa, pk = self._mgk_plan
                self._mgk_plan = None
                p_plan(self, *pa, **pk)
            return p_run(self, q, kvc, *a, **k)

        def run_w(self, q, paged_kv_cache, *a, **k):
            m = getattr(self, "_mgk", None)
            if m is None:
                return p_run(self, q, paged_kv_cache, *a, **k)
            sf = k.get("kv_cache_sf")
            why = None
            if a or sf is None or not isinstance(paged_kv_cache, (tuple, list)):
                why = "not an NVFP4 KV call"
            elif k.get("return_lse") or k.get("lse") is not None or set(k) - {"q_scale", "k_scale", "v_scale", "out", "kv_cache_sf"}:
                why = f"arguments {sorted(k)}"
            elif q.dim() != 3 or q.shape[1] != QH or q.shape[0] != m["qo"][-1] or q.dtype != torch.bfloat16:
                why = f"query {tuple(q.shape)} {q.dtype} for {m['qo'][-1]} planned rows"
            elif tuple(paged_kv_cache[0].shape[1:]) != (PAGE, KVH, D // 2):
                why = f"KV {tuple(paged_kv_cache[0].shape)}"
            elif not (is_one(k.get("q_scale")) and is_one(k.get("k_scale")) and is_one(k.get("v_scale"))):
                why = f"scales {k.get('q_scale')} {k.get('k_scale')} {k.get('v_scale')}"
            if why is not None:
                say("prefill", "stock kernel: " + why)
                return stock_run(self, q, paged_kv_cache, a, k)
            pages = pages_of(paged_kv_cache[0].view(u8), sf[0].view(u8), paged_kv_cache[1].view(u8), sf[1].view(u8))
            if pages is None:
                say("prefill", f"stock kernel: KV page layout {paged_kv_cache[0].stride()} {sf[0].stride()}")
                return stock_run(self, q, paged_kv_cache, a, k)
            mod = model("prefill", psel)
            say("prefill", f"kernel {os.path.basename(psel)}")
            out = k.get("out")
            if out is not None and (out.dtype != torch.bfloat16 or tuple(out.shape) != tuple(q.shape)):
                say("prefill", f"stock kernel: output {tuple(out.shape)} {out.dtype}")
                return stock_run(self, q, paged_kv_cache, a, k)
            idx = m["idx"].to(device=q.device)
            lens = torch.tensor(m["kv_len"], dtype=torch.int32, device=q.device)
            res = out if out is not None else torch.empty_like(q)
            for i in range(len(m["kv_len"])):
                r0, r1 = m["qo"][i], m["qo"][i + 1]
                if r1 > r0:
                    res[r0:r1].copy_(mod(q[r0:r1], pages, idx[m["ip"][i]:m["ip"][i + 1]], lens[i:i + 1]))
            return res

        PW.plan, PW.run = plan_w, run_w
    log.info("mg_kern: decode = %s, prefill = %s", dsel or "stock", psel or "stock")
