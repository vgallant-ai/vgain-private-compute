"""vLLM general plugin: run a different sparse attention (QSA) implementation for the prompt-chunk rows inside the
real server.

Loaded like bench/e2e/plugin/moe_candidate (a minimal .dist-info, so mounting this directory on PYTHONPATH is
enough). Without QSA_CANDIDATE it does nothing.

Where the prompt-chunk rows are attended in config P (HiSparse, run_hisparse_qsa_attention), per full-attention layer
and forward step:
  resident  while every context page of the step's requests is on the GPU, ONE Qwen4ExpQSAImpl.attend call on all
            rows of the step (decode rows first, then prompt-chunk rows) over the resident cache view: the layer's
            [blocks, 1088, 1024] rows inside vLLM's whole KV buffer, with logical block IDs, positions, the resident
            block table and use_prefill_config=True. In the 61-user x 126K load this is the only prompt path seen
            (8000 of 8000 prompt calls; bench/e2e/plugin log "calls/rows per path").
  staged    otherwise HiSparse stages the prompt rows' KV from host memory (HiSparseMLAIndexGroup.stage_prefill_rows)
            and calls attend on the prompt-chunk rows over the staged rows (the form the operator was described in).
  physical  decode rows whose pages are not all resident: physical rows + valid counts. Never routed.
The plugin routes the PROMPT-CHUNK ROWS of the resident and staged calls; in a resident call the decode rows (the
first num_decode_tokens rows) are sent to vLLM's own kernel in a separate call, so both arms split identically.

  QSA_CANDIDATE=tuned          vLLM's Triton split-K kernel at the fastest passing launch config of the 64-config
                               sweep (bench/qsa_bench.py triton_tuned: block_n 16, 1 split, 4 warps) = the best
                               existing implementation
  QSA_CANDIDATE=<kernel.py>    any module exposing class Model with the operator's forward signature (an AKA
                               kernel). It writes its own output tensor; the wrapper copies it into vLLM's output
                               (one copy per call, counted in the measurement). The kernel is compiled on a small
                               synthetic call when the attention impl is built, i.e. during server start-up.
                               The kernel takes a KV buffer of < 2^31 elements (32-bit offsets) while vLLM's buffer
                               is larger, so the wrapper passes the slice of pages [lo, hi] that the chunk's
                               requests use (pages 0..max position // 1088 of each request's block-table row) with
                               the block table rebased to lo and the requests renumbered 0..k-1. Finding lo/hi reads
                               two numbers back to the host (one GPU->CPU sync per call), a cost only this arm pays.
                               If the slice is still >= 2^31 elements the call stays on vLLM's kernel (logged).
  QSA_ROUTE=staged             route only the staged call (default "all": resident and staged)
  QSA_FULL_KV=1                pass vLLM's whole resident KV buffer and block table (for a candidate that addresses
                               >= 2^31 elements); requests pass unchanged: the candidate must itself treat a padding
                               row (token_to_req -1, as in vLLM's warm-up) as reading nothing and giving 0;
                               default: slice the buffer to the pages the call uses when it has >= 2^31 elements, and
                               fall back to vLLM's kernel when that slice is still too large
  QSA_CHECK=<N>                correctness run (never in timing runs): on N routed calls spread over the run (every
                               QSA_CHECK_EVERY-th, default 199), also run vLLM's own kernel on the same rows and the
                               fp32 reference (bench/op/qwen4_qsa_prefill/reference.py at QSA_REFERENCE) on up to 256
                               evenly spaced rows over vLLM's ORIGINAL buffer and block table, and log both errors.

Logged at INFO through vLLM's logger ("vllm.qsa_candidate"): the route of every new (path, n, route) once, how many
HiSparse QSA calls each forward step made (one per full-attention layer: 10 expected), the attend calls and rows per
path, slices that did not fit, and the check results.
"""
import collections
import importlib.util
import os
import time

_SEEN = set()
logger = None
TUNED = (16, 1, 4)
HQ, D, PAGE, ROW = 16, 256, 1088, 1024   # ROW = elements per token: [K0 | V0 | K1 | V1] x 256
LIMIT = 2 ** 31


def _once(key, msg, *args):
    if key not in _SEEN:
        _SEEN.add(key)
        logger.info(msg, *args)


def _load(path, name="Model"):
    spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def register():
    global logger
    cand = os.environ.get("QSA_CANDIDATE")
    if not cand:
        return
    import torch
    from vllm.logger import init_logger
    logger = init_logger("vllm.qsa_candidate")
    from vllm.models.qwen4_exp.nvidia import model as _model  # noqa: F401  (qsa imports model: load it first)
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    Impl = qsa_mod.Qwen4ExpQSAImpl
    if getattr(Impl.attend, "_qsa_candidate", False):
        return
    check_n = int(os.environ.get("QSA_CHECK", "0"))
    check_every = int(os.environ.get("QSA_CHECK_EVERY", "199"))
    route = os.environ.get("QSA_ROUTE", "all")
    full_kv = os.environ.get("QSA_FULL_KV", "0") == "1"   # the candidate addresses any kv size: pass vLLM's whole buffer
    assert route in ("all", "staged")
    paths = collections.Counter()
    st = {"model": None, "staged": False, "nd": 0, "last_meta": None, "run": 0, "runs": collections.Counter(),
          "routed": 0, "checked": 0}
    orig_attend, orig_init = Impl.attend, Impl.__init__
    orig_stage, orig_run = HiSparseMLAIndexGroup.stage_prefill_rows, qsa_mod.run_hisparse_qsa_attention
    stock_select = qsa_ops._select_sm120_config

    def model():
        if st["model"] is None:
            st["model"] = _load(cand)().cuda()
            logger.info("loaded QSA candidate %s", cand)
        return st["model"]

    def warm():  # compile the candidate on a small synthetic call (one request, 2 pages, 32 rows)
        if cand == "tuned" or st["model"] is not None or not torch.cuda.is_available():
            return
        t = time.time()
        dev = torch.device("cuda", torch.cuda.current_device())
        n = 32
        q = torch.randn(n, HQ, D, device=dev, dtype=torch.bfloat16)
        kv = torch.randn(2, PAGE, ROW, device=dev, dtype=torch.bfloat16)
        idx = torch.full((n, 512), -1, device=dev, dtype=torch.int32)
        idx[:, 0] = 0
        pos = torch.arange(1000, 1000 + n, device=dev, dtype=torch.int64)
        bt = torch.arange(2, device=dev, dtype=torch.int32)[None]
        req = torch.zeros(n, device=dev, dtype=torch.int32)
        model()(q, kv, idx, pos, bt, req, torch.randn_like(q))
        torch.cuda.synchronize(dev)
        logger.info("QSA candidate compiled and run once on a synthetic call in %.1f s", time.time() - t)

    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        try:
            warm()
        except Exception as e:  # noqa: BLE001  (then it compiles on its first real call, which the log shows)
            logger.warning("QSA candidate warm-up failed (%r); compiling on first call instead", e)

    def run_hisparse(impl, group, layer, query, block_indices, positions, metadata, *a, **kw):
        st["nd"] = metadata.num_decode_tokens
        if metadata is st["last_meta"]:  # same forward step (the reference keeps the object's id unique)
            st["run"] += 1
        else:
            if st["run"]:
                st["runs"][st["run"]] += 1
                total = sum(st["runs"].values())
                if total in (1, 10, 100) or total % 500 == 0:
                    logger.info("HiSparse QSA calls per forward step after %d steps: %s", total,
                                dict(sorted(st["runs"].items())))
            st["last_meta"], st["run"] = metadata, 1
        return orig_run(impl, group, layer, query, block_indices, positions, metadata, *a, **kw)

    def stage(self, layer_index, kv_cache, attn_metadata):
        res = orig_stage(self, layer_index, kv_cache, attn_metadata)
        st["staged"] = True
        return res

    def why_not(query, kv_cache, selected_indices, block_table, token_to_req, use_prefill_config, positions):
        if positions is None or not use_prefill_config:
            return "not the logical-ID prefill form"
        if cand == "tuned":
            return None
        if query.dtype != torch.bfloat16 or kv_cache.dtype != torch.bfloat16:
            return f"dtype {query.dtype}/{kv_cache.dtype}"
        if tuple(query.shape[1:]) != (HQ, D) or selected_indices.shape[1] != 512:
            return f"shape q {tuple(query.shape)} indices {tuple(selected_indices.shape)}"
        rows = kv_cache.transpose(1, 2)
        if not rows.is_contiguous() or tuple(rows.shape[1:]) != (PAGE, 2, 2 * D):
            return f"kv view {tuple(kv_cache.shape)} contiguous={rows.is_contiguous()}"
        if positions.dtype != torch.int64 or block_table.dtype != torch.int32 or token_to_req.dtype != torch.int32:
            return "metadata dtype"
        return None

    def run_stock(self, layer, query, kv_cache, idx, bt, req, output, gate, positions, config=None):
        qsa_ops._select_sm120_config = stock_select if config is None else (lambda *a: config)
        try:
            orig_attend(self, layer, query, kv_cache, idx, bt, req, True, output, gate, positions=positions)
        finally:
            qsa_ops._select_sm120_config = stock_select

    def page_slice(kv, bt, req, positions):
        """kv [blocks, 1088, 1024] -> (kv slice, rebased block table, renumbered requests), or a reason."""
        if full_kv:  # whole buffer, vLLM's block table and requests as given (the candidate handles request -1)
            return kv, bt, req, None
        if kv.numel() < LIMIT:
            return kv, bt, req, None
        uniq, inv = torch.unique(req, return_inverse=True)
        maxpos = torch.zeros(uniq.numel(), dtype=torch.int64, device=req.device)
        maxpos.scatter_reduce_(0, inv, positions, "amax", include_self=False)
        rows = bt[uniq.long()]
        used = torch.arange(rows.shape[1], device=rows.device)[None] <= (maxpos // PAGE)[:, None]
        lo = torch.where(used, rows, torch.iinfo(torch.int32).max).min()
        hi = torch.where(used, rows, -1).max()
        lo, hi = torch.stack((lo, hi)).tolist()
        if (hi - lo + 1) * PAGE * ROW >= LIMIT:
            return None, None, None, f"pages {lo}-{hi} span {hi - lo + 1} >= {LIMIT // (PAGE * ROW) + 1}"
        return kv[lo:hi + 1], (rows - lo).to(torch.int32).contiguous(), inv.to(torch.int32), None

    def check(self, path, layer, query, kv_cache, idx, bt, req, output, gate, positions):
        import sys
        ref_dir = os.environ.get("QSA_REFERENCE", "/moe/qsa_op")
        if ref_dir not in sys.path:
            sys.path.insert(0, ref_dir)
        import reference as qref
        n = query.shape[0]
        r = torch.linspace(0, n - 1, min(n, 256), device=query.device).round().long().unique()
        stock = torch.empty_like(output)
        run_stock(self, layer, query, kv_cache, idx, bt, req, stock, gate, positions)
        kv = kv_cache.transpose(1, 2).flatten(2)
        ref = qref.Model(chunk=16)(query[r], kv, idx[r], positions[r], bt, req[r], gate.view_as(query)[r])

        def err(o):
            o, f = o.double(), ref.double()
            return {"rel_l2": round(float((o - f).norm() / f.norm().clamp_min(1e-30)), 5),
                    "max_abs": round(float((o - f).abs().max()), 5)}

        c, s = output[r], stock[r]
        logger.info("QSA check %d (%s): n=%d positions %d-%d requests %d rows %d | candidate vs fp32 %s | "
                    "vLLM vs fp32 %s | candidate == vLLM bitwise %.4f", st["checked"], path, n,
                    int(positions.min()), int(positions.max()), int(req.unique().numel()), len(r), err(c), err(s),
                    float((c == s).float().mean()))

    def attend(self, layer, query, kv_cache, selected_indices, block_table, token_to_req, use_prefill_config,
               output, output_gate, positions=None, valid_counts=None):
        staged, st["staged"] = st["staged"], False
        n = query.shape[0]
        path = "staged" if staged else ("physical" if valid_counts is not None else "resident")
        nd = st["nd"] if path == "resident" else 0
        paths[path + "_calls"] += 1
        paths[path + "_rows"] += n
        paths[path + "_decode_rows"] += nd
        if paths[path + "_calls"] in (1, 10, 100) or paths[path + "_calls"] % 2000 == 0:
            logger.info("QSA attend calls/rows per path: %s", dict(sorted(paths.items())))
        reason = "physical decode form" if path == "physical" else (
            "QSA_ROUTE=staged" if path == "resident" and route == "staged" else (
                "no prompt-chunk rows" if nd >= n else why_not(query, kv_cache, selected_indices, block_table,
                                                                token_to_req, use_prefill_config, positions)))
        if reason is not None:
            if path != "physical" and nd < n:
                _once((path, reason), "%s n=%d -> vLLM (%s)", path, n, reason)
            return orig_attend(self, layer, query, kv_cache, selected_indices, block_table, token_to_req,
                               use_prefill_config, output, output_gate, positions=positions,
                               valid_counts=valid_counts)
        if nd:  # decode rows of a resident call: vLLM's own kernel, as one call
            orig_attend(self, layer, query[:nd], kv_cache, selected_indices[:nd], block_table, token_to_req[:nd],
                        use_prefill_config, output[:nd], output_gate[:nd], positions=positions[:nd])
        q, idx, req, pos = query[nd:], selected_indices[nd:], token_to_req[nd:], positions[nd:]
        out, gate = output[nd:], output_gate[nd:]
        if cand == "tuned":
            _once((path, "tuned"), "%s prompt-chunk rows -> vLLM Triton at %s (first n=%d, decode rows %d)",
                  path, TUNED, n - nd, nd)
            return run_stock(self, layer, q, kv_cache, idx, block_table, req, out, gate, pos, TUNED)
        kv = kv_cache.transpose(1, 2).flatten(2)  # the cache rows [blocks, 1088, 1024]
        kv_s, bt_s, req_s, why = page_slice(kv, block_table, req, pos)
        if why is not None:
            paths["slice_too_wide_calls"] += 1
            _once(("wide", why), "%s n=%d -> vLLM (%s)", path, n - nd, why)
            return run_stock(self, layer, q, kv_cache, idx, block_table, req, out, gate, pos)
        st["routed"] += 1
        _once((path, "candidate"), "%s prompt-chunk rows -> candidate (first n=%d, decode rows %d, kv %s of %s)",
              path, n - nd, nd, tuple(kv_s.shape), tuple(kv.shape))
        out.copy_(model()(q, kv_s, idx, pos, bt_s, req_s, gate.view_as(q)))
        if check_n and st["checked"] < check_n and st["routed"] % check_every == 0:
            check(self, path, layer, q, kv_cache, idx, block_table, req, out, gate, pos)
            st["checked"] += 1

    attend._qsa_candidate = True
    Impl.attend = attend
    Impl.__init__ = init
    HiSparseMLAIndexGroup.stage_prefill_rows = stage
    qsa_mod.run_hisparse_qsa_attention = run_hisparse
    logger.info("QSA candidate %s active (route %s, check %d calls)", cand, route, check_n)
