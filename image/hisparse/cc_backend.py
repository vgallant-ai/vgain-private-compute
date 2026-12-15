# SPDX-License-Identifier: Apache-2.0
"""HiSparse under NVIDIA Confidential Computing (bespoke, Dec 2026).

The stock CUDA backend registers the host KV pool with cudaHostRegister and
lets two kernels (hisparse_gather_compact, hisparse_gather_plan) read it
zero-copy. Under CC, cudaHostRegister is refused and the GPU cannot read
enclave memory directly. This backend keeps every GPU-side kernel that works
on GPU memory and replaces the two host readers with the pattern the Qwen4
PLE host table already uses in CC:

    row list D2H -> CPU index_select from the host pool into a pinned chunk
    -> one explicit H2D copy -> GPU index_copy into the destination rows.

- The host KV pool is ordinary (pageable) enclave memory of a fixed size;
  copies into the GPU go through the driver's encrypted bounce path.
- Every H2D copy stages through a fixed ring of pinned chunks allocated once
  at start (VLLM_HISPARSE_CC_RING_GB), so pinned memory never grows with load.
- The CPU gather runs on torch's OpenMP threads; follower layers of an index
  group copy in a background thread while the GPU computes the leader layer.
- FULL decode CUDA graphs are captured as segments broken at each HiSparse
  swap (cc_graph.py), so the host-synchronous copy runs eagerly between them.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.v1.hisparse.backend import CUDAHiSparseBackend

logger = init_logger(__name__)

_cudart: ctypes.CDLL | None = None


def _rt() -> ctypes.CDLL:
    global _cudart
    if _cudart is None:
        from vllm.utils.system_utils import find_loaded_library

        torch.cuda.init()
        path = find_loaded_library("libcudart")
        assert path is not None, "libcudart is not loaded"
        lib = ctypes.CDLL(path)
        lib.cudaHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.cudaHostAlloc.restype = ctypes.c_int
        lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
        lib.cudaFreeHost.restype = ctypes.c_int
        _cudart = lib
    return _cudart


_ALLOCS: dict[int, int] = {}


def host_alloc(nbytes: int) -> torch.Tensor:
    """Exact-size cudaHostAlloc'd int8 CPU tensor (no power-of-two rounding)."""
    ptr = ctypes.c_void_p()
    err = _rt().cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes), 0)
    if err != 0:
        raise RuntimeError(f"cudaHostAlloc({nbytes / 2**30:.1f} GiB) failed: {err}")
    buf = (ctypes.c_int8 * nbytes).from_address(ptr.value)
    t = torch.frombuffer(buf, dtype=torch.int8, count=nbytes)
    _ALLOCS[t.data_ptr()] = ptr.value
    return t


def host_free(t: torch.Tensor) -> None:
    p = _ALLOCS.pop(t.data_ptr(), None)
    if p is not None:
        _rt().cudaFreeHost(ctypes.c_void_p(p))


class _Staging:
    """Grow-only pinned CPU buffer plus an event guarding its reuse."""

    def __init__(self) -> None:
        self.buf: torch.Tensor | None = None
        self.event: torch.cuda.Event | None = None

    def get(self, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
        if self.event is not None:
            self.event.synchronize()
        need = rows * width * dtype.itemsize
        if self.buf is None or self.buf.numel() < need:
            size = max(need, 64 << 20)
            self.buf = torch.empty(size, dtype=torch.int8, pin_memory=True)
        return self.buf[:need].view(dtype).view(rows, width)

    def done(self) -> None:
        if self.event is None:
            self.event = torch.cuda.Event()
        self.event.record()


# Largest single H2D chunk for prefill staging (rows are gathered in pieces).
_CHUNK_BYTES = int(os.environ.get("VLLM_HISPARSE_CC_CHUNK_MB", "256")) << 20


# Fixed copy ring: every host-to-GPU copy stages through one of a fixed set of
# pinned chunks allocated once at start, so pinned RAM never grows with load
# (the caching host allocator kept 256 MiB blocks whenever the CPU ran ahead of
# the copy engine). VLLM_HISPARSE_CC_RING_GB sets the total; 0 = old behaviour.
_RING_GB = float(os.environ.get("VLLM_HISPARSE_CC_RING_GB", "0"))


class _Ring:
    def __init__(self, total_bytes: int, chunk_bytes: int) -> None:
        n = max(2, total_bytes // chunk_bytes)
        self.chunk = chunk_bytes
        self.slots = [host_alloc(chunk_bytes) for _ in range(n)]
        self.events: list = [None] * n
        # Last in, first out: hand back the chunk released most recently. Under
        # CC a copy from pinned pages not used recently runs about 3x slower
        # (24 MB: 2.3 ms when reusing up to 4 chunks, 7.1-7.6 ms when rotating
        # over 8-80), so reusing the same few chunks keeps copies fast. Each
        # chunk is still guarded by the event of the copy that last read it.
        self.free = list(range(n))
        self.cv = threading.Condition()
        logger.info("HiSparse CC: fixed copy ring %d x %d MiB = %.2f GiB pinned",
                    n, chunk_bytes >> 20, n * chunk_bytes / 2**30)

    def take(self, rows: int, width: int, dtype: torch.dtype):
        need = rows * width * dtype.itemsize
        if need > self.chunk:
            raise RuntimeError(f"ring chunk too small: {need} > {self.chunk}")
        with self.cv:
            while not self.free:
                self.cv.wait()
            k = self.free.pop()
        ev = self.events[k]
        if ev is not None:
            ev.synchronize()  # the copy that last read this chunk has finished
        return k, self.slots[k][:need].view(dtype).view(rows, width)

    def release(self, k: int) -> None:
        ev = self.events[k]
        if ev is None:
            ev = self.events[k] = torch.cuda.Event()
        ev.record()
        with self.cv:
            self.free.append(k)
            self.cv.notify()


_RING = None
_RING_LOCK = threading.Lock()


def _ring():
    global _RING
    if _RING is None and _RING_GB > 0:
        with _RING_LOCK:
            if _RING is None:
                _RING = _Ring(int(_RING_GB * 2**30), _CHUNK_BYTES)
    return _RING


def _upload_rows(
    host: torch.Tensor,
    src_rows: torch.Tensor,
    dst: torch.Tensor,
    dst_rows: torch.Tensor,
    staging: _Staging,
) -> None:
    """dst[dst_rows[i]] = host[src_rows[i]] (host: CPU 2D, dst: GPU 2D view)."""
    n = src_rows.numel()
    if n == 0:
        return
    width = host.shape[1]
    step = max(1, _CHUNK_BYTES // (width * host.element_size()))
    dst_rows_gpu = dst_rows.to(dst.device, non_blocking=False)
    for s in range(0, n, step):
        e = min(n, s + step)
        ring = _ring()
        if ring is not None:
            k, buf = ring.take(e - s, width, host.dtype)
            _par_select(host, src_rows[s:e], buf)
            rows = buf.to(dst.device, non_blocking=True)
            ring.release(k)
        else:
            buf = staging.get(e - s, width, host.dtype)
            torch.index_select(host, 0, src_rows[s:e], out=buf)
            rows = buf.to(dst.device, non_blocking=True)
            staging.done()
        dst.index_copy_(0, dst_rows_gpu[s:e], rows)


def _flat_rows(cache: torch.Tensor) -> torch.Tensor:
    """(blocks, block_size, w) paged view -> (blocks*block_size, w) row view.

    Works for strided (layer-interleaved) slabs: a row index r maps to
    block r // block_size, offset r % block_size, exactly as the 3D view.
    """
    if cache.ndim == 2:
        return cache
    nb, bs, w = cache.shape
    if cache.stride(0) == bs * w and cache.stride(1) == w and cache.stride(2) == 1:
        return cache.view(nb * bs, w)
    return None  # type: ignore[return-value]


# ---- Faster CPU copy path -----------------------------------------------------
# vLLM pins the serving process to 1 torch CPU thread, so the row gather from
# the host pool was single-threaded. Gather on torch's own OpenMP threads
# instead (see _par_select), read the row list back once per index group
# instead of once per layer. Follower layers can also be copied in a background
# thread (VLLM_HISPARSE_CC_OVERLAP=1); with the reuse-first ring below that is
# slower than copying them in line, so it is off by default.
_THREADS = int(os.environ.get("VLLM_HISPARSE_CC_THREADS", "16"))
_OVERLAP = os.environ.get("VLLM_HISPARSE_CC_OVERLAP", "0") == "1"
# Fast path: when the scheduler reports that every request's context pages are
# on the device, the residency kernel resolves every row to a device page and
# the swap list is empty by construction, so the host read-back of the list is
# skipped. VLLM_HISPARSE_CC_FASTPATH_CHECK=1 still reads the list and logs any
# non-empty one under the flag (expected: none).
_FASTPATH = os.environ.get("VLLM_HISPARSE_CC_FASTPATH", "1") == "1"
_FASTPATH_CHECK = os.environ.get("VLLM_HISPARSE_CC_FASTPATH_CHECK", "0") == "1"
_GROUP_PLAN = os.environ.get("VLLM_HISPARSE_CC_GROUP_PLAN", "1") == "1"
_MIN_ROWS_PER_THREAD = 256
_BG = ThreadPoolExecutor(1, thread_name_prefix="hscc-bg")


_SELECT_LOCK = threading.Lock()


def _par_select(host: torch.Tensor, src: torch.Tensor, out: torch.Tensor) -> None:
    """out[i] = host[src[i]] on _THREADS intra-op (OpenMP) threads.

    Measured in the TD (69K rows x 1152 B): 1 thread 14.8 ms, 16 OpenMP threads
    1.2 ms, a 16-thread Python pool 5.8 ms (GIL + launch overhead). vLLM sets
    torch to 1 thread for serving, so raise it only around the gather. The
    OpenMP thread count is per calling thread; the lock keeps the main thread
    and the follower worker from oversubscribing the cores together.
    """
    if src.numel() < _MIN_ROWS_PER_THREAD * 2 or _THREADS <= 1:
        torch.index_select(host, 0, src, out=out)
        return
    with _SELECT_LOCK:
        prev = torch.get_num_threads()
        torch.set_num_threads(_THREADS)
        try:
            torch.index_select(host, 0, src, out=out)
        finally:
            torch.set_num_threads(prev)


_TIME = {"sync_s": 0.0, "syncs": 0, "copy_cpu_s": 0.0}

_STATS = {"compact_calls": 0, "compact_rows": 0, "plan_calls": 0, "plan_rows": 0,
          "fast_skips": 0, "fast_checked": 0, "fast_violations": 0}


def _count(kind: str, rows: int) -> None:
    _STATS[kind + "_calls"] += 1
    _STATS[kind + "_rows"] += rows
    n = _STATS[kind + "_calls"]
    if n == 1 or n % 500 == 0:
        logger.info("HiSparse CC stats: %s time %s", _STATS,
                    {k: round(v, 2) for k, v in _TIME.items()})


class _CCCacheOps:
    """torch.ops._C_cache_ops with the two host-memory readers replaced."""

    def __init__(self, runtime: Any) -> None:
        self._ops = torch.ops._C_cache_ops
        self._runtime = runtime
        self._decode_staging = _Staging()
        self._prefill_staging = _Staging()
        # "physical": row r lives at base + r * row_bytes (the space the attention
        # kernel indexes with attention_block_stride); "block": hot[r // bs, r % bs].
        self.dev_row_mode = os.environ.get("VLLM_HISPARSE_CC_DEVROW", "physical")
        self._proxy: torch.Tensor | None = None
        self._logged = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ops, name)

    def hisparse_resolve_residency(self, host_cache: torch.Tensor, *args: Any) -> Any:
        # The stock op validates that host_cache is pinned CPU memory; under CC
        # the pool is ordinary TD RAM. If it refuses, hand it a pinned stand-in
        # of the same shape (stride-0 rows): it only needs the row count.
        if self._proxy is None:
            try:
                return self._ops.hisparse_resolve_residency(host_cache, *args)
            except RuntimeError as e:
                if "pinned" not in str(e):
                    raise
                row = torch.zeros((1, host_cache.shape[1]), dtype=host_cache.dtype, pin_memory=True)
                self._proxy = row.expand(host_cache.shape[0], host_cache.shape[1])
                logger.warning("HiSparse CC: resolve_residency gets a pinned stand-in pool (%s)", str(e)[:120])
        return self._ops.hisparse_resolve_residency(self._proxy, *args)

    def _check_not_capturing(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "HiSparse CC backend cannot run inside a CUDA graph; use "
                "-cc.cudagraph_mode=PIECEWISE or --enforce-eager."
            )

    def plan_compact(
        self, host_rows: torch.Tensor, dev_rows: torch.Tensor, counts: torch.Tensor
    ) -> dict[str, Any] | None:
        """One host-synchronous read of the swap list (shared by a whole group)."""
        t, k = host_rows.shape
        if t == 0:
            return None
        t0 = time.perf_counter()
        meta = torch.cat(
            (counts.view(t, 1).to(torch.int32), host_rows, dev_rows), dim=1
        ).cpu()
        _TIME["sync_s"] += time.perf_counter() - t0
        _TIME["syncs"] += 1
        c = meta[:, 0].clamp(0, k)
        if int(c.sum()) == 0:
            return None
        mask = torch.arange(k)[None, :] < c[:, None]
        return {
            "src": meta[:, 1 : 1 + k][mask].to(torch.long),
            "dst": meta[:, 1 + k :][mask].to(torch.long),
            "dst_gpu": None,
        }

    def apply_plan(
        self, plan: dict[str, Any] | None, host_cache: torch.Tensor, hot_cache: torch.Tensor
    ) -> None:
        """Copy plan rows from one layer's host pool into its hot cache (current stream)."""
        if plan is None:
            return
        src, dst = plan["src"], plan["dst"]
        _count("compact", src.numel())
        t0 = time.perf_counter()
        try:
            self._apply_plan(plan, src, dst, host_cache, hot_cache)
        finally:
            _TIME["copy_cpu_s"] += time.perf_counter() - t0

    def _apply_plan(self, plan, src, dst, host_cache, hot_cache) -> None:
        w = hot_cache.shape[-1]
        if not self._logged:
            self._logged = True
            logger.info("HiSparse CC: hot cache shape %s stride %s, dev rows %s, "
                        "threads %d, group plan %s, overlap %s",
                        tuple(hot_cache.shape), tuple(hot_cache.stride()), self.dev_row_mode,
                        _THREADS, _GROUP_PLAN, _OVERLAP)
        if hot_cache.ndim == 3 and self.dev_row_mode == "physical":
            nb, bs, _ = hot_cache.shape
            rows = (nb - 1) * (hot_cache.stride(0) // w) + bs
            flat = torch.as_strided(hot_cache, (rows, w), (w, 1), hot_cache.storage_offset())
            dst_gpu = plan["dst_gpu"]
            if dst_gpu is None:
                dst_gpu = dst.pin_memory().to(hot_cache.device, non_blocking=True)
                plan["dst_gpu"] = dst_gpu
            n = src.numel()
            step = max(1, _CHUNK_BYTES // (w * host_cache.element_size()))
            for a in range(0, n, step):
                e = min(n, a + step)
                # Caching host allocator: a pinned block is reused only after
                # the async copy that read it has finished.
                ring = _ring()
                if ring is not None:
                    k, buf = ring.take(e - a, w, host_cache.dtype)
                    _par_select(host_cache, src[a:e], buf)
                    rows = buf.to(hot_cache.device, non_blocking=True)
                    ring.release(k)
                    flat.index_copy_(0, dst_gpu[a:e], rows)
                    continue
                buf = torch.empty((e - a, w), dtype=host_cache.dtype, pin_memory=True)
                _par_select(host_cache, src[a:e], buf)
                flat.index_copy_(0, dst_gpu[a:e], buf.to(hot_cache.device, non_blocking=True))
            return
        if hot_cache.ndim == 3:
            nb, bs, _ = hot_cache.shape
            if self.dev_row_mode == "stride":
                stride_rows = hot_cache.stride(0) // w
                blk, off = dst // stride_rows, dst % stride_rows
            else:
                blk, off = dst // bs, dst % bs
            flat = _flat_rows(hot_cache)
            if flat is not None:
                _upload_rows(host_cache, src, flat, blk * bs + off, self._decode_staging)
                return
            tmp = torch.empty((src.numel(), w), dtype=hot_cache.dtype, device=hot_cache.device)
            _upload_rows(
                host_cache, src, tmp, torch.arange(src.numel()), self._decode_staging
            )
            hot_cache[blk.to(hot_cache.device), off.to(hot_cache.device)] = tmp
        else:
            _upload_rows(host_cache, src, hot_cache, dst, self._decode_staging)

    def hisparse_gather_compact(
        self,
        host_cache: torch.Tensor,
        hot_cache: torch.Tensor,
        host_rows: torch.Tensor,
        dev_rows: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        self._check_not_capturing()
        if host_cache.is_cuda:  # probe / GPU-resident pool: stock kernel
            return self._ops.hisparse_gather_compact(
                host_cache, hot_cache, host_rows, dev_rows, counts
            )
        self.apply_plan(self.plan_compact(host_rows, dev_rows, counts), host_cache, hot_cache)

    def hisparse_gather_plan(
        self,
        host_cache: torch.Tensor,
        staged: torch.Tensor,
        row_ids: torch.Tensor,
        dst_rows: torch.Tensor,
        miss_mask: torch.Tensor,
    ) -> None:
        self._check_not_capturing()
        if host_cache.is_cuda:
            return self._ops.hisparse_gather_plan(
                host_cache, staged, row_ids, dst_rows, miss_mask
            )
        n = row_ids.shape[-1]
        if n == 0:
            return
        meta = torch.stack(
            (
                row_ids.reshape(-1).to(torch.int64),
                dst_rows.reshape(-1).to(torch.int64),
                miss_mask.reshape(-1).to(torch.int64),
            )
        ).cpu()
        sel = (meta[2] != 0) & (meta[0] >= 0)
        _count("plan", int(sel.sum()))
        if not bool(sel.any()):
            return
        w = staged.shape[-1]
        _upload_rows(
            host_cache,
            meta[0][sel],
            staged.view(-1, w),
            meta[1][sel],
            self._prefill_staging,
        )


class CCHiSparseBackend(CUDAHiSparseBackend):
    """CUDA HiSparse backend for GPUs in Confidential Computing mode."""

    # The shared (TP>1) pool is an mmap registered with cudaHostRegister.
    supports_shared_host_pool = False

    pool_kind = os.environ.get("VLLM_HISPARSE_CC_POOL", "pageable")

    def allocate_host_pool(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        page = 4096
        padded = (size + page - 1) // page * page
        if self.pool_kind == "hostalloc":
            pool = host_alloc(padded)
        else:  # ordinary TD RAM, like the PLE table; DMA via the driver's bounce path
            backing = torch.empty(padded + page, dtype=torch.int8)
            off = (-backing.data_ptr()) % page
            pool = backing[off : off + padded]
        logger.info(
            "HiSparse CC: host KV pool %.1f GiB (%s; no cudaHostRegister, no "
            "GPU zero-copy reads).",
            padded / 2**30,
            self.pool_kind,
        )
        return pool[:size], pool

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        # Already driver-pinned by cudaHostAlloc; registration is refused in CC.
        return

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        host_free(tensor)

    def create_cache_ops(self, runtime: Any) -> Any:
        if _GROUP_PLAN:
            _install_group_plan()
        _ring()  # allocate the fixed ring up front so RAM use is flat from start
        return _CCCacheOps(runtime)

    def gather_device_rows(
        self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor
    ) -> None:
        """Stock copy, done in chunks so it needs no second full-size buffer.

        The stock version materialises every device row in one temporary as
        large as the staging buffer itself (2.4 GiB for 12 returning 110K
        conversations), which the warmup-sized memory budget does not cover.
        """
        n = destination.shape[0]
        row_bytes = destination.shape[-1] * destination.element_size()
        step = max(1, _CHUNK_BYTES // max(row_bytes, 1))
        block_size = source.shape[1]
        for s in range(0, n, step):
            rows = row_ids[s : s + step].to(torch.long).clamp_min(0)
            payload = source[rows // block_size, rows % block_size]
            if payload.dtype != destination.dtype:
                payload = payload.contiguous().view(destination.dtype)
            destination[s : s + step].copy_(payload)


# ---- Group plan runtime patch -------------------------------------------------


def _join(rt: Any) -> None:
    fut = getattr(rt, "_cc_future", None)
    if fut is not None:
        rt._cc_future = None
        fut.result()


def _join_group(group: Any) -> None:
    _join(group.leader)
    for rt in group.followers:
        _join(rt)


def _bg_one(plan: Any, rt: Any, stream: torch.cuda.Stream, device: Any) -> None:
    torch.cuda.set_device(device)
    with torch.cuda.stream(stream):
        rt.cache_ops.apply_plan(plan, rt.host_cache, rt.hot.cache)
        rt._layer_ready_event.record(stream)


_GROUP_INSTALLED = False


def _install_group_plan() -> None:
    """HiSparseRuntime: one swap-list read per index group; followers overlapped."""
    global _GROUP_INSTALLED
    if _GROUP_INSTALLED:
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.forward_context import in_piecewise_cudagraph
    from vllm.v1.hisparse.runtime import HiSparseRuntime

    orig_stage = HiSparseRuntime._resolve_and_stage_group
    orig_wait = HiSparseRuntime.wait_for_staged_swap

    def _resolve_and_stage_group(self: Any, **kw: Any) -> None:
        ops = self.cache_ops
        if not isinstance(ops, _CCCacheOps) or self.host_cache.is_cuda:
            return orig_stage(self, **kw)
        group = self.index_group
        _join_group(group)
        device_handle = kw["device_handle"]
        shared_rows = kw["shared_rows"]
        compute_stream = torch.accelerator.current_stream()
        if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
            group.copy_stream.wait_event(group.logical_topk_ready)
        else:
            group.copy_stream.wait_stream(compute_stream)
        with group.copy_stream:
            self._launch_residency_kernel(
                device_handle=device_handle,
                req_id_per_token=kw["req_id_per_token"],
                num_valid_rows=kw["num_valid_rows"],
                block_table=kw["block_table"],
                topk_indices=kw["logical_topk_indices"],
                block_size=kw["block_size"],
                return_valid_counts=kw["return_valid_counts"],
                shared_rows=shared_rows,
                attention_indices_out=kw["attention_indices_out"],
                valid_counts_out=kw["valid_counts_out"],
            )
            ops._check_not_capturing()
            shared = group.shared_topk
            fast = _FASTPATH and device_handle.all_context_pages_on_device
            if fast and not _FASTPATH_CHECK:
                _STATS["fast_skips"] += 1
                if _STATS["fast_skips"] == 1 or _STATS["fast_skips"] % 5000 == 0:
                    logger.info("HiSparse CC fast path: %s", _STATS)
                runtimes = [self]
                if device_handle.prefetch_decode_group:
                    runtimes.extend(group.followers)
                for rt in runtimes:
                    if rt._layer_ready_event is None:
                        rt._layer_ready_event = torch.Event()
                    rt._layer_ready_event.record(group.copy_stream)
                    rt._swap_staged = True
                return
            plan = ops.plan_compact(
                shared.swap_host_physical_rows[shared_rows],
                shared.swap_device_physical_rows[shared_rows],
                shared.swap_counts[shared_rows],
            )
            if fast:
                _STATS["fast_checked"] += 1
                if plan is not None:
                    _STATS["fast_violations"] += 1
                    logger.warning("HiSparse CC fast path: %d rows to copy under the flag",
                                   plan["src"].numel())
            runtimes = [self]
            if device_handle.prefetch_decode_group:
                runtimes.extend(group.followers)
            for rt in runtimes:
                if rt._layer_ready_event is None:
                    rt._layer_ready_event = torch.Event()
                rt._swap_staged = True
            ops.apply_plan(plan, self.host_cache, self.hot.cache)
            self._layer_ready_event.record(group.copy_stream)
            rest = runtimes[1:]
            if not rest:
                return
            if plan is None:
                for rt in rest:
                    rt._layer_ready_event.record(group.copy_stream)
                return
            if _OVERLAP and BreakableCUDAGraphCapture.current() is None:
                # One task per follower on a single FIFO worker: layers finish
                # in order, and each follower waits only for its own copy.
                for rt in rest:
                    rt._cc_future = _BG.submit(_bg_one, plan, rt, group.copy_stream, self.device)
                return
            for rt in rest:
                rt.cache_ops.apply_plan(plan, rt.host_cache, rt.hot.cache)
                rt._layer_ready_event.record(group.copy_stream)

    def wait_for_staged_swap(self: Any) -> None:
        _join(self)
        return orig_wait(self)

    HiSparseRuntime._resolve_and_stage_group = _resolve_and_stage_group
    HiSparseRuntime.wait_for_staged_swap = wait_for_staged_swap
    _GROUP_INSTALLED = True
    logger.info("HiSparse CC: group swap plan ON (threads %d, overlap %s, fast path %s, check %s)",
                _THREADS, _OVERLAP, _FASTPATH, _FASTPATH_CHECK)
