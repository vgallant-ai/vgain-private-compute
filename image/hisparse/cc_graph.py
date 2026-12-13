# SPDX-License-Identifier: Apache-2.0
"""FULL decode CUDA graphs with eager breaks only at the HiSparse swap (bespoke).

Stock vLLM captures a FULL decode graph as
one monolithic torch.cuda.graph, so the CC HiSparse copy (a host-synchronous
CPU gather + encrypted H2D memcpy) could not run in it and would need
PIECEWISE, which breaks at every GDN/QSA/short-conv/indexer op (~-59 %
decode). Here a FULL graph is captured with vLLM's own
BreakableCUDAGraphCapture (the sglang-style runtime-break mechanism vLLM
already uses for breakable PIECEWISE). In FULL mode the stock
`eager_break_during_capture` ops do not break, so the only breaks are the
HiSparse `resolve_residency` calls added below: one per sparse-attention layer.

With no resolve_residency in a forward the capture holds a single graph segment and
replays exactly like the stock FULL graph.
"""

from __future__ import annotations

import contextlib
import functools
import os
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ON: bool | None = None


def enabled() -> bool:
    global _ON
    if _ON is None:
        flag = os.environ.get("VLLM_HISPARSE_CC_SEGMENTED_FULL", "auto")
        if flag == "auto":
            from vllm.platforms.cuda import _detect_confidential_compute

            _ON = bool(_detect_confidential_compute())
        else:
            _ON = flag == "1"
        logger.info("HiSparse CC: segmented FULL graphs %s", "ON" if _ON else "off")
    return _ON


class SegmentedFullGraph:
    """Stands in for torch.cuda.CUDAGraph in CudaGraphManager.graphs."""

    def __init__(self) -> None:
        self.capture: Any = None

    def replay(self) -> None:
        self.capture.replay()

    def reset(self) -> None:
        self.capture = None


def new_full_graph() -> Any:
    return SegmentedFullGraph() if enabled() else torch.cuda.CUDAGraph()


_NUM_LOGGED = 0


@contextlib.contextmanager
def full_graph_capture(graph: Any, pool: Any, stream: torch.cuda.Stream | None = None):
    if not isinstance(graph, SegmentedFullGraph):
        with torch.cuda.graph(graph, pool, stream=stream):
            yield
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    global _NUM_LOGGED
    install_resolve_residency_break()
    torch.cuda.synchronize()
    stream = stream if stream is not None else torch.cuda.Stream()
    cap = BreakableCUDAGraphCapture(pool=pool)
    with torch.cuda.stream(stream), cap:
        yield
    graph.capture = cap
    if _NUM_LOGGED < 3:
        _NUM_LOGGED += 1
        logger.info("HiSparse CC: FULL graph captured as %r", cap)


_INSTALLED = False


def install_resolve_residency_break() -> None:
    """Make every HiSparseRuntime.resolve_residency an eager break inside a capture."""
    global _INSTALLED
    if _INSTALLED:
        return
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.utils.torch_utils import weak_ref_tensor
    from vllm.v1.hisparse.runtime import HiSparseRuntime

    orig = HiSparseRuntime.resolve_residency

    def eager_resolve(self: HiSparseRuntime, **kw: Any) -> Any:
        # The copy stream must order after the graph segments launched before
        # this break on the current stream; the indexer's logical_topk_ready
        # event was recorded inside a captured segment, so it can't be waited
        # on from eager code. Join the whole compute stream instead.
        group = self.index_group
        ev = group.logical_topk_ready
        group.logical_topk_ready = None
        try:
            return orig(self, **kw)
        finally:
            group.logical_topk_ready = ev

    @functools.wraps(orig)
    def resolve_residency(self: HiSparseRuntime, **kw: Any) -> Any:
        cap = BreakableCUDAGraphCapture.current()
        if cap is None or not cap._capturing:
            return orig(self, **kw)
        weak = {k: weak_ref_tensor(v) for k, v in kw.items()}
        # Python state that a stock FULL graph bakes in at capture: the
        # per-forward swap step (reset by begin_forward, which runs inside the
        # captured forward and so never runs at replay) and whether the leader
        # prefetches the whole decode group.
        step = self._swap_step
        device_handle = kw["device_handle"]
        prefetch = device_handle.prefetch_decode_group

        def replay() -> Any:
            self._swap_step = step
            device_handle.prefetch_decode_group = prefetch
            return eager_resolve(self, **weak)

        return cap.add_eager(replay)

    HiSparseRuntime.resolve_residency = resolve_residency
    _INSTALLED = True
    logger.info("HiSparse CC: resolve_residency is an eager break in FULL graph capture")
