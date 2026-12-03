"""DFlash/DSpark drafter groups in vLLM 0.34 native KV offloading (OffloadingConnector).

Problem (measured 2 Dec on GPU 3, DFlash2 + --kv-offloading-backend native): the connector looks up the drafter's
KV group (DFlashSlidingWindowManager, window 2048 = 3 chunks of 896) like a plain sliding-window group, so every tier
hit at h needs the 3 drafter chunks below h. A finished 40K conversation stores only 2 drafter chunks (the drafter
backs only a tail), so the drafter lookup misses and `_lookup_complete_chunks` returns 0 for ALL groups: the tier
stores conversations but serves none back.

Fix: the drafter group uses vLLM's own DFlash hit rule instead of the plain sliding-window one
(DFlashSlidingWindowManager.find_longest_cache_hit: "A prefix hit at h for a request of L tokens needs cached blocks
only in [L - sliding_window + 1, h): the drafter reads only past the last target token, and everything from h on is
recomputed"):
  1. the drafter group is taken out of the connector's generic lookup loop; after the target groups (full attention
     + GDN state) agree on a hit h, the drafter chunks overlapping [L - reach, h) must also be in the tier
     (reach = SlidingWindowManager.sliding_window_reach = window - 1 + retained). If one is missing the hit is 0, as
     before; if one is still being written the lookup is deferred, as before.
  2. at load time the connector sees the drafter blocks below L - reach as null (as the GPU prefix-cache hit leaves
     them: core allocates them but no draft step reads them), so only the confirmed chunks are loaded and the
     unwritten blocks are never recorded for storing.
Target KV and GDN state load exactly as without DFlash. The target verifies every draft, so the drafter can only
change the acceptance rate, never the output. Off unless VLLM_DFLASH_OFFLOAD_FIX=1.
"""
import os
import sys


def _log(msg):
    print(f"[vtldflashoff pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def install():
    if os.environ.get("VLLM_DFLASH_OFFLOAD_FIX") != "1":
        return
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler as S
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
    from vllm.v1.kv_offload.base import LookupResult
    C = S.OffloadingConnectorScheduler
    if getattr(C, "_vtldflashoff", False):
        return
    C._vtldflashoff = True

    init0 = C.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        cfgs = self.config.kv_group_configs
        idx = tuple(i for i, c in enumerate(cfgs) if issubclass(c.manager_cls, DFlashSlidingWindowManager))
        self._vtl_dflash_idx = idx
        if not idx:
            return
        self._vtl_reach = {i: cfgs[i].manager_cls.sliding_window_reach(cfgs[i].manager_config) for i in idx}
        self._vtl_by_group = {cfgs[i].group_idx: i for i in idx}
        self._sliding_window_groups = tuple(g for g in self._sliding_window_groups if g not in idx)
        self._lookup_groups = tuple(g for g in self._lookup_groups if g not in idx)
        _log(f"drafter groups {sorted(self._vtl_by_group)} use the DFlash hit rule (chunks in [L - reach, h), "
             f"reach {sorted(set(self._vtl_reach.values()))}); lookup order {self._lookup_groups}")

    C.__init__ = init

    lc0 = C._lookup_complete_chunks

    def lc(self, req_status, max_num_new_tokens=None):
        hits, boundary = lc0(self, req_status, max_num_new_tokens)
        idx = getattr(self, "_vtl_dflash_idx", ())
        if not idx or not hits:
            return hits, boundary
        req = req_status.req
        local = req_status.num_locally_computed_tokens
        h = local + hits
        pending = False
        for i in idx:
            cfg = self.config.kv_group_configs[i]
            tpc = cfg.tokens_per_chunk
            first = max(req.num_tokens - self._vtl_reach[i], local, 0) // tpc
            end = -(-h // tpc)
            keys = req_status.group_states[i].offload_keys
            for c in range(first, end):
                r = self.manager.lookup(keys[c], req_status.req_context)
                if r is LookupResult.MISS:
                    return 0, boundary
                if r is not LookupResult.HIT:
                    pending = True
            req_status.group_states[i].lookup_hit_end_chunk_idx = end
        if pending:
            return None, boundary
        return hits, boundary

    C._lookup_complete_chunks = lc

    usa0 = C.update_state_after_alloc

    def usa(self, request, blocks, num_external_tokens):
        by_group = getattr(self, "_vtl_by_group", None)
        if by_group and num_external_tokens:
            cfgs = self.config.kv_group_configs
            n_mask = {gi: min(len(blocks.blocks[gi]),
                              max(request.num_tokens - self._vtl_reach[i], 0) // cfgs[i].tokens_per_block)
                      for gi, i in by_group.items() if gi < len(blocks.blocks)}
            if any(n_mask.values()):  # short conversations (L <= reach) need no masking at all
                null = _null_block(blocks)
                if null is None:
                    # vLLM's null block is the block_id-0 placeholder (BlockPool.null_block); the connector skips
                    # is_null blocks and never uses block 0, so a stand-in is equivalent. Never fail the request.
                    null = _placeholder_null()
                new = []
                for gi, gb in enumerate(blocks.blocks):
                    n = n_mask.get(gi, 0)
                    if n:
                        gb = list(gb)
                        gb[:n] = [null] * n
                    new.append(gb)
                blocks = _with_blocks(blocks, new)
        return usa0(self, request, blocks, num_external_tokens)

    C.update_state_after_alloc = usa
    _log("installed")


def _null_block(blocks):
    for gb in blocks.blocks:
        for b in gb:
            if b.is_null:
                return b
    return None


_NULL = None


def _placeholder_null():
    global _NULL
    if _NULL is None:
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        _NULL = KVCacheBlock(block_id=0)
        _NULL.is_null = True
        _log("no null block in this request's blocks; using a block-0 placeholder for drafter masking")
    return _NULL


def _with_blocks(blocks, new):
    import copy
    out = copy.copy(blocks)
    out.blocks = tuple(new)
    return out
