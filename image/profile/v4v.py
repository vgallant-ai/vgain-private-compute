"""Qwen3.8-27B full-attention layer, cached-context prefill (extend): causal GQA over a paged FP8 KV cache.

vLLM-layout variant of v4 (1 Dec 2026). The maths, tiling and instruction sequence are v4's; only the cache
addressing differs. vLLM 0.34 (FlashInfer backend) stores one layer as [blocks, block_tokens, 4 KV heads, 512]
(NHD = LBNHC, vLLM's default) or [blocks, 4 KV heads, block_tokens, 512] (HND = LBHNC) FP8, with K in content
bytes 0..255 and V in 256..511 of each (token, head) row. Layout and block size are compile-time constants. A block of
block_tokens (a multiple of 64, e.g. 1600) is addressed here as block_tokens/64 sub-pages of 64 tokens:
kv_indices hold sub-page ids s = block * (block_tokens // 64) + j, and sub-page s is rows 64 j .. 64 j + 63
of block s // (block_tokens // 64). The page-level metadata (indptr / indices / last_page_len) is the v4 one.

TileLang implementation. One CTA handles a 128-row tile of one (request, KV head) pair, where a row is a
(query token, head-in-group) pair, so every K/V page that is loaded feeds all 6 query heads of the group.
Each key tile is exactly one 64-token page, located at run time through kv_indptr / kv_indices.

Numerics: Q stays BF16; K is dequantised e4m3 -> BF16 (exact) and Q.K is a BF16 tensor-core MMA with FP32
accumulation; the online softmax (max, exp2 with log2(e) folded into the scale, row sum, rescale) is FP32;
P is rounded to FP16 and V is dequantised e4m3 -> FP16 (exact), so P.V is an FP16 tensor-core MMA with FP32
accumulation (FP16 keeps 11 significand bits of P against BF16's 8). Output is BF16.

Structure of the key loop (all of it on the default stream, no asynchronous copies):
  * The tensor-core MMAs are throughput-bound on this GPU, so the remaining time is page loading and the
    softmax. Page loads are software-pipelined through registers: the FP8 bytes of V(k) are loaded into
    per-thread staging registers before the Q.K MMA of tile k and those of K(k+1) before its P.V MMA, so the
    memory latency overlaps tensor-core work. Conversion to BF16 / FP16 and the store to shared memory happen
    one phase later, between barriers, so no shared buffer is ever written while it is being read.
  * Q, K, V and the output accumulator are handled as two 128-column halves (two MMAs each). This halves the
    per-thread V operand registers of the P.V MMA and keeps the kernel inside the 255-register limit.
  * Launch-plan and CSR-derived scalars are computed once into locals instead of being re-derived at each use.
  * Codegen: the kernel is compiled with --ftz=true (denormal results flush to zero; no fast-math, no
    approximate divide), and the final division by the row sum is done without a divide instruction - a
    reciprocal seed, one Newton step and an exact FMA remainder correction of the quotient - because any
    IEEE divide / reciprocal instruction in this kernel costs about 0.65 ms on the large shape. Measured
    output is bit-identical to the plain-division, non-ftz build on both benchmark shapes.

torch is used only to allocate the output tensor and to hand tensor pointers to the compiled kernel.
"""
import torch
import torch.nn as nn
import tilelang
import tilelang.language as T

_HQ, _HKV, _D, _PAGE = 24, 4, 256, 64
_GROUP = _HQ // _HKV
_BLOCK_M = 128  # rows per CTA tile; a row is (token, head-in-group)
_BLOCK_N = _PAGE  # keys per tile: exactly one page
_THREADS = 256
_MERGE_ROWS = 32  # rows per CTA of the split-KV merge kernel


@tilelang.jit(
    pass_configs={
        # K0/K1 and V0/V1 are never live at the same time, so each pair may share one 16 KB region
        # (Q 64 KB + K/V 32 KB = 96 KB of shared memory per CTA).
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
        # Every global access is in bounds by construction (clamped / guarded indices, pages from kv_indices).
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
    compile_flags=["--ftz=true"],
)
def _build_gqa_extend(blk_tok=1600, hnd=False, block_M=_BLOCK_M, block_N=_BLOCK_N, threads=_THREADS):
    # blk_tok (vLLM block size) is a compile-time constant: one kernel per block size, so the sub-page split
    # (page // nsub, page % nsub) is a division by a constant.
    heads, head_kv, dim, group = _HQ, _HKV, _D, _GROUP
    half = dim // 2
    scale = (1.0 / dim) ** 0.5 * 1.44269504  # 1/sqrt(d) * log2(e)
    q_dtype = T.bfloat16
    kv_dtype = T.float8_e4m3fn
    pv_dtype = T.float16
    accum_dtype = T.float32

    def stage_layout(i, j):
        # Staging-register layout of a (block_N, 128) FP8 slice for 256 threads and one 64-key page: a thread
        # owns one 8-byte column chunk of 4 rows (16 rows x 16 chunks per row group), so a warp reads two
        # contiguous 128-byte row halves per load.
        return (i % 16) * 16 + j // 8, (i // 16) * 8 + j % 8

    num_q = T.dynamic("num_q")
    num_blocks = T.dynamic("num_blocks")
    num_idx = T.dynamic("num_idx")
    num_ptr = T.dynamic("num_ptr")
    batch = T.dynamic("batch")
    num_slots = T.dynamic("num_slots")

    @T.prim_func
    def main(
        Q: T.Tensor([num_q, heads, dim], q_dtype),
        KV: T.Tensor([num_blocks, head_kv, blk_tok, 2 * dim] if hnd else [num_blocks, blk_tok, head_kv, 2 * dim], kv_dtype),
        qo_indptr: T.Tensor([num_ptr], T.int32),
        kv_indptr: T.Tensor([num_ptr], T.int32),
        kv_indices: T.Tensor([num_idx], T.int32),
        kv_last_page_len: T.Tensor([batch], T.int32),
        Output: T.Tensor([num_q, heads, dim], q_dtype),
        PartO: T.Tensor([num_slots, block_M, dim], accum_dtype),
        PartML: T.Tensor([num_slots, block_M, 2], accum_dtype),
        split_tiles: T.int32,
        pieces: T.int32,
    ):
        # Grid: ((row tile or tile piece) x KV head, request). The row-tile extent is an upper bound taken
        # from the total query count; CTAs past a request's own rows run zero key tiles and write nothing.
        # The last `split_tiles` row tiles are each cut along the key axis into `pieces` CTAs (split-KV) that
        # write unnormalised partial states to PartO / PartML for the merge kernel; all other tiles are
        # processed whole and write Output directly. Any (split_tiles, pieces >= 1) is correct.
        with T.Kernel(
            (T.ceildiv(num_q * group, block_M) - split_tiles + split_tiles * pieces) * head_kv, batch, threads=threads
        ) as (bx, bz):
            by = bx % head_kv
            unit = bx // head_kv
            whole_tiles = T.ceildiv(num_q * group, block_M) - split_tiles
            is_piece = unit >= whole_tiles
            # Scalars derived from the launch plan and the CSR metadata are computed once into locals.
            sp = T.alloc_var(T.int32)
            tile = T.alloc_var(T.int32)
            piece = T.alloc_var(T.int32)
            q_start = T.alloc_var(T.int32)
            n_q = T.alloc_var(T.int32)
            page_start = T.alloc_var(T.int32)
            n_keys = T.alloc_var(T.int32)
            offset = T.alloc_var(T.int32)
            row0 = T.alloc_var(T.int32)
            n_rows = T.alloc_var(T.int32)
            loop_range = T.alloc_var(T.int32)
            n_full = T.alloc_var(T.int32)
            k_begin = T.alloc_var(T.int32)
            k_end = T.alloc_var(T.int32)
            k = T.alloc_var(T.int32)
            page = T.alloc_var(T.int64)
            blk = T.alloc_var(T.int64)
            tok0 = T.alloc_var(T.int32)
            nsub = blk_tok // block_N
            sp = T.max(unit - whole_tiles, 0)
            tile = unit
            piece = 0
            if is_piece:
                tile = whole_tiles + sp // pieces
                piece = sp % pieces
            Q0 = T.alloc_shared([block_M, half], q_dtype)
            Q1 = T.alloc_shared([block_M, half], q_dtype)
            K0 = T.alloc_shared([block_N, half], q_dtype)
            K1 = T.alloc_shared([block_N, half], q_dtype)
            V0 = T.alloc_shared([block_N, half], pv_dtype)
            V1 = T.alloc_shared([block_N, half], pv_dtype)
            # FP8 staging registers (32 bytes per thread each). A page slice is loaded into them one phase
            # before it is needed, so the memory latency overlaps the tensor-core work of the previous phase.
            SK0 = T.alloc_fragment([block_N, half], kv_dtype)
            SK1 = T.alloc_fragment([block_N, half], kv_dtype)
            SV0 = T.alloc_fragment([block_N, half], kv_dtype)
            SV1 = T.alloc_fragment([block_N, half], kv_dtype)
            T.annotate_layout(
                {
                    SK0: T.Fragment([block_N, half], forward_fn=stage_layout),
                    SK1: T.Fragment([block_N, half], forward_fn=stage_layout),
                    SV0: T.Fragment([block_N, half], forward_fn=stage_layout),
                    SV1: T.Fragment([block_N, half], forward_fn=stage_layout),
                }
            )
            acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
            acc_s_cast = T.alloc_fragment([block_M, block_N], pv_dtype)
            acc_o0 = T.alloc_fragment([block_M, half], accum_dtype)
            acc_o1 = T.alloc_fragment([block_M, half], accum_dtype)
            scores_max = T.alloc_fragment([block_M], accum_dtype)
            scores_max_prev = T.alloc_fragment([block_M], accum_dtype)
            scores_scale = T.alloc_fragment([block_M], accum_dtype)
            scores_sum = T.alloc_fragment([block_M], accum_dtype)
            logsum = T.alloc_fragment([block_M], accum_dtype)
            rescale = T.alloc_var(T.bool)

            q_start = qo_indptr[bz]
            n_q = qo_indptr[bz + 1] - q_start
            page_start = kv_indptr[bz]
            n_keys = (kv_indptr[bz + 1] - page_start - 1) * block_N + kv_last_page_len[bz]
            offset = n_keys - n_q  # query token t may attend keys 0 .. offset + t
            row0 = tile * block_M
            n_rows = n_q * group

            # Rows are (token, head-in-group). Rows past the request's end re-read a clamped valid token so
            # the load stays in bounds; those rows are never written back.
            for i, d in T.Parallel(block_M, half):
                Q0[i, d] = Q[T.min(q_start + (row0 + i) // group, num_q - 1), by * group + (row0 + i) % group, d]
            for i, d in T.Parallel(block_M, half):
                Q1[i, d] = Q[T.min(q_start + (row0 + i) // group, num_q - 1), by * group + (row0 + i) % group, half + d]

            T.fill(acc_o0, 0)
            T.fill(acc_o1, 0)
            T.fill(logsum, 0)
            T.fill(scores_max, -T.infinity(accum_dtype))

            # Exact causal skip: the last valid token of this tile sees keys 0 .. offset + t_last.
            loop_range = 0
            if row0 < n_rows:
                loop_range = T.ceildiv(offset + T.min(n_q - 1, (row0 + block_M - 1) // group) + 1, block_N)

            # Pages below n_full are visible in full to every row of the tile (and lie wholly inside the request).
            n_full = T.max(T.min((offset + row0 // group + 1) // block_N, loop_range), 0)
            # A piece takes an even share of the fully visible pages; the last piece also takes the diagonal
            # pages, so every non-empty piece starts on a page in which each valid row sees at least one key.
            k_begin = 0
            k_end = loop_range
            if is_piece:
                k_begin = piece * n_full // pieces
                if piece < pieces - 1:
                    k_end = (piece + 1) * n_full // pieces

            if k_end > k_begin:
                page = T.Cast("int64", kv_indices[page_start + k_begin])
                blk = page // nsub
                tok0 = T.Cast("int32", page % nsub) * block_N
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, 0:half], SK0)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, 0:half], SK0)
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, half:dim], SK1)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, half:dim], SK1)
            for kk in T.serial(k_end - k_begin):
                k = k_begin + kk
                # int64 page index: pool_pages * 64 * 4 * 256 overflows int32 at production pool sizes.
                page = T.Cast("int64", kv_indices[page_start + k])
                blk = page // nsub
                tok0 = T.Cast("int32", page % nsub) * block_N

                # e4m3 -> bf16 dequantisation (exact) fused into the global -> shared copy.
                T.copy(SK0, K0)
                T.copy(SK1, K1)
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, dim:dim + half], SV0)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, dim:dim + half], SV0)
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, dim + half:2 * dim], SV1)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, dim + half:2 * dim], SV1)
                T.clear(acc_s)
                T.gemm(Q0, K0, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(Q1, K1, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                # Causal mask, applied after the MMA so stale bytes past the request's length cannot leak.
                # Keys >= n_keys are always above the diagonal of every valid row.
                if k >= n_full:
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.if_then_else(
                            k * block_N + j > offset + (row0 + i) // group, -T.infinity(accum_dtype), acc_s[i, j]
                        )

                T.copy(scores_max, scores_max_prev)
                T.reduce_max(acc_s, scores_max, dim=1, clear=False)  # running max
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.exp2(scores_max_prev[i] * scale - scores_max[i] * scale)
                for i, j in T.Parallel(block_M, block_N):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - scores_max[i] * scale)
                T.reduce_sum(acc_s, scores_sum, dim=1)
                for i in T.Parallel(block_M):
                    logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                T.copy(acc_s, acc_s_cast)

                # The running max rarely moves after the first pages; a factor of exactly 1 needs no rescale.
                rescale = False
                for i in T.Parallel(block_M):
                    if scores_scale[i] != 1.0:
                        rescale = True
                if rescale:
                    for i, j in T.Parallel(block_M, half):
                        acc_o0[i, j] *= scores_scale[i]
                    for i, j in T.Parallel(block_M, half):
                        acc_o1[i, j] *= scores_scale[i]

                # e4m3 -> fp16 dequantisation (exact) fused into the global -> shared copy.
                T.copy(SV0, V0)
                T.copy(SV1, V1)
                if (k + 1) * block_N > n_keys:
                    # Partial last page: zero the value rows past the request's length (their P is 0).
                    for j, d in T.Parallel(block_N, half):
                        V0[j, d] = T.if_then_else(k * block_N + j < n_keys, V0[j, d], 0)
                    for j, d in T.Parallel(block_N, half):
                        V1[j, d] = T.if_then_else(k * block_N + j < n_keys, V1[j, d], 0)
                page = T.Cast("int64", kv_indices[page_start + T.min(k + 1, k_end - 1)])
                blk = page // nsub
                tok0 = T.Cast("int32", page % nsub) * block_N
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, 0:half], SK0)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, 0:half], SK0)
                if hnd:
                    T.copy(KV[blk, by, tok0:tok0 + block_N, half:dim], SK1)
                else:
                    T.copy(KV[blk, tok0:tok0 + block_N, by, half:dim], SK1)
                T.gemm(acc_s_cast, V0, acc_o0, policy=T.GemmWarpPolicy.FullRow)
                T.gemm(acc_s_cast, V1, acc_o1, policy=T.GemmWarpPolicy.FullRow)

            if is_piece:
                slot = ((bz * head_kv + by) * split_tiles + (tile - whole_tiles)) * pieces + piece
                for i, d in T.Parallel(block_M, half):
                    PartO[slot, i, d] = acc_o0[i, d]
                for i, d in T.Parallel(block_M, half):
                    PartO[slot, i, half + d] = acc_o1[i, d]
                for i in T.Parallel(block_M):
                    PartML[slot, i, 0] = scores_max[i]
                for i in T.Parallel(block_M):
                    PartML[slot, i, 1] = logsum[i]
            else:
                # Division by the row sum without a divide instruction: reciprocal seed, one Newton step, then
                # the quotient is corrected with its exact FMA remainder (q + r * (a - q * l)).
                for i in T.Parallel(block_M):
                    scores_scale[i] = T.fast_rcp(logsum[i])
                for i in T.Parallel(block_M):
                    scores_sum[i] = T.ieee_fmaf(scores_scale[i], T.ieee_fmaf(-logsum[i], scores_scale[i], 1.0), scores_scale[i])
                for i, j in T.Parallel(block_M, half):
                    acc_o0[i, j] = T.ieee_fmaf(
                        T.ieee_fmaf(-T.ieee_mul(acc_o0[i, j], scores_sum[i]), logsum[i], acc_o0[i, j]),
                        scores_sum[i],
                        T.ieee_mul(acc_o0[i, j], scores_sum[i]),
                    )
                for i, j in T.Parallel(block_M, half):
                    acc_o1[i, j] = T.ieee_fmaf(
                        T.ieee_fmaf(-T.ieee_mul(acc_o1[i, j], scores_sum[i]), logsum[i], acc_o1[i, j]),
                        scores_sum[i],
                        T.ieee_mul(acc_o1[i, j], scores_sum[i]),
                    )

                T.copy(acc_o0, Q0)  # fp32 -> bf16, staged through shared memory
                T.copy(acc_o1, Q1)
                for i, d in T.Parallel(block_M, half):
                    if row0 + i < n_rows:
                        Output[q_start + (row0 + i) // group, by * group + (row0 + i) % group, d] = Q0[i, d]
                for i, d in T.Parallel(block_M, half):
                    if row0 + i < n_rows:
                        Output[q_start + (row0 + i) // group, by * group + (row0 + i) % group, half + d] = Q1[i, d]

    return main


@tilelang.jit
def _build_gqa_merge(block_M=_BLOCK_M, block_R=_MERGE_ROWS, threads=128):
    """Split-KV merge: combines the partial (O, max, sum) states of each split row tile in FP32."""
    heads, head_kv, dim, group = _HQ, _HKV, _D, _GROUP
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    accum_dtype = T.float32
    chunks = block_M // block_R

    num_q = T.dynamic("num_q")
    num_slots = T.dynamic("num_slots")
    num_ptr = T.dynamic("num_ptr")

    @T.prim_func
    def main(
        PartO: T.Tensor([num_slots, block_M, dim], accum_dtype),
        PartML: T.Tensor([num_slots, block_M, 2], accum_dtype),
        qo_indptr: T.Tensor([num_ptr], T.int32),
        Output: T.Tensor([num_q, heads, dim], T.bfloat16),
        split_tiles: T.int32,
        pieces: T.int32,
    ):
        with T.Kernel(split_tiles * chunks, head_kv, num_ptr - 1, threads=threads) as (bx, by, bz):
            m = T.alloc_shared([block_R], accum_dtype)
            l = T.alloc_shared([block_R], accum_dtype)
            acc = T.alloc_shared([block_R, dim], accum_dtype)

            st = bx // chunks
            r0 = (bx % chunks) * block_R
            row0 = (T.ceildiv(num_q * group, block_M) - split_tiles + st) * block_M + r0
            q_start = qo_indptr[bz]
            n_rows = (qo_indptr[bz + 1] - q_start) * group
            base = ((bz * head_kv + by) * split_tiles + st) * pieces

            for i in T.Parallel(block_R):
                m[i] = PartML[base, r0 + i, 0]
                l[i] = 0
            for i, d in T.Parallel(block_R, dim):
                acc[i, d] = 0
            for p in T.serial(1, pieces):
                for i in T.Parallel(block_R):
                    m[i] = T.max(m[i], PartML[base + p, r0 + i, 0])
            for p in T.serial(pieces):
                # Weight of a piece: 2^((max_piece - max) * scale); an empty piece (max = -inf) weighs 0.
                for i in T.Parallel(block_R):
                    l[i] += (
                        T.if_then_else(
                            PartML[base + p, r0 + i, 0] > -T.infinity(accum_dtype),
                            T.exp2(PartML[base + p, r0 + i, 0] * scale - m[i] * scale),
                            0,
                        )
                        * PartML[base + p, r0 + i, 1]
                    )
                for i, d in T.Parallel(block_R, dim):
                    acc[i, d] += (
                        T.if_then_else(
                            PartML[base + p, r0 + i, 0] > -T.infinity(accum_dtype),
                            T.exp2(PartML[base + p, r0 + i, 0] * scale - m[i] * scale),
                            0,
                        )
                        * PartO[base + p, r0 + i, d]
                    )
            for i, d in T.Parallel(block_R, dim):
                if row0 + i < n_rows:
                    Output[q_start + (row0 + i) // group, by * group + (row0 + i) % group, d] = acc[i, d] / l[i]

    return main


class Model(nn.Module):
    """q: (total_new_tokens, 24, 256) BF16. kv_cache: (blocks, block_tokens, 4, 512) if layout NHD or
    (blocks, 4, block_tokens, 512) if HND, float8_e4m3fn, scale 1.0 (vLLM per-layer view, K|V packed in the last
    dim); kv_indices are 64-token sub-page ids (see top).

    Paged layout and metadata follow FlashInfer's BatchPrefillWithPagedKVCacheWrapper (NHD, page_size 64):
    request b has query rows qo_indptr[b]:qo_indptr[b+1] and pages kv_indices[kv_indptr[b]:kv_indptr[b+1]];
    its last page holds kv_last_page_len[b] valid tokens. The queries are the LAST rows of the request's KV
    sequence, so query i of a request with L keys and n queries may attend keys 0 .. L-n+i (causal,
    bottom-right aligned). GQA: query head h uses KV head h // 6. Scale 1/sqrt(256). Output BF16.
    """

    def __init__(self) -> None:
        super().__init__()
        # One shape-polymorphic kernel with a hard-coded tile configuration, compiled once.
        self.kernels = {}
        self.merge = _build_gqa_merge()
        self._sm_count = {}

    def _launch_plan(self, q, kv_indices, batch):
        """(split_tiles, pieces) from shapes and the device's SM count only.

        One CTA occupies one SM. With U = tiles * KV heads * requests equal work units on S SMs, the last
        U mod S units would run as a nearly idle extra wave; cutting just those units along the key axis into
        about S pieces in total lets every SM take one piece instead.
        """
        dev = q.device
        sms = self._sm_count.get(dev)
        if sms is None:
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
            self._sm_count[dev] = sms
        tiles = -(-q.shape[0] * _GROUP // _BLOCK_M)
        per_tile = _HKV * batch
        rem = (tiles * per_tile) % sms
        if rem == 0:
            return 0, 1
        split_tiles = -(-rem // per_tile)
        pieces = sms // (split_tiles * per_tile)
        # Keep every piece at least a few pages long (page count per request estimated from shapes).
        pieces = min(pieces, kv_indices.shape[0] // (batch * 8))
        if pieces < 2:
            return 0, 1
        return split_tiles, pieces

    def forward(self, q, kv_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, out=None, layout="NHD"):
        if out is None:
            out = torch.empty_like(q)
        batch = kv_last_page_len.shape[0]
        if q.shape[0] == 0 or batch == 0:
            return out
        split_tiles, pieces = self._launch_plan(q, kv_indices, batch)
        slots = max(1, batch * _HKV * split_tiles * pieces)
        part_o = torch.empty((slots, _BLOCK_M, _D), dtype=torch.float32, device=q.device)
        part_ml = torch.empty((slots, _BLOCK_M, 2), dtype=torch.float32, device=q.device)
        hnd = layout == "HND"
        blk_tok = kv_cache.shape[2] if hnd else kv_cache.shape[1]
        kern = self.kernels.get((blk_tok, hnd))
        if kern is None:
            kern = self.kernels[(blk_tok, hnd)] = _build_gqa_extend(blk_tok, hnd)
        kern(
            q, kv_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, out, part_o, part_ml,
            split_tiles, pieces,
        )
        if split_tiles > 0:
            self.merge(part_o, part_ml, qo_indptr, out, split_tiles, pieces)
        return out
