"""Qwen4-35B-A3B hyper-connection boundary (prefill) as ONE fused CuTe DSL kernel (sm_120).  Step H10 = H7 + one lever:
phase 3 desynchronised across clusters.  Each CTA walks the 16 column groups (64 out columns x 4 streams) of its
column half starting at group rot = (cluster index) mod 16 and wrapping around, instead of all clusters starting at
group 0: clusters enter phase 3 at about the same time, and in H7 every SM asked L2 for the same w_up tile at once.
Only the walk order changes (w_up tile source, read-back columns, out columns of walk step nt use group
(nt + rot) mod 16); each output tile's k-quarter order and stream accumulation order are H7's, so new_res, out and
inj_out are bitwise H7's.  The rest of this docstring describes H7, which H10 keeps unchanged.

Step H7: phase 3 (up GEMM)
column-split across a 2-CTA thread-block cluster through distributed shared memory, so every CTA streams HALF of
w_up (2.1 MB instead of 4.19 MB); everything else is H6 (combine folded into the down GEMM's k-loop).

H7 lever (fewer weight bytes through L2 per SM).  CTAs 2c and 2c + 1 form cluster c (cluster dims (2, 1, 1); rank
cr = block_idx_in_cluster).  Phases 1+2 are unchanged: each CTA reads only its own rows (<= 48) and computes their
new_res, inj_out, rrms and lr = silu(d / 4).  Each CTA then writes its lr rows into rows 48 cr .. 48 cr + 47 of a
96-row lr tile (with the row's rrms[4] in fp32 in the row's padding columns 256 .. 263) and copies those 25344
contiguous bytes into the PEER CTA's shared memory at the same offsets (16-byte ld.shared + st.shared::cluster via
mapa).  In phase 3 each CTA computes ALL 96 rows of the cluster for its half of the out columns (gate columns
2048 s + 1024 cr + [0, 1024)), streaming only rows 1024 cr .. 1024 cr + 1023 of every stream of w_up.  Per CTA the
up GEMM has the same tile count (64 output tiles x 4 k-quarters) and the same per-warp mma work as H6: warp w owns row
half w >> 2 (3 row blocks of 16) and the 16 columns 16 (w & 3) .. + 15 of a 64-column output tile.  Weight bytes
through L2 at M = 7646 (160 CTAs): 160 x (4.46 MB w_down + 2.10 MB w_up) = 1.05 GB (H6: 1.38 GB).
Cluster synchronisation after the k-loop (no global-memory flags, no atomics):
  cp.async.wait_group 0, barrier; cluster_arrive (release: this CTA's phase-1+2 smem reads and new_res stores are done);
  issue w_up tiles 0, 1; phase-2 epilogue (lr rows, rrms, inj_out); barrier; cluster_wait (acquire: the PEER is done
  with its phase-1+2 shared memory, which this CTA is about to write, and its new_res rows are visible); issue
  read-back tile 0 (new_res of all 96 cluster rows, including the peer's); DSMEM copy of the own lr rows to the peer;
  cluster_arrive + cluster_wait (the peer's lr rows have landed here).  No remote shared memory is touched after that,
  so no cluster barrier is needed at the end.
At M = 1 the grid is 2 CTAs: the second CTA owns no row (its lr rows are padding) and computes the second column half
of row 0.

Framework: CuTe DSL (nvidia-cutlass-dsl). torch is used only for output allocation, views and the
current-stream handle; every arithmetic operation of the operator runs inside the CuTe DSL kernel below.

Row split (unchanged from H5).  A CTA holds at most BM = 48 rows = 3 mma row blocks of 16.  The grid is the FEWEST CTAs
that reach the smallest number of row blocks per CTA achievable in one wave: rb = min(3, ceil(ceil(M / NUM_SMS) / 16)),
G = ceil(M / (16 rb)) (G > NUM_SMS, i.e. a second wave, only if M > 48 NUM_SMS).  CTA b owns the contiguous rows
[start_b, start_b + n_b) of the balanced static split q = M // G, r = M % G, n_b = q + (b < r),
start_b = b q + min(b, r).  At M = 7646: 160 CTAs of 47 / 48 rows, one wave.  Rows n_b .. 47 of a CTA are padding:
they read the CTA's last row, are scaled by rrms = 0 and are never stored.
256 threads = 8 warps; M (through q, r) and the injection row stride are runtime values; one kernel is compiled per
block kind (attention / MoE).

  Phase 1+2 (the H6 lever: combine merged into the down GEMM)
                      d[48, 272] = xn @ w_down^T over K = 8192 in k-tiles of 64; k-tile kt lies in stream kt >> 5
                      (32 k-tiles per stream).  The A tile is built straight from residual / block (/ shared) /
                      injection inside the k-loop by warps 2..7 (thread = one row, 16 of the 64 columns: 16-byte chunks
                      c and c + 4 of the row's 128-byte tile segment):
                        new_res = bf16(residual + blk * 2 sigmoid(inj_s / 4)), blk = block (+ sigmoid(gate) * shared):
                                  fp32 mul, then fp32 add, then one RNE rounding (explicit mul.rn / add.rn, no FMA
                                  contraction): the same arithmetic as H5's combine, so new_res is bitwise H5's.  It is
                                  written to global memory from here (side output; padding rows are not stored).
                        ssq[row, s] += new_res^2 (of the ROUNDED values), per thread, over the stream's 32 k-tiles.
                        A = bf16(new_res * (1 + norm_w))  -> A stage in shared memory (rounded BEFORE the rrms scale).
                      The mma accumulates each stream into a temporary accumulator acc_t (fp32).  When the builders have
                      built a stream's last k-tile they reduce ssq over the row's 4 threads (2 xor shuffles) and write
                      rrms[row, s] = rsqrt(ssq / 2048 + 1e-6) (0 for padding rows) to shared memory; after the mma of
                      that last k-tile (one barrier later) every thread folds acc_d += rrms[row, s] * acc_t and zeroes
                      acc_t.  So d = sum_s rrms_s * (sum_{k in s} bf16(new_res (1 + w))_k w_down_k).
                      B tile = w_down[0:272, k:k+64] via cp.async, then mma.sync m16n8k16 (bf16 -> fp32), unchanged
                      from H5: warp w owns ALL 3 row blocks and the n8 atoms 4w .. 4w + 3 (columns 32 w .. 32 w + 31);
                      warps 0 and 1 also own atom 32 + w (columns 256 .. 263 = the inject logits, 264 .. 271 = padding).
                      Epilogue: inj_out = bf16(d[:, 256:260]); lr = bf16(silu(d[:, 0:256] / 4)) into shared memory.
  Phase 3 (up GEMM)   H7: per 64-column output tile i of the CTA's column half and stream s: gate[96, 64] =
                      lr @ w_up[2048 s + 1024 cr + n .. + 64, :]^T in four k-quarters of 64 (B tiles via cp.async,
                      mma.sync); warp w owns row half w >> 2 (3 row blocks) and the columns 16 (w & 3) .. + 15;
                      acc += sigmoid(gate) * xn_s (xn_s recomputed in fp32 from a new_res / norm_w read-back tile staged
                      in shared memory by cp.async: (new_res * rrms_s) * (1 + norm_w), the same arithmetic as H6), and
                      out = bf16(0.25 * acc) after the 4 streams, stored for the rows that exist.

Phase 1+2 pipeline: two shared-memory stages (one barrier per k-tile of 64), k-loop unrolled by 2 (so the stage
indices and the residual register set below are compile-time):
  top of tile i:  cp.async.wait_group 0 (B tile i landed), barrier (A and B tile i visible, every warp is done with
                  tile i - 1, rrms of a stream whose last tile is i visible)
                  issue the B loads of tile i + 1 into the other stage while multiplying tile i: cp.async chunks
                  interleaved with the mma k-steps (2 per k-step); after the mma (and a bar.warp.sync issue fence):
                  fold the stream accumulator if tile i ends a stream; warps 2..7 build A tile i + 1 (combine, new_res
                  store, ssq, A store into the other stage) from registers, then issue the global loads (16-byte
                  vector loads, 2 chunks per array per thread) of the block (/ shared) of tile i + 2 (one iteration
                  ahead) and of the residual of tile i + 3 (two iterations ahead: two residual register sets, even /
                  odd tiles; the residual always comes from DRAM).  norm_w is read from shared memory: two 4 KB
                  buffers hold the norm_w of streams s and s + 1 (cp.async; streams 0 / 1 in the prologue, stream
                  s + 2 into the buffer of stream s at the top of the tile after stream s's last A tile was built).
                  The last iterations build / load nothing; the last B tile re-loads itself into the free stage (no
                  branch around the mma); drained.
  Stages: A 2 x 48 x 72 bf16 (6912 B each), B 2 x 272 x 72 bf16 (39168 B each) = 92160 B (as H5) + norm_w
          2 x 2048 bf16 (8192 B) = 100352 B; the A-side raw tiles live in registers (residual 2 x 2 x 16 B, block
          (/ shared) 2 (4) x 16 B per thread).
Phase 3: three-stage w_up ring (k-tile 64, prefetch distance 2) + two-stage read-back ring (one barrier per w_up tile):
  w_up tile j = (output tile j >> 2, k-quarter j & 3) lives in stage j mod 3.  Top of tile j: cp.async.wait_group 1
                  (tile j landed, only tile j + 1 may still be in flight), barrier (visible; every warp is done with
                  tile j - 1), then the 2 x 16-byte chunks per thread of tile j + 2 (64 x 64 bf16) are issued into the
                  stage of tile j - 1 (at mma k-steps 0 and 2) and committed as one group.  At the first k-quarter of
                  output tile i the read-back tile of output tile i + 1 (new_res[96 cluster rows, its 64 columns] +
                  norm_w[those columns]) is
                  issued into read-back stage (i + 1) & 1 in the same group, so it has landed (and is visible) at
                  output tile i + 1's first barrier, four tiles later: the gate-mix epilogue reads only shared memory.
                  The prologue tiles 0, 1 are issued before the phase-2 epilogue (they land under it); read-back 0 after
                  the first cluster_wait (it includes the peer's new_res rows), under the DSMEM exchange.
                  The last tiles re-load the final tile into the free stage (no branch in the loop body); drained at the end.
  Phase 3 stages: lr 96 x 264 bf16 (50688 B, resident; both CTAs' rows, fp32 rrms in the row padding) + B 3 x 64 x 64
                  bf16 (8192 B each) + read-back 2 x (96 x 64 + 64) bf16 (12416 B each) = 100096 B.  The w_up and new_res tiles have no row padding: 16-byte
                  chunk c of row r is stored at chunk c ^ (r & 7) (XOR swizzle, bank-conflict free 32-bit reads).
  Phases 1+2 and 3 share one 100352 B region (+ 768 B rrms) = 101120 B of shared memory per CTA (as H6), 1 CTA per SM;
  254 registers, no spills (H6: 255).
mma operand fragments are read from shared memory with ldmatrix (.m8n8.b16, not transposed: A and B are both stored
K-contiguous, so the non-transposed 8x8 matrices are exactly the m16n8k16 register fragments).  Per k-step of 16:
  A (48-row tile / lr tile): one x4 per row block = (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15),
                             (rows 8-15, k 8-15) of the block -> a0..a7.
  B (w_down / w_up tile):    one x4 per two n8 atoms = (atom 2p, k 0-7), (atom 2p, k 8-15), (atom 2p+1, k 0-7),
                             (atom 2p+1, k 8-15) -> b0..b3 of both atoms; the extra down atom uses one x2.
  Lane l supplies the address of row l & 7 of matrix l >> 3.  The layouts are bank-conflict free for ldmatrix
  (each 8-row phase touches 8 distinct 16-byte bank groups: 144 B and 528 B padded row strides, and the w_up tile's
  chunk ^ (row & 7) swizzle).
  ldmatrix addresses: each lane's row pointer is built once per tile as s_u + cute.assume(offset, divby=8), so it is
  16-byte aligned by construction and the per-k-step / per-atom / per-row-block offsets are constants in the LDSM
  immediate; the w_up swizzle is one XOR per k-step.
Sigmoids: the gate-mix epilogue uses sigmoid(x) = 0.5 + 0.5 tanh.approx(x / 2) (FMUL, MUFU.TANH, FFMA: one MUFU,
  abs err <= 4e-6); the SiLU of the phase-2 epilogue uses sigmoid(x) = rcp.approx.ftz(1 + ex2.approx.ftz(-x log2 e))
  (FMUL, MUFU.EX2, FADD, MUFU.RCP); neither has an IEEE division slow path.  The combine (injection scale, shared
  gate, which feed new_res) keeps the IEEE form 1 / (1 + expf(-x)).
Every output element is written by exactly one thread; there are no atomics, so the result is bitwise deterministic.
"""
import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr
from cutlass.memory import SmemAllocator

HC, H, R, NDOWN = 4, 2048, 256, 272
HID = HC * H                      # 8192
BM = 48                           # max rows per CTA (3 mma row blocks of 16)
NMB = BM // 16                    # 3 row blocks
THREADS = 256                     # 8 warps
KT = 64                           # k-tile of the down GEMM
A_LD = 72                         # padded row stride (bf16) of the 64-wide smem tiles: 144 B, conflict-free
L_LD = 264                        # padded row stride (bf16) of the 256-wide smem tiles: 528 B, conflict-free
DA = 4                            # down-GEMM n8 atoms per warp (+ one extra atom for warps 0 and 1)
NKT = HID // KT                   # 128 k-tiles in the down GEMM
KPS = H // KT                     # 32 k-tiles per stream
assert NKT == 1 << 7 and KPS == 1 << 5    # "next tile" clamp below: i + 1 - ((i + 1) >> 7); stream = tile >> 5
A_STAGE = BM * A_LD               # bf16 elements of one down-GEMM A stage (6912 B)
B_STAGE = NDOWN * A_LD            # bf16 elements of one down-GEMM B stage (39168 B)
B_BASE = 2 * A_STAGE              # element offset of B stage 0 (after the two A stages)
CL = 2                            # CTAs per thread-block cluster (H7)
RB = CL * BM                      # phase-3 rows of every CTA = the rows of its cluster (96)
HALF = H // CL                    # out columns of one CTA of a cluster in phase 3 (1024)
LRW = L_LD // 2                   # 32-bit words per lr row (132)
RRMS_W = R // 2                   # word 128 of an lr row = columns 256 .. 263 (row padding): the row's rrms[4] (fp32)
assert L_LD - R == 2 * HC         # the padding holds exactly the 4 fp32 rrms of the row
LR_ELEMS = RB * L_LD              # bf16 elements of the resident lr tile, both CTAs' rows (50688 B), at offset 0
XCH = BM * L_LD * 2 // 16         # 16-byte chunks of one CTA's lr rows sent to the peer CTA (1584)
UN = 64                           # output columns per up-GEMM output tile
KQ = 64                           # k-tile of the up GEMM: one w_up tile = 64 rows x 64 k (four per output tile)
NTL = HALF // UN                  # 16 column groups of 64 per CTA half (H10: walked from group (cluster mod 16))
assert NTL == 1 << 4
NT_UP = HC * NTL                  # 64 output tiles per CTA
NQ_UP = NT_UP * (R // KQ)         # 256 w_up tiles per CTA in the up GEMM
assert NT_UP == 1 << 6 and NQ_UP == 1 << 8
W_LD = KQ                         # unpadded row stride of the up-GEMM B tile (XOR-swizzled 16-byte chunks)
W_STAGE = UN * W_LD               # bf16 elements of one up-GEMM B stage (8192 B)
W_SLOTS = 3                       # up-GEMM B stages (prefetch distance 2)
W_BASE = LR_ELEMS                 # element offset of up-GEMM B stage 0 (after the resident lr tile)
E_LD = UN                         # row stride of the gate-mix read-back tile (64 bf16 = 128 B, XOR-swizzled chunks)
E_NW = RB * E_LD                  # element offset of the norm_w segment inside a read-back stage
E_STAGE = E_NW + UN               # read-back stage: new_res 96 x 64 + norm_w 64 bf16 (12416 B)
E_BASE = W_BASE + W_SLOTS * W_STAGE   # element offset of read-back stage 0
NW_BASE = 2 * A_STAGE + 2 * B_STAGE   # element offset of the two per-stream norm_w buffers of phase 1+2 (2 x 4096 B)
U_ELEMS = max(NW_BASE + 2 * H, E_BASE + 2 * E_STAGE)   # shared region of phases 1+2 and 3 (100352 B)
assert U_ELEMS == NW_BASE + 2 * H   # phase 3 (100096 B) fits in the phase-1+2 region: smem stays 101120 B
assert (W_BASE * 2) % 128 == 0 and (E_BASE * 2) % 16 == 0 and (E_STAGE * 2) % 16 == 0
assert (A_STAGE * 2) % 16 == 0 and (A_LD * 2) % 16 == 0 and (BM * L_LD * 2) % 16 == 0
_RN = cute.math.RoundingMode.NEAREST_EVEN
_GMEM = cute.AddressSpace.gmem


# ----------------------------------------------------------------------------------------------------------------
# trace-time helpers (straight-line code only)
# ----------------------------------------------------------------------------------------------------------------
def _sigmoid(x):
    """IEEE form (accurate expf + div.rn): combine only (injection scale, shared gate: a few per row), where it feeds
    new_res, the one-rounding output."""
    return 1.0 / (1.0 + cute.math.exp(-x))


_NEG_LOG2E = -1.4426950408889634


def _sigmoid_tanh(x):
    """sigmoid(x) = 0.5 + 0.5 tanh.approx(x / 2): FMUL, MUFU.TANH, FFMA."""
    return 0.5 + 0.5 * cute.math.tanh(x * 0.5, approx=True)


def _sigmoid_fast(x):
    """sigmoid(x) = rcp.approx.ftz(1 + ex2.approx.ftz(-x log2 e)): FMUL, MUFU.EX2, FADD, MUFU.RCP, no division slow
    path.  Saturates like the IEEE form: x -> -inf: ex2 -> +inf, rcp(+inf) = 0; x -> +inf: ex2 -> 0, rcp(1) = 1."""
    return cute.math.rcp(1.0 + cute.math.exp2(x * _NEG_LOG2E, approx=True, ftz=True), approx=True, ftz=True)


def _f32_of_u16(v):
    """bf16 bit pattern held in a Uint16 -> Float32 (exact)."""
    return (v.to(cutlass.Uint32) << 16).bitcast(cutlass.Float32)


def _unpack2(v):
    """Uint32 holding two bf16 -> two Float32 (exact)."""
    return (v << 16).bitcast(cutlass.Float32), ((v >> 16) << 16).bitcast(cutlass.Float32)


def _bf16_bits(x):
    """Float32 -> bf16 (round to nearest even), returned as the bit pattern in the low half of a Uint32."""
    return x.to(cutlass.BFloat16).bitcast(cutlass.Uint16).to(cutlass.Uint32)


def _pack2_bits(b0, b1):
    return b0 | (b1 << 16)


def _pack2(x0, x1):
    return _pack2_bits(_bf16_bits(x0), _bf16_bits(x1))


def _silu_quarter(d):
    """silu(d / 4) in fp32."""
    u = d * 0.25
    return u * _sigmoid_fast(u)


def _zero4(frag):
    frag[0] = 0.0
    frag[1] = 0.0
    frag[2] = 0.0
    frag[3] = 0.0


def _mul_rn(a, b):
    return cute.math.mul(a, b, rounding=_RN)


def _add_rn(a, b):
    return cute.math.add(a, b, rounding=_RN)


def _cp16(cp_atom, v8, src, dst):
    """One 16-byte cp.async (global -> shared)."""
    cute.copy_atom_call(cp_atom, cute.make_tensor(src.align(16), v8), cute.make_tensor(dst.align(16), v8))


def _ld16(cp_u, v8, src, frag):
    """One 16-byte vector load (8 bf16, global -> registers)."""
    cute.copy_atom_call(cp_u, cute.make_tensor(src.align(16), v8), frag)


def _st16(cp_u, v8, frag, dst):
    """One 16-byte vector store (8 bf16, registers -> global or shared memory)."""
    cute.copy_atom_call(cp_u, frag, cute.make_tensor(dst.align(16), v8))


def _cp_down_b(cp_atom, v8, wdown, s_u, c, k0, b_el):
    """cp.async of 16-byte chunk c (row c >> 3, 8 columns at 8 (c & 7)) of the w_down tile at column k0."""
    _cp16(cp_atom, v8, wdown + (c >> 3) * HID + k0 + (c & 7) * 8, s_u + b_el + (c >> 3) * A_LD + (c & 7) * 8)


def _cp_up_w1(cp_atom, v8, wup, s_u, wsrc, w_el, r, hc, hsc):
    """cp.async of chunk hc (16 B, 0..7) of local row r of the w_up tile whose first element is wup[wsrc]
    (128 rows x 64 k). In shared memory chunk c of row r is stored at chunk c ^ (r & 7) = hsc."""
    _cp16(cp_atom, v8, wup + wsrc + r * R + hc * 8, s_u + w_el + r * W_LD + hsc * 8)


def _cp_up_w(cp_atom, v8, wup, s_u, wsrc, w_el, hr, hc, hsc):
    """cp.async of the whole w_up tile (64 rows: rows hr + 32 i of this thread), 2 chunks of 16 B per thread."""
    for i in range(UN // 32):
        _cp_up_w1(cp_atom, v8, wup, s_u, wsrc, w_el, hr + 32 * i, hc, hsc)


def _cp_epi(cp_atom, v8, nres_b, s_u, col0, e_el, e_src, e_dst):
    """cp.async of the new_res part of the gate-mix read-back tile, new_res[96 cluster rows, col0 .. col0 + 63]: 3
    chunks of 16 B per thread (padding rows read their CTA's last row); chunk c of row r is stored at chunk c ^ (r & 7)."""
    for i in range(len(e_src)):
        _cp16(cp_atom, v8, nres_b + e_src[i] + col0, s_u + e_el + e_dst[i])


def _cp_nw(cp_atom, v8, normw_b, s_u, c, col0, e_el):
    """cp.async of chunk c (0..7) of norm_w[col0 .. col0 + 63] into the norm_w segment of a read-back stage."""
    _cp16(cp_atom, v8, normw_b + col0 + c * 8, s_u + e_el + E_NW + c * 8)


def _ld_res(cp_u, v8, res, rrow, a_c8, k, fx):
    """Global loads of this thread's part of the residual of A-side tile k into registers: two 16-byte chunks (columns
    a_c8 .. + 7 and a_c8 + 32 .. + 39 of the tile, at column 64 k).  Each warp-wide load instruction covers 8 rows x 64
    contiguous bytes (whole 32-byte sectors)."""
    kc = k * KT + a_c8
    for h in range(2):
        _ld16(cp_u, v8, res + (rrow + kc + 32 * h), fx[h])


def _ld_blk(cp_u, v8, moe, blk, shr, brow, a_c8, k, fb, fh):
    """The same two chunks of block (/ shared) for A-side tile k (column 64 (k mod 32))."""
    bc = (k & (KPS - 1)) * KT + a_c8
    for h in range(2):
        _ld16(cp_u, v8, blk + (brow + bc + 32 * h), fb[h])
        if moe:
            _ld16(cp_u, v8, shr + (brow + bc + 32 * h), fh[h])


def _ld_nw(cp_u, v8, s_u, k, a_c8, fw):
    """norm_w part of A-side tile k from the shared-memory buffer of its stream (buffer (k >> 5) & 1)."""
    o = NW_BASE + ((k >> 5) & 1) * H + (k & (KPS - 1)) * KT + a_c8
    for h in range(2):
        _ld16(cp_u, v8, s_u + (o + 32 * h), fw[h])


def _a_build(moe, fx32, fb32, fh32, fw32, fn32, fa32, sg, sc, ssq):
    """Combine + A-tile values of this thread's 16 columns (two chunks of 8):
    new_res = bf16(x + blk * sc) (blk = b (+ sg * h)), fp32 mul.rn then add.rn then one RNE rounding (H5's combine);
    ssq += new_res^2 (rounded values); A = bf16(new_res * (1 + w)).  Returns the updated ssq."""
    for hh in range(2):
        parts = []
        for i in range(4):
            x0, x1 = _unpack2(fx32[hh][i])
            b0, b1 = _unpack2(fb32[hh][i])
            if moe:
                h0, h1 = _unpack2(fh32[hh][i])
                b0 = _add_rn(b0, _mul_rn(sg, h0))
                b1 = _add_rn(b1, _mul_rn(sg, h1))
            y = _pack2_bits(_bf16_bits(_add_rn(x0, _mul_rn(b0, sc))), _bf16_bits(_add_rn(x1, _mul_rn(b1, sc))))
            fn32[hh][i] = y
            z0, z1 = _unpack2(y)
            parts.append(z0 * z0 + z1 * z1)
            w0, w1 = _unpack2(fw32[hh][i])
            fa32[hh][i] = _pack2(z0 * (1.0 + w0), z1 * (1.0 + w1))
        ssq = ssq + ((parts[0] + parts[1]) + (parts[2] + parts[3]))
    return ssq


class HCBoundaryKernel:
    """Fused boundary kernel for one block kind (moe=False: attention block, moe=True: MoE block)."""

    def __init__(self, moe: bool):
        self.moe = bool(moe)

    @cute.jit
    def __call__(
        self,
        res: cute.Pointer, blk: cute.Pointer, shr: cute.Pointer, sgt: cute.Pointer, inj: cute.Pointer,
        normw: cute.Pointer, wdown: cute.Pointer, wup: cute.Pointer,
        nres: cute.Pointer, out: cute.Pointer, injo: cute.Pointer,
        q: cutlass.Int32, r: cutlass.Int32, inj_stride: cutlass.Int32, grid_x: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.hc_boundary_fused(
            res, blk, shr, sgt, inj, normw, wdown, wup, nres, out, injo, q, r, inj_stride
        ).launch(grid=[grid_x, 1, 1], block=[THREADS, 1, 1], cluster=[CL, 1, 1], stream=stream)

    @cute.kernel
    def hc_boundary_fused(
        self,
        res: cute.Pointer,      # residual  [M, 8192] bf16, 16 B aligned
        blk: cute.Pointer,      # block     [M, 2048] bf16, 16 B aligned
        shr: cute.Pointer,      # shared    [M, 2048] bf16, 16 B aligned (MoE only)
        sgt: cute.Pointer,      # Uint16 view of shared_gate [M]     bf16 (MoE only)
        inj: cute.Pointer,      # Uint16 view of injection, element (n, s) at n * inj_stride + s
        normw: cute.Pointer,    # Uint64 view of norm_w    [8192] bf16, 16 B aligned
        wdown: cute.Pointer,    # w_down [272, 8192] bf16, 16 B aligned
        wup: cute.Pointer,      # w_up   [8192, 256] bf16, 16 B aligned
        nres: cute.Pointer,     # new_res   [M, 8192] bf16 (output), 16 B aligned
        out: cute.Pointer,      # Uint32 view of out       [M, 2048] bf16 (output)
        injo: cute.Pointer,     # Uint32 view of inj_out   [M, 4]    bf16 (output)
        q: cutlass.Int32,       # M // grid: rows of every CTA ...
        r: cutlass.Int32,       # ... plus one for the first M % grid CTAs
        inj_stride: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = tid & 31
        warp = tid >> 5
        g = lane >> 2               # mma row group inside a 16-row block
        t = lane & 3                # mma column pair inside an n8 atom

        # ---------------- static row split: rows [r0, r0 + nrows) of this CTA ----------------
        r0 = bid * q + r
        nrows = q
        if bid < r:
            r0 = bid * (q + 1)
            nrows = q + 1
        rlast = r0 + nrows - 1      # padding rows (local row >= nrows) read this row
        # cluster of CL = 2 CTAs = blocks pb, pb + 1 (rank cr = this CTA): rows [a0, a0 + an0) of rank 0 and
        # [a1, a1 + an1) of rank 1 (the same static split), padding rows of rank h read row alast_h
        cr = cute.arch.block_idx_in_cluster()
        pb = bid - cr
        a0 = pb * q + r
        an0 = q
        if pb < r:
            a0 = pb * (q + 1)
            an0 = q + 1
        a1 = (pb + 1) * q + r
        an1 = q
        if pb + 1 < r:
            a1 = (pb + 1) * (q + 1)
            an1 = q + 1
        alast0 = a0 + an0 - 1
        alast1 = a1 + an1 - 1

        # ---------------- shared memory: 100352 + 768 = 101120 B per CTA ----------------
        # phase 1+2: [A0 | A1 | B0 | B1 | NW0 | NW1];  phase 3: [lr (96 rows) | W0 | W1 | W2 | E0 | E1]
        smem = SmemAllocator()
        s_u = smem.allocate_array(cutlass.BFloat16, U_ELEMS, byte_alignment=128)
        s_rrms = smem.allocate_array(cutlass.Float32, BM * HC, byte_alignment=16)            # rrms 48 x 4
        s_u32 = cute.recast_ptr(s_u, dtype=cutlass.Uint32)
        s_f32 = cute.recast_ptr(s_u, dtype=cutlass.Float32)

        normw_b = cute.recast_ptr(normw, dtype=cutlass.BFloat16)

        # ---------------- register state ----------------
        frag_a = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(NMB)]   # A fragments, 3 row blocks
        frag_b = cute.make_rmem_tensor((4,), cutlass.BFloat16)
        frag_bb = cute.make_rmem_tensor((8,), cutlass.BFloat16)    # ldmatrix x4 of B: fragments of two n8 atoms
        frag_b32 = cute.recast_tensor(frag_b, cutlass.Uint32)
        frag_bb32 = cute.recast_tensor(frag_bb, cutlass.Uint32)
        acc_d = [[cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(DA + 1)] for _ in range(NMB)]  # 60: d
        acc_t = [[cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(DA + 1)] for _ in range(NMB)]  # 60: stream
        acc_g = [[cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(2)] for _ in range(NMB)]       # 24
        acc_o = cute.make_rmem_tensor((NMB * 8,), cutlass.Float32)                                          # 24
        # A-side registers of the builders (warps 2..7): the residual of the next two A tiles (set 0: even tiles,
        # set 1: odd tiles, each 2 chunks of 8 bf16), block (/ shared) of the next tile, norm_w / new_res / A chunks of
        # the tile being built, the 4 injection scales and [ssq, shared-gate scale, scale]
        fxs = [[cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)] for _ in range(2)]
        fb = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)]
        fh = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)]
        fw = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)]
        fn = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)]
        fa = [cute.make_rmem_tensor((8,), cutlass.BFloat16) for _ in range(2)]
        fx32s = [[cute.recast_tensor(v, cutlass.Uint32) for v in fx] for fx in fxs]
        fb32 = [cute.recast_tensor(v, cutlass.Uint32) for v in fb]
        fh32 = [cute.recast_tensor(v, cutlass.Uint32) for v in fh]
        fw32 = [cute.recast_tensor(v, cutlass.Uint32) for v in fw]
        fn32 = [cute.recast_tensor(v, cutlass.Uint32) for v in fn]
        fa32 = [cute.recast_tensor(v, cutlass.Uint32) for v in fa]
        scl = cute.make_rmem_tensor((HC,), cutlass.Float32)
        st = cute.make_rmem_tensor((3,), cutlass.Float32)          # [0] ssq of the stream being built, [1] sg, [2] sc

        mma_atom = cute.make_mma_atom(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        )
        cp_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        cp_u = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        cp_w = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128)
        v8 = cute.make_layout((8,))
        v4 = cute.make_layout((4,))
        ldsm4 = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
        ldsm2 = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16)
        # ldmatrix row roles of this lane (lane l addresses row l & 7 of 8x8 matrix l >> 3)
        lm_ar = (lane & 7) + 8 * ((lane >> 3) & 1)             # A x4: row inside a 16-row block
        lm_ak = 8 * (lane >> 4)                                # A x4: k offset (0 / 8)
        lm_bn = 8 * (lane >> 4) + (lane & 7)                   # B x4: n offset inside an atom pair
        lm_bk = 8 * ((lane >> 3) & 1)                          # B x4: k offset (0 / 8)

        # ======================= Phase 1+2: combine inside the down GEMM d = xn @ w_down^T =======================
        for mb in cutlass.range_constexpr(NMB):
            for jn in cutlass.range_constexpr(DA + 1):
                _zero4(acc_d[mb][jn])
                _zero4(acc_t[mb][jn])

        # A-tile build by warps 2..7 (warps 0 and 1 carry the extra n8 atom): local row and 16-byte chunk pair
        a_t = tid - 64
        a_row = a_t >> 2
        a_seg = a_t & 3
        a_c8 = a_seg * 8            # first column of this thread's chunk 0 inside a tile (chunk 1: + 32)
        a_rc = r0 + a_row
        a_realf = cutlass.Float32(1.0)
        if a_row >= nrows:
            a_rc = rlast            # padding rows read the CTA's last row, get rrms = 0 and are never stored
            a_realf = cutlass.Float32(0.0)
        rrow = a_rc * HID           # element offset of the row in residual / new_res
        brow = a_rc * H             # element offset of the row in block / shared
        a_dst = a_row * A_LD + a_c8                        # element offset of chunk 0 in an A stage
        dla = lm_ar * A_LD + lm_ak                         # ldmatrix element offsets: A (row block 0) in an A stage,
        dlb = (warp * (8 * DA) + lm_bn) * A_LD + lm_bk     # B (atom pair 0 of this warp) in a B stage,
        dlx = (NDOWN - 16 + 8 * warp + lm_bn) * A_LD + lm_bk   # the extra atom 32 + warp (x2: lanes 0..15)

        # prologue: B tile 0 into stage 0 and norm_w of streams 0 / 1 into norm_w buffers 0 / 1 (one 16-byte chunk per
        # thread each); residual of A tiles 0, 1 and block (/ shared) of A tile 0 -> registers; A tile 0 built into
        # stage 0; then the residual of A tile 2 and block (/ shared) of A tile 1 -> registers
        for i in cutlass.range_constexpr(8):
            _cp_down_b(cp_atom, v8, wdown, s_u, tid + THREADS * i, 0, B_BASE)
        if tid < NDOWN * 8 - 8 * THREADS:
            _cp_down_b(cp_atom, v8, wdown, s_u, tid + 8 * THREADS, 0, B_BASE)
        for b in cutlass.range_constexpr(2):
            _cp16(cp_atom, v8, normw_b + (b * H + tid * 8), s_u + (NW_BASE + b * H + tid * 8))
        cute.arch.cp_async_commit_group()
        if warp >= 2:
            _ld_res(cp_u, v8, res, rrow, a_c8, 0, fxs[0])
            _ld_blk(cp_u, v8, self.moe, blk, shr, brow, a_c8, 0, fb, fh)
            _ld_res(cp_u, v8, res, rrow, a_c8, 1, fxs[1])
            io = a_rc * inj_stride
            for s in cutlass.range_constexpr(HC):
                scl[s] = 2.0 * _sigmoid(_f32_of_u16(inj[io + s]) / 4.0)
            st[0] = 0.0
            st[1] = 0.0
            if cutlass.const_expr(self.moe):
                st[1] = _sigmoid(_f32_of_u16(sgt[a_rc]))
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()         # norm_w buffers visible
        if warp >= 2:
            _ld_nw(cp_u, v8, s_u, 0, a_c8, fw)
            st[0] = _a_build(self.moe, fx32s[0], fb32, fh32, fw32, fn32, fa32, st[1], scl[0], st[0])
            if a_row < nrows:
                for hh in cutlass.range_constexpr(2):
                    _st16(cp_u, v8, fn[hh], nres + (rrow + a_c8 + 32 * hh))
            for hh in cutlass.range_constexpr(2):
                _st16(cp_u, v8, fa[hh], s_u + (a_dst + 32 * hh))
            _ld_res(cp_u, v8, res, rrow, a_c8, 2, fxs[0])
            _ld_blk(cp_u, v8, self.moe, blk, shr, brow, a_c8, 1, fb, fh)

        # k-loop unrolled by 2 (par = kt & 1): the stage indices and the residual register set are compile-time
        for kt2 in cutlass.range(NKT // 2):
            for par in cutlass.range_constexpr(2):
                kt = kt2 * 2 + par
                cur = par
                nxt = 1 - par
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                # B tile kt + 1 goes into the other stage (its previous content, tile kt - 1, is consumed by every
                # warp).  The last iteration re-loads tile NKT - 1 into the free stage instead, so the mma body has no
                # branch.
                kn = kt + 1 - ((kt + 1) >> 7)
                k1 = kn * KT
                b_el = B_BASE + nxt * B_STAGE
                if tid < NDOWN * 8 - 8 * THREADS:
                    _cp_down_b(cp_atom, v8, wdown, s_u, tid + 8 * THREADS, k1, b_el)
                if (kt & (KPS - 1)) == KPS - 1:
                    if kt < 2 * KPS:
                        # stream so = kt >> 5 (0 / 1) is fully built (its last A tile was built before this barrier):
                        # norm_w of stream so + 2 into its buffer, landed and visible long before stream so + 2 starts
                        sb = kt >> 5
                        _cp16(cp_atom, v8, normw_b + ((sb + 2) * H + tid * 8), s_u + (NW_BASE + sb * H + tid * 8))
                # mma on tile kt into the stream accumulator; the other 8 cp.async chunks of B tile kn are issued 2 per
                # k-step, between the mma.  ldmatrix row pointers of this tile: 16-byte aligned by construction
                # (element offsets divisible by 8), so the per-(k-step, row block, atom) offsets below are compile-time
                # constants folded into the LDSM immediate
                p_da = s_u + cute.assume(cur * A_STAGE + dla, divby=8)
                p_db = s_u + cute.assume(B_BASE + cur * B_STAGE + dlb, divby=8)
                p_dx = s_u + cute.assume(B_BASE + cur * B_STAGE + dlx, divby=8)
                for ks in cutlass.range_constexpr(KT // 16):
                    for mb in cutlass.range_constexpr(NMB):
                        cute.copy_atom_call(ldsm4, cute.make_tensor(p_da + (mb * 16 * A_LD + ks * 16), v8), frag_a[mb])
                    for p in cutlass.range_constexpr(DA // 2):
                        _cp_down_b(cp_atom, v8, wdown, s_u, tid + THREADS * (2 * ks + p), k1, b_el)
                        # atoms 2p, 2p + 1 of this warp: one x4
                        cute.copy_atom_call(ldsm4, cute.make_tensor(p_db + (p * 16 * A_LD + ks * 16), v8), frag_bb)
                        for a in cutlass.range_constexpr(2):
                            frag_b32[0] = frag_bb32[2 * a]
                            frag_b32[1] = frag_bb32[2 * a + 1]
                            for mb in cutlass.range_constexpr(NMB):
                                cute.mma_atom_call(mma_atom, acc_t[mb][2 * p + a], frag_a[mb], frag_b,
                                                   acc_t[mb][2 * p + a])
                    if warp < 2:
                        # extra atom 32 + warp (columns 256 .. 263: inject logits / 264 .. 271: zero padding): one x2
                        cute.copy_atom_call(ldsm2, cute.make_tensor(p_dx + ks * 16, v8), frag_b)
                        for mb in cutlass.range_constexpr(NMB):
                            cute.mma_atom_call(mma_atom, acc_t[mb][DA], frag_a[mb], frag_b, acc_t[mb][DA])
                # Issue-order fence (bar.warp.sync; the warp is converged here): keeps the A-tile build below (and the
                # next global loads) out of the mma k-steps (compiler scheduling, as in H4 / H5).
                cute.arch.sync_warp()
                cute.arch.cp_async_commit_group()
                if (kt & (KPS - 1)) == KPS - 1:
                    # tile kt ended stream kt >> 5: its rrms was written before this iteration's barrier -> fold
                    so = kt >> 5
                    for mb in cutlass.range_constexpr(NMB):
                        rr0 = s_rrms[(mb * 16 + g) * HC + so]
                        rr1 = s_rrms[(mb * 16 + g + 8) * HC + so]
                        for jn in cutlass.range_constexpr(DA + 1):
                            acc_d[mb][jn][0] = acc_d[mb][jn][0] + rr0 * acc_t[mb][jn][0]
                            acc_d[mb][jn][1] = acc_d[mb][jn][1] + rr0 * acc_t[mb][jn][1]
                            acc_d[mb][jn][2] = acc_d[mb][jn][2] + rr1 * acc_t[mb][jn][2]
                            acc_d[mb][jn][3] = acc_d[mb][jn][3] + rr1 * acc_t[mb][jn][3]
                            _zero4(acc_t[mb][jn])
                if warp >= 2:
                    if kt + 1 < NKT:
                        # A tile ka = kt + 1 (stream sa, parity nxt): residual from register set nxt (loaded two
                        # iterations ago), block (/ shared) loaded one iteration ago, norm_w from shared memory
                        ka = kt + 1
                        sa = ka >> 5
                        st[2] = scl[0]
                        for s in cutlass.range_constexpr(1, HC):
                            if sa == s:
                                st[2] = scl[s]
                        _ld_nw(cp_u, v8, s_u, ka, a_c8, fw)
                        st[0] = _a_build(self.moe, fx32s[nxt], fb32, fh32, fw32, fn32, fa32, st[1], st[2], st[0])
                        if a_row < nrows:
                            for hh in cutlass.range_constexpr(2):
                                _st16(cp_u, v8, fn[hh], nres + (rrow + ka * KT + a_c8 + 32 * hh))
                        for hh in cutlass.range_constexpr(2):
                            _st16(cp_u, v8, fa[hh], s_u + (nxt * A_STAGE + a_dst + 32 * hh))
                        if (ka & (KPS - 1)) == KPS - 1:
                            # stream sa fully built: rrms of this row (sum over its 4 threads = lanes 4 j .. 4 j + 3)
                            v = st[0]
                            v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
                            v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
                            if a_seg == 0:
                                s_rrms[a_row * HC + sa] = cute.math.rsqrt(v * (1.0 / H) + 1e-6) * a_realf
                            st[0] = 0.0
                        # Global loads, issued before the next barrier so they cannot be sunk into the mma: block
                        # (/ shared) of tile kt + 2 (one iteration ahead), residual of tile kt + 3 into the register
                        # set just consumed (two iterations ahead)
                        if kt + 2 < NKT:
                            _ld_blk(cp_u, v8, self.moe, blk, shr, brow, a_c8, kt + 2, fb, fh)
                            if kt + 3 < NKT:
                                _ld_res(cp_u, v8, res, rrow, a_c8, kt + 3, fxs[nxt])
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()         # every warp is done with the phase-2 stages before they are reused
        # Cluster barrier 1, arrive (release): this CTA no longer touches its phase-1+2 shared memory, so the peer may
        # write its lr rows into this CTA's lr region; this CTA's new_res stores are released for the peer's read-back.
        cute.arch.cluster_arrive()

        # phase-3 cp.async roles of this thread
        hr = tid >> 3               # w_up tile: chunk hc of local rows hr + 32 i, stored at chunk hc ^ (hr & 7)
        hc = tid & 7
        hsc = hc ^ (hr & 7)
        er = tid >> 3               # read-back tile: chunk ec of cluster rows er + 32 i, at chunk ec ^ (er & 7)
        ec = tid & 7
        e_src = []
        e_dst = []
        for i in cutlass.range_constexpr(RB // 32):
            # cluster row lrw: rank-0 rows 0 .. 47, rank-1 rows 48 .. 95; padding rows read their CTA's last row
            # (their output is not stored)
            lrw = er + 32 * i
            eb = a0
            en = an0
            el = alast0
            lrr = lrw
            if lrw >= BM:
                eb = a1
                en = an1
                el = alast1
                lrr = lrw - BM
            erc = eb + lrr
            if lrr >= en:
                erc = el
            e_src.append(erc * HID + ec * 8)
            e_dst.append(lrw * E_LD + (ec ^ (er & 7)) * 8)
        # this CTA's half of the up GEMM: gate columns 2048 s + HALF cr .. + HALF - 1 = w_up rows of that range
        wup_c = wup + cr * (HALF * R)
        col_c = cr * HALF
        # H10: the phase-3 walk over the NTL = 16 column groups nt of this half starts at group rot = (cluster index)
        # mod 16 and wraps around (group of walk step v = (v + rot) mod 16).  Concurrent clusters therefore stream
        # different w_up tiles (and read back different new_res columns); each output tile's math, its k-quarter
        # order and the stream order of its accumulation are unchanged, so every output is bitwise H7's.
        rot = (pb >> 1) & (NTL - 1)

        # w_up tiles 0 and 1 (stream 0, columns HALF cr + 64 rot .. + 63, k 0 .. 63 / 64 .. 127) into stages 0 / 1,
        # in flight during the down epilogue (two commit groups; the peer never writes the W / E stages)
        _cp_up_w(cp_atom, v8, wup_c, s_u, rot * (UN * R), W_BASE, hr, hc, hsc)
        cute.arch.cp_async_commit_group()
        _cp_up_w(cp_atom, v8, wup_c, s_u, rot * (UN * R) + KQ, W_BASE + W_STAGE, hr, hc, hsc)
        cute.arch.cp_async_commit_group()

        # Phase 2 epilogue: lr = bf16(silu(d / 4)) -> this CTA's rows 48 cr .. 48 cr + 47 of the lr tile,
        # inj_out = bf16(d[:, 256:260]) -> global
        lrb = cr * (BM * LRW)       # word offset of this CTA's rows in the lr tile
        for mb in cutlass.range_constexpr(NMB):
            lrow0 = lrb + (mb * 16 + g) * LRW + warp * (4 * DA) + t     # word of columns 32 w + 2 t (+1)
            lrow1 = lrow0 + 8 * LRW
            for jn in cutlass.range_constexpr(DA):
                s_u32[lrow0 + jn * 4] = _pack2(_silu_quarter(acc_d[mb][jn][0]), _silu_quarter(acc_d[mb][jn][1]))
                s_u32[lrow1 + jn * 4] = _pack2(_silu_quarter(acc_d[mb][jn][2]), _silu_quarter(acc_d[mb][jn][3]))
        if warp == 0:
            # warp 0's extra atom = columns 256 .. 263: the inject logits are 256 .. 259 (t < 2)
            if t < 2:
                for mb in cutlass.range_constexpr(NMB):
                    rl0 = mb * 16 + g
                    if rl0 < nrows:
                        injo[(r0 + rl0) * 2 + t] = _pack2(acc_d[mb][DA][0], acc_d[mb][DA][1])
                    if rl0 + 8 < nrows:
                        injo[(r0 + rl0 + 8) * 2 + t] = _pack2(acc_d[mb][DA][2], acc_d[mb][DA][3])
        # rrms[row, 0..3] (fp32) of this CTA's rows into the padding columns 256 .. 263 of their lr rows
        if tid < BM * HC:
            s_f32[lrb + (tid >> 2) * LRW + RRMS_W + (tid & 3)] = s_rrms[tid]
        cute.arch.barrier()         # this CTA's lr rows (with their rrms) are complete in its shared memory
        # Cluster barrier 1, wait (acquire): the peer is done with its phase-1+2 shared memory and its new_res stores
        # are visible here
        cute.arch.cluster_wait()
        # read-back tile of output tile 0 (column group rot of stream 0, both CTAs' rows) into read-back stage 0
        # (third commit group)
        col_r = col_c + rot * UN
        _cp_epi(cp_atom, v8, nres, s_u, col_r, E_BASE, e_src, e_dst)
        if tid < UN // 8:
            _cp_nw(cp_atom, v8, normw_b, s_u, tid, col_r, E_BASE)
        cute.arch.cp_async_commit_group()
        # lr exchange through distributed shared memory: this CTA's 48 lr rows (25344 contiguous bytes, rrms included)
        # are stored at the same offsets of the peer CTA's shared memory (16-byte ld.shared + st.shared::cluster)
        peer = 1 - cr
        xf = [cute.make_rmem_tensor((4,), cutlass.Uint32) for _ in range((XCH + THREADS - 1) // THREADS)]
        for k in cutlass.range_constexpr((XCH + THREADS - 1) // THREADS):
            if cutlass.const_expr((k + 1) * THREADS <= XCH):
                cute.copy_atom_call(cp_w, cute.make_tensor((s_u32 + (lrb + (tid + THREADS * k) * 4)).align(16), v4),
                                    xf[k])
            else:
                if tid + THREADS * k < XCH:
                    cute.copy_atom_call(cp_w, cute.make_tensor((s_u32 + (lrb + (tid + THREADS * k) * 4)).align(16), v4),
                                        xf[k])
        for k in cutlass.range_constexpr((XCH + THREADS - 1) // THREADS):
            if cutlass.const_expr((k + 1) * THREADS <= XCH):
                rp = cute.arch.map_dsmem_ptr((s_u32 + (lrb + (tid + THREADS * k) * 4)).align(16), peer)
                cute.copy_atom_call(cp_w, xf[k], cute.make_tensor(rp, v4))
            else:
                if tid + THREADS * k < XCH:
                    rp = cute.arch.map_dsmem_ptr((s_u32 + (lrb + (tid + THREADS * k) * 4)).align(16), peer)
                    cute.copy_atom_call(cp_w, xf[k], cute.make_tensor(rp, v4))
        # Cluster barrier 2: this CTA's remote stores are released to the peer and the peer's lr rows are visible here.
        # No shared memory is accessed remotely after this point.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        # ======================= Phase 3: up GEMM + gated stream mean =======================
        # warp w: cluster rows 48 wr .. 48 wr + 47 (wr = w >> 2: the rows of rank wr), columns 16 cg .. 16 cg + 15
        # (cg = w & 3) of each 64-column output tile of this CTA's column half
        wr = warp >> 2
        cg = warp & 3
        wrow = wr * BM
        w_r0 = a0                   # global rows of this warp's row half
        w_n = an0
        if wr == 1:
            w_r0 = a1
            w_n = an1
        # ldmatrix A (lr, resident): 16-byte aligned row pointer of this lane; the row-block / k offsets are constants
        p_ua = s_u + cute.assume((wrow + lm_ar) * L_LD + lm_ak, divby=8)
        # ldmatrix B (w_up stage): the B row of this lane starts at element ulb of a stage; its chunk 2 kstep + (lm_bk >> 3)
        # is stored at chunk (2 kstep) ^ ulx (row & 7 = lane & 7).  ulb is a multiple of 64 elements and
        # 8 ((2 kstep) ^ ulx) = (16 kstep) ^ (8 ulx) < 64, so the element offset is
        # ulb + 8 ((2 kstep) ^ ulx) = ubx ^ (16 kstep) with ubx = ulb + 8 ulx: one XOR per k-step.
        ulb = (cg * 16 + lm_bn) * W_LD
        ulx = (lm_bk >> 3) ^ (lane & 7)
        ubx = ulb + ulx * 8

        # Output tile i = 4 nt + s (columns HALF cr + n0 .. + 63 of stream s) = w_up tiles j = 4 i + kq (k 64 kq .. + 63).
        # Tile j lives in stage j mod 3 and is issued two tiles ahead (during tile j - 2); the read-back tile of
        # output tile i + 1 goes into read-back stage (i + 1) & 1 during tile 4 i.
        for nt in cutlass.range(HALF // UN):
            n0 = ((nt + rot) & (NTL - 1)) * UN      # H10: column group of walk step nt
            for e in cutlass.range_constexpr(NMB * 8):
                acc_o[e] = 0.0
            for s in cutlass.range(HC):
                i = nt * HC + s
                for mb in cutlass.range_constexpr(NMB):
                    for a in cutlass.range_constexpr(2):
                        _zero4(acc_g[mb][a])
                for kq in cutlass.range_constexpr(R // KQ):
                    j = 4 * i + kq
                    j2 = j + 2
                    ws = j - 3 * ((j * 43691) >> 17)            # j mod 3 (exact for j < 2^15)
                    ws2 = j2 - 3 * ((j2 * 43691) >> 17)         # stage of tile j + 2 = stage of tile j - 1
                    cute.arch.cp_async_wait_group(1)            # tile j landed (only tile j + 1 may be in flight)
                    cute.arch.barrier()                         # ... and visible; every warp is done with tile j - 1
                    # tile j + 2 into the stage of tile j - 1; the last two tiles re-load tile 255 into the free
                    # stage instead, so the loop body has no branch
                    j2c = j2 - (j2 >> 8) * (j2 - (NQ_UP - 1))
                    wsrc_n = ((j2c >> 2) & 3) * (H * R) + (((j2c >> 4) + rot) & (NTL - 1)) * (UN * R) + (j2c & 3) * KQ
                    w_el_n = W_BASE + ws2 * W_STAGE
                    if cutlass.const_expr(kq == 0):
                        # read-back tile of output tile i + 1 into the read-back stage of output tile i - 1
                        # (consumed before this barrier); the last output tile re-loads itself into the free stage
                        i1 = i + 1
                        i1c = i1 - (i1 >> 6)
                        col_n = (i1c & 3) * H + col_c + (((i1c >> 2) + rot) & (NTL - 1)) * UN
                        e_el_n = E_BASE + (i1 & 1) * E_STAGE
                        _cp_epi(cp_atom, v8, nres, s_u, col_n, e_el_n, e_src, e_dst)
                        if tid < UN // 8:
                            _cp_nw(cp_atom, v8, normw_b, s_u, tid, col_n, e_el_n)
                    p_w = s_u + cute.assume(W_BASE + ws * W_STAGE, divby=8)     # w_up stage of tile j
                    for ks in cutlass.range_constexpr(KQ // 16):
                        # one cp.async chunk of tile j + 2 every other k-step of this tile's mma (2 per thread)
                        if cutlass.const_expr(ks % 2 == 0):
                            _cp_up_w1(cp_atom, v8, wup_c, s_u, wsrc_n, w_el_n, hr + 32 * (ks // 2), hc, hsc)
                        # A x4 per row block from lr, B x4 (this warp's atom pair) from the swizzled w_up stage
                        for mb in cutlass.range_constexpr(NMB):
                            cute.copy_atom_call(
                                ldsm4,
                                cute.make_tensor(p_ua + (mb * 16 * L_LD + kq * KQ + ks * 16), v8),
                                frag_a[mb],
                            )
                        p_wb = p_w + cute.assume(ubx ^ (ks * 16), divby=8)
                        cute.copy_atom_call(ldsm4, cute.make_tensor(p_wb, v8), frag_bb)
                        for a in cutlass.range_constexpr(2):
                            frag_b32[0] = frag_bb32[2 * a]
                            frag_b32[1] = frag_bb32[2 * a + 1]
                            for mb in cutlass.range_constexpr(NMB):
                                cute.mma_atom_call(mma_atom, acc_g[mb][a], frag_a[mb], frag_b, acc_g[mb][a])
                    cute.arch.cp_async_commit_group()
                # acc += sigmoid(gate) * xn_s, xn_s recomputed in fp32 from the new_res / norm_w read-back tile
                # (landed and made visible by the wait + barrier of tile 4 i - 2) and the row's rrms (lr row padding)
                e_w = E_BASE // 2 + (i & 1) * (E_STAGE // 2)
                for mb in cutlass.range_constexpr(NMB):
                    rw0 = wrow + mb * 16 + g                    # cluster rows rw0, rw0 + 8
                    rr0 = s_f32[rw0 * LRW + RRMS_W + s]
                    rr1 = s_f32[(rw0 + 8) * LRW + RRMS_W + s]
                    ew0 = rw0 * (E_LD // 2)                     # read-back tile word offsets of rows rw0 (+8)
                    ew1 = ew0 + 8 * (E_LD // 2)
                    for a in cutlass.range_constexpr(2):
                        cw = (((cg * 2 + a) ^ g) * 4) + t       # swizzled chunk of columns 16 cg + 8 a .. + 7
                        w0, w1 = _unpack2(s_u32[e_w + E_NW // 2 + cg * 8 + a * 4 + t])
                        w0 = 1.0 + w0
                        w1 = 1.0 + w1
                        x0, x1 = _unpack2(s_u32[e_w + ew0 + cw])
                        x2, x3 = _unpack2(s_u32[e_w + ew1 + cw])
                        o = (mb * 2 + a) * 4
                        acc_o[o + 0] = acc_o[o + 0] + _sigmoid_tanh(acc_g[mb][a][0]) * ((x0 * rr0) * w0)
                        acc_o[o + 1] = acc_o[o + 1] + _sigmoid_tanh(acc_g[mb][a][1]) * ((x1 * rr0) * w1)
                        acc_o[o + 2] = acc_o[o + 2] + _sigmoid_tanh(acc_g[mb][a][2]) * ((x2 * rr1) * w0)
                        acc_o[o + 3] = acc_o[o + 3] + _sigmoid_tanh(acc_g[mb][a][3]) * ((x3 * rr1) * w1)
            oc = ((col_c + n0) >> 1) + cg * 8 + t
            for mb in cutlass.range_constexpr(NMB):
                rl0 = mb * 16 + g
                if rl0 < w_n:
                    for a in cutlass.range_constexpr(2):
                        o = (mb * 2 + a) * 4
                        out[(w_r0 + rl0) * (H // 2) + oc + a * 4] = _pack2(acc_o[o + 0] * 0.25, acc_o[o + 1] * 0.25)
                if rl0 + 8 < w_n:
                    for a in cutlass.range_constexpr(2):
                        o = (mb * 2 + a) * 4
                        out[(w_r0 + rl0 + 8) * (H // 2) + oc + a * 4] = _pack2(acc_o[o + 2] * 0.25, acc_o[o + 3] * 0.25)
        cute.arch.cp_async_wait_group(0)     # the last tiles' re-loads


# ----------------------------------------------------------------------------------------------------------------
# host side: allocation, views and launch glue only
# ----------------------------------------------------------------------------------------------------------------
def _dense(x, align):
    """Glue: a contiguous, `align`-byte aligned view of x (a copy only if x is not already one)."""
    if not x.is_contiguous():
        x = x.contiguous()
    if x.data_ptr() % align != 0:
        x = x.clone()
    return x


def _ptr(dtype, x, align):
    return make_ptr(dtype, x.data_ptr(), _GMEM, assumed_align=align)


_NUM_SMS = {}


def _num_sms(dev):
    """SM count of the device (a device constant, read once; 188 on the RTX PRO 6000 Blackwell Server Edition)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _NUM_SMS.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _NUM_SMS[idx] = n
    return n


def _grid(m, num_sms):
    """Static row split (depends on M and the device's SM count only): the fewest CTAs that reach the smallest number
    of 16-row blocks per CTA achievable with one wave of num_sms CTAs (at most NMB blocks = BM rows per CTA; more
    than num_sms CTAs only if M > num_sms * BM), rounded up to a whole number of CL-CTA clusters (at M = 1 the second
    CTA of the cluster owns no row: it only computes its half of the out columns of the first CTA's row)."""
    rows = (m + num_sms - 1) // num_sms             # rows per CTA if spread over every SM
    rb = min(NMB, (rows + 15) // 16)                # fewest row blocks per CTA in one wave
    g = (m + 16 * rb - 1) // (16 * rb)              # fewest CTAs with rb row blocks each
    return (g + CL - 1) // CL * CL


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self._compiled = {}     # block kind -> compiled launch plan (depends on nothing else)

    def forward(self, residual, block, shared, shared_gate, injection, norm_w, w_down, w_up):
        m = residual.shape[0]
        dev = residual.device
        new_res = torch.empty(m, HID, dtype=torch.bfloat16, device=dev)
        out = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        inj_out = torch.empty(m, HC, dtype=torch.bfloat16, device=dev)
        if m == 0:
            return {"new_res": new_res, "out": out, "inj_out": inj_out}
        moe = shared.shape[0] > 0

        residual = _dense(residual, 16)
        block = _dense(block, 16)
        norm_w = _dense(norm_w, 16)
        w_down = _dense(w_down, 16)
        w_up = _dense(w_up, 16)
        if moe:
            shared = _dense(shared, 16)
            shared_gate = _dense(shared_gate, 2)
        else:
            shared, shared_gate = block, block      # placeholders, never dereferenced by the attention kernel
        # injection may be a column slice of a wider [M, 272] tensor: keep it in place, pass its row stride
        if injection.dim() != 2 or injection.stride(1) != 1:
            injection = injection.contiguous()
        inj_stride = injection.stride(0)

        grid = _grid(m, _num_sms(dev))
        q, r = divmod(m, grid)
        args = (
            _ptr(cutlass.BFloat16, residual, 16),
            _ptr(cutlass.BFloat16, block, 16),
            _ptr(cutlass.BFloat16, shared, 16),
            _ptr(cutlass.Uint16, shared_gate, 2),
            _ptr(cutlass.Uint16, injection, 2),
            _ptr(cutlass.Uint64, norm_w, 16),
            _ptr(cutlass.BFloat16, w_down, 16),
            _ptr(cutlass.BFloat16, w_up, 16),
            _ptr(cutlass.BFloat16, new_res, 16),
            _ptr(cutlass.Uint32, out, 4),
            _ptr(cutlass.Uint32, inj_out, 4),
            q,
            r,
            inj_stride,
            grid,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        fn = self._compiled.get(moe)
        if fn is None:
            fn = cute.compile(HCBoundaryKernel(moe), *args)
            self._compiled[moe] = fn
        fn(*args)
        return {"new_res": new_res, "out": out, "inj_out": inj_out}
