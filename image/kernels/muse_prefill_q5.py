"""Muse Glimmer 1.5 full-attention PREFILL over an NVFP4 paged KV cache with the 8-BIT MULTIPLY (reference.py) --
step Q5: Q4 with one lever changed, the page seam; plain CuTe DSL kernels (the mma, ldmatrix, cvt, prmt and
vote instructions are PTX via the DSL's llvm inline_asm, as cute.arch does).

Q5 lever (against Q4): the page seam. Measured on sm_120a (clock probes, L06 188K): Q4's warps reach the page-end
barrier spread over ~0.5k cycles while the tensor pipe holds only ~80 cycles of queued w.V work, so every
sub-partition idles until the last warp arrives (~450 cycles a page), then the page-start wait + barrier (~60) and
the first S head 0 QMMA's operand loads with an empty pipe (~190 cycles barrier -> first S result); cp.async data
was already there (~40). Q5 holds THREE operand stages (share step i uses stage i % 3) and fetches step i + 2 between
the warps' two heads, so one barrier a page suffices: in the middle of head 0's w.V (pipe busy), every thread waits
for its own step i + 1 bytes (cp.async.wait_group 0: fetched a page earlier) and then the CTA barrier makes them
visible to all and proves every warp is past step i - 1, whose stage the fetch after it overwrites. The page seam
has no barrier and no wait: head 0's S of page p + 1 issues behind head 1's w.V of page p. The prologue fetches
steps 0 and 1 and waits for step 0. Values, order of sums and lockstep pairs unchanged: outputs bitwise equal to Q4.
Shared memory 3 x 20480 + 32768 + 256 = 94464 B (Q4: 73984 B).

Q4 lever (against Q3): the page fill, done once per call (form b). _fill_kernel (grid P x HKV, P = block_table
length) reads the cache in place through block_table, runs Q3's own _unpack_k/_unpack_v (same r4 operands, same block
exponents, V keys >= kv_len get scale 0) and writes each (logical page, kv head) as one 16768-byte chunk of a per-call
scratch (2P chunks, fully rewritten every call) in the exact smem stage layout: K rows 128 B, V^T 64 B a dim, K and V
scale words. _attn_kernel then fetches a ready stage with 16-byte cp.async (4-5 per thread, two stages) at the same
read-ahead point as Q3; its page start is cp.async.wait + barrier instead of the unpack. Measured (fetch-only ablation,
188 CTAs, real page order, after an L2 flush): the unpacked stream stays L2-resident (99.7% of samples < 600 cycles)
and costs no more than the packed one. Everything else (QMMA form, softmax, running O and fold, lockstep warps, even
split, two-pass page loop, merge) is Q3's; outputs bitwise equal to Q3.

Q3 lever (against Q2): the softmax window, shortened without changing a value. Measured on sm_120a (probes): a QMMA
stream and another warp's softmax on the same SM sub-partition run ~8% slower together than one after the other, so
overlapping them does not pay; inside the window FRND (floor) and F2I issue on MUFU's 1/8-rate pipe (8 cycles a warp
instruction), next to the 32 EX2 a head. Q3 moves everything but those 32 EX2 to the ALU/FMA pipes, bit-equal to Q2
(checked over all 2^32 inputs): floor = (x + copysign(2^23, x) rounded down) - copysign(2^23, x) for |x| < 2^23;
the UE8M0 bytes = low bytes of max(m - M + 2^23 + 120, 2^23) packed by one prmt (the fmin(254) was dead: m <= M);
alpha = 2^(m_old - M) built in the exponent field (an integer <= 0; 0 below 2^-126 as ex2.approx.ftz). Per head
42 -> 32 MUFU-pipe instructions; outputs bitwise equal to Q2.

Q2 lever (against Q1): how a page's w.V reaches the running O. Measured on sm_120a (probe): the QMMA accumulate aligns
its addends to the largest and normalises by truncation (round toward zero), so a chain D -> C loses ~7.7e-8 of the
value per mma, always toward zero (3.1e-4 after 4096 steps); chains of G steps started from zero and added in FP32
(round to nearest) stay at G x ~7e-8 whatever the depth. Q1 therefore gave every page a fresh accumulator and folded
it into the register-resident O with 64 FFMA a head, which also put 20 float pairs of head 1 through the stack every
page. Q2: the w.V mma accumulates straight into its C operand (the 128 output registers) for a group of FOLD pages
that starts from zero; once per group the group sum is added in FP32 to the running O, which lives in a per-thread
global scratch (L2-resident) and is touched only at the fold and at the segment end. When a row's integer maximum M
rises, the group accumulator is multiplied by alpha (exact power of two; skipped when no row of the warp moved) and the
scratch O's factor is deferred to the fold (product of the alphas since the fold). Bias: <= 2 FOLD steps of the chain.

Q1 lever (against P6): the multiply format. Both passes run mma.sync m16n8k32 kind::mxf8f6f4.block_scale
.scale_vec::1X (e4m3 x e4m3 -> FP32, one UE8M0 power-of-two scale per 32 values of K for every row of A and every
column of B), compiled for sm_120a. A power of two moved between an operand and its block scale never changes r4, so
every operand is exactly r4 of the specification as long as it lands in E4M3's normal range [2^-6, 448]:
  keys    (B of S = q K^T; column = key, 32 dims a block): e4m3 = r4(v * s * 2^(12 - F)) with F = max(5, the larger
          E4M3 exponent field of the block's two scale bytes); block scale 2^(F - 12). The block's largest products
          land in [16, 384]; everything within 2^10 of the block's larger scale is exact.
  values  (B of O = w V; column = dim, 32 keys a block): the same with F = max over the block's 32 keys of the scale
          byte of the dim's 16-group. Keys at or beyond kv_len get scale 0 (value 0) before the max, so the poisoned
          tail can neither enter the sum nor move the block exponent.
  query   (A of S; row, 32 dims a block): r4(q * 2^(134 - E)) with E = the largest bf16 exponent field of the block,
          block scale 2^(E - 134): the block's largest values land in [128, 256].
  weights (A of w V; row, 32 keys a block): m = floor(max_block t) (an integer), e4m3 = r4(2^(t - m + 7)) in
          (0, 256], block scale 2^(m - 7 - M) against the row's running integer maximum M. A weight is exact when
          t >= m - 13 (E4M3 normal); the 32-key block keeps that window local.
  the e2m1 x E4M3 product: cvt e2m1x2 -> f16x2, one exact f16x2 multiply by the block-relative scale built from the
  scale byte's bits, cvt.rn.satfinite.e4m3x2 (round to nearest, ties to even = r4). Scale bytes 0x7F / 0xFF keep the
  reference's +-480, the sign bit is honoured, zero stays zero.
The weights' denominator: one more n8 tile of the second mma with V = 1 (e4m3 0x38, scale 1) sums exactly the
rounded, block-scaled weights the numerator uses, in FP32, in every column (no quad reduction).
The key order inside a 32-key block is permuted identically in w and V so the S accumulator fragment is the w
operand fragment without data movement: logical k = 16 h + 4 t + i <-> key 16 h + (2t, 2t+1, 2t+8, 2t+9)[i]; the V
unpack writes V^T with that order.
The unpack: K threads (token, 64 dims) as P6; V threads take 4 keys (one permuted quad) x one 16-dim group, convert,
transpose the 4 x 4 byte blocks with prmt and store V^T rows (fp8 bytes) for ldmatrix.

Everything else is P6 (P5 + cheaper unpack, P4 in-place pages, P2 even split): the work unit = 16 query rows x the 16
query heads of one KV head; the call's (unit, page) steps split evenly over G = SM-count CTAs on the device from
kv_len; cp.async read-ahead of the CTA's next page between the warps' two heads (each thread fetches the raw bytes it
unpacks: no block-table entry beyond its share, no page outside the block table); 8 warps in lockstep (wait, unpack,
barrier, head 0, fetch, head 1, barrier); online softmax with the running O as above (Q2); cut units' partial states
(integer max, sum, O) merged by the merge kernel in fixed CTA order. torch is used only to allocate the output and the
workspaces and to read pointers / shapes / strides.
A segment's pages run in two passes of the same body: the pages left of the diagonal with no mask code, then the (at
most 2) pages crossing it with the causal mask. (Q1 measured direct accumulation over a whole segment at rel L2 up to
1.3e-3 at 188K: the truncating chain above; FOLD bounds it.)
"""
import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

HQ, HKV, D, PAGE = 32, 2, 128, 64
GROUP = HQ // HKV                 # 16 query heads share one KV head
BQ = 16                           # query rows per unit (one m16 row block per head)
NWARPS = 8
NTHREADS = 32 * NWARPS            # warps 0-3 unpack K, warps 4-7 unpack V; every warp computes two heads
HPW = GROUP // NWARPS             # heads per warp
WORDS = D // 8                    # int32 words of e2m1 nibbles per (token, KV head) row
SWORDS = D // 64                  # int32 words of E4M3 scales per (token, KV head) row
PAGE_BYTES = 18432                # one page of the server's buffer: K data | K scales | V data | V scales
PAGE_WORDS = PAGE_BYTES // 4      # page stride of every part, in int32 words
KD_OFF, KS_OFF, VD_OFF, VS_OFF = 0, 8192, 9216, 17408    # byte offset of each part inside a page (16-aligned)
SCALE_LOG2 = 1.4426950408889634 / (D ** 0.5)    # C = fp32(log2(e) / sqrt(128)): t = S * C
_I32 = lambda x: x - (1 << 32) if x >= (1 << 31) else x  # a 32-bit pattern as an int32 constant
NEG_INF = float("-inf")
NEG_BIG = -3.0e38                 # finite floor of the subtracted max (a row with no visible key in a piece)
KROW = D + 16                     # sK row: 128 fp8 dims + 16 bytes pad (ldmatrix / STS.128 bank-conflict free)
KROW_W = KROW // 4
VT_BYTES = D * 80 + (D // 16) * 64   # V^T rows of 64 fp8 keys at 80 bytes + 64 bytes after every 16 rows
VT_GROUP_W = (16 * 80 + 64) // 4     # words between two 16-dim groups of V^T (336)
ONES = 0x38383838                 # four e4m3 1.0
SCALE_ONE = 0x7F7F7F7F            # four UE8M0 1.0
KOFF = (0, 1, 8, 9)               # keys of a V thread's quad, relative to 32 b + 16 h + 2 t
RAW_BYTES = NTHREADS * (2 * 16 + 4 * 4)   # raw stage: per thread 32 bytes of e2m1 data + 4 scale words
Q_BYTES = NWARPS * HPW * 4 * 32 * 16      # q A fragments: per (warp, head, 32-dim step, lane) 4 words
SEARCH_STEPS = 10                 # binary search over <= 1024 units (Q <= 16384)
MERGE_Y = GROUP * BQ // NWARPS    # merge CTAs per unit: 8 query vectors (one per warp) each
FOLD = 64                         # pages accumulated in the mma C operand between two FP32 folds into the running O
# Q4: the operands of one (logical page, KV head), unpacked once per call by the fill kernel into the scratch chunk
# 2 p + kvh: K rows (128 B a key) | V^T rows (64 B a dim, permuted keys) | K scales (64 words) | V scales (4 words).
CH = 16768                        # bytes per chunk (8192 + 8192 + 256 + 16, padded to 128-byte lines)
CH_W = CH // 4
CH_V = 512                        # 16-byte piece index of V^T in a chunk (K rows: pieces 0..511)
CH_SC = 1024                      # piece index of the K scales (16 pieces), then the V scales (1 piece)
# One operand stage in shared memory (bytes): sK rows at KROW | V^T (Q3's grouped rows) | K scales | V scales.
ST_K = 0
ST_V = PAGE * KROW                # 9216
ST_KS = ST_V + VT_BYTES           # 19968
ST_VS = ST_KS + 256               # 20224
STAGE = 20480
STAGE_W = STAGE // 4
NSTAGE = 3                        # operand stages: share step i uses stage i % 3, step i + 2 is fetched during step i
SMEM_BYTES = NSTAGE * STAGE + Q_BYTES + 256
FILL_SMEM = PAGE * KROW + VT_BYTES + PAGE * 4 + 16 + RAW_BYTES + 256


# ------------------------------------------------------------------------------------------------- PTX helpers
def _asm(res_type, ins, text, cons, side_effects=False, loc=None, ip=None):
    return llvm.inline_asm(res_type, ins, text, cons, has_side_effects=side_effects, is_align_stack=False,
                           asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def _i(x, loc, ip):
    return cutlass.Int32(x).ir_value(loc=loc, ip=ip)


def _f(x, loc, ip):
    return cutlass.Float32(x).ir_value(loc=loc, ip=ip)


def _unpack_struct(r, n, ty, cls, loc, ip):
    return [cls(llvm.extractvalue(ty, r, [k], loc=loc, ip=ip)) for k in range(n)]


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """PTX prmt.b32: byte k of the result = byte (nibble k of sel) of {b, a} (bytes 0-3 = a)."""
    return cutlass.Int32(_asm(T.i32(), [_i(a, loc, ip), _i(b, loc, ip), _i(sel, loc, ip)],
                              "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", loc=loc, ip=ip))


@dsl_user_op
def _hmul2(a, b, *, loc=None, ip=None):
    """f16x2 multiply on raw words, round to nearest (subnormals kept)."""
    return cutlass.Int32(_asm(T.i32(), [_i(a, loc, ip), _i(b, loc, ip)], "mul.rn.f16x2 $0, $1, $2;", "=r,r,r",
                              loc=loc, ip=ip))


@dsl_user_op
def _fp4x8_to_e4m3(w, ss, *, loc=None, ip=None):
    """8 e2m1 values (one data word, value 2b in the low nibble of byte b) times the f16x2 scale pair ss -> two words
    of 4 e4m3 bytes each (values 0-3, 4-7): cvt e2m1x2 -> f16x2 (exact), f16x2 multiply (exact: <= 6 significant
    bits, in the f16 normal range), cvt.rn.satfinite to e4m3 (round to nearest even = r4 in E4M3's normal range)."""
    st = llvm.StructType.get_literal([T.i32()] * 2)
    text = ("{\n.reg .b8 q8a, q8b, q8c, q8d;\n.reg .b32 h2a, h2b, h2c, h2d;\n.reg .b16 e2a, e2b, e2c, e2d;\n"
            "mov.b32 {q8a, q8b, q8c, q8d}, $2;\n"
            "cvt.rn.f16x2.e2m1x2 h2a, q8a;\ncvt.rn.f16x2.e2m1x2 h2b, q8b;\n"
            "cvt.rn.f16x2.e2m1x2 h2c, q8c;\ncvt.rn.f16x2.e2m1x2 h2d, q8d;\n"
            "mul.rn.f16x2 h2a, h2a, $3;\nmul.rn.f16x2 h2b, h2b, $3;\n"
            "mul.rn.f16x2 h2c, h2c, $3;\nmul.rn.f16x2 h2d, h2d, $3;\n"
            "cvt.rn.satfinite.e4m3x2.f16x2 e2a, h2a;\ncvt.rn.satfinite.e4m3x2.f16x2 e2b, h2b;\n"
            "cvt.rn.satfinite.e4m3x2.f16x2 e2c, h2c;\ncvt.rn.satfinite.e4m3x2.f16x2 e2d, h2d;\n"
            "mov.b32 $0, {e2a, e2b};\nmov.b32 $1, {e2c, e2d};\n}")
    r = _asm(st, [_i(w, loc, ip), _i(ss, loc, ip)], text, "=r,=r,r,r", loc=loc, ip=ip)
    return _unpack_struct(r, 2, T.i32(), cutlass.Int32, loc, ip)


@dsl_user_op
def _f32x4_to_e4m3(v0, v1, v2, v3, *, loc=None, ip=None):
    """Four fp32 -> one word of e4m3 bytes (v0 in byte 0), round to nearest even, saturating (never NaN)."""
    text = ("{\n.reg .b16 e2a, e2b;\ncvt.rn.satfinite.e4m3x2.f32 e2a, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 e2b, $4, $3;\nmov.b32 $0, {e2a, e2b};\n}")
    return cutlass.Int32(_asm(T.i32(), [_f(v0, loc, ip), _f(v1, loc, ip), _f(v2, loc, ip), _f(v3, loc, ip)],
                              text, "=r,f,f,f,f", loc=loc, ip=ip))


@dsl_user_op
def _bits_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [_i(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip))


@dsl_user_op
def _floor(x, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [_f(x, loc, ip)], "cvt.rmi.f32.f32 $0, $1;", "=f,f", loc=loc, ip=ip))


@dsl_user_op
def _f2i(x, *, loc=None, ip=None):
    return cutlass.Int32(_asm(T.i32(), [_f(x, loc, ip)], "cvt.rzi.s32.f32 $0, $1;", "=r,f", loc=loc, ip=ip))


@dsl_user_op
def _fmin(a, b, *, loc=None, ip=None):
    return cutlass.Float32(_asm(T.f32(), [_f(a, loc, ip), _f(b, loc, ip)], "min.f32 $0, $1, $2;", "=f,f,f",
                                loc=loc, ip=ip))


@dsl_user_op
def _vote_any(x, *, loc=None, ip=None):
    """1 if x != 0 in any lane of the warp, else 0 (warp-uniform)."""
    return cutlass.Int32(_asm(T.i32(), [_i(x, loc, ip)],
                              "{\n.reg .pred p, q;\nsetp.ne.s32 p, $1, 0;\nvote.sync.any.pred q, p, 0xffffffff;\n"
                              "selp.s32 $0, 1, 0, q;\n}", "=r,r", side_effects=True, loc=loc, ip=ip))


@dsl_user_op
def _floor_alu(x, *, loc=None, ip=None):
    """floor(x) off the 1/8-rate conversion pipe (FRND shares it with MUFU on sm_120): x + M rounded down, minus M,
    M = copysign(2^23, x); |x| >= 2^23 (integers), inf and NaN pass through. Equal to cvt.rmi.f32.f32 for every
    float but -0 (gives +0; no value downstream sees the sign of a zero)."""
    text = ("{\n.reg .b32 xb, mb;\n.reg .f32 m, t, a;\n.reg .pred p;\nmov.b32 xb, $1;\n"
            "and.b32 mb, xb, 0x80000000;\nor.b32 mb, mb, 0x4B000000;\nmov.b32 m, mb;\n"
            "add.rm.f32 t, $1, m;\nsub.rn.f32 t, t, m;\nabs.f32 a, $1;\nsetp.lt.f32 p, a, 0f4B000000;\n"
            "selp.f32 $0, t, $1, p;\n}")
    return cutlass.Float32(_asm(T.f32(), [_f(x, loc, ip)], text, "=f,f", loc=loc, ip=ip))


@dsl_user_op
def _scale_word(d, *, loc=None, ip=None):
    """For d = m - M (integer-valued, <= 0, or NaN): the word 0x4B000000 + e, e = clamp(d + 120, 0, 254) -- the
    float max(d + 2^23 + 120, 2^23), whose low byte is e (no F2I)."""
    text = "{\n.reg .f32 t;\nadd.rn.f32 t, $1, 0f4B000078;\nmax.f32 t, t, 0f4B000000;\nmov.b32 $0, t;\n}"
    return cutlass.Int32(_asm(T.i32(), [_f(d, loc, ip)], text, "=r,f", loc=loc, ip=ip))


@dsl_user_op
def _exp2_int(d, *, loc=None, ip=None):
    """2^d for integer-valued d <= 0 or -inf, bit-equal to ex2.approx.ftz.f32 there (an exact power of two, 0 below
    2^-126), built in the exponent field: bits(d + 1.5 2^23) << 23 + bits(1.0) (no MUFU)."""
    text = ("{\n.reg .f32 t;\n.reg .b32 tb, r;\n.reg .pred p;\nadd.rn.f32 t, $1, 0f4B400000;\nmov.b32 tb, t;\n"
            "shl.b32 r, tb, 23;\nadd.u32 r, r, 0x3F800000;\nsetp.ge.f32 p, $1, 0fC2FC0000;\nselp.b32 r, r, 0, p;\n"
            "mov.b32 $0, r;\n}")
    return cutlass.Float32(_asm(T.f32(), [_f(d, loc, ip)], text, "=f,f", loc=loc, ip=ip))


@dsl_user_op
def _ldsm_x4(addr, *, loc=None, ip=None):
    """ldmatrix .x4 (b16 8x8 tiles = 8 rows x 16 fp8 bytes): lane l gets word l % 4 of row l // 4 of each tile.
    Volatile: it reads shared memory rewritten every page."""
    st = llvm.StructType.get_literal([T.i32()] * 4)
    r = _asm(st, [_i(addr, loc, ip)], "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
             "=r,=r,=r,=r,r", side_effects=True, loc=loc, ip=ip)
    return _unpack_struct(r, 4, T.i32(), cutlass.Int32, loc, ip)


@dsl_user_op
def _sts128(addr, v, *, loc=None, ip=None):
    """st.shared.v4.b32 of the four words v at shared byte address addr (16-aligned), straight from registers (an
    rmem staging array written per element would live on the stack)."""
    _asm(None, [_i(addr, loc, ip)] + [_i(x, loc, ip) for x in v], "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
         "r,r,r,r,r", side_effects=True, loc=loc, ip=ip)


@dsl_user_op
def _mma(a, b, c, sa, bida, sb, bidb, *, loc=None, ip=None):
    """D = A B + C, m16n8k32 e4m3 x e4m3 -> fp32 with UE8M0 block scales: row g's scale = byte bida of lane 4g's sa,
    row g + 8's = byte bida of lane 4g + 1's; column n's = byte bidb of lane 4n's sb (measured on sm_120a)."""
    st = llvm.StructType.get_literal([T.f32()] * 4)
    text = ("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, $14, {%d, 0}, $15, {%d, 0};"
            % (bida, bidb))
    ins = [_i(x, loc, ip) for x in a] + [_i(x, loc, ip) for x in b] + [_f(x, loc, ip) for x in c]
    ins += [_i(sa, loc, ip), _i(sb, loc, ip)]
    r = _asm(st, ins, text, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r", loc=loc, ip=ip)
    return _unpack_struct(r, 4, T.f32(), cutlass.Float32, loc, ip)


# ------------------------------------------------------------------------------------------------- page fetch
@cute.jit
def _fetch_k(mData, mScale, pg, kvh, tok, half, tidx, sRawD, sRawS, atom_d, atom_s):
    """cp.async of the raw bytes K thread (tok, half) unpacks: its 32 bytes of e2m1 data and its scale word."""
    for j in cutlass.range_constexpr(2):
        cute.copy(atom_d, cute.local_tile(mData[pg, tok, kvh, None], (4,), (2 * half + j,)), sRawD[j, tidx, None])
    cute.copy(atom_s, cute.local_tile(mScale[pg, tok, kvh, None], (1,), (half,)),
              cute.local_tile(sRawS[0, None], (1,), (tidx,)))


@cute.jit
def _fetch_v(mData, mScale, pg, kvh, kbase, grp, tidx, sRawD, sRawS, atom_d8, atom_s):
    """cp.async of the raw bytes V thread (key quad kbase + KOFF, 16-dim group grp) unpacks: 8 data bytes per key
    and the scale word holding the group's byte."""
    for i in cutlass.range_constexpr(4):
        key = kbase + KOFF[i]
        cute.copy(atom_d8, cute.local_tile(mData[pg, key, kvh, None], (2,), (grp,)),
                  cute.local_tile(sRawD[i // 2, tidx, None], (2,), (i % 2,)))
        cute.copy(atom_s, cute.local_tile(mScale[pg, key, kvh, None], (1,), (grp // 4,)),
                  cute.local_tile(sRawS[i, None], (1,), (tidx,)))


# ------------------------------------------------------------------------------------------------- unpack
@cute.jit
def _scale_pair(b):
    """Scale byte b (0..255, in bits 8..15 and 24..31 of the argument already) -> f16x2 bits of (s, s) * 2^-8:
    sign to bit 15, the 7 E4M3 bits to bits 7..13 (E4M3 subnormals become f16 subnormals, exactly)."""
    return (b & _I32(0x80008000)) | ((b >> 1) & 0x3F803F80)


@cute.jit
def _block_mult(fm):
    """f16x2 (2^(20 - fm), 2^(20 - fm)), 5 <= fm <= 15."""
    e = (35 - fm) << 10
    return e | (e << 16)


@cute.jit
def _unpack_k(sRawD, sRawS, tidx, tok, half, sKw, sKsc8):
    """K thread (tok, half): dims [64 half, 64 half + 64) of key tok -> e4m3 bytes in sK[tok] (+ the two 32-dim
    blocks' UE8M0 scales in sKsc)."""
    words = cute.make_rmem_tensor((8,), cutlass.Int32)
    for j in cutlass.range_constexpr(2):
        cute.autovec_copy(sRawD[j, tidx, None], cute.local_tile(words, (4,), (j,)))
    sw = sRawS[0, tidx]
    ue = []
    for kb in cutlass.range_constexpr(2):                    # 32-dim blocks
        f0 = ((sw >> (16 * kb)) & 0x7F) >> 3
        f1 = ((sw >> (16 * kb + 8)) & 0x7F) >> 3
        fm = cutlass.max(cutlass.max(f0, f1), 5)
        ue.append(fm + 115)                                  # block scale 2^(fm - 12)
        mult = _block_mult(fm)
        for gi in cutlass.range_constexpr(2):
            grp = 2 * kb + gi
            sel = 4 | (grp << 4) | (4 << 8) | (grp << 12)    # (0, byte grp, 0, byte grp)
            ss = _hmul2(_scale_pair(_prmt(sw, 0, sel)), mult)
            out = []
            for wi in cutlass.range_constexpr(2):
                out += _fp4x8_to_e4m3(words[2 * grp + wi], ss)
            _sts128(cutlass.Int32(sKw.iterator.toint()) + tok * KROW + 16 * (4 * half + grp), out)
    # byte of key 8 j + g, step kk: 4 (8 g + 2 kk + j // 4) + j % 4
    for kb in cutlass.range_constexpr(2):
        sKsc8[32 * (tok % 8) + 8 * (2 * half + kb) + tok // 8] = cutlass.Int8(ue[kb])


@cute.jit
def _unpack_v(sRawD, sRawS, tidx, kq, grp, lim, sVtw, sVsc8):
    """V thread (key quad kq of the page, 16-dim group grp): 4 keys x 16 dims -> e4m3 V^T words (4 keys of one dim
    in permuted order) + the (grp, 32-key block) UE8M0 scale. Keys >= lim (= kv_len - page start) get scale 0."""
    words = cute.make_rmem_tensor((8,), cutlass.Int32)
    for j in cutlass.range_constexpr(2):
        cute.autovec_copy(sRawD[j, tidx, None], cute.local_tile(words, (4,), (j,)))
    kbase = (kq // 8) * 32 + ((kq // 4) % 2) * 16 + (kq % 4) * 2
    sh = (grp % 4) * 8
    sb = []
    fm = cutlass.Int32(0)
    for i in cutlass.range_constexpr(4):
        b = (sRawS[i, tidx] >> sh) & 0xFF
        b = b & ((kbase + KOFF[i] - lim) >> 31)             # key >= kv_len -> scale 0
        sb.append(b)
        fm = cutlass.max(fm, (b & 0x7F) >> 3)
    for off in cutlass.range_constexpr(3):                   # the 8 key quads of the 32-key block
        fm = cutlass.max(fm, cute.arch.shuffle_sync_bfly(fm, offset=1 << off))
    fm = cutlass.max(fm, 5)
    if kq % 8 == 0:
        sVsc8[2 * grp + kq // 8] = cutlass.Int8(fm + 115)
    mult = _block_mult(fm)
    ss = []
    for i in cutlass.range_constexpr(4):
        ss.append(_hmul2(_scale_pair(sb[i] * 0x01000100), mult))
    vb = grp * VT_GROUP_W + kq
    for wi in cutlass.range_constexpr(2):                    # dims 8 wi .. 8 wi + 7
        e = []                                               # e[i][qq] = key i, dims 8 wi + 4 qq .. + 3
        for i in cutlass.range_constexpr(4):
            e.append(_fp4x8_to_e4m3(words[2 * i + wi], ss[i]))
        for qq in cutlass.range_constexpr(2):                # 4 x 4 byte transposes
            q = 2 * wi + qq
            x01l = _prmt(e[0][qq], e[1][qq], 0x5140)
            x01h = _prmt(e[0][qq], e[1][qq], 0x7362)
            x23l = _prmt(e[2][qq], e[3][qq], 0x5140)
            x23h = _prmt(e[2][qq], e[3][qq], 0x7362)
            sVtw[vb + 20 * (4 * q + 0)] = _prmt(x01l, x23l, 0x5410)
            sVtw[vb + 20 * (4 * q + 1)] = _prmt(x01l, x23l, 0x7632)
            sVtw[vb + 20 * (4 * q + 2)] = _prmt(x01h, x23h, 0x5410)
            sVtw[vb + 20 * (4 * q + 3)] = _prmt(x01h, x23h, 0x7632)


@cute.jit
def _fetch_page(mScr, ci, stage, tidx, sSt, atom):
    """cp.async of scratch chunk ci (one page's ready operands) into operand stage `stage`: 4 16-byte pieces a thread
    (K rows to their 144-byte sK rows, V^T rows to Q3's grouped V^T rows) + the 17 scale pieces (threads 0..16)."""
    src = mScr[ci, None]
    for j in cutlass.range_constexpr(4):
        i = tidx + NTHREADS * j
        if cutlass.const_expr(j < 2):                       # K: key i // 8, bytes 16 (i % 8) ..
            dw = stage * STAGE_W + (i // 8) * KROW_W + 4 * (i % 8)
            sp = i
        else:                                               # V^T: dim d = i2 // 4, bytes 16 (i2 % 4) ..
            i2 = i - 2 * NTHREADS
            d = i2 // 4
            dw = stage * STAGE_W + ST_V // 4 + (d // 16) * VT_GROUP_W + (d % 16) * 20 + 4 * (i2 % 4)
            sp = CH_V + i2
        cute.copy(atom, cute.local_tile(src, (4,), (sp,)), cute.local_tile(sSt, (4,), (dw // 4,)))
    if tidx < 17:
        cute.copy(atom, cute.local_tile(src, (4,), (CH_SC + tidx,)),
                  cute.local_tile(sSt, (4,), ((stage * STAGE_W + ST_KS // 4) // 4 + tidx,)))


@cute.kernel
def _fill_kernel(mKd: cute.Tensor, mKs: cute.Tensor, mVd: cute.Tensor, mVs: cute.Tensor, mBT: cute.Tensor,
                 mKVL: cute.Tensor, mScr: cute.Tensor):
    """CTA (p, kvh): Q3's fetch and unpack of logical page p (physical page block_table[p]), KV head kvh, into shared
    memory, then copied to scratch chunk 2 p + kvh. Reads only the request's pages (entries 0 .. P - 1); V keys at or
    beyond kv_len get scale 0 exactly as in Q3."""
    tidx, _, _ = cute.arch.thread_idx()
    p, kvh, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32
    kv_len = mKVL[0]
    smem = cutlass.utils.SmemAllocator()
    sKw = smem.allocate_tensor(cutlass.Int32, cute.make_layout((PAGE, KROW_W), stride=(KROW_W, 1)), 16)
    sVtw = smem.allocate_tensor(cutlass.Int32, cute.make_layout((VT_BYTES // 4,)), 16)
    sKsc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((PAGE,)), 16)   # word 8 (key % 8) + 2 kk + key // 32
    sVsc = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 16)      # byte 2 grp + block
    # Raw stage of one page: thread t's data chunk j at words [4 (j NTHREADS + t), +4), its scale word i at
    # i NTHREADS + t.
    sRawD = smem.allocate_tensor(cutlass.Int32, cute.make_layout((2, NTHREADS, 4), stride=(4 * NTHREADS, 4, 1)), 16)
    sRawS = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4, NTHREADS), stride=(NTHREADS, 1)), 16)
    sKsc8 = cute.recast_tensor(sKsc, cutlass.Int8)
    sVsc8 = cute.recast_tensor(sVsc, cutlass.Int8)
    atom_d = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), cutlass.Int32,
                                 num_bits_per_copy=128)
    atom_d8 = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), cutlass.Int32,
                                  num_bits_per_copy=64)
    atom_s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.ALWAYS), cutlass.Int32,
                                 num_bits_per_copy=32)
    is_k = warp < NWARPS // 2                             # warps 0-3 unpack K, 4-7 V^T
    ut = tidx % (NTHREADS // 2)
    tok = ut // 2                                          # K thread: key tok, dims 64 half ..
    half = ut % 2
    vgrp = 2 * (ut // 32) + (lane // 16)                   # V thread: 16-dim group, key quad kq
    vkq = lane % 16
    vkbase = (vkq // 8) * 32 + ((vkq // 4) % 2) * 16 + (vkq % 4) * 2
    pg = mBT[p]
    if is_k:
        _fetch_k(mKd, mKs, pg, kvh, tok, half, tidx, sRawD, sRawS, atom_d, atom_s)
    else:
        _fetch_v(mVd, mVs, pg, kvh, vkbase, vgrp, tidx, sRawD, sRawS, atom_d8, atom_s)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    if warp >= NWARPS // 2:
        _unpack_v(sRawD, sRawS, tidx, vkq, vgrp, kv_len - p * PAGE, sVtw, sVsc8)
    else:
        _unpack_k(sRawD, sRawS, tidx, tok, half, sKw, sKsc8)
    cute.arch.sync_threads()
    dst = mScr[2 * p + kvh, None]
    for j in cutlass.range_constexpr(4):
        i = tidx + NTHREADS * j
        v = cute.make_rmem_tensor((4,), cutlass.Int32)
        if cutlass.const_expr(j < 2):
            cute.autovec_copy(cute.local_tile(sKw[i // 8, None], (4,), (i % 8,)), v)
            cute.autovec_copy(v, cute.local_tile(dst, (4,), (i,)))
        else:
            i2 = i - 2 * NTHREADS
            d = i2 // 4
            cute.autovec_copy(cute.local_tile(sVtw, (4,), (((d // 16) * VT_GROUP_W + (d % 16) * 20) // 4 + i2 % 4,)), v)
            cute.autovec_copy(v, cute.local_tile(dst, (4,), (CH_V + i2,)))
    if tidx < 16:
        v = cute.make_rmem_tensor((4,), cutlass.Int32)
        cute.autovec_copy(cute.local_tile(sKsc, (4,), (tidx,)), v)
        cute.autovec_copy(v, cute.local_tile(dst, (4,), (CH_SC + tidx,)))
    if tidx == 16:
        v = cute.make_rmem_tensor((4,), cutlass.Int32)
        cute.autovec_copy(sVsc, v)
        cute.autovec_copy(v, cute.local_tile(dst, (4,), (CH_SC + 16,)))


# ------------------------------------------------------------------------------------------------- work split
@cute.jit
def _block_pages(first, n_q, mblk):
    """Pages row block mblk visits: through the last key its last (real) row sees."""
    last_row = cutlass.min(mblk * BQ + BQ - 1, n_q - 1)
    return (first + last_row) // PAGE + 1


@cute.jit
def _tri4(n):
    """sum_{k < n} k // 4 (n >= 0)."""
    q4 = n // 4
    return 2 * q4 * (q4 - 1) + (n - 4 * q4) * q4


@cute.jit
def _blocks_prefix(first, n_q, nb):
    """Pages visited by row blocks 0 .. nb - 1 (0 <= nb <= ceil(Q / 16))."""
    n_full = n_q // BQ
    b = (first + BQ - 1) // BQ
    nf = cutlass.min(nb, n_full)
    s = nf + _tri4(b + nf) - _tri4(b)
    return s + (nb - nf) * ((first + n_q - 1) // PAGE + 1)    # nb - nf is 0 or 1


@cute.jit
def _unit_start(first, n_q, u):
    """S(u): (unit, page) steps before unit u = 2 * mblk + kvh."""
    mblk = u // 2
    return 2 * _blocks_prefix(first, n_q, mblk) + (u % 2) * _block_pages(first, n_q, mblk)


@cute.jit
def _find_unit(first, n_q, n_units, w):
    """The unit holding step w: the largest u with S(u) <= w (0 <= w < W)."""
    lo = cutlass.Int32(0)
    hi = n_units
    for _ in cutlass.range_constexpr(SEARCH_STEPS):
        mid = (lo + hi) // 2
        if _unit_start(first, n_q, mid) <= w:
            lo = mid
        else:
            hi = mid
    return lo


@cute.jit
def _chunk_after(first, n_q, u, p, n_pages, d):
    """Scratch chunk (2 page + KV head) of the share step d (1 or 2) steps after page p of unit u (n_pages pages),
    for a step inside the share: page p + d of unit u, else page q = p + d - n_pages of unit u + 1 (KV head 1 - kvh),
    else page q - n_pages(u + 1) (= 0) of unit u + 2 (KV head kvh; only when unit u + 1 has a single page)."""
    kvh = u % 2
    q = p + d - n_pages
    np1 = _block_pages(first, n_q, u // 2 + kvh)       # pages of unit u + 1 (the same row block when kvh = 0)
    a = cutlass.Int32(q < 0)
    b = cutlass.Int32(q < np1)
    return a * (2 * (p + d) + kvh) + (1 - a) * (b * (2 * q + 1 - kvh) + (1 - b) * (2 * (q - np1) + kvh))


# ------------------------------------------------------------------------------------------------- running O
@cute.jit
def _fold(acc_O, a_run, run_ok, mRun, cta, warp, lane, store=True):
    """acc = scratch O a_run + acc when the scratch holds a fold (run_ok), else acc; with store, write it to the
    scratch. Thread-private words (16-byte vectors, a warp's 32 lanes contiguous): no barrier."""
    for hh in cutlass.range_constexpr(HPW):
        for j in cutlass.range_constexpr(16):
            dst = mRun[cta, warp, 16 * hh + j, lane, None]
            v = cute.make_rmem_tensor((4,), cutlass.Float32)
            if run_ok[0] != 0:
                cute.autovec_copy(dst, v)
                for x in cutlass.range_constexpr(4):
                    v[x] = v[x] * a_run[hh][x // 2] + acc_O[hh][4 * j + x]
            else:
                for x in cutlass.range_constexpr(4):
                    v[x] = acc_O[hh][4 * j + x]
            if cutlass.const_expr(store):
                cute.autovec_copy(v, dst)
            else:
                for x in cutlass.range_constexpr(4):
                    acc_O[hh][4 * j + x] = v[x]


# ------------------------------------------------------------------------------------------------- attention
@cute.kernel
def _attn_kernel(mQw: cute.Tensor, mScr: cute.Tensor, mKVL: cute.Tensor, mO: cute.Tensor, mWO: cute.Tensor,
                 mWML: cute.Tensor, mRun: cute.Tensor, n_q: cutlass.Int32, n_cta: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane = tidx % 32
    gq = lane // 4                                         # mma group (row g / column n)
    tq = lane % 4                                          # thread in group
    par = lane % 2                                         # A-scale rows: even lanes row g, odd lanes row g + 8
    kv_len = mKVL[0]
    first = kv_len - n_q                                   # request position of query row 0
    n_mblk = (n_q + BQ - 1) // BQ
    n_units = 2 * n_mblk
    total = 2 * _blocks_prefix(first, n_q, n_mblk)         # W: (unit, page) steps of the call
    w_beg = cta * total // n_cta                           # this CTA's share [w_beg, w_end)
    w_end = (cta + 1) * total // n_cta
    nonempty = cutlass.min(w_end - w_beg, 1)
    u_beg = _find_unit(first, n_q, n_units, w_beg)
    u_last = _find_unit(first, n_q, n_units, cutlass.max(w_end - 1, w_beg))
    n_seg = (u_last - u_beg + 1) * nonempty

    smem = cutlass.utils.SmemAllocator()
    # Two operand stages (page p uses stage (its step in the share) % 2), each sK rows | V^T | K scales | V scales
    # exactly as Q3's unpack left them; filled by cp.async from the fill kernel's scratch.
    sSt = smem.allocate_tensor(cutlass.Int32, cute.make_layout((NSTAGE * STAGE_W,)), 128)
    # q's e4m3 A fragments, per thread (written and read only by the thread itself: no barrier): registers freed
    # for the accumulators.
    sQ = smem.allocate_tensor(cutlass.Int32, cute.make_layout((NWARPS, HPW, 4, 32, 4),
                                                              stride=(HPW * 512, 512, 128, 4, 1)), 16)
    atom_d = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), cutlass.Int32,
                                 num_bits_per_copy=128)

    # ldmatrix lane addresses. K: tile pair (n-tiles 2 jp, 2 jp + 1) x (32-dim k-step kk): lane l -> key
    # 16 jp + 8 (l // 16) + l % 8, byte 32 kk + 16 ((l // 8) % 2). V^T: n-tile j -> dim 8 j + l % 8, byte 16 (l // 8).
    lm = lane // 8
    lr = lane % 8
    st_addr = cutlass.Int32(sSt.iterator.toint())
    k_addr = st_addr + ST_K + (8 * (lm // 2) + lr) * KROW + 16 * (lm % 2)
    v_addr = st_addr + ST_V + 80 * lr + 16 * lm

    qsc = cute.make_rmem_tensor((HPW,), cutlass.Int32)
    acc_O = []
    row_max = []
    row_sum = []
    a_run = []
    for hh in cutlass.range_constexpr(HPW):
        acc_O.append(cute.make_rmem_tensor((64,), cutlass.Float32))   # [4 n-tile + c]: the group's sum (mma C)
        row_max.append(cute.make_rmem_tensor((2,), cutlass.Float32))  # integer running max M (or -inf)
        row_sum.append(cute.make_rmem_tensor((2,), cutlass.Float32))
        a_run.append(cute.make_rmem_tensor((2,), cutlass.Float32))    # alphas since the last fold (scratch O factor)
    run_ok = cute.make_rmem_tensor((1,), cutlass.Int32)              # 1 once the segment's scratch O holds a fold

    # Prologue: fetch the share's first page (unit u_beg, logical page w_beg - S(u_beg)) into stage 0.
    if n_seg > 0:
        p0 = w_beg - _unit_start(first, n_q, u_beg)
        _fetch_page(mScr, 2 * p0 + u_beg % 2, 0, tidx, sSt, atom_d)
        cute.arch.cp_async_commit_group()
        if w_end - w_beg > 1:
            _fetch_page(mScr, _chunk_after(first, n_q, u_beg, p0, _block_pages(first, n_q, u_beg // 2), 1), 1, tidx,
                        sSt, atom_d)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(1)                   # step 0's bytes have landed ...
        cute.arch.sync_threads()                           # ... for every thread
    for si in cutlass.range(0, n_seg, 1):                  # the share's segments, one per unit it touches
        u = u_beg + si
        mblk = u // 2
        kvh = u % 2
        m0 = mblk * BQ
        n_pages = _block_pages(first, n_q, mblk)
        s_u = 2 * _blocks_prefix(first, n_q, mblk) + kvh * n_pages
        p_beg = cutlass.max(w_beg - s_u, 0)
        p_end = cutlass.min(n_pages, w_end - s_u)
        diag = first + m0                                  # last key row 0 of the unit may see

        # q of the warp's two heads -> e4m3 A fragments with one UE8M0 scale per (row, 32 dims): r4(q 2^(134 - E))
        # with E the block's largest bf16 exponent field (byte kk of qsc). Rows past Q re-read row Q - 1 (never
        # stored).
        for hh in cutlass.range_constexpr(HPW):
            h = kvh * GROUP + warp * HPW + hh
            qs = [cutlass.Int32(0), cutlass.Int32(0)]
            for kk in cutlass.range_constexpr(4):
                qa = [None] * 4                                     # (a0, a1, a2, a3)
                for r in cutlass.range_constexpr(2):
                    row = cutlass.min(m0 + gq + 8 * r, n_q - 1)
                    xw = cute.make_rmem_tensor((4,), cutlass.Int32)
                    cute.autovec_copy(cute.local_tile(mQw[row, h, None], (2,), (8 * kk + tq,)),
                                      cute.local_tile(xw, (2,), (0,)))
                    cute.autovec_copy(cute.local_tile(mQw[row, h, None], (2,), (8 * kk + 4 + tq,)),
                                      cute.local_tile(xw, (2,), (1,)))
                    mm = cutlass.Int32(0)
                    for wv in cutlass.range_constexpr(4):
                        mm = cutlass.max(mm, cutlass.max(xw[wv] & 0x7FFF, (xw[wv] >> 16) & 0x7FFF))
                    mm = cutlass.max(mm, cute.arch.shuffle_sync_bfly(mm, offset=1))
                    mm = cutlass.max(mm, cute.arch.shuffle_sync_bfly(mm, offset=2))
                    ue = cutlass.max((mm >> 7) - 7, 0)
                    mult = _bits_f32((254 - ue) << 23)
                    fv = []
                    for wv in cutlass.range_constexpr(4):
                        fv.append(_bits_f32(xw[wv] << 16) * mult)
                        fv.append(_bits_f32(xw[wv] & _I32(0xFFFF0000)) * mult)
                    qa[r] = _f32x4_to_e4m3(fv[0], fv[1], fv[2], fv[3])
                    qa[2 + r] = _f32x4_to_e4m3(fv[4], fv[5], fv[6], fv[7])
                    qs[r] = qs[r] | (ue << (8 * kk))
                _sts128(cutlass.Int32(sQ.iterator.toint()) + 4 * (((warp * HPW + hh) * 4 + kk) * 128 + 4 * lane), qa)
            qsc[hh] = qs[0] ^ ((qs[0] ^ qs[1]) & (0 - par))
            acc_O[hh].fill(0.0)
            row_max[hh].fill(NEG_INF)
            row_sum[hh].fill(0.0)
            a_run[hh].fill(1.0)
        run_ok[0] = 0

        # Pages left of the diagonal (p PAGE + PAGE - 1 <= diag) need no mask: a mask-free pass, then a masked pass
        # over the (at most 2) pages that cross some row's last visible key.
        p_mask = cutlass.max(cutlass.min((diag + 1) // PAGE, p_end), p_beg)
        for masked in cutlass.range_constexpr(2):
            for p in cutlass.range(p_beg * (1 - masked) + p_mask * masked, p_mask * (1 - masked) + p_end * masked, 1):
                # @clk 0
                i_st = s_u + p - w_beg                         # the page's step in the share
                stg = i_st % NSTAGE                            # its operand stage
                so = stg * STAGE
                # @clk 1

                for hh in cutlass.range_constexpr(HPW):
                    # Per 32-key block b (n-tiles 4b .. 4b + 3): S = q K^T over 4 k-steps of 32 dims, the block's
                    # integer max m = floor(max t) per row, and its weights' e4m3 bytes r4(2^(t - m + 7)) in
                    # (0, 256] -- they need only the block's own m, so a block's 16 accumulators die before the next
                    # block's are born. The running M (and with it the blocks' UE8M0 scales 2^(m - 7 - M) and alpha)
                    # follows both blocks.
                    pa = []                                # pa[4 b + (a0, a1, a2, a3)]: w A fragment of k-step b
                    mb = [[None, None], [None, None]]          # [r][b]
                    for b in cutlass.range_constexpr(2):
                        acc_S = cute.make_rmem_tensor((16,), cutlass.Float32)   # [4 jl + c], n-tile 4 b + jl
                        acc_S.fill(0.0)
                        for kk in cutlass.range_constexpr(4):
                            qf = cute.make_rmem_tensor((4,), cutlass.Int32)
                            cute.autovec_copy(sQ[warp, hh, kk, lane, None], qf)
                            # column gq of n-tile 4 b + jl (key 32 b + 8 jl + gq): byte jl
                            ksw = sSt[stg * STAGE_W + ST_KS // 4 + 8 * gq + 2 * kk + b]
                            for jp2 in cutlass.range_constexpr(2):
                                kb = _ldsm_x4(k_addr + so + (16 * (2 * b + jp2) * KROW + 32 * kk))
                                for jj in cutlass.range_constexpr(2):
                                    jl = 2 * jp2 + jj
                                    d4 = _mma([qf[x] for x in range(4)], [kb[2 * jj], kb[2 * jj + 1]],
                                              [acc_S[4 * jl + x] for x in range(4)], qsc[hh], kk, ksw, jl)
                                    for x in cutlass.range_constexpr(4):
                                        acc_S[4 * jl + x] = d4[x]
                        # @clk 2 + 7 * hh + 2 * b
                        if masked == 1:                        # the page crosses some row's last visible key
                            # key 32 b + 8 jl + 2 tq + c is past row gq + 8 r's last key: 8 jl + c > lim_r
                            lim = [diag + gq + 8 * r - p * PAGE - 2 * tq - 32 * b for r in range(2)]
                            for il in cutlass.range_constexpr(16):
                                if 8 * (il // 4) + (il % 2) > lim[(il % 4) // 2]:
                                    acc_S[il] = NEG_INF
                        bias = [None, None]
                        for r in cutlass.range_constexpr(2):
                            mx = acc_S[2 * r]
                            for il in cutlass.range_constexpr(16):
                                if (il % 4) // 2 == r and il != 2 * r:
                                    mx = cute.arch.fmax(mx, acc_S[il])
                            mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))
                            mx = cute.arch.fmax(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))
                            mb[r][b] = _floor_alu(mx * SCALE_LOG2)
                            bias[r] = 7.0 - cute.arch.fmax(mb[r][b], NEG_BIG)   # finite: masked t = -inf -> w = 0
                        for il in cutlass.range_constexpr(16):
                            acc_S[il] = cute.arch.exp2(acc_S[il] * SCALE_LOG2 + bias[(il % 4) // 2])
                        # The S accumulator fragment of n-tiles 4b .. 4b + 3 is the A fragment of k-step b (permuted
                        # keys).
                        for hb in cutlass.range_constexpr(2):
                            for r in cutlass.range_constexpr(2):
                                j0 = 2 * hb
                                pa.append(_f32x4_to_e4m3(acc_S[4 * j0 + 2 * r], acc_S[4 * j0 + 2 * r + 1],
                                                         acc_S[4 * j0 + 4 + 2 * r], acc_S[4 * j0 + 5 + 2 * r]))
                        # @clk 3 + 7 * hh + 2 * b
                    alpha = [None, None]
                    scb = [None, None]
                    moved = cutlass.Int32(0)
                    for r in cutlass.range_constexpr(2):
                        m_old = row_max[hh][r]
                        m_new = cute.arch.fmax(m_old, cute.arch.fmax(mb[r][0], mb[r][1]))
                        m_use = cute.arch.fmax(m_new, NEG_BIG)
                        alpha[r] = _exp2_int(m_old - m_use)                       # m_old = -inf -> 0
                        row_max[hh][r] = m_new
                        # the row held weights (finite M) and its M rose: its group sum needs alpha
                        moved = moved | (cutlass.Int32(m_new > m_old) & cutlass.Int32(m_old > NEG_BIG))
                        # UE8M0 bytes e_b = clamp(m_b - M + 120, 0, 254) (m_b <= M: at most 120): bytes 0 | 1
                        sw = [_scale_word(mb[r][b] - m_use) for b in range(2)]
                        scb[r] = _prmt(sw[0], sw[1], 0x2140)
                    psc = scb[0] ^ ((scb[0] ^ scb[1]) & (0 - par))
                    # @clk 6 + 7 * hh
                    # Denominator: the same weights times an n8 tile of ones.
                    dl = [cutlass.Float32(0.0)] * 4
                    for b in cutlass.range_constexpr(2):
                        dl = _mma(pa[4 * b:4 * b + 4], [ONES, ONES], dl, psc, b, SCALE_ONE, 0)
                    for r in cutlass.range_constexpr(2):
                        row_sum[hh][r] = row_sum[hh][r] * alpha[r] + dl[2 * r]
                        a_run[hh][r] = a_run[hh][r] * alpha[r]
                    # The group sum follows M: times alpha (exact power of two) when some row of the warp moved.
                    # ptxas predicates this (64 FMUL+MOV); a 0/1-trip loop branches but spills (stack 136 B, slower).
                    if cute.arch.make_warp_uniform(_vote_any(moved)) != 0:
                        for i in cutlass.range_constexpr(64):
                            acc_O[hh][i] = acc_O[hh][i] * alpha[(i % 4) // 2]
                    vsc = cute.make_rmem_tensor((4,), cutlass.Int32)
                    cute.autovec_copy(cute.local_tile(sSt, (4,), ((stg * STAGE_W + ST_VS // 4) // 4,)), vsc)
                    # group sum += w V, straight into the mma C operand (16 n-tiles x 2 k-steps).
                    for j in cutlass.range_constexpr(16):
                        if hh == 0 and j == 8:
                            cute.arch.cp_async_wait_group(0)   # step i + 1's operand bytes have landed ...
                            cute.arch.sync_threads()           # ... for every thread; every warp is past step i - 1
                        c = j // 2
                        vb = _ldsm_x4(v_addr + so + (1344 * (j // 2) + 640 * (j % 2)))
                        dv = [acc_O[hh][4 * j + x] for x in range(4)]
                        for b in cutlass.range_constexpr(2):
                            dv = _mma(pa[4 * b:4 * b + 4], [vb[2 * b], vb[2 * b + 1]], dv, psc, b,
                                      vsc[c // 2], 2 * (c % 2) + b)
                        for x in cutlass.range_constexpr(4):
                            acc_O[hh][4 * j + x] = dv[x]
                    # @clk 7 + 7 * hh
                    if hh == 0:
                        # Read-ahead of step i + 2 (into the stage step i - 1 used), issued between the two heads.
                        if i_st + 2 < w_end - w_beg:
                            _fetch_page(mScr, _chunk_after(first, n_q, u, p, n_pages, 2), (i_st + 2) % NSTAGE, tidx,
                                        sSt, atom_d)
                        cute.arch.cp_async_commit_group()
                        # @clk 8
                # Every FOLD pages of the segment (not on its last page): running O = O a_run + group sum, in FP32,
                # in the scratch; the group restarts from zero.
                if (p - p_beg) % FOLD == FOLD - 1:
                    if p + 1 < p_end:
                        _fold(acc_O, a_run, run_ok, mRun, cta, warp, lane)
                        for hh in cutlass.range_constexpr(HPW):
                            acc_O[hh].fill(0.0)
                            a_run[hh].fill(1.0)
                        run_ok[0] = 1
                # @clk 15

        if run_ok[0] != 0:                                 # O = scratch O a_run + the last group's sum
            _fold(acc_O, a_run, run_ok, mRun, cta, warp, lane, store=False)
        if p_end - p_beg == n_pages:                       # the whole unit: out = O / sum -> bf16
            for hh in cutlass.range_constexpr(HPW):
                h = kvh * GROUP + warp * HPW + hh
                for r in cutlass.range_constexpr(2):
                    inv = 1.0 / row_sum[hh][r]
                    for i in cutlass.range_constexpr(64):
                        if (i % 4) // 2 == r:
                            acc_O[hh][i] = acc_O[hh][i] * inv
                rO = cute.make_rmem_tensor((64,), cutlass.BFloat16)
                rO.store(acc_O[hh].load().to(cutlass.BFloat16))
                for i in cutlass.range_constexpr(64):
                    row = m0 + gq + 8 * ((i % 4) // 2)
                    if row < n_q:
                        mO[row, h, 8 * (i // 4) + 2 * tq + (i % 2)] = rO[i]
        else:                                              # a piece: partial state -> workspace slot (cta, slot)
            slot = cutlass.min(si, 1)
            for hh in cutlass.range_constexpr(HPW):
                hl = warp * HPW + hh
                for i in cutlass.range_constexpr(64):
                    mWO[cta, slot, hl, gq + 8 * ((i % 4) // 2), 8 * (i // 4) + 2 * tq + (i % 2)] = acc_O[hh][i]
                if tq == 0:
                    for r in cutlass.range_constexpr(2):
                        mWML[cta, slot, hl, gq + 8 * r, 0] = row_max[hh][r]
                        mWML[cta, slot, hl, gq + 8 * r, 1] = row_sum[hh][r]


@cute.kernel
def _merge_kernel(mWO: cute.Tensor, mWML: cute.Tensor, mKVL: cute.Tensor, mO: cute.Tensor,
                  n_q: cutlass.Int32, n_cta: cutlass.Int32):
    """CTA (u, y): query vectors (head 16 kvh + y // 2, rows 8 (y % 2) + warp) of unit u; lane = 4 output columns.
    The pieces' maxima are integers in the log2 domain: the rescale factors are exact powers of two."""
    tidx, _, _ = cute.arch.thread_idx()
    u, y, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    kv_len = mKVL[0]
    first = kv_len - n_q
    n_mblk = (n_q + BQ - 1) // BQ
    total = 2 * _blocks_prefix(first, n_q, n_mblk)
    mblk = u // 2
    kvh = u % 2
    n_pages = _block_pages(first, n_q, mblk)
    s_u = 2 * _blocks_prefix(first, n_q, mblk) + kvh * n_pages
    c_a = ((s_u + 1) * n_cta - 1) // total                 # CTA holding the unit's first step
    c_b = ((s_u + n_pages) * n_cta - 1) // total           # CTA holding its last step
    hl = y // 2
    row = (y % 2) * 8 + warp
    grow = mblk * BQ + row
    if c_a < c_b:                                          # the unit was cut
        if grow < n_q:
            m_run = cutlass.Float32(NEG_INF)
            l_run = cutlass.Float32(0.0)
            acc = cute.make_rmem_tensor((4,), cutlass.Float32)
            acc.fill(0.0)
            for c in cutlass.range(c_a, c_b + 1, 1):       # fixed order: increasing CTA index
                ws = c * total // n_cta
                we = (c + 1) * total // n_cta
                if ws < we:                                # CTA c holds a piece (shares can be empty when W < G)
                    slot = 1 - cutlass.min(cutlass.max(ws - s_u + 1, 0), 1)   # 0 if its share starts in unit u
                    m_i = mWML[c, slot, hl, row, 0]
                    l_i = mWML[c, slot, hl, row, 1]
                    o_i = cute.make_rmem_tensor((4,), cutlass.Float32)
                    cute.autovec_copy(cute.local_tile(mWO[c, slot, hl, row, None], (4,), (lane,)), o_i)
                    m_new = cute.arch.fmax(m_run, m_i)
                    m_use = cute.arch.fmax(m_new, NEG_BIG)
                    a = cute.arch.exp2(m_run - m_use)
                    b = cute.arch.exp2(m_i - m_use)
                    l_run = l_run * a + l_i * b
                    for k in cutlass.range_constexpr(4):
                        acc[k] = acc[k] * a + o_i[k] * b
                    m_run = m_new
            inv = 1.0 / l_run
            for k in cutlass.range_constexpr(4):
                acc[k] = acc[k] * inv
            ob = cute.make_rmem_tensor((4,), cutlass.BFloat16)
            ob.store(acc.load().to(cutlass.BFloat16))
            cute.autovec_copy(ob, cute.local_tile(mO[grow, kvh * GROUP + hl, None], (4,), (lane,)))


def _ws_layouts(n_cta):
    wo = cute.make_layout((n_cta, 2, GROUP, BQ, D), stride=(2 * GROUP * BQ * D, GROUP * BQ * D, BQ * D, D, 1))
    wml = cute.make_layout((n_cta, 2, GROUP, BQ, 2), stride=(2 * GROUP * BQ * 2, GROUP * BQ * 2, BQ * 2, 2, 1))
    return wo, wml


def _run_layout(n_cta):
    """Running-O scratch: per (CTA, warp, 16-byte vector j of the thread's 128 floats, lane) 4 floats."""
    n_vec = HPW * 16
    return cute.make_layout((n_cta, NWARPS, n_vec, 32, 4), stride=(NWARPS * n_vec * 128, n_vec * 128, 128, 4, 1))


def _scr_layout(n_bt):
    """Operand scratch: chunk 2 p + kvh of CH_W words per (logical page p, KV head kvh)."""
    return cute.make_layout((2 * n_bt, CH_W), stride=(CH_W, 1))


@cute.jit
def _fill_launch(kd_ptr: cute.Pointer, ks_ptr: cute.Pointer, vd_ptr: cute.Pointer, vs_ptr: cute.Pointer,
                 bt_ptr: cute.Pointer, kvl_ptr: cute.Pointer, scr_ptr: cute.Pointer, n_pool: cutlass.Int32,
                 n_bt: cutlass.Int32, stream: cuda.CUstream):
    # The four KV parts are views of the one page buffer (base + part offset) with the buffer's page stride of 4608
    # words.
    data_layout = cute.make_layout((n_pool, PAGE, HKV, WORDS), stride=(PAGE_WORDS, HKV * WORDS, WORDS, 1))
    scale_layout = cute.make_layout((n_pool, PAGE, HKV, SWORDS), stride=(PAGE_WORDS, HKV * SWORDS, SWORDS, 1))
    mKd = cute.make_tensor(kd_ptr, data_layout)
    mKs = cute.make_tensor(ks_ptr, scale_layout)
    mVd = cute.make_tensor(vd_ptr, data_layout)
    mVs = cute.make_tensor(vs_ptr, scale_layout)
    mBT = cute.make_tensor(bt_ptr, cute.make_layout((n_bt,)))
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    mScr = cute.make_tensor(scr_ptr, _scr_layout(n_bt))
    _fill_kernel(mKd, mKs, mVd, mVs, mBT, mKVL, mScr).launch(
        grid=[n_bt, HKV, 1], block=[NTHREADS, 1, 1], smem=FILL_SMEM, stream=stream)


@cute.jit
def _attn_launch(q_ptr: cute.Pointer, scr_ptr: cute.Pointer, kvl_ptr: cute.Pointer, o_ptr: cute.Pointer,
                 wo_ptr: cute.Pointer, wml_ptr: cute.Pointer, run_ptr: cute.Pointer, n_q: cutlass.Int32,
                 n_bt: cutlass.Int32, n_cta: cutlass.Int32, stream: cuda.CUstream):
    # q as int32 words (bf16 pairs).
    mQw = cute.make_tensor(q_ptr, cute.make_layout((n_q, HQ, D // 2), stride=(HQ * D // 2, D // 2, 1)))
    wo_layout, wml_layout = _ws_layouts(n_cta)
    mO = cute.make_tensor(o_ptr, cute.make_layout((n_q, HQ, D), stride=(HQ * D, D, 1)))
    mScr = cute.make_tensor(scr_ptr, _scr_layout(n_bt))
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    mWO = cute.make_tensor(wo_ptr, wo_layout)
    mWML = cute.make_tensor(wml_ptr, wml_layout)
    mRun = cute.make_tensor(run_ptr, _run_layout(n_cta))
    _attn_kernel(mQw, mScr, mKVL, mO, mWO, mWML, mRun, n_q, n_cta).launch(
        grid=[n_cta, 1, 1], block=[NTHREADS, 1, 1], smem=SMEM_BYTES, stream=stream)


@cute.jit
def _merge_launch(wo_ptr: cute.Pointer, wml_ptr: cute.Pointer, kvl_ptr: cute.Pointer, o_ptr: cute.Pointer,
                  n_q: cutlass.Int32, n_cta: cutlass.Int32, stream: cuda.CUstream):
    wo_layout, wml_layout = _ws_layouts(n_cta)
    mWO = cute.make_tensor(wo_ptr, wo_layout)
    mWML = cute.make_tensor(wml_ptr, wml_layout)
    mKVL = cute.make_tensor(kvl_ptr, cute.make_layout((1,)))
    mO = cute.make_tensor(o_ptr, cute.make_layout((n_q, HQ, D), stride=(HQ * D, D, 1)))
    _merge_kernel(mWO, mWML, mKVL, mO, n_q, n_cta).launch(
        grid=[2 * ((n_q + BQ - 1) // BQ), MERGE_Y, 1], block=[NTHREADS, 1, 1], stream=stream)


_G = cute.AddressSpace.gmem


def _gptr(t, dtype, align):
    return make_ptr(dtype, t.data_ptr(), _G, assumed_align=align)


_COMPILED = {}
_SM_COUNT = {}


def _sm_count(dev):
    if dev not in _SM_COUNT:
        _SM_COUNT[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _SM_COUNT[dev]


def _compiled(dev):
    """One compilation of each kernel for every Q, kv_len, pool size and block-table length (all dynamic)."""
    if dev not in _COMPILED:
        d = lambda t, a: make_ptr(t, 1 << 20, _G, assumed_align=a)
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        n_cta = _sm_count(dev)
        fill = cute.compile(_fill_launch, d(cutlass.Int32, 16), d(cutlass.Int32, 16), d(cutlass.Int32, 16),
                            d(cutlass.Int32, 16), d(cutlass.Int32, 4), d(cutlass.Int32, 4), d(cutlass.Int32, 16),
                            1, 1, stream)
        attn = cute.compile(_attn_launch, d(cutlass.Int32, 16), d(cutlass.Int32, 16), d(cutlass.Int32, 4),
                            d(cutlass.BFloat16, 16), d(cutlass.Float32, 16), d(cutlass.Float32, 16),
                            d(cutlass.Float32, 16), 2048, 1, n_cta, stream)
        merge = cute.compile(_merge_launch, d(cutlass.Float32, 16), d(cutlass.Float32, 16), d(cutlass.Int32, 4),
                             d(cutlass.BFloat16, 16), 2048, n_cta, stream)
        _COMPILED[dev] = (fill, attn, merge)
    return _COMPILED[dev]


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            _sm_count(dev)                             # grid = SM count, a property of the card
            _compiled(dev)                             # compile once, outside any timed call

    def forward(self, q, kv_pages, block_table, kv_len):
        dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
        fill, attn, merge = _compiled(dev)
        n_cta = _sm_count(dev)
        n_q = q.shape[0]
        # The server's page buffer, read in place: only its shape, strides and address are inspected here.
        assert kv_pages.dtype == torch.uint8 and kv_pages.dim() == 2 and kv_pages.shape[1] == PAGE_BYTES
        assert kv_pages.stride() == (PAGE_BYTES, 1) and kv_pages.data_ptr() % 16 == 0
        assert q.dtype == torch.bfloat16 and q.is_contiguous() and q.data_ptr() % 16 == 0
        out = torch.empty((n_q, HQ, D), dtype=torch.bfloat16, device=q.device)
        # Partial states of cut units: 2 slots per CTA (its first and its last segment), FP32.
        ws_o = torch.empty((n_cta, 2, GROUP, BQ, D), dtype=torch.float32, device=q.device)
        ws_ml = torch.empty((n_cta, 2, GROUP, BQ, 2), dtype=torch.float32, device=q.device)
        # Running O of every thread between folds (written before read within the call), FP32.
        ws_run = torch.empty((n_cta, NWARPS, HPW * 16, 32, 4), dtype=torch.float32, device=q.device)
        # The request's unpacked operands, one chunk per (logical page, KV head), all rewritten by the fill kernel
        # every call (sized from P = block_table length, a shape).
        n_bt = block_table.shape[0]
        ws_scr = torch.empty((2 * n_bt, CH), dtype=torch.uint8, device=q.device)
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        kvl = _gptr(kv_len, cutlass.Int32, 4)
        o = _gptr(out, cutlass.BFloat16, 16)
        wo = _gptr(ws_o, cutlass.Float32, 16)
        wml = _gptr(ws_ml, cutlass.Float32, 16)
        base = kv_pages.data_ptr()
        part = lambda off: make_ptr(cutlass.Int32, base + off, _G, assumed_align=16)   # a view, no copy
        scr = _gptr(ws_scr, cutlass.Int32, 16)
        fill(part(KD_OFF), part(KS_OFF), part(VD_OFF), part(VS_OFF), _gptr(block_table, cutlass.Int32, 4), kvl, scr,
             kv_pages.shape[0], n_bt, stream)
        attn(_gptr(q, cutlass.Int32, 16), scr, kvl, o, wo, wml, _gptr(ws_run, cutlass.Float32, 16), n_q, n_bt, n_cta,
             stream)
        merge(wo, wml, kvl, o, n_q, n_cta, stream)
        return out
