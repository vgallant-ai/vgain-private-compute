"""Muse Glimmer 1.5 full-attention DECODE over an NVFP4 paged KV cache: CuTe DSL implementation (step A12).

A12 = A9 + ONE lever: the stage hand-over between the unpack and the multiply becomes a per-T choice made when the
kernel is built (SYNC_HI2, a static configuration of T like the unpack plan). False keeps A9's scheme: one CTA bar.sync
per page (stage s ^ 1 complete, every read of stage s done). True is step A11's trial "hi2": per-stage FULL / EMPTY
mbarriers (every thread arrives once per page on each), polled with mbarrier.test_wait; an unpacker writes a stage after
the EMPTY phase of the page it held before, the multiply reads it after its FULL phase; the high warps (4..7) wait for
EMPTY of page p - 1 before their slot-0 multiply; one CTA barrier per unit after its pages. No value changes: the output
is bitwise A9's. The scheme and the unpack plan per T are picked by ABBA timing against A9 (table at SYNC_HI2): hi2 at
every T but 4, with the plan re-picked at T = 3, 11..16 (UNPACK_PLAN).

A9 = A8 + ONE lever: the per-page chain between the S and the PV multiply (_piece_mma, flags OPT_*). The row max is a
pairwise tree; a page whose keys are all visible to the piece skips the key mask (warp-uniform branch); alpha and the
weights use ex2.approx.ftz (no range fixup: 2 instructions fewer an exponential, and the freed registers keep the
running max of both slots out of the stack); the O rescale is skipped when, warp-uniformly (vote.all), no row max
changed (alpha = exp2(0) = 1 exactly). Same operations in the same order otherwise: the output is bitwise equal to
A8's on every case tested (a weight below 2^-126 would be flushed to 0 instead of kept subnormal). The plans per T,
the fetch, the unpack, the split and the merge are A8's.

A8 = A7 + ONE lever: the raw-page fetch. A7 fetched page p + 2 with a per-lane cp.async stream (two 16-B cp.async.cg
+ one 4-B cp.async.ca per lane and job: 3 x 256 LDGSTS a page, issued by the lanes that unpack) and every thread read
the block-table entry (an LDG whose result was spilled at once, so each warp waited for it every page); measured:
0.47-0.63k cycles of issue a page. A8 fetches each (page, KV head) region with TWO bulk tensor copies (TMA,
cp.async.bulk.tensor.4d, destination .shared::cta, completion on an mbarrier with expect_tx 10,240 B), issued by ONE
thread (lane 0 of warp 4 for the HIGH2 plan, whose low warps multiply more, else warp 0): data box [2 parts (K, V),
64 tokens, the head's 64 B] and scale box [2 parts, 64 tokens, 16 B (both heads' 8 B: the TMA's 16-byte minimum)];
every byte read lies inside the page the block table names. Only that thread reads block-table entries: page p + 3's
entry goes by one 4-B cp.async (no L2 hint) into a 2-slot shared ring and is read one page later. Raw buffer (10,240
B, two of them): data [part][token][64 B], then scales [part][token][16 B]; the unpackers wait on the buffer's mbarrier
(parity from the CTA's fetch count nb + p, no state between units) instead of cp.async.wait_group and read the same
bytes as A7 from the new offsets: the unpack arithmetic, the bf16 stages, the multiply placement, the plans and
everything else are A7's, the output is bitwise equal. Same read-ahead depth (page p + 2 issued at the top of page p).

A7 = A6 + ONE lever: a cheaper unpack. The 4-bit keys and values become bf16 with two prmt table lookups per 4 values,
two prmt per bf16 pair and one fma.rn.bf16x2 per pair (the P6 prefill unpack, _unpack_store), instead of A2's
nibble -> fp32 table load -> FMUL -> F2FP path: 352 -> 220 thread instructions per job (5.5 -> 3.4 per value), the
same bf16 values (an exact zero is now +0 where A2 gave -0; the output is bitwise equal to A6's). The e2m1 / E4M3
shared-memory tables are gone. The plan per T is re-picked among A6's plans (UNPACK_PLAN: T 7 -> LOW2, 15 and
16 -> HIGH2). Everything else is A6's.

A6 = A5 + ONE lever: the unpack of page p + 1 is given to the warps of each sub-partition by their multiply work.
A sub-partition k4 (warps k4 and k4 + 4) unpacks two jobs per page, its K rows 16 k4.. (job 0) and V rows (job 1),
16 rows x 2 halves = 32 lanes each, A2's arithmetic unchanged. The plan of a T (UNPACK_PLAN, a function of the shape)
says which warp does which job and where: before its multiply, between its slot-0 and slot-1 multiply, or after it.
T 1, 2, 9, 10: the low warp (less multiply) does both; T 4, 5, 6, 12, 13, 14: the high warp does both (between its
slots); T 3, 7, 11: one each, reversed interleave (high before, low after); T 8, 15, 16: A5's interleave. The lane that
converts a job also cp.asyncs its bytes (raw index 32 job + lane), so the raw buffers stay lane-private. The plan is
a trace-time constant: the split kernel is compiled once per distinct plan (4) and contains only the job copies that
plan uses (a warp's own job keeps A5's thread mapping, a one-job-per-warp site is one copy, as in A5).

A5 = A4 + ONE lever: the page's multiply work is spread evenly over the SM's four sub-partitions (warp schedulers;
warps w and w + 4 share sub-partition w % 4) at every T except 7 and 15. A4 put token j's whole tile on warp j % 8,
slot j // 8, so at T = 6 sub-partitions 0, 1 carried two tiles and 2, 3 one. A5 keeps whole tiles for the first
4 * (T // 4) tokens (A4's places) and cuts the remaining T % 4 tokens by keys into halves (32 keys) or quarters (16
keys) on slot 1, one piece per sub-partition (placement table in the kernel). Each piece runs A4's online softmax on
its own keys of every page; at the end of the unit the piece with key offset 0 folds in the other pieces of its token
(through the bf16 stages, fixed order: bitwise deterministic) and finishes or writes the workspace exactly as A4.
T = 7 and 15 keep A4's placement: there the even cut puts a quarter behind a whole tile on warps 0..3 (measured
slower: the piece's softmax chain serialises after the tile), and avoiding that needs a piece in slot 0 too, a fifth
multiply copy that does not fit the 255-register budget (measured: 128-192 B stack, every T slower).
Everything else (in-place page reads, the share rule, the two-stage cp.async page loop, the unpack, the workspace and
the merge kernel) is A4's.

A4 = A3 with the contract correction only (no lever): the kernels read the server's own page buffer kv_pages
[NP, 18432] uint8 IN PLACE. One base pointer; the four parts of a page are four fixed offsets into it (K data 0,
K scales 8192, V data 9216, V scales 17408 bytes, all 16-byte aligned), and every part has the page stride 18,432 B
(4,608 int32 words) instead of A3's dense 8,192 / 1,024 B. Inside a part the layout is A3's ([64 tokens, 2 KV heads,
64 or 8 bytes]), so the cp.async fetches, their order and everything below are A3's, unchanged. Nothing of kv_pages is
copied, repacked or made contiguous.

A3 = A2 + ONE lever: the page loop is software-pipelined, so page p + 1 is fetched and unpacked while page p is being
multiplied (A2 ran fetch -> unpack -> barrier -> smem -> barrier -> multiply serially for every page).

Schedule of one unit segment, pages [p0, p1) (the CTA's part of the unit; nothing outside it is ever read):
  prologue   the issuer TMAs page p0 (raw buffer (nb + p0) & 1) and, if p0 + 1 < p1, page p0 + 1; if p0 + 2 < p1 it
             cp.asyncs the block-table entry of p0 + 2 into the ring; all wait for p0's mbarrier, unpack -> stage 0;
             barrier
  page p     (stage s = (p - p0) & 1 holds page p in bf16; raw buffer (nb + p + 1) & 1 holds / receives page p + 1)
    issue    issuer only, if p + 2 < p1: wait for the ring entry of p + 2, fence.proxy.async, expect_tx, two TMAs of
             page p + 2 into raw buffer (nb + p) & 1 (freed by the barrier that ended page p - 1); if p + 3 < p1:
             cp.async the block-table entry of p + 3 into the ring
    multiply slot 0, then slot 1 (A2's S = q K^T, mask, online softmax, O += P V of the warp's pieces, stage s);
             the jobs of the warp's plan (wait on page p + 1's mbarrier, unpack exactly as A7 -> stage s ^ 1) run
             before slot 0, between the slots or after slot 1 (A6)
    barrier  ONE per page: stage s ^ 1 is complete, every read of stage s and of page p + 1's raw buffer is done
On each SM sub-partition (warps w and w + 4) one warp unpacks while the other uses the tensor pipe. Shared memory:
two bf16 stages 69,632 B + two raw buffers 20,480 B + 2 mbarriers + 2-entry ring + page prefix ~1.1 KB = ~91 KB, one
CTA per SM (as A2). DIAG_SKIP (empty in production) only builds diagnostic ablations.

Unchanged from A2: work unit u = (request b, KV head g), units ordered g-major, all T token tiles, 8 warps, warp w holds
the tiles of block tokens w and w + 8. Split kernel, grid = NC = the device's SM count: CTA c owns the (unit, page)
steps [floor(c W / NC), floor((c + 1) W / NC)), W = 2 sum_b ceil(seq_lens[b] / 64), computed ON THE DEVICE from
seq_lens (graph replay safe, no host read). A unit wholly inside the share is finished in place (O / sum -> bf16); a
cut unit writes its partial state (unnormalised O fp32, row max m, row sum l) to workspace slot (c, 0) if it started
before the share, else (c, 1). Merge kernel, grid (B * T, 2): combines the pieces of a cut unit in increasing c (fixed
order, two passes), an empty piece weighs exactly 0. No atomics: bitwise deterministic. Keys at or beyond seq_lens[b]
get scale 0 (their garbage never reaches P V) and are masked to -inf in S.
B, T, NP, MAXP and NC are runtime values (merge: one compilation; split: one per distinct unpack plan, A6). torch only
allocates the output / workspace.
"""
import math

import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir
from cutlass import AddressSpace
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T as _IR_T, dsl_user_op

try:  # cutlass.memory is the current home of the shared-memory allocator
    from cutlass.memory import SmemAllocator
except ImportError:  # pragma: no cover - older layout
    from cutlass.utils import SmemAllocator

HQ, HKV, D, PAGE = 32, 2, 128, 64
G = HQ // HKV                 # 16 query heads per KV head = the MMA M tile
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS  # 256: threads 0..127 unpack K, 128..255 unpack V (2 threads per token row)
SLOTS = 2                     # tiles per warp
MAX_T = NUM_WARPS * SLOTS     # 16
MAX_B = NUM_THREADS           # the on-device page prefix holds one request per thread
DPAD = D + 8                  # smem row pitch (elements) of the K / V tiles: 272 B, conflict-free ldmatrix
SCALE_LOG2 = (1.0 / math.sqrt(D)) * 1.4426950408889634   # softmax in base 2: exp(x / sqrt(D)) = 2^(x * this)
NEG_INF = float("-inf")
NOV = G * D // 32             # O values per lane of one tile (16 x 128 fp32 over 32 lanes)
SCR_W = NOV + 4               # piece-merge record per warp and lane: 64 O values, m (2 rows), l (2 rows)
MERGE_VEC = 8                 # merge kernel: each thread owns 8 consecutive dims of one query-head row
STAGES = 2                    # bf16 K / V stages of the page pipeline
RAW_BUFS = 2                  # raw (TMA) staging buffers: the raw bytes are fetched two pages ahead
RAW_BYTES = 10240             # one raw buffer: data [2 parts][64 tokens][64 B] = 8192, scales [2][64][16 B] = 2048
RAW_WORDS = RAW_BYTES // 4
RAW_SCALE = 8192              # byte offset of the scales in a raw buffer
# The server's page buffer kv_pages [NP, PAGE_BYTES] uint8: one row = one page = four dense parts back to back.
PAGE_BYTES = 18432
PAGE_WORDS = PAGE_BYTES // 4  # page stride of every part, in int32 words
OFF_K_DATA, OFF_K_SCALE, OFF_V_DATA, OFF_V_SCALE = 0, 8192, 9216, 17408   # part offsets in bytes (16-B aligned)
# Diagnostic builds only (never set in production; tools/mg_probe.py sets them before compiling):
PHASE_CLOCKS = False          # per-warp clock totals of the unit segments -> workspace rows NC*2*T.. (see _prepare)
DBG_SLOTS = 16                # per warp: pages, page-loop cycles, prologue cycles, segments, jobs before, multiply,
                              # jobs after, barrier, fetch issue, wait for page p + 1's bytes, (spare)
DBG_ROWS = NUM_WARPS * DBG_SLOTS // (2 * 16)   # workspace rows (16 x 2 fp32) per CTA of the clock dump
DIAG_SKIP = ()                # ablation: any of "multiply", "unpack", "fetch" is left out of the page loop, "wait": the
                              # unpack does not wait for the TMA bytes (timing only)
_phase_clock = cute.arch.clock   # diagnostic hook; the harness substitutes a clock read the compiler cannot move
# A9: the low warp's chain between the S and the PV HMMAs (each exact w.r.t. A8 except OPT_FTZ below subnormal weights;
# False restores A8's code for that part):
OPT_MASKFAST = True           # no key mask on a page whose keys are all visible to the piece (warp-uniform branch)
OPT_FTZ = True                # ex2.approx.ftz for alpha and the weights: no range fixup (differs only when 2^x < 2^-126)
OPT_RSKIP = True              # skip the O rescale when no row max of the warp changed (alpha == exp2(0) == 1)
OPT_TREE = True               # row max as a pairwise tree (depth 4) instead of a serial chain
# A13: the quad row max in one shuffle round (xor 1, 2, 3 of the thread's max, then a depth-2 max) instead of two
# dependent rounds (xor 1, then xor 2): one SHFL latency less on every piece's chain; max is exact and order-free, so
# every value is A12's (bitwise). False restores A12's code.
OPT_SHFL1 = True
CHAIN_ABS = False             # with CHAIN_CLOCKS: slots 10..14 hold offsets from the page start instead of segments
CHAIN_CLOCKS = False          # with PHASE_CLOCKS: per-page clock segments of each piece chain -> DBG slots 10..14 (slot 15 = page start; see _piece_mma)
# Chain ablations (timing only, wrong results), also via DIAG_SKIP: "mask" (no key mask), "rescale" (no O *= alpha),
# "ex2" (no MUFU for the 32 weights: FFMA only), "shfl" (no quad shuffles of the row max), "ftz" (ex2.approx.ftz).


def _s32(x):
    """A 32-bit pattern as a signed Python int (an Int32 constant)."""
    return x - (1 << 32) if x >= (1 << 31) else x


# A7 unpack constants (P6): prmt byte tables and bf16x2 words.
TP_LO, TP_HI = 0x06040200, 0x18100C08    # code c (0..7) -> 2 x, x = 2 |v| = 0 1 2 3 4 6 8 12; c >= 8 -> 0 (sign mode)
TN_LO, TN_HI = 0x3D3E3F40, 0x34383A3C    # code & 7 -> 64 - x
C43 = 0x43434343                         # bf16 high byte 0x43: 0x43LL = 128 + LL
SC_SEL = 0x8080                          # (scale byte, its sign replicated) twice
SC_MASK = _s32(0x87F087F0)               # sign + the E4M3 exponent / mantissa fields of each bf16 half
BF2_2P119 = 0x7B007B00                   # (2^119, 2^119)
BF2_M96P120 = _s32(0xFEC0FEC0)           # (-1.5 * 2^126, ...) = -96 * 2^120
BF2_NEG0 = _s32(0x80008000)              # (-0, -0)


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """PTX prmt.b32: byte k of the result = byte (nibble k of sel) of {b, a} (bytes 0-3 = a); a nibble with bit 3 set
    gives the sign of that byte replicated (0x00 / 0xFF)."""
    return cutlass.Int32(llvm.inline_asm(
        _IR_T.i32(), [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                      cutlass.Int32(sel).ir_value(loc=loc, ip=ip)],
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fma_bf16x2(a, b, c, *, loc=None, ip=None):
    """PTX fma.rn.bf16x2 on raw 32-bit words: (a * b + c) per 16-bit half, one rounding (subnormals kept)."""
    return cutlass.Int32(llvm.inline_asm(
        _IR_T.i32(), [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                      cutlass.Int32(c).ir_value(loc=loc, ip=ip)],
        "fma.rn.bf16x2 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _warp_same2(a0, b0, a1, b1, *, loc=None, ip=None):
    """1 if a0 == b0 and a1 == b1 on every lane of the warp (vote.sync.all), else 0: warp-uniform."""
    return cutlass.Int32(llvm.inline_asm(
        _IR_T.i32(), [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a0, b0, a1, b1)],
        "{\n\t.reg .pred p, q, r;\n\tsetp.eq.f32 p, $1, $2;\n\tsetp.eq.f32 q, $3, $4;\n\tand.pred p, p, q;\n\t"
        "vote.sync.all.pred r, p, 0xffffffff;\n\tselp.s32 $0, 1, 0, r;\n\t}",
        "=r,f,f,f,f", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip))


def _asm(ins, txt, cons, loc, ip):
    llvm.inline_asm(None, [x.ir_value(loc=loc, ip=ip) if isinstance(x, cutlass.Int64)
                           else cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in ins], txt, cons,
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _mbar_init(bar, count, *, loc=None, ip=None):
    _asm([bar, count], "mbarrier.init.shared::cta.b64 [$0], $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def _mbar_fence_init(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _fence_proxy_async(*, loc=None, ip=None):
    """Order this CTA's earlier generic-proxy accesses of shared memory before the next async-proxy (TMA) write."""
    llvm.inline_asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _mbar_expect_tx(bar, nbytes, *, loc=None, ip=None):
    _asm([bar, nbytes], "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;", "r,r,~{memory}", loc, ip)


@dsl_user_op
def _mbar_wait(bar, parity, *, loc=None, ip=None):
    """Wait until the phase of parity `parity` of the mbarrier at shared address bar has completed."""
    _asm([bar, parity], "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
         "mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
         "r,r,~{memory}", loc, ip)


@dsl_user_op
def _mbar_arrive(bar, *, loc=None, ip=None):
    """hi2: arrive on the mbarrier at shared address bar (.release, CTA scope: the thread's earlier shared-memory reads
    and writes are performed before a waiter's acquire)."""
    _asm([bar], "mbarrier.arrive.shared::cta.b64 _, [$0];", "r,~{memory}", loc, ip)


@dsl_user_op
def _mbar_poll(bar, parity, *, loc=None, ip=None):
    """hi2: _mbar_wait by polling mbarrier.test_wait.parity (non-blocking: the thread never suspends; try_wait
    oversleeps on sm_120, measured in A11)."""
    _asm([bar, parity], "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
         "mbarrier.test_wait.parity.shared::cta.b64 P1, [$0], $1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}",
         "r,r,~{memory}", loc, ip)


@dsl_user_op
def _tma_load_4d(dst, desc, c0, c1, c2, c3, bar, *, loc=None, ip=None):
    """Bulk tensor copy global -> this CTA's shared memory (.shared::cta destination: no cluster addressing, no driver
    syscall in the cubin), completion counted in bytes on the mbarrier at bar. No L2 cache hint."""
    _asm([dst, desc, c0, c1, c2, c3, bar],
         "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [$0], [$1, {$2, $3, $4, $5}], [$6];",
         "r,l,r,r,r,r,r,~{memory}", loc, ip)


@dsl_user_op
def _desc_addr(atom, *, loc=None, ip=None):
    """Generic address (i64) of a TMA atom's descriptor (a kernel parameter)."""
    ty = _cute_ir.PtrType.get(_cute_nvgpu_ir.TmaDescriptorTiledType.get(), AddressSpace.generic, 64)
    ex = _cute_nvgpu_ir.atom_make_exec_tma(atom._trait.value, loc=loc, ip=ip)
    ptr = _cute_nvgpu_ir.get_tma_desc_addr(ty, ex, loc=loc, ip=ip)
    if hasattr(ptr, "toint"):
        return ptr.toint(loc=loc, ip=ip)
    return cutlass.Int64(_cute_ir.ptrtoint(_IR_T.i64(), ptr, loc=loc, ip=ip))


def _plan_sites(plan):
    """A6 unpack plan of one T -> per-site job groups, a trace-time constant of the compiled kernel.
    plan = (low, high[, low3, high3]); low / high = (jobs before the multiply, jobs between the slot-0 and the slot-1
    multiply, jobs after it) of the low warp k4 and the high warp k4 + 4 of sub-partition k4; low3 / high3: the same for
    sub-partition 3 if it differs (T = 7, 15). A sub-partition has two jobs per page, jx 0 = its K rows 16 k4.. and
    jx 1 = its V rows; the low warp takes the first ones, each warp in site order. Warp class: cls = (warp >= 4) +
    2 (warp % 4 == 3). Result [site] = ((class mask, jobs, jx bits), ...): site 0 = all jobs of the class (cp.async
    and the prologue), 1..3 = before / between / after the multiply. Only these job copies are compiled; where every
    class of a site does one job, one copy serves them all with jx = bit cls of `jx bits` (A5's form). A job is
    `natural` when every warp of its group does its own job (warp's thread t <-> raw index t, row t // 2, as in A5)."""
    low, high = plan[0], plan[1]
    classes = (low, high, plan[2] if len(plan) > 2 else low, plan[3] if len(plan) > 3 else high)
    sites = []
    for site in range(4):
        groups = {}
        for ci, cls in enumerate(classes):
            partner = classes[ci ^ 1]
            assert len(cls) == 3 and min(cls) >= 0 and sum(cls) + sum(partner) == 2, plan
            first = 0 if ci % 2 == 0 else sum(partner)
            lo, hi = (first, first + sum(cls)) if site == 0 else (first + sum(cls[:site - 1]), first + sum(cls[:site]))
            if hi > lo:
                groups[tuple(range(lo, hi))] = groups.get(tuple(range(lo, hi)), 0) | (1 << ci)
        ent = [(m, j, -1) for j, m in sorted(groups.items())]
        if len(ent) > 1 and all(len(j) == 1 for _, j, _ in ent):   # one job per class, chosen by class: one copy
            ent = [(sum(m for m, _, _ in ent), (None,), sum(m for m, j, _ in ent if j[0] == 1))]
        out = []
        for m, jobs, jxb in ent:
            cl = [ci for ci in range(4) if m >> ci & 1]
            # natural: every warp of the group does its own job (low: K = 0, high: V = 1), A5's tidx indexing
            nat = tuple(all(((jxb >> ci & 1) if j is None else j) == ci % 2 for ci in cl) for j in jobs)
            out.append((m, jobs, jxb, nat))
        sites.append(tuple(out))
    return tuple(sites)


A5_PLAN = ((1, 0, 0), (0, 0, 1))  # A5: the low warp unpacks the K job before its multiply, the high warp V after
REV_PLAN = ((0, 0, 1), (1, 0, 0))  # interleave reversed: the high warp unpacks (V) before its multiply, the low warp after
LOW2_PLAN = ((2, 0, 0), (0, 0, 0))  # the low warp (less multiply) unpacks both jobs, before its multiply
HIGH2_PLAN = ((0, 0, 0), (0, 2, 0))  # the high warp (less multiply) unpacks both jobs, between its slot-0 and slot-1
# A6 unpack assignment per T (measured, L06_s60, ABBA vs A5). Multiply keys per sub-partition low / high warp:
# T 1, 2: 0 / 16, 0 / 32; 9, 10: 64 / 80, 64 / 96 -> the low warp unpacks both jobs.
# T 4, 5, 6: 64 / 0, 64 / 16, 64 / 32; 12, 13, 14: 128 / 64, 128 / 80, 128 / 96 -> the high warp unpacks both.
# T 3, 7, 11 (16 / 32, 64 / 64 with sub-partition 3 at 64 / 0, 80 / 96): one job each, reversed interleave.
# T 8, 15, 16 (equal work): A5's interleave (low warp before, high warp after its multiply); nothing measured better.
# A7 re-pick with the cheaper unpack (L06_s60, every plan timed at every T in two allocations, ABBA): T = 7 -> LOW2
# (-1.5 / -1.8% vs REV), T = 15, 16 -> HIGH2 (-1.9% vs A5 at 15; -1.1 / -2.1% at 16); every other T keeps A6's plan.
# A8 re-pick with the TMA fetch (ABBA, every plan at T = 3..8 and 16): T = 8 -> LOW2 (-2.4 .. -2.9% vs A5 on L06_s60,
# L00_s30, L12_s90); T = 3, 4, 5, 6, 7 keep their plan (the others 0.6-11% slower), T = 16 HIGH2 / LOW2 tie.
# The plan also picks the TMA-issuing warp (_issuer_warp): warp 4 for HIGH2, whose high warps multiply less, else 0.
# A12 re-pick with the hi2 hand-over (every plan timed with hi2 at T = 1..16, ABBA vs A9, L06_s60 and L00_s30, the two
# within 0.15%): T = 3, 11 REV -> LOW2 (-2.2 / -6.4% vs A9; hi2 + REV is +4.0 / -0.4%), T = 12, 13 HIGH2 -> A5 (-4.8%;
# hi2 + HIGH2 -4.3 / -3.4%), T = 14, 15, 16 HIGH2 -> LOW2 (-3.5 / -3.7 / -3.9%; hi2 + HIGH2 -2.9 / -0.0 / -0.5%).
# T = 4 keeps A9 (page barrier + HIGH2): hi2 is +2.3% there with HIGH2, +14..19% with the other plans.
UNPACK_PLAN = {1: LOW2_PLAN, 2: LOW2_PLAN, 3: LOW2_PLAN, 4: HIGH2_PLAN, 5: HIGH2_PLAN, 6: HIGH2_PLAN, 7: LOW2_PLAN,
               8: LOW2_PLAN, 9: LOW2_PLAN, 10: LOW2_PLAN, 11: LOW2_PLAN, 12: A5_PLAN, 13: A5_PLAN,
               14: LOW2_PLAN, 15: LOW2_PLAN, 16: LOW2_PLAN}
assert sorted(UNPACK_PLAN) == list(range(1, MAX_T + 1))
_TRACE_SITES = _plan_sites(A5_PLAN)   # set by _compiled() before each trace: the plan of the kernel being compiled


def _issuer_warp(plan):
    """A8: the warp whose lane 0 issues the TMA fetches and reads the block table: one of the warps with less multiply
    work in the plan (HIGH2: the high warps; otherwise warp 0)."""
    return NUM_WARPS // 2 if plan == HIGH2_PLAN else 0


_TRACE_ISSUER = 0                     # set by _compiled() with _TRACE_SITES

# A12: the stage hand-over per T (built in, like the plan): False = A9's per-page CTA barrier (that build is A9's SASS,
# instruction for instruction), True = A11's "hi2" FULL / EMPTY mbarriers. Picked by ABBA against A9 (30 interleaved
# reps, 512 MiB flush, L06_s60 / L00_s30; A9 vs its own copy within 0.1%), with the plan above, vs A9:
#   T     1     2     3     4      5     6     7     8     9     10    11    12    13    14    15    16
#   hi2  -0.8  -0.9  -2.2  (+2.3) -1.9  -2.7  -3.2  -2.8  -1.2  -0.7  -6.4  -4.8  -4.9  -3.5  -3.7  -3.9 %
# T = 4: the high warps have no multiply there; they poll and cost the low warps their lockstep (A11).
SYNC_HI2 = {1: True, 2: True, 3: True, 4: False, 5: True, 6: True, 7: True, 8: True, 9: True, 10: True, 11: True,
            12: True, 13: True, 14: True, 15: True, 16: True}
assert sorted(SYNC_HI2) == list(range(1, MAX_T + 1))
_TRACE_HI2 = False                    # set by _compiled() with _TRACE_SITES: the scheme of the kernel being compiled


def _exp2(x, ftz):
    """Trace-time helper: 2^x as A8 (cute.math.exp2), or ex2.approx.ftz in the diagnostic "ftz" build."""
    if ftz:
        return cute.math.exp2(x, fastmath=True)
    return cute.math.exp2(x)


def _rowmax(acc_S):
    """Trace-time helper: the max of each row half's values of the S fragment (row 0: values i with bit 1 clear, row
    1: bit 1 set), serial in index order (A8's order) or as a pairwise tree (OPT_TREE); max is exact either way."""
    rows = ([], [])
    for i in range(cute.size(acc_S)):
        rows[(i >> 1) & 1].append(acc_S[i])
    out = []
    for vals in rows:
        if OPT_TREE:
            while len(vals) > 1:
                vals = [cute.arch.fmax(vals[k], vals[k + 1]) for k in range(0, len(vals) - 1, 2)] + \
                       ([vals[-1]] if len(vals) % 2 else [])
            out.append(vals[0])
        else:
            m = cutlass.Float32(NEG_INF)
            for v in vals:
                m = cute.arch.fmax(m, v)
            out.append(m)
    return out[0], out[1]


def _diag_keep(part):
    """Trace-time constant: False only in an ablation build that leaves `part` out (DIAG_SKIP)."""
    return part not in DIAG_SKIP


@cute.jit
def _page_prefix(mSL: cute.Tensor, B: cutlass.Int32, sIncl: cute.Tensor, sWarp: cute.Tensor, tidx: cutlass.Int32):
    """sIncl[i] = sum_{b <= i} ceil(seq_lens[b] / 64) for i < B (entries >= B repeat the total).
    The caller must barrier before reading sIncl."""
    warp = tidx // 32
    lane = tidx % 32
    npg = cutlass.Int32(0)
    if tidx < B:
        npg = (mSL[tidx] - 1) // PAGE + 1
    x = npg
    for k in cutlass.range_constexpr(5):
        y = cute.arch.shuffle_sync_up(x, 1 << k)
        if lane >= (1 << k):
            x = x + y
    if lane == 31:
        sWarp[warp] = x
    cute.arch.barrier()
    add = cutlass.Int32(0)
    for w in cutlass.range_constexpr(NUM_WARPS):
        if w < warp:
            add = add + sWarp[w]
    sIncl[tidx] = x + add


@cute.jit
def _share_start(c: cutlass.Int32, W: cutlass.Int32, NC: cutlass.Int32) -> cutlass.Int32:
    """First (unit, page) step of CTA c's share: floor(c * W / NC) (64-bit product)."""
    return cutlass.Int32((cutlass.Int64(c) * cutlass.Int64(W)) // cutlass.Int64(NC))


@cute.jit
def _unit_of(x: cutlass.Int32, S: cutlass.Int32, B: cutlass.Int32, sIncl: cute.Tensor) -> cutlass.Int32:
    """Unit (g-major, u = g * B + b) holding step x: g = x >= S, b = first b with prefix[b] > x - g * S."""
    g = cutlass.Int32(0)
    r = x
    if x >= S:
        g = cutlass.Int32(1)
        r = x - S
    lo = cutlass.Int32(0)
    hi = B - 1
    for _ in cutlass.range_constexpr(8):   # B <= 256
        mid = (lo + hi) // 2
        if sIncl[mid] > r:
            hi = mid
        else:
            lo = mid + 1
    return g * B + lo


@cute.jit
def _tma_issue(tma_d: cute.CopyAtom, tma_s: cute.CopyAtom, phys: cutlass.Int32, g: cutlass.Int32, raw0: cutlass.Int32,
               bar0: cutlass.Int32, r: cutlass.Int32):
    """ONE thread: the raw bytes of KV head g of page phys -> raw buffer r (shared address raw0 + r RAW_BYTES), two bulk
    tensor copies counted on mbarrier r: data box (64 B of the head, 64 tokens, K / V part) at (64 g, 0, 0, phys) and
    scale box (16 B = both heads, 64 tokens, K / V part) at (0, 0, 0, phys). Both boxes lie inside page phys."""
    dst = raw0 + r * RAW_BYTES
    bar = bar0 + r * 8
    if cutlass.const_expr(_diag_keep("fence")):
        _fence_proxy_async()      # the buffer's previous page was read (generic proxy) before the last page barrier
    _mbar_expect_tx(bar, RAW_BYTES)
    _tma_load_4d(dst, _desc_addr(tma_d), g * 64, 0, 0, phys, bar)
    _tma_load_4d(dst + RAW_SCALE, _desc_addr(tma_s), 0, 0, 0, phys, bar)


@cute.jit
def _unpack_store(rD: cute.Tensor, rS: cute.Tensor, dead: cutlass.Boolean, dst: cute.Tensor):
    """The thread's 64 values (8 data words, value 2b = low nibble of byte b; scale byte k of rS[0] for values
    16 k .. 16 k + 15) -> exact bf16 e2m1 x E4M3 -> dst (64 bf16 in shared memory).
    dead: the key is at or beyond the request's length -> scale 0 (its garbage never reaches P V).

    A7 = the P6 prmt-table unpack (same values as A2's fp32 product -> bf16, only an exact zero is +0 where A2 gave -0):
      per 4 values (16 bits of a data word, the 4 nibbles are the prmt selector):
        Y = TP[code] (2 x for a positive code, 0 for a negative one: sign-replicate of a byte < 0x80),
        Z = TN[code & 7] (64 - x), x = 2 |v|, so Y + Z = 64 + 2 v (52..76, no carry between bytes);
      two prmt put each byte under a 0x43 high byte: bf16 0x43LL = 128 + LL = 192 + 2 v, exact;
      one fma.rn.bf16x2 per 2 values: (192 + 2 v) * (s / 2) + (-96 s) = v s (exact real result, one rounding).
    per scale byte (16 values): prmt (byte, its sign replicated) -> (<< 4) & 0x87F087F0 = the bf16 pair whose bits are the
    E4M3 fields (value s * 2^-120, subnormal for E4M3 subnormals); two fma.rn.bf16x2 scale it exactly to (s / 2, s / 2)
    and (-96 s, -96 s). Scale 0 (dead key) gives +0 for every value. The 4 groups of 16 values are fully unrolled
    (scale byte g4 picked by the prmt selector): P6's rolled loop (words rotating through registers) spills here, 440 B
    of stack with 53 LDL / 40 STL inside the mma loops (measured, T = 6 plan); any runtime loop nested in the page loop
    does the same. The unrolled form keeps A6's spills between the first and the last HMMA; A5 / REV builds keep A6's
    page loop exactly; LOW2 / HIGH2 builds add one 4 B slot (stack 40 -> 48 B): A6's read-ahead block-table entry,
    1 LDL + 2 STL at the top of each page (not removable from the unpack side: ten variants tried, all identical)."""
    kw = cute.make_rmem_tensor((4, 2), cutlass.Int32)
    cute.autovec_copy(rD, kw)
    sw = rS[0]
    if dead:
        sw = cutlass.Int32(0)
    dst_w = cute.recast_tensor(dst, cutlass.Int32)        # 32 words = the 64 bf16
    for g4 in cutlass.range_constexpr(4):                  # 4 groups of 16 values (scale byte g4)
        sp = (_prmt(sw, sw, SC_SEL + 0x1111 * g4) << 4) & SC_MASK   # bf16 pair (s, s) * 2^-120 from the E4M3 fields
        sa = _fma_bf16x2(sp, BF2_2P119, BF2_NEG0)          # (s / 2, s / 2)
        sc = _fma_bf16x2(sp, BF2_M96P120, BF2_NEG0)        # (-96 s, -96 s)
        for j2 in cutlass.range_constexpr(2):
            w = kw[2 * g4 + j2]
            wm = w & 0x77777777                            # magnitude codes only
            out = cute.make_rmem_tensor((4,), cutlass.Int32)
            for hh in cutlass.range_constexpr(2):          # values 4 hh .. 4 hh + 3 of the word
                sel = w if hh == 0 else (w >> 16)
                selm = wm if hh == 0 else (wm >> 16)
                lo = _prmt(TP_LO, TP_HI, sel) + _prmt(TN_LO, TN_HI, selm)    # bytes 64 + 2 v
                out[2 * hh] = _fma_bf16x2(_prmt(lo, C43, 0x4140), sa, sc)
                out[2 * hh + 1] = _fma_bf16x2(_prmt(lo, C43, 0x4342), sa, sc)
            cute.autovec_copy(out, cute.local_tile(dst_w, (4,), (2 * g4 + j2,)))


@cute.jit
def _job_unpack(jx: cutlass.Int32, natural: cutlass.Constexpr, tidx: cutlass.Int32, u_row: cutlass.Int32,
                u_tok: cutlass.Int32, u_half: cutlass.Int32, g: cutlass.Int32, k4: cutlass.Int32,
                lane: cutlass.Int32, dead: cutlass.Boolean, sRawD: cute.Tensor, sRawS: cute.Tensor, r: cutlass.Int32,
                sKV2: cute.Tensor, st: cutlass.Int32):
    """Unpack job k4 + 4 jx from raw buffer r -> bf16 stage st (A7's prmt-table unpack). The lane's bytes: part jx
    (0: K, 1: V), token u_tok, half u_half: data words [8 u_half, 8 u_half + 8) of the token's 64-B row and scale
    word 2 g + u_half of its 16-B scale row (the same bytes A7 cp.async'd for this lane). natural: the warp's own job,
    destination row tidx // 2 (A5's form); else row 16 (k4 + 4 jx) + lane // 2 (the same row)."""
    rD = sRawD[None, u_half, u_tok, jx, r]
    rS = sRawS[None, u_half, g, u_tok, jx, r]
    if cutlass.const_expr(natural):
        _unpack_store(rD, rS, dead, cute.local_tile(sKV2[u_row, None, st], (64,), (u_half,)))
    else:
        job = k4 + 4 * jx
        _unpack_store(rD, rS, dead, cute.local_tile(sKV2[16 * job + lane // 2, None, st], (64,), (lane % 2,)))


@cute.jit
def _wait_raw(bar0: cutlass.Int32, rq: cutlass.Int32):
    """Wait for the bytes of the CTA's fetch number rq: phase (rq >> 1) & 1 of mbarrier rq & 1. Ablation build without
    the fetch (timing only): the same wait instruction on parity 1, which a barrier still in phase 0 passes at once."""
    if cutlass.const_expr(_diag_keep("fetch") and _diag_keep("wait")):
        _mbar_wait(bar0 + (rq & 1) * 8, (rq >> 1) & 1)
    elif cutlass.const_expr(_diag_keep("fetch")):    # ablation "wait": fetch, but never wait (mbarrier 2 stays in phase 0)
        _mbar_wait(bar0 + RAW_BUFS * 8, cutlass.Int32(1))
    else:
        _mbar_wait(bar0 + (rq & 1) * 8, cutlass.Int32(1))


@cute.jit
def _bt_ahead(mBT: cute.Tensor, b: cutlass.Int32, pn: cutlass.Int32, sBT: cute.Tensor, atom_bt: cute.CopyAtom):
    """Issuer: block-table entry of page pn (pn < the unit's p1) -> ring slot pn & 1 by a 4-B cp.async (one group)."""
    cute.copy(atom_bt, cute.local_tile(mBT[b, None], (1,), (pn,)), cute.local_tile(sBT, (1,), (pn & 1,)))
    cute.arch.cp_async_commit_group()


@cute.jit
def _drain_prev(bar0: cutlass.Int32, n: cutlass.Int32):
    """Ablation "wait" only (the issuer): wait for fetch n - 2 (the previous use of fetch n's buffer), if any."""
    if n >= 2:
        _mbar_wait(bar0 + (n & 1) * 8, ((n - 2) >> 1) & 1)


def _site_mask(groups):
    """Trace-time helper: the union of the class masks of a site's job groups."""
    m = 0
    for ent in groups:
        m |= ent[0]
    return m


@cute.jit
def _diag_wait(msk: cutlass.Constexpr, cls: cutlass.Int32, more: cutlass.Boolean, bar0: cutlass.Int32,
               rq: cutlass.Int32) -> cutlass.Int32:
    """Diagnostic builds only: the mbarrier wait of a site's unpack (fetch number rq), done explicitly by the classes
    that have jobs at the site (class mask msk), and its duration in cycles (the site's own wait then returns at once)."""
    dt = cutlass.Int32(0)
    if ((cutlass.Int32(msk) >> cls) & 1) != 0:
        if more:
            w0 = _phase_clock()
            _wait_raw(bar0, rq)
            dt = _phase_clock() - w0
    return dt


def _jx_of(job, jxb, cls):
    """Trace-time helper: the job index, a constant, or bit cls of jxb (one copy serving one job per class)."""
    if job is not None:
        return job
    return (cutlass.Int32(jxb) >> cls) & 1


@cute.jit
def _wait_empty(sync0: cutlass.Int32, rq: cutlass.Int32):
    """hi2: before writing page rq (the CTA's page counter) into stage rq & 1: wait until every thread has read the
    page that stage held before, rq - 2 (phase ((rq - 2) >> 1) & 1 of EMPTY[rq & 1]); nothing to wait for if rq < 2."""
    if rq >= 2:
        _mbar_poll(sync0 + 8 * (2 + (rq & 1)), ((rq - 2) >> 1) & 1)


def _last_masks(si):
    """Trace-time helper (hi2): per job group of in-loop site si (1..3) of the traced plan, the mask of the classes for
    which it is their last group of the page (they arrive on FULL after it)."""
    last = {}
    for s in (1, 2, 3):
        for gi, ent in enumerate(_TRACE_SITES[s]):
            for ci in range(4):
                if ent[0] >> ci & 1:
                    last[ci] = (s, gi)
    return tuple(sum(1 << ci for ci in range(4) if last.get(ci) == (si, gi)) for gi in range(len(_TRACE_SITES[si])))


def _nojob_mask():
    """Trace-time helper (hi2): the classes with no unpack job in the page loop (all of them in the "unpack" ablation):
    they arrive on FULL of page p + 1 at the top of page p."""
    m = 0
    if _diag_keep("unpack"):
        for s in (1, 2, 3):
            m |= _site_mask(_TRACE_SITES[s])
    return 15 & ~m


@cute.jit
def _group_unpack(ent: cutlass.Constexpr, in_loop: cutlass.Constexpr, lm: cutlass.Constexpr, pn: cutlass.Int32,
                  p1: cutlass.Int32, sl: cutlass.Int32, cls: cutlass.Int32, tidx: cutlass.Int32, u_row: cutlass.Int32,
                  u_tok: cutlass.Int32, u_half: cutlass.Int32, g: cutlass.Int32, k4: cutlass.Int32,
                  lane: cutlass.Int32, sRawD: cute.Tensor, sRawS: cute.Tensor, bar0: cutlass.Int32, rq: cutlass.Int32,
                  sKV2: cute.Tensor, st: cutlass.Int32, sync0: cutlass.Int32):
    """Unpack page pn's jobs of one group (the CTA's fetch number rq: raw buffer rq & 1 -> stage st). in_loop: only if
    pn < p1, after waiting for the phase (rq >> 1) & 1 of mbarrier rq & 1; the prologue has waited already.
    hi2 builds: the stage is written only after its EMPTY phase of page rq - 2 has completed (_wait_empty); in the loop
    the classes in lm (this is their last group of the page) then arrive on FULL[rq & 1]: their raw-buffer reads and
    stage writes of page rq are done."""
    mask, jobs, jxb, nat = ent
    r = rq & 1
    if cutlass.const_expr(in_loop):
        if pn < p1:
            _wait_raw(bar0, rq)
            if cutlass.const_expr(_TRACE_HI2):
                _wait_empty(sync0, rq)
            for ji in cutlass.range_constexpr(len(jobs)):
                _job_unpack(_jx_of(jobs[ji], jxb, cls), nat[ji], tidx, u_row, u_tok, u_half, g, k4, lane,
                            pn * PAGE + u_tok >= sl, sRawD, sRawS, r, sKV2, st)
            if cutlass.const_expr(_TRACE_HI2 and lm == mask):
                _mbar_arrive(sync0 + 8 * r)
            elif cutlass.const_expr(_TRACE_HI2 and lm != 0):
                if ((cutlass.Int32(lm) >> cls) & 1) != 0:
                    _mbar_arrive(sync0 + 8 * r)
    else:
        if cutlass.const_expr(_TRACE_HI2):
            _wait_empty(sync0, rq)
        for ji in cutlass.range_constexpr(len(jobs)):
            _job_unpack(_jx_of(jobs[ji], jxb, cls), nat[ji], tidx, u_row, u_tok, u_half, g, k4, lane,
                        pn * PAGE + u_tok >= sl, sRawD, sRawS, r, sKV2, st)


@cute.jit
def _site_unpack(groups: cutlass.Constexpr, lms: cutlass.Constexpr, in_loop: cutlass.Constexpr, pn: cutlass.Int32,
                 p1: cutlass.Int32, sl: cutlass.Int32, cls: cutlass.Int32, warp: cutlass.Int32, tidx: cutlass.Int32,
                 u_row: cutlass.Int32, u_tok: cutlass.Int32, u_half: cutlass.Int32, g: cutlass.Int32,
                 k4: cutlass.Int32, lane: cutlass.Int32, sRawD: cute.Tensor, sRawS: cute.Tensor, bar0: cutlass.Int32,
                 rq: cutlass.Int32, sKV2: cute.Tensor, st: cutlass.Int32, sync0: cutlass.Int32):
    """Unpack the jobs of one site for the warp's class: page pn (fetch number rq) -> stage st. lms (hi2, in the
    loop; () in the prologue): per group, the classes arriving on FULL after it (_last_masks)."""
    for gi in cutlass.range_constexpr(len(groups)):
        mask = groups[gi][0]
        lm = lms[gi] if len(lms) > 0 else 0
        if cutlass.const_expr(mask == 15):
            _group_unpack(groups[gi], in_loop, lm, pn, p1, sl, cls, tidx, u_row, u_tok, u_half, g, k4, lane, sRawD,
                          sRawS, bar0, rq, sKV2, st, sync0)
        elif cutlass.const_expr(mask == 5):
            if warp < NUM_WARPS // 2:
                _group_unpack(groups[gi], in_loop, lm, pn, p1, sl, cls, tidx, u_row, u_tok, u_half, g, k4, lane, sRawD,
                              sRawS, bar0, rq, sKV2, st, sync0)
        elif cutlass.const_expr(mask == 10):
            if warp >= NUM_WARPS // 2:
                _group_unpack(groups[gi], in_loop, lm, pn, p1, sl, cls, tidx, u_row, u_tok, u_half, g, k4, lane, sRawD,
                              sRawS, bar0, rq, sKV2, st, sync0)
        else:
            if ((cutlass.Int32(mask) >> cls) & 1) != 0:
                _group_unpack(groups[gi], in_loop, lm, pn, p1, sl, cls, tidx, u_row, u_tok, u_half, g, k4, lane, sRawD,
                              sRawS, bar0, rq, sKV2, st, sync0)


@cute.jit
def _piece_mma(NK: cutlass.Constexpr, si: cutlass.Constexpr, kblk: cutlass.Int32, p: cutlass.Int32,
               lastk: cutlass.Int32, sKVs: cute.Tensor, tSrQ_s: cute.Tensor, acc_o_s: cute.Tensor,
               m_run: cute.Tensor, l_run: cute.Tensor, tiled_mma, thr_mma, thr_copy_K, thr_copy_V, copy_K, copy_V,
               dbg: cute.Tensor):
    """One piece of a tile on one page: keys [kblk * NK, (kblk + 1) * NK) of the page (stage sKVs) against the 16 query
    heads of slot si. A4's multiply (S = q K^T, mask, online softmax, O += P V) on NK = 64, 32 or 16 keys; the piece
    keeps its own running max / sum / O (merged with the token's other pieces at the end of the unit)."""
    sKp = cute.local_tile(cute.local_tile(sKVs, (PAGE, D), (0, 0)), (NK, D), (kblk, 0))            # (NK keys, dim)
    sVt = cute.make_tensor(cute.local_tile(sKVs, (PAGE, D), (1, 0)).iterator,
                           cute.make_layout((D, PAGE), stride=(1, DPAD)))                            # V as (dim, key)
    sVp = cute.local_tile(sVt, (D, NK), (0, kblk))                                                   # (dim, NK keys)
    tSsK = thr_copy_K.partition_S(sKp)
    tOsV = thr_copy_V.partition_S(sVp)
    tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKp))         # (vals, NK / 8 key tiles, 8 dim blocks)
    tSrK_view = thr_copy_K.retile(tSrK)
    tOrV = thr_mma.make_fragment_B(thr_mma.partition_B(sVp))         # (vals, 16 dim tiles, NK / 16 key blocks)
    tOrV_view = thr_copy_V.retile(tOrV)
    sPd = cute.make_tensor(sKVs.iterator, cute.make_layout((G, NK), stride=(DPAD, 1)))   # shape-only
    tOrP_proto = thr_mma.make_fragment_A(thr_mma.partition_A(sPd))   # ((2,2,2), 1, NK / 16)
    acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((G, NK)), cutlass.Float32)   # ((2,2), 1, NK / 8)
    rP = cute.make_rmem_tensor_like(acc_S, cutlass.BFloat16)
    # The m16n8 accumulators of key tiles 2 kk and 2 kk + 1 are exactly the A fragment of key block kk: view rP as A.
    tOrP = cute.make_tensor(rP.iterator, cute.make_layout(tOrP_proto.shape))
    tScS = thr_mma.partition_C(cute.make_identity_tensor((G, NK)))   # (query head, key in piece) per S value
    key0 = p * PAGE                   # lastk is relative to the piece's first key: key c of the piece is masked iff
                                      # p * 64 + c > lastk

    chain = PHASE_CLOCKS and CHAIN_CLOCKS               # diagnostic build only (trace-time constant)
    if cutlass.const_expr(chain):
        c0 = _phase_clock()
    # ---- S = q K^T over the piece's NK keys
    acc_S.fill(0.0)
    for k in cutlass.range_constexpr(D // 16):
        cute.copy(copy_K, tSsK[None, None, k], tSrK_view[None, None, k])
        cute.gemm(tiled_mma, acc_S, tSrQ_s[None, None, k], tSrK[None, None, k], acc_S)
    if cutlass.const_expr(chain):
        c1 = _phase_clock()

    # ---- mask keys the token may not see; row max over the quad
    mx0 = cutlass.Float32(NEG_INF)
    mx1 = cutlass.Float32(NEG_INF)
    if cutlass.const_expr(OPT_MASKFAST):
        if key0 + (NK - 1) <= lastk:          # warp-uniform: every key of the piece on this page is visible
            mx0, mx1 = _rowmax(acc_S)
        else:
            for i in cutlass.range_constexpr(cute.size(acc_S)):
                key = key0 + tScS[i][1]
                sv = acc_S[i]
                if key > lastk:
                    sv = cutlass.Float32(NEG_INF)
                acc_S[i] = sv
            mx0, mx1 = _rowmax(acc_S)
    else:
        for i in cutlass.range_constexpr(cute.size(acc_S)):
            key = key0 + tScS[i][1]
            sv = acc_S[i]
            if cutlass.const_expr(_diag_keep("mask")):
                if key > lastk:
                    sv = cutlass.Float32(NEG_INF)
                acc_S[i] = sv
            if ((i >> 1) & 1) == 0:
                mx0 = cute.arch.fmax(mx0, sv)
            else:
                mx1 = cute.arch.fmax(mx1, sv)
    if cutlass.const_expr(_diag_keep("shfl") and OPT_SHFL1):
        qa0 = cute.arch.shuffle_sync_bfly(mx0, 1)
        qb0 = cute.arch.shuffle_sync_bfly(mx0, 2)
        qc0 = cute.arch.shuffle_sync_bfly(mx0, 3)
        qa1 = cute.arch.shuffle_sync_bfly(mx1, 1)
        qb1 = cute.arch.shuffle_sync_bfly(mx1, 2)
        qc1 = cute.arch.shuffle_sync_bfly(mx1, 3)
        mx0 = cute.arch.fmax(cute.arch.fmax(mx0, qa0), cute.arch.fmax(qb0, qc0))
        mx1 = cute.arch.fmax(cute.arch.fmax(mx1, qa1), cute.arch.fmax(qb1, qc1))
    elif cutlass.const_expr(_diag_keep("shfl")):
        for off in cutlass.range_constexpr(1, 3):
            mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, off))
            mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, off))
    if cutlass.const_expr(chain):
        c2 = _phase_clock()

    # ---- online softmax (FP32)
    ftz = OPT_FTZ or not _diag_keep("ftz")
    mn0 = cute.arch.fmax(m_run[2 * si], mx0)       # finite: the piece's first key on this page is visible
    mn1 = cute.arch.fmax(m_run[2 * si + 1], mx1)
    if cutlass.const_expr(OPT_RSKIP):
        same = _warp_same2(mn0, m_run[2 * si], mn1, m_run[2 * si + 1])
    alpha0 = _exp2((m_run[2 * si] - mn0) * SCALE_LOG2, ftz)
    alpha1 = _exp2((m_run[2 * si + 1] - mn1) * SCALE_LOG2, ftz)
    m_run[2 * si] = mn0
    m_run[2 * si + 1] = mn1
    ms0 = mn0 * SCALE_LOG2
    ms1 = mn1 * SCALE_LOG2
    sm0 = cutlass.Float32(0.0)
    sm1 = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(cute.size(acc_S)):
        if ((i >> 1) & 1) == 0:
            if cutlass.const_expr(_diag_keep("ex2")):
                pv = _exp2(acc_S[i] * SCALE_LOG2 - ms0, ftz)
            else:
                pv = acc_S[i] * SCALE_LOG2 - ms0
            sm0 = sm0 + pv
            acc_S[i] = pv
        else:
            if cutlass.const_expr(_diag_keep("ex2")):
                pv = _exp2(acc_S[i] * SCALE_LOG2 - ms1, ftz)
            else:
                pv = acc_S[i] * SCALE_LOG2 - ms1
            sm1 = sm1 + pv
            acc_S[i] = pv
    l_run[2 * si] = l_run[2 * si] * alpha0 + sm0
    l_run[2 * si + 1] = l_run[2 * si + 1] * alpha1 + sm1
    rP.store(acc_S.load().to(cutlass.BFloat16))   # softmax weights rounded to bf16 for the second MMA
    if cutlass.const_expr(chain):
        c3 = _phase_clock()
    if cutlass.const_expr(OPT_RSKIP):
        if same == 0:
            for i in cutlass.range_constexpr(cute.size(acc_o_s)):
                if ((i >> 1) & 1) == 0:
                    acc_o_s[i] = acc_o_s[i] * alpha0
                else:
                    acc_o_s[i] = acc_o_s[i] * alpha1
    elif cutlass.const_expr(_diag_keep("rescale")):
        for i in cutlass.range_constexpr(cute.size(acc_o_s)):
            if ((i >> 1) & 1) == 0:
                acc_o_s[i] = acc_o_s[i] * alpha0
            else:
                acc_o_s[i] = acc_o_s[i] * alpha1
    if cutlass.const_expr(chain):
        c4 = _phase_clock()

    # ---- O += P V over the piece's NK keys
    for kk in cutlass.range_constexpr(NK // 16):
        cute.copy(copy_V, tOsV[None, None, kk], tOrV_view[None, None, kk])
        cute.gemm(tiled_mma, acc_o_s, tOrP[None, None, kk], tOrV[None, None, kk], acc_o_s)
    if cutlass.const_expr(chain):
        c5 = _phase_clock()
        ctid, _, _ = cute.arch.thread_idx()
        if ctid % 32 == 0:
            db = (ctid // 32) * DBG_SLOTS
            tp = dbg[db + 15]                           # this page's start clock (page loop top, lane 0)
            if cutlass.const_expr(CHAIN_ABS):           # timeline: offsets from the page start
                dbg[db + 10] = dbg[db + 10] + (c0 - tp)     # S starts
                dbg[db + 11] = dbg[db + 11] + (c1 - tp)     # last S HMMA issued
                dbg[db + 12] = dbg[db + 12] + (c2 - tp)     # row max + shuffles done
                dbg[db + 13] = dbg[db + 13] + (c3 - tp)     # weights done
                dbg[db + 14] = dbg[db + 14] + (c5 - tp)     # last PV HMMA issued
            else:
                dbg[db + 10] = dbg[db + 10] + (c1 - c0)     # S: ldmatrix + HMMA issue
                dbg[db + 11] = dbg[db + 11] + (c2 - c1)     # wait for S, mask, row max, quad shuffles
                dbg[db + 12] = dbg[db + 12] + (c3 - c2)     # alpha, 32 weights (exp2), sums, bf16 pack
                dbg[db + 13] = dbg[db + 13] + (c4 - c3)     # O rescale
                dbg[db + 14] = dbg[db + 14] + (c5 - c4)     # PV: ldmatrix + HMMA issue


@cute.kernel
def _attn_split_kernel(
    mQ: cute.Tensor,    # (B*T, 32, 128) bf16
    tma_d: cute.CopyAtom,   # TMA over kv_pages (uint8) [byte 0..127, token, part K / V, page]: the data rows
    tma_s: cute.CopyAtom,   # TMA over kv_pages + 8192 [byte 0..15, token, part, page]: the scale rows
    mBT: cute.Tensor,   # (B, MAXP) int32
    mSL: cute.Tensor,   # (B,) int32
    mO: cute.Tensor,    # (B*T, 32, 128) bf16
    mWO: cute.Tensor,   # (NC*2*T, 16, 128) fp32: partial unnormalised O, piece (c, slot, token)
    mWML: cute.Tensor,  # (NC*2*T, 16, 2) fp32: partial (row max, row sum)
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    c, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32

    # ------------------------------------------------------------------ shared memory
    smem = SmemAllocator()
    # STAGES bf16 stages; stage t: rows 0..63 = K tile (key, dim), rows 64..127 = V tile (key, dim)
    sKV2 = smem.allocate_tensor(cutlass.BFloat16, cute.make_layout(
        (2 * PAGE, D, STAGES), stride=(DPAD, 1, 2 * PAGE * DPAD)), 16)
    # RAW_BUFS raw staging buffers (TMA destinations, 10,240 B each): data [part][token][64 B], scales [part][token][16 B]
    sRaw = smem.allocate_tensor(cutlass.Int32, cute.make_layout(RAW_BUFS * RAW_WORDS), 128)
    # views: data words (0..3, 4..7) of [half, token, part, buffer]; scale word of [half, head, token, part, buffer]
    sRawD = cute.make_tensor(sRaw.iterator, cute.make_layout(
        ((4, 2), 2, PAGE, 2, RAW_BUFS), stride=((1, 4), 8, 16, 16 * PAGE, RAW_WORDS)))
    sRawS = cute.make_tensor(sRaw.iterator + RAW_SCALE // 4, cute.make_layout(
        (1, 2, HKV, PAGE, 2, RAW_BUFS), stride=(1, 1, 2, 4, 4 * PAGE, RAW_WORDS)))
    NBAR = RAW_BUFS + (0 if _diag_keep("wait") else 1)          # one mbarrier per raw buffer (+1: ablation "wait")
    # hi2: + 4 stage mbarriers at sync0: FULL[0..1] (page rq unpacked into stage rq & 1), EMPTY[0..1] (page rq read)
    sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(NBAR + (4 if _TRACE_HI2 else 0)), 8)
    sBT = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), 16)   # block-table read-ahead ring (issuer)
    raw0 = sRaw.iterator.toint()
    bar0 = sBar.iterator.toint()
    sync0 = bar0                          # hi2: the stage mbarriers (A9 scheme: unused)
    if cutlass.const_expr(_TRACE_HI2):
        sync0 = bar0 + 8 * NBAR
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)   # page prefix sums per request
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)
    # A5 piece-merge scratch: the bf16 stages reread as fp32 [warp, 68 values, lane] (8 * 68 * 32 * 4 = 69,632 B =
    # exactly the two stages); used only between the last page barrier of a unit and the next unit's prologue.
    sScr = cute.make_tensor(cute.recast_ptr(sKV2.iterator, dtype=cutlass.Float32),
                            cute.make_layout((NUM_WARPS, SCR_W, 32), stride=(SCR_W * 32, 32, 1)))
    sKV0 = sKV2[None, None, 0]
    sQd = cute.make_tensor(sKV0.iterator, cute.make_layout((G, D), stride=(DPAD, 1)))   # shape-only (q fragments)
    atom_bt = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.ALWAYS),
                                  cutlass.Int32, num_bits_per_copy=32)   # no L2 cache hint
    if tidx == 0:
        for r0 in cutlass.range_constexpr(NBAR):
            _mbar_init(bar0 + 8 * r0, 1)
        if cutlass.const_expr(_TRACE_HI2):
            for r0 in cutlass.range_constexpr(4):    # every thread arrives once per page on each kind
                _mbar_init(sync0 + 8 * r0, NUM_THREADS)
        _mbar_fence_init()                # visible to every thread after the barrier below
    sDbg = None
    if cutlass.const_expr(PHASE_CLOCKS):
        sDbg = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS * DBG_SLOTS), 16)
        if tidx < NUM_WARPS * DBG_SLOTS:
            sDbg[tidx] = cutlass.Int32(0)
    dbgT = sIncl                          # the chain-clock dump target of _piece_mma (unused in production)
    if cutlass.const_expr(PHASE_CLOCKS):
        dbgT = sDbg

    # ------------------------------------------------------------------ MMA setup: one warp per tile
    tiled_mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
        (1, 1, 1),
    )
    thr_mma = tiled_mma.get_slice(lane)
    copy_K = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16), tiled_mma)
    copy_V = cute.make_tiled_copy_B(
        cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 2), cutlass.BFloat16), tiled_mma)
    thr_copy_K = copy_K.get_slice(lane)
    thr_copy_V = copy_V.get_slice(lane)

    # ------------------------------------------------------------------ A5: placement of the page's multiply work
    # Linear slot index x = slot * 8 + warp (SM sub-partition = warp % 4). With F = T // 4, R = T % 4:
    #   whole tiles: token j < NW sits at x = j (A4's placement), NW = 4 F (NW = T at T = 7, 15: A4's placement);
    #   the R remaining tokens are cut by keys into pieces on slot 1 (x = 8 + warp), one piece per sub-partition:
    #     group A, warps 4..7: R = 1 -> token 4F in quarters (16 keys each, warp 4 + r takes keys 16 r ..);
    #                          R = 2, 3 -> tokens 4F, 4F + 1 in halves (warps 4, 5: token 4F; 6, 7: token 4F + 1)
    #     group B, warps 0..3 (R = 3 only): token 4F + 2 in quarters.
    #   So every sub-partition multiplies T * 16 keys of the page at every T except 7 and 15. T = 15: 12 whole tiles
    #   + 3 cannot be cut evenly with two slots per warp. T = 7: the even cut stacks a quarter behind a whole tile on
    #   warps 0..3 (slower than A4, measured) and a slot-0 piece does not fit the register budget. Slot 0 only ever
    #   holds a whole tile.
    # A piece keeps its own running max / sum / O; the piece with key offset 0 (the owner) merges its token's other
    # pieces at the end of the unit (fixed order, through the free bf16 stages), then finishes as a whole tile.
    Fq = T // 4
    Rq = T - 4 * Fq
    NW = 4 * Fq
    if T == 15:
        NW = cutlass.Int32(15)
    if T == 7:
        NW = cutlass.Int32(7)
    j0 = cutlass.Int32(-1)                # slot 0: whole tile of token j0 or nothing
    if warp < NW:
        j0 = warp
    j1 = cutlass.Int32(-1)                # slot 1: token j1, piece of nk1 keys at key block kb1 (offset nk1 * kb1)
    nk1 = cutlass.Int32(PAGE)
    kb1 = cutlass.Int32(0)
    if 8 + warp < NW:
        j1 = 8 + warp
    else:
        if NW < T:
            if warp >= 4:
                r4 = warp - 4
                if Rq == 1:
                    j1 = 4 * Fq
                    nk1 = cutlass.Int32(16)
                    kb1 = r4
                if Rq >= 2:
                    j1 = 4 * Fq + r4 // 2
                    nk1 = cutlass.Int32(32)
                    kb1 = r4 % 2
            else:
                if Rq == 3:
                    j1 = 4 * Fq + 2
                    nk1 = cutlass.Int32(16)
                    kb1 = warp
    has_pieces = cutlass.Int32(0)         # CTA-uniform: some token is cut into pieces
    if NW < T:
        has_pieces = cutlass.Int32(1)

    # ------------------------------------------------------------------ this CTA's share of the step
    _page_prefix(mSL, B, sIncl, sWarp, tidx)

    tSrQ = []
    acc_O = []
    for s0 in cutlass.range_constexpr(SLOTS):
        tSrQ.append(thr_mma.make_fragment_A(thr_mma.partition_A(sQd)))   # ((2,2,2), 1, 8): q stays in registers
        acc_O.append(cute.make_rmem_tensor(thr_mma.partition_shape_C((G, D)), cutlass.Float32))

    m_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running max (raw score units), [slot, row half]
    l_run = cute.make_rmem_tensor((2 * SLOTS,), cutlass.Float32)   # running per-thread partial sum

    # Unpack jobs (A6): job j (0..7) = sKV rows 16 j .. 16 j + 15 (K tokens for j < 4, V tokens 16 (j - 4) .. for
    # j >= 4), lane l of the warp doing it converts row 16 j + l // 2, half l % 2 (A2's mapping with tidx -> 32 j + l).
    # Sub-partition k4 owns jobs k4 (K) and k4 + 4 (V); both have token 16 k4 + l // 2, so u_tok does not depend on
    # which of the two a lane does. A8: the raw bytes of a whole (page, KV head) arrive by TMA (one issuing thread,
    # _TRACE_ISSUER); the lane reads its half row and scale word of part j // 4, token u_tok from the raw buffer.
    k4 = warp % 4
    u_tok = 16 * k4 + lane // 2
    u_half = lane % 2
    ucls = warp // 4                  # A6 warp class of the unpack plan (_plan_sites): high warp, sub-partition 3
    if k4 == 3:
        ucls = ucls + 2
    u_row = tidx // 2                 # a warp's own job (A5's mapping): row tidx // 2 of sKV, K rows for tidx < 128
    issuer = tidx == 32 * _TRACE_ISSUER   # the one thread that reads block-table entries and issues the TMA

    cute.arch.barrier()                   # tables and page prefix visible

    S = sIncl[B - 1]                      # pages of one KV head over all requests
    W = 2 * S                             # (unit, page) steps of the step
    st = _share_start(c, W, NC)
    en = _share_start(c + 1, W, NC)
    if st < en:
        u_first = _unit_of(st, S, B, sIncl)
        u_last = _unit_of(en - 1, S, B, sIncl)
        for u in cutlass.range(u_first, u_last + 1, unroll=1):
            g = cutlass.Int32(0)
            b = u
            if u >= B:
                g = cutlass.Int32(1)
                b = u - B
            pre = cutlass.Int32(0)
            if b > 0:
                pre = sIncl[b - 1]
            U0 = g * S + pre              # the unit's steps [U0, U1)
            U1 = g * S + sIncl[b]
            p0 = cutlass.Int32(0)         # this CTA's pages [p0, p1) of the unit
            if st > U0:
                p0 = st - U0
            p1 = U1 - U0
            if en < U1:
                p1 = en - U0
            whole = cutlass.Int32(1)      # the unit lies wholly in this share: finish it here
            slot = cutlass.Int32(1)       # else workspace slot: 0 = the unit started before the share
            if U0 < st:
                whole = cutlass.Int32(0)
                slot = cutlass.Int32(0)
            if U1 > en:
                whole = cutlass.Int32(0)
            sl = mSL[b]

            # lastq[s]: last key block token js sees, minus the piece's key offset in the page (-1: empty slot). The
            # piece works on page p iff its first key there is visible, p * 64 <= lastq[s] (A4: p < lim), and masks
            # its key p * 64 + c (c = key in the piece) iff p * 64 + c > lastq[s]: one loop-carried value per slot.
            lastq = []
            for s0 in cutlass.range_constexpr(SLOTS):
                js = j0 if s0 == 0 else j1
                lk = sl - T + js
                if cutlass.const_expr(s0 == 1):
                    lk = lk - nk1 * kb1
                if js >= 0:
                    gQ = cute.local_tile(mQ[b * T + js, None, None], (G, D), (g, 0))   # heads 16 g .. 16 g + 15
                    cute.autovec_copy(thr_mma.partition_A(gQ), tSrQ[s0])
                else:
                    lk = cutlass.Int32(-1)
                acc_O[s0].fill(0.0)
                lastq.append(lk)
            m_run.fill(NEG_INF)
            l_run.fill(0.0)

            # ---- pipeline prologue: raw bytes of pages p0 and p0 + 1 in flight (TMA), page p0 -> stage 0. Each lane
            # converts the jobs of its warp class (site 0 of the plan: 0 to 2 jobs).
            # Fetch numbers: page p of this unit is the CTA's fetch nb + p (nb = U0 - st: the pages of its share before
            # the unit), into raw buffer (nb + p) & 1, completing phase ((nb + p) >> 1) & 1 of that buffer's mbarrier:
            # every fetched page is waited for (unpacked) before its buffer is refilled, so a waiter is never a phase
            # behind. No state between units or calls.
            nb = U0 - st
            if cutlass.const_expr(PHASE_CLOCKS):
                tq = _phase_clock()
            if cutlass.const_expr(_diag_keep("fetch")):
                if issuer:
                    if cutlass.const_expr(not _diag_keep("wait")):   # ablation "wait": the issuer drains instead
                        _drain_prev(bar0, nb + p0)
                    _tma_issue(tma_d, tma_s, mBT[b, p0], g, raw0, bar0, (nb + p0) & 1)
                    if p0 + 1 < p1:
                        if cutlass.const_expr(not _diag_keep("wait")):
                            _drain_prev(bar0, nb + p0 + 1)
                        _tma_issue(tma_d, tma_s, mBT[b, p0 + 1], g, raw0, bar0, (nb + p0 + 1) & 1)
                    if p0 + 2 < p1:        # block-table entry of page p0 + 2 -> ring slot (p0 + 2) & 1 (async)
                        _bt_ahead(mBT, b, p0 + 2, sBT, atom_bt)
            _wait_raw(bar0, nb + p0)
            st0 = cutlass.Int32(0)        # stage of page p0: 0 (A9 scheme); hi2: the CTA's page counter nb + p0, & 1
            if cutlass.const_expr(_TRACE_HI2):
                st0 = (nb + p0) & 1
            _site_unpack(_TRACE_SITES[0], (), False, p0, p1, sl, ucls, warp, tidx, u_row, u_tok, u_half, g, k4, lane,
                         sRawD, sRawS, bar0, nb + p0, sKV2, st0, sync0)
            if cutlass.const_expr(_TRACE_HI2):
                _mbar_arrive(sync0 + 8 * st0)   # FULL of page p0 (every thread)
            cute.arch.barrier()           # stage st0 complete
            if cutlass.const_expr(PHASE_CLOCKS):
                tl = _phase_clock()
                if lane == 0:
                    sDbg[warp * DBG_SLOTS + 2] = sDbg[warp * DBG_SLOTS + 2] + (tl - tq)
                    sDbg[warp * DBG_SLOTS + 3] = sDbg[warp * DBG_SLOTS + 3] + 1

            for p in cutlass.range(p0, p1, unroll=1):
                s = (p - p0) & 1          # stage holding page p
                rq = nb + p               # fetch number of page p: raw buffer rq & 1 held it (consumed); page p + 1 is
                                          # fetch rq + 1 (buffer rq & 1 ^ 1), page p + 2 goes to buffer rq & 1
                if cutlass.const_expr(_TRACE_HI2):
                    s = rq & 1            # hi2: the CTA's page counter, continuous over units (FULL / EMPTY phases)
                if cutlass.const_expr(PHASE_CLOCKS):
                    t0 = _phase_clock()
                    tw = cutlass.Int32(0)
                    if cutlass.const_expr(CHAIN_CLOCKS):
                        if lane == 0:
                            sDbg[warp * DBG_SLOTS + 15] = t0
                if cutlass.const_expr(_TRACE_HI2):
                    # ---- hi2 hand-over in: page p is in stage s once FULL[s] phase (rq >> 1) & 1 has completed (every
                    #      unpacker's stage writes and raw-buffer reads of page p done; the TMA below reuses that raw
                    #      buffer). Classes without unpack jobs arrive on FULL of page p + 1 here.
                    _mbar_poll(sync0 + 8 * s, (rq >> 1) & 1)
                    if cutlass.const_expr(_nojob_mask() == 15):
                        if p + 1 < p1:
                            _mbar_arrive(sync0 + 8 * (s ^ 1))
                    elif cutlass.const_expr(_nojob_mask() != 0):
                        if ((cutlass.Int32(_nojob_mask()) >> ucls) & 1) != 0:
                            if p + 1 < p1:
                                _mbar_arrive(sync0 + 8 * (s ^ 1))
                # ---- issue (one thread): raw bytes of page p + 2 -> raw buffer rq & 1 (TMA); its block-table entry
                #      was copied to the ring one page ago (4-B cp.async, complete by now); the entry of page p + 3
                #      -> the other ring slot. The entry never sits in a register across the page (A7 spilled it to
                #      the stack right after its load: the warp waited for the load at the top of every page).
                if cutlass.const_expr(_diag_keep("fetch")):
                    if issuer:
                        if p + 2 < p1:
                            if cutlass.const_expr(not _diag_keep("wait")):
                                _drain_prev(bar0, rq + 2)
                            cute.arch.cp_async_wait_group(0)
                            if cutlass.const_expr(_diag_keep("dram")):
                                _tma_issue(tma_d, tma_s, sBT[(p + 2) & 1], g, raw0, bar0, rq & 1)
                            else:                  # ablation "dram": always page c (one per CTA, L2-resident; timing
                                _tma_issue(tma_d, tma_s, c + cutlass.Int32(0) * sBT[(p + 2) & 1], g, raw0, bar0,
                                           rq & 1)  # only, needs NP > NC)
                            if p + 3 < p1:
                                _bt_ahead(mBT, b, p + 3, sBT, atom_bt)
                if cutlass.const_expr(PHASE_CLOCKS):
                    ta = _phase_clock()
                # ---- jobs before the multiply: unpack page p + 1 (raw buffer s ^ 1) -> stage s ^ 1
                if cutlass.const_expr(PHASE_CLOCKS and _diag_keep("unpack") and len(_TRACE_SITES[1]) > 0):
                    tw = tw + _diag_wait(_site_mask(_TRACE_SITES[1]), ucls, p + 1 < p1, bar0, rq + 1)
                if cutlass.const_expr(_diag_keep("unpack") and len(_TRACE_SITES[1]) > 0):
                    _site_unpack(_TRACE_SITES[1], _last_masks(1), True, p + 1, p1, sl, ucls, warp, tidx, u_row,
                                 u_tok, u_half, g, k4, lane, sRawD, sRawS, bar0, rq + 1, sKV2, s ^ 1, sync0)
                if cutlass.const_expr(PHASE_CLOCKS):
                    tb = _phase_clock()

                sKVs = sKV2[None, None, s]
                # slot 0: a whole tile (64 keys) or nothing
                if cutlass.const_expr(_diag_keep("multiply")):
                    if p * PAGE <= lastq[0]:
                        if cutlass.const_expr(_TRACE_HI2):   # hi2: the high warps wait for EMPTY of page p - 1
                            if warp >= NUM_WARPS // 2:
                                _wait_empty(sync0, rq + 1)
                        _piece_mma(PAGE, 0, cutlass.Int32(0), p, lastq[0], sKVs, tSrQ[0], acc_O[0], m_run, l_run,
                                   tiled_mma, thr_mma, thr_copy_K, thr_copy_V, copy_K, copy_V, dbgT)
                # ---- jobs between the slot-0 and the slot-1 multiply
                if cutlass.const_expr(PHASE_CLOCKS and _diag_keep("unpack") and len(_TRACE_SITES[2]) > 0):
                    tw = tw + _diag_wait(_site_mask(_TRACE_SITES[2]), ucls, p + 1 < p1, bar0, rq + 1)
                if cutlass.const_expr(_diag_keep("unpack") and len(_TRACE_SITES[2]) > 0):
                    _site_unpack(_TRACE_SITES[2], _last_masks(2), True, p + 1, p1, sl, ucls, warp, tidx, u_row,
                                 u_tok, u_half, g, k4, lane, sRawD, sRawS, bar0, rq + 1, sKV2, s ^ 1, sync0)
                # slot 1: a whole tile, a half (32 keys) or a quarter (16 keys) of one; nk1 is warp-uniform
                if cutlass.const_expr(_diag_keep("multiply")):
                    if p * PAGE <= lastq[1]:
                        if nk1 == PAGE:
                            _piece_mma(PAGE, 1, cutlass.Int32(0), p, lastq[1], sKVs, tSrQ[1], acc_O[1], m_run, l_run,
                                       tiled_mma, thr_mma, thr_copy_K, thr_copy_V, copy_K, copy_V, dbgT)
                        elif nk1 == 32:
                            _piece_mma(32, 1, kb1, p, lastq[1], sKVs, tSrQ[1], acc_O[1], m_run, l_run,
                                       tiled_mma, thr_mma, thr_copy_K, thr_copy_V, copy_K, copy_V, dbgT)
                        else:
                            _piece_mma(16, 1, kb1, p, lastq[1], sKVs, tSrQ[1], acc_O[1], m_run, l_run,
                                       tiled_mma, thr_mma, thr_copy_K, thr_copy_V, copy_K, copy_V, dbgT)
                if cutlass.const_expr(PHASE_CLOCKS):
                    tc = _phase_clock()
                # ---- jobs after the multiply
                if cutlass.const_expr(PHASE_CLOCKS and _diag_keep("unpack") and len(_TRACE_SITES[3]) > 0):
                    tw = tw + _diag_wait(_site_mask(_TRACE_SITES[3]), ucls, p + 1 < p1, bar0, rq + 1)
                if cutlass.const_expr(_diag_keep("unpack") and len(_TRACE_SITES[3]) > 0):
                    _site_unpack(_TRACE_SITES[3], _last_masks(3), True, p + 1, p1, sl, ucls, warp, tidx, u_row,
                                 u_tok, u_half, g, k4, lane, sRawD, sRawS, bar0, rq + 1, sKV2, s ^ 1, sync0)
                if cutlass.const_expr(PHASE_CLOCKS):
                    td = _phase_clock()
                if cutlass.const_expr(_TRACE_HI2):
                    _mbar_arrive(sync0 + 8 * (2 + s))   # hi2 hand-over out: this thread's reads of stage s are done
                else:
                    cute.arch.barrier()               # stage s ^ 1 complete, every read of stage s done
                if cutlass.const_expr(PHASE_CLOCKS):
                    te = _phase_clock()
                    if lane == 0:
                        dq = warp * DBG_SLOTS
                        sDbg[dq + 4] = sDbg[dq + 4] + (tb - ta)      # jobs before (incl. their cp.async wait)
                        sDbg[dq + 5] = sDbg[dq + 5] + (tc - tb)      # multiply (incl. jobs between the slots)
                        sDbg[dq + 6] = sDbg[dq + 6] + (td - tc)      # jobs after
                        sDbg[dq + 7] = sDbg[dq + 7] + (te - td)      # page barrier wait
                        sDbg[dq + 8] = sDbg[dq + 8] + (ta - t0)      # fetch issue (+ block-table read)
                        sDbg[dq + 9] = sDbg[dq + 9] + tw             # wait for the bytes of page p + 1
            if cutlass.const_expr(_TRACE_HI2):
                # hi2: the unit's one CTA barrier after its pages (A9's last page barrier): every read of both stages
                # and raw buffers is done and every FULL / EMPTY phase of the unit's pages has completed; the piece
                # merge below and the next unit's prologue may reuse them.
                cute.arch.barrier()
            if cutlass.const_expr(PHASE_CLOCKS):
                if lane == 0:
                    dbase = warp * DBG_SLOTS
                    sDbg[dbase + 0] = sDbg[dbase + 0] + (p1 - p0)
                    sDbg[dbase + 1] = sDbg[dbase + 1] + (_phase_clock() - tl)
            # -------------------------------------------------------------- A5: merge the pieces of a cut token
            # Every read of the stages is done (last page barrier; hi2: the unit's barrier above): they hold one record per warp (68 x 32 fp32,
            # lane-major) for the slot-1 piece of that warp. A non-owner piece (key offset > 0) stores its O, m, l;
            # the owner (offset 0, same lane = same rows and dims) folds them in in increasing warp order.
            if has_pieces == 1:
                if nk1 < PAGE:
                    if kb1 > 0:
                        for v in cutlass.range_constexpr(NOV):     # the slot's 64 O values per lane
                            sScr[warp, v, lane] = acc_O[1][v]
                        sScr[warp, 64, lane] = m_run[2]
                        sScr[warp, 65, lane] = m_run[3]
                        sScr[warp, 66, lane] = l_run[2]
                        sScr[warp, 67, lane] = l_run[3]
                cute.arch.barrier()
                if nk1 < PAGE:
                    if kb1 == 0:
                        npart = PAGE // nk1 - 1           # partners: warps warp + 1 .. warp + npart
                        M0 = m_run[2]
                        M1 = m_run[3]
                        for k1 in cutlass.range(1, npart + 1, unroll=1):
                            M0 = cute.arch.fmax(M0, sScr[warp + k1, 64, lane])
                            M1 = cute.arch.fmax(M1, sScr[warp + k1, 65, lane])
                        f0 = cutlass.Float32(0.0)         # a piece that saw no visible key weighs exactly 0
                        f1 = cutlass.Float32(0.0)
                        if m_run[2] > cutlass.Float32(NEG_INF):
                            f0 = cute.math.exp2((m_run[2] - M0) * SCALE_LOG2)
                        if m_run[3] > cutlass.Float32(NEG_INF):
                            f1 = cute.math.exp2((m_run[3] - M1) * SCALE_LOG2)
                        l_run[2] = l_run[2] * f0
                        l_run[3] = l_run[3] * f1
                        acc_m = acc_O[1]
                        for v in cutlass.range_constexpr(NOV):
                            if ((v >> 1) & 1) == 0:
                                acc_m[v] = acc_m[v] * f0
                            else:
                                acc_m[v] = acc_m[v] * f1
                        for k1 in cutlass.range(1, npart + 1, unroll=1):
                            wp = warp + k1
                            mp0 = sScr[wp, 64, lane]
                            mp1 = sScr[wp, 65, lane]
                            g0 = cutlass.Float32(0.0)
                            g1 = cutlass.Float32(0.0)
                            if mp0 > cutlass.Float32(NEG_INF):
                                g0 = cute.math.exp2((mp0 - M0) * SCALE_LOG2)
                            if mp1 > cutlass.Float32(NEG_INF):
                                g1 = cute.math.exp2((mp1 - M1) * SCALE_LOG2)
                            l_run[2] = l_run[2] + g0 * sScr[wp, 66, lane]
                            l_run[3] = l_run[3] + g1 * sScr[wp, 67, lane]
                            for v in cutlass.range_constexpr(NOV):
                                if ((v >> 1) & 1) == 0:
                                    acc_m[v] = acc_m[v] + g0 * sScr[wp, v, lane]
                                else:
                                    acc_m[v] = acc_m[v] + g1 * sScr[wp, v, lane]
                        m_run[2] = M0
                        m_run[3] = M1
                cute.arch.barrier()               # the next unit's prologue overwrites a stage
            # -------------------------------------------------------------- finish the unit or write its piece
            for sf in cutlass.range_constexpr(SLOTS):
                jf = j0
                if cutlass.const_expr(sf == 1):
                    jf = j1
                fin = cutlass.Int32(0)
                if jf >= 0:
                    fin = cutlass.Int32(1)
                if cutlass.const_expr(sf == 1):
                    if kb1 > 0:                   # a non-owner piece: its token is finished by the owner
                        fin = cutlass.Int32(0)
                if fin == 1:
                    lf0 = l_run[2 * sf]
                    lf1 = l_run[2 * sf + 1]
                    for off2 in cutlass.range_constexpr(1, 3):
                        lf0 = lf0 + cute.arch.shuffle_sync_bfly(lf0, off2)
                        lf1 = lf1 + cute.arch.shuffle_sync_bfly(lf1, off2)
                    acc_fin = acc_O[sf]
                    if whole == 1:
                        inv0 = cutlass.Float32(1.0) / lf0
                        inv1 = cutlass.Float32(1.0) / lf1
                        for i2 in cutlass.range_constexpr(cute.size(acc_fin)):
                            if ((i2 >> 1) & 1) == 0:
                                acc_fin[i2] = acc_fin[i2] * inv0
                            else:
                                acc_fin[i2] = acc_fin[i2] * inv1
                        rO = cute.make_rmem_tensor_like(acc_fin, cutlass.BFloat16)
                        rO.store(acc_fin.load().to(cutlass.BFloat16))
                        gO = cute.local_tile(mO[b * T + jf, None, None], (G, D), (g, 0))
                        cute.autovec_copy(rO, thr_mma.partition_C(gO))
                    else:
                        widx = (c * 2 + slot) * T + jf
                        cute.autovec_copy(acc_fin, thr_mma.partition_C(mWO[widx, None, None]))
                        if lane % 4 == 0:
                            r0 = lane // 4
                            mWML[widx, r0, 0] = m_run[2 * sf]
                            mWML[widx, r0, 1] = lf0
                            mWML[widx, r0 + 8, 0] = m_run[2 * sf + 1]
                            mWML[widx, r0 + 8, 1] = lf1
    if cutlass.const_expr(not _diag_keep("wait")):   # ablation "wait": no TMA in flight at exit
        if st < en:
            if issuer:
                _drain_prev(bar0, en - st + 1)
                _drain_prev(bar0, en - st)
    if cutlass.const_expr(PHASE_CLOCKS):
        cute.arch.barrier()
        if tidx < NUM_WARPS * DBG_SLOTS:   # rows NC*2*T + DBG_ROWS c .. of the (enlarged) workspace
            mWML[NC * 2 * T + DBG_ROWS * c + tidx // (2 * G), (tidx // 2) % G, tidx % 2] = cutlass.Float32(sDbg[tidx])


@cute.kernel
def _merge_kernel(
    mWO: cute.Tensor,   # (NC*2*T, 16, 128) fp32
    mWML: cute.Tensor,  # (NC*2*T, 16, 2) fp32
    mSL: cute.Tensor,   # (B,) int32
    mO: cute.Tensor,    # (B*T, 32, 128) bf16
    B: cutlass.Int32,
    T: cutlass.Int32,
    NC: cutlass.Int32,
):
    tidx, _, _ = cute.arch.thread_idx()
    bj, g, _ = cute.arch.block_idx()
    b = bj // T
    j = bj - b * T

    smem = SmemAllocator()
    sIncl = smem.allocate_tensor(cutlass.Int32, cute.make_layout(MAX_B), 16)
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(NUM_WARPS), 16)
    _page_prefix(mSL, B, sIncl, sWarp, tidx)
    cute.arch.barrier()

    S = sIncl[B - 1]
    W = 2 * S
    pre = cutlass.Int32(0)
    if b > 0:
        pre = sIncl[b - 1]
    U0 = g * S + pre
    U1 = g * S + sIncl[b]
    # CTA holding step U0: the largest c with floor(c * W / NC) <= U0
    c_first = cutlass.Int32((cutlass.Int64(U0 + 1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W))
    if U1 > _share_start(c_first + 1, W, NC):          # the unit was cut: merge its pieces
        c_last = cutlass.Int32((cutlass.Int64(U1) * cutlass.Int64(NC) - 1) // cutlass.Int64(W))
        row = tidx // (D // MERGE_VEC)
        cblk = tidx % (D // MERGE_VEC)
        rM = cute.make_rmem_tensor((1,), cutlass.Float32)
        rL = cute.make_rmem_tensor((1,), cutlass.Float32)
        acc = cute.make_rmem_tensor((MERGE_VEC,), cutlass.Float32)
        ro = cute.make_rmem_tensor((MERGE_VEC,), cutlass.Float32)
        rM.fill(NEG_INF)
        rL.fill(0.0)
        acc.fill(0.0)
        for cc in cutlass.range(c_first, c_last + 1, unroll=1):     # pass 1: the row max over the pieces
            sc = _share_start(cc, W, NC)
            if sc < _share_start(cc + 1, W, NC):
                slot = cutlass.Int32(1)
                if U0 < sc:
                    slot = cutlass.Int32(0)
                widx = (cc * 2 + slot) * T + j
                rM[0] = cute.arch.fmax(rM[0], mWML[widx, row, 0])
        mx = rM[0]
        for cc in cutlass.range(c_first, c_last + 1, unroll=1):     # pass 2: weighted sums, fixed order
            sc = _share_start(cc, W, NC)
            if sc < _share_start(cc + 1, W, NC):
                slot = cutlass.Int32(1)
                if U0 < sc:
                    slot = cutlass.Int32(0)
                widx = (cc * 2 + slot) * T + j
                mc = mWML[widx, row, 0]
                f = cutlass.Float32(0.0)                      # a piece with no visible key weighs exactly 0
                if mc > cutlass.Float32(NEG_INF):
                    f = cute.math.exp2((mc - mx) * SCALE_LOG2)
                rL[0] = rL[0] + f * mWML[widx, row, 1]
                cute.autovec_copy(cute.local_tile(mWO[widx, row, None], (MERGE_VEC,), (cblk,)), ro)
                for i in cutlass.range_constexpr(MERGE_VEC):
                    acc[i] = acc[i] + f * ro[i]
        inv = cutlass.Float32(1.0) / rL[0]
        for i in cutlass.range_constexpr(MERGE_VEC):
            acc[i] = acc[i] * inv
        rb = cute.make_rmem_tensor((MERGE_VEC,), cutlass.BFloat16)
        rb.store(acc.load().to(cutlass.BFloat16))
        cute.autovec_copy(rb, cute.local_tile(mO[b * T + j, g * G + row, None], (MERGE_VEC,), (cblk,)))


def _tensors(q_ptr, kv_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC):
    # Fixed inner strides (the cache layout is fixed); only the outer extents are runtime values.
    mQ = cute.make_tensor(q_ptr, cute.make_layout((B * T, HQ, D), stride=(HQ * D, D, 1)))
    mO = cute.make_tensor(o_ptr, cute.make_layout((B * T, HQ, D), stride=(HQ * D, D, 1)))
    # kv_pages read in place: one base pointer (int32 words), each part = a fixed offset into the page, page stride
    # PAGE_WORDS for every part; inside a part the dense [64 tokens, 2 KV heads, 64 | 8 bytes] layout of A3.
    data_layout = cute.make_layout((NP, PAGE, HKV, 2, 8), stride=(PAGE_WORDS, HKV * 16, 16, 8, 1))
    scale_layout = cute.make_layout((NP, PAGE, HKV, 2), stride=(PAGE_WORDS, HKV * 2, 2, 1))
    mKd = cute.make_tensor(kv_ptr + OFF_K_DATA // 4, data_layout)
    mKs = cute.make_tensor(kv_ptr + OFF_K_SCALE // 4, scale_layout)
    mVd = cute.make_tensor(kv_ptr + OFF_V_DATA // 4, data_layout)
    mVs = cute.make_tensor(kv_ptr + OFF_V_SCALE // 4, scale_layout)
    mBT = cute.make_tensor(bt_ptr, cute.make_layout((B, MAXP), stride=(MAXP, 1)))
    mSL = cute.make_tensor(sl_ptr, cute.make_layout((B,), stride=(1,)))
    mWO = cute.make_tensor(wo_ptr, cute.make_layout((NC * 2 * T, G, D), stride=(G * D, D, 1)))
    mWML = cute.make_tensor(wml_ptr, cute.make_layout((NC * 2 * T, G, 2), stride=(G * 2, 2, 1)))
    return mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML


@cute.jit
def _split_launch(
    q_ptr: cute.Pointer, kv_ptr: cute.Pointer, bt_ptr: cute.Pointer, sl_ptr: cute.Pointer, o_ptr: cute.Pointer,
    wo_ptr: cute.Pointer, wml_ptr: cute.Pointer,
    B: cutlass.Int32, T: cutlass.Int32, NP: cutlass.Int32, MAXP: cutlass.Int32, NC: cutlass.Int32,
    stream: cuda.CUstream,
):
    mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML = _tensors(
        q_ptr, kv_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC)
    # A8: TMA descriptors over kv_pages in place (uint8 view of the same pointer, encoded on the host per call from
    # the current pointer and NP: no device data read). Dims (byte in the row, token, part K / V, page), strides
    # (1, row, 9216 = V part - K part, 18432 = page); the boxes cover one head's 64 B data rows / the 16 B scale rows
    # of the 64 tokens of both parts of ONE page: a fetch never reads outside the page it names.
    kv8 = cute.recast_ptr(kv_ptr, dtype=cutlass.Uint8)
    gD = cute.make_tensor(kv8 + OFF_K_DATA, cute.make_layout(
        (2 * 64, PAGE, 2, NP), stride=(1, 2 * 64, OFF_V_DATA - OFF_K_DATA, PAGE_BYTES)))
    gS = cute.make_tensor(kv8 + OFF_K_SCALE, cute.make_layout(
        (2 * 8, PAGE, 2, NP), stride=(1, 2 * 8, OFF_V_SCALE - OFF_K_SCALE, PAGE_BYTES)))
    tma_d, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gD,
                                           cute.make_layout((64, PAGE, 2), stride=(1, 64, 64 * PAGE)), (64, PAGE, 2))
    tma_s, _ = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), gS,
                                           cute.make_layout((16, PAGE, 2), stride=(1, 16, 16 * PAGE)), (16, PAGE, 2))
    if cutlass.const_expr(PHASE_CLOCKS):   # diagnostic build: the inferred size missed sDbg (memcheck), state it
        _attn_split_kernel(mQ, tma_d, tma_s, mBT, mSL, mO, mWO, mWML, B, T, NC).launch(
            grid=(NC, 1, 1), block=(NUM_THREADS, 1, 1), smem=96 * 1024, stream=stream)
    else:
        _attn_split_kernel(mQ, tma_d, tma_s, mBT, mSL, mO, mWO, mWML, B, T, NC).launch(
            grid=(NC, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)


@cute.jit
def _merge_launch(
    q_ptr: cute.Pointer, kv_ptr: cute.Pointer, bt_ptr: cute.Pointer, sl_ptr: cute.Pointer, o_ptr: cute.Pointer,
    wo_ptr: cute.Pointer, wml_ptr: cute.Pointer,
    B: cutlass.Int32, T: cutlass.Int32, NP: cutlass.Int32, MAXP: cutlass.Int32, NC: cutlass.Int32,
    stream: cuda.CUstream,
):
    mQ, mKd, mKs, mVd, mVs, mBT, mSL, mO, mWO, mWML = _tensors(
        q_ptr, kv_ptr, bt_ptr, sl_ptr, o_ptr, wo_ptr, wml_ptr, B, T, NP, MAXP, NC)
    _merge_kernel(mWO, mWML, mSL, mO, B, T, NC).launch(
        grid=(B * T, HKV, 1), block=(NUM_THREADS, 1, 1), stream=stream)


_COMPILED = {}
_SM_COUNT = {}


def _sm_count(device):
    """Number of SMs of the device: a property of the card, read once on the host."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


def _contig(x):
    return x if x.is_contiguous() else x.contiguous()


def _prepare(q, kv_pages, block_tables, seq_lens, nc):
    """Shape checks, output + workspace allocation and the launch arguments (shapes only, no tensor values).
    kv_pages is used in place: only its pointer, shape and strides are inspected, it is never copied."""
    B, MAXP = block_tables.shape
    T = q.shape[0] // B
    NP = kv_pages.shape[0]
    assert q.dtype == torch.bfloat16 and tuple(q.shape[1:]) == (HQ, D)
    assert 1 <= T <= MAX_T and q.shape[0] == B * T, (q.shape, B)
    assert 1 <= B <= MAX_B, B
    assert kv_pages.dtype == torch.uint8 and kv_pages.dim() == 2 and kv_pages.shape[1] == PAGE_BYTES, kv_pages.shape
    assert kv_pages.stride(1) == 1 and (NP <= 1 or kv_pages.stride(0) == PAGE_BYTES), kv_pages.stride()
    assert kv_pages.data_ptr() % 16 == 0, "kv_pages must be 16-byte aligned"
    assert NP * PAGE_WORDS < 2 ** 31, NP   # int32 word offsets into the pool (8.6 GB per layer)
    assert block_tables.dtype == torch.int32 and seq_lens.dtype == torch.int32
    q, block_tables, seq_lens = (_contig(t) for t in (q, block_tables, seq_lens))
    dev = q.device
    out = torch.empty((B * T, HQ, D), dtype=torch.bfloat16, device=dev)
    ws_o = torch.empty((nc * 2 * T, G, D), dtype=torch.float32, device=dev)    # partial states, written before read
    ws_ml = torch.empty((nc * 2 * T + (DBG_ROWS * nc if PHASE_CLOCKS else 0), G, 2), dtype=torch.float32, device=dev)
    gm = cute.AddressSpace.gmem
    ptrs = (
        make_ptr(cutlass.BFloat16, q.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, kv_pages.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Int32, block_tables.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.Int32, seq_lens.data_ptr(), gm, assumed_align=4),
        make_ptr(cutlass.BFloat16, out.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, ws_o.data_ptr(), gm, assumed_align=16),
        make_ptr(cutlass.Float32, ws_ml.data_ptr(), gm, assumed_align=16),
    )
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    args = (*ptrs, cutlass.Int32(B), cutlass.Int32(T), cutlass.Int32(NP), cutlass.Int32(MAXP), cutlass.Int32(nc), stream)
    return out, (ws_o, ws_ml), args, (UNPACK_PLAN[T], SYNC_HI2[T])


def _compiled(name, args, cfg=None):
    """B, T, NP, MAXP and NC are runtime arguments; the split kernel is compiled once per distinct configuration
    cfg = (unpack plan, hi2 scheme), a function of T alone (UNPACK_PLAN, SYNC_HI2), the merge kernel once."""
    global _TRACE_SITES, _TRACE_ISSUER, _TRACE_HI2
    key = (name, cfg if name == "split" else None)
    fn = _COMPILED.get(key)
    if fn is None:
        if name == "split":
            plan, _TRACE_HI2 = cfg
            _TRACE_SITES = _plan_sites(plan)
            _TRACE_ISSUER = _issuer_warp(plan)
        fn = cute.compile(_split_launch if name == "split" else _merge_launch, *args)
        _COMPILED[key] = fn
    return fn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self._nc = _sm_count(torch.device("cuda")) if torch.cuda.is_available() else None

    def forward(self, q, kv_pages, block_tables, seq_lens):
        nc = self._nc if self._nc is not None else _sm_count(q.device)
        out, ws, args, cfg = _prepare(q, kv_pages, block_tables, seq_lens, nc)
        _compiled("split", args, cfg)(*args)
        _compiled("merge", args)(*args)
        return out
