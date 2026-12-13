"""Qwen4-35B-A3B routed-expert MoE, prefill (BF16) -- step K14a: K12a with MMA row granularity 16 instead of 32 (no
ldmatrix A / mma.sync for wholly-padding m16 fragments) and no A copies for padding rows.

Step K14a (one lever: tensor-core work on padding rows -- MMA row granularity 32 -> 16).
  Mechanism. Tiles are 32 / 64 / 96 / 128 rows; padding rows (mSorted = -1) are the suffix of an expert's segment, so
  only the tile's last 16 rows can form a wholly-padding m16 fragment. That fragment is fragment mma_m - 1 of warp row
  warps_m - 1. Before the K loop one thread tests the row (bm_rows - 16) (FC1: mSorted < 0 into a shared flag; FC2:
  sPair < 0) and, after the existing sync, the warps of that warp row (warp-uniform: warp index + one shared word,
  make_warp_uniform) run the K loop with mma_m - 1 fragments: per k-block they ldmatrix and mma.sync only fragments
  0 .. mma_m - 2 (prefix views of the same register fragments). Every warp still waits on the full barrier, releases
  the slot and runs the producer step, so the mbarrier protocol is unchanged. Issued MMA rows of a remainder tile =
  its rows rounded up to 16. The accumulators of the skipped fragment stay 0; the epilogue's stores of padding rows
  are already masked, so no output changes. Real rows use the same A / B elements in the same k order: bitwise equal.
  Form: 1 (keep the 4 tile classes, skip per warp) plus two supports:
   - PAD_WARP_ORDER "m_major": in K12a's warp order (warp row = w % wm) the skipping warps of a 2 x 4 grid are warps
     1, 3, 5, 7 -> SMSPs 1 / 3 idle on 0 / 2; m_major (warp row = w // wn) puts them on warps 4..7, one per SMSP.
     Used for the remainder grids only; full 128-row tiles keep K12a's grids and order.
   - PAD128_REMAINDER_GRID: a 128-class tile with 97..112 real rows runs the remainder grid (2 x 4 warps, warp tile
     64 x 32 in both GEMMs) so its last fragment can be skipped; tiles with >= 113 real rows keep the full path.
   - PAD_A_SKIP (the optional lever): padding rows issue no A cp.async (K12a: FC1 copied x row 0 for each padding
     row, FC2 copied the zeroed padding rows of the intermediate); their shared-memory rows in every ring stage are
     zeroed once per tile before the first copy, so every row ldmatrix may read is defined.
  Form 2 (16-row route segments) was not built: it changes route padding, readiness counters and fc2 bookkeeping,
  and Diag B showed per-CTA time hardly depends on tile rows (S2: a 32-row fc1 CTA 57 us, a 128-row one 67 us).
  Rows issued / real rows (both GEMMs, from the tile map; public shapes 2048 / 4096 / 7646 / 8192 / 7646 skewed):
    32-row granularity (K12a)  1.240 1.105 1.067 1.057 1.074   (rows 20320 36224 65248 69280 65664)
    16-row granularity (K14a)  1.105 1.050 1.031 1.027 1.032   (rows 18112 34416 63056 67312 63152)
    tiles with a skipped fragment 138/276 113/396 137/610 123/654 157/645; mma.sync m16n8k16 per 16 rows: FC1 16384,
    FC2 8192 -> fewer mma.sync (millions): FC1 2.26 1.85 2.24 2.02 2.57, FC2 1.13 0.93 1.12 1.01 1.29.
  Resources (cubin, cuFuncGetAttribute / occupancy API), K12a -> K14a: FC1 128 -> 128 registers, FC2 126 -> 124,
    0 spill / local memory, 49920 B dynamic shared memory per CTA (+16 B flag), 2 CTAs and 16 warps per SM, both.
  Measurements (us). Diag B = %globaltimer probe in one Check job, variants interleaved, median of 9, instrumented
  (tot = first fc1 CTA start -> last fc2 CTA end; fc2t = last fc1 end -> last fc2 end):
                 tot                                  fc1                                fc2t
    K12a   943.8 1044.6 1396.6 1417.3 1389.4    659.9 736.9 918.4 918.4 911.9    281.8 307.5 478.8 502.6 481.9
    v1     943.6 1046.2 1398.1 1416.6 1388.0    659.1 738.7 919.9 919.4 909.7    282.8 307.6 477.7 503.0 479.2
    v3     944.6 1045.4 1395.7 1412.9 1386.5    656.3 739.7 918.3 913.6 908.5    288.3 304.6 478.2 505.4 478.9
    v3c    942.0 1049.5 1357.5 1403.9 1357.9    649.9 742.0 881.3 902.2 879.0    293.3 306.9 478.4 504.8 480.6
    (v1 = form 1, K12a warp order; v3 = + m_major + padded-128 remainder grid; v3c = v3 + PAD_A_SKIP = this file)
    Summed fc2 CTA busy time (ms) K12a -> v3c: 101.9 / 116.3 / 178.1 / 188.2 / 179.4 -> 101.3 / 115.5 / 174.4 /
    183.1 / 174.6 (-1..-3 %): remainder fc2 CTAs get 3..5 % faster, but fc2 ends at the readiness/tail of fc1.
  Atrex full Evaluate, form 1 only (v1, one run): 900.8 1003.8 1416.0 1486.3 1458.5 geomean 1226.53 (K12a incumbent
    record: 903.7 1004.5 1423.9 1443.3 1464.5 geomean 1222.64) -- within run-to-run noise.
  Conclusion: skipping padding MMA rows alone does not move end-to-end time (both GEMMs are bound by streaming the
  B operand (weights) per tile, not by tensor issue); the saving that measures is the padding rows' A traffic
  (v3c: fc1 -37 / -16 / -33 us on 7646 / 8192 / 7646 skewed, tot -2.8 / -0.9 / -2.3 %; ~0 on 2048 / 4096).
  Next levers: cut B (weight) bytes per M row -- one weight tile feeding 2 M tiles (2-CTA cluster + DSMEM multicast,
  or BM 256 for hot experts); fewer / cheaper remainder tiles (the fixed per-tile B stream dominates a 32-row tile);
  FC1 at 2048 is near the weight-stream bound.

Step K12a: K10a with fc2 at 256 threads per CTA (8 warps, 2 x 4) instead of 128 (4 warps, 2 x 2).

Step K12a (one lever: fc2 resident warps per SM -- warp slots / register file).
  K10a's fc2 ran 128 threads, warp tile 64 x 64 (128 fp32 accumulators per thread), no launch bound: 188 registers,
  2 CTAs / SM (shared memory: 49.9 KB per CTA) = 8 warps per SM of 48. While a CTA waited on a ring stage or ran its
  epilogue (bf16 pack, packed per-slot stores, fence, last-arriver sum) little else on the SM could issue. Now fc2 has
  256 threads, 2 (M) x 4 (N) warps, warp tile 64 x 32 (64 accumulators per thread; per k-block 16 A + 8 B fragment
  registers), launch bound 2 CTAs / SM -> ptxas register cap 65536 / (256 x 2) = 128: 2 CTAs x 8 warps = 16 warps per
  SM. Same 128 x 128 CTA tile, BLOCK_K 32, 3-stage ring, shared-memory size (49920 B), mbarrier scheme (full count =
  threads, empty count = warps), tile order, PDL/readiness overlap and epilogue arithmetic.
  Remainder tiles (32 / 64 / 96 rows) use 2 x 4 warps too (warp tile (rows / 2) x 32; K10a: 1 x 4, rows x 32). With
  256 threads one cp.async step covers 64 rows, which does not divide 32- or 96-row tiles, so (as fc1 already does)
  only the first 128 threads copy those tiles' A rows (32 rows per step); every thread still copies B and arrives on
  the full barrier. Each output element is still accumulated by one thread over K in the seed's order (kt, then k-block
  0 / 1, mma.sync m16n8k16 on the same A / B elements), so the output is bitwise unchanged.
  Forms tried (Atrex full Evaluate, us, shapes 2048 / 4096 / 7646 / 8192 / 7646 skewed; one run each):
    K10a seed  128 thr, 2 x 2, 64 x 64            906.6 1010.7 1439.7 1514.9 1450.5   geomean 1237.2
    256 thr, 2 x 4, warp tile 64 x 32 (this)      916.5 1004.9 1423.6 1492.9 1465.9   geomean 1234.7
    256 thr, 4 x 2, warp tile 32 x 64             901.3 1004.6 1424.4 1497.4 1466.3   geomean 1231.4
    512 thr, 4 x 4, warp tile 32 x 32, cap 64 reg 903.6 1016.6 1469.7 1540.5 1459.3   geomean 1248.6  (rejected)

Step K10a: K9b with every DRAM read of w13 / w2 covering whole
contiguous 8 KiB blocks instead of 64-byte row segments (one-time tile-contiguous weight repack). Route, the K9b
PDL/readiness overlap, tile orders, the 128 x 128 CTA tile, BLOCK_K 32, the 3-stage ring, 2 CTAs / SM, thread counts,
warp layouts, the mbarrier scheme, both epilogues' arithmetic and the MMA order along K are K9b's; the B-operand
cp.async copies read the same weight elements into the same shared-memory positions, so the output is bitwise equal.

Step K10a (one lever: weight-read granularity, DRAM burst / page locality).
  K9b read each weight tile row by row in the layout given: per K step, fc1 copied 64 gate rows + 64 up rows x 64 B
  (rows 4096 B apart; the other half of each 128 B line arrived one K step later) and fc2 128 w2 rows x 64 B (rows
  1024 B apart). Now (form 1 of the step brief) each weight is repacked ONCE into tile-contiguous blocks in the order
  the mainloop consumes them:
    w13p[e, bn, kt] = [ gate rows 64 bn .. 64 bn + 63 | up rows 512 + 64 bn .. 512 + 64 bn + 63 ] x cols 32 kt .. +31
                      (128 rows x 32 cols, row-major, 8 KiB contiguous; bn = fc1 N tile 0..7, kt = K tile 0..63)
    w2p[e, bn, kt]  = w2 rows 128 bn .. 128 bn + 127 x cols 32 kt .. 32 kt + 31   (8 KiB contiguous; bn 0..15, kt 0..15)
  so one ring stage's B operand is a single contiguous 8 KiB block (every 128 B line wholly read in one K step, a tile's
  whole K stream is one contiguous 512 KiB (fc1) / 128 KiB (fc2) range). Each warp's cp.async covers 512 contiguous
  bytes (8 rows x 64 B) instead of 8 x 64 B segments 4 KiB / 1 KiB apart. Only the global addresses of the B-operand
  cp.async change: same thread -> (row, 16 B chunk) assignment, same smem layout and Swizzle<2,3,3>.
  The repack is a self-authored CuTe DSL copy kernel pair (repack_w13_kernel, repack_w2_kernel: one 16 B chunk per
  thread), run outside the timed call: Model.forward looks the weight up in _PACKED by (data_ptr, shape, stride,
  dtype, device) and repacks only on a miss (first call with that weight; REPACK_COUNT counts launches). Staleness
  guards: the entry holds a weakref to the source tensor (dead source -> its address may have been reused -> repack;
  the callback also frees the packed copy) and the source's version counter (in-place update -> repack).
  W13_LAYOUT / W2_LAYOUT = "given" restores K9b's reads of that weight (control).

Step K9b (one lever: inter-kernel overlap / dependency scheduling between fc1 and fc2).
  Mechanism. fc2 is launched as a programmatic dependent of fc1 (PDL, launch attribute on the default stream; CUDA
  graph capturable). Every fc1 CTA executes griddepcontrol.launch_dependents at entry, so fc2 CTAs may be scheduled
  once every fc1 CTA has been dispatched -- i.e. during fc1's last wave -- and take the SM slots that retiring fc1
  CTAs free. fc2 never executes griddepcontrol.wait; instead each fc2 tile waits only for its own M tile through a
  per-M-tile integer readiness counter ready[m]:
    route_place   writes ready[t] = 0 next to tile map entry t (every t < max_tiles, every call: no stale counts).
    fc1 tile      (m, bn): epilogue stores (unchanged) -> bar.sync -> thread 0: red.release.gpu.global.add ready[m], 1.
    fc2 tile      (m, bn): thread 0 spins on ld.acquire.gpu.global ready[m] (nanosleep FC2_SPIN_NS between polls)
                  until it reads FC1_N_TILES = 8, before the tile's existing pair-id bar.sync; every intermediate read
                  (cp.async of mInter) comes after that barrier.
  Memory ordering (why fc2 reads complete fc1 rows). The 512 intermediate columns of M tile m are written by exactly
  the 8 fc1 CTAs (m, 0..7). In each, every thread's st.global of its fragment precedes the CTA barrier, which precedes
  thread 0's release add (release is cumulative over the stores the barrier ordered before it, as in CUTLASS's
  semaphore arrive). An fc2 thread 0 that reads 8 with ld.acquire has synchronised with all 8 releases; the following
  bar.sync extends that to every thread of the fc2 CTA, whose cp.async.cg (L2) reads of mInter are therefore ordered
  after all 8 tiles' stores. Route outputs (tile map, pair ids, cnt, zeroed output rows) were complete before fc1
  started (fc1 is an ordinary stream-ordered launch), hence before any fc2 CTA started. Counters are 0..8 integers
  (values never touch the arithmetic); the next call's route_hist is an ordinary launch, so it waits for both fc1
  and fc2 to finish before route_place re-zeroes the counters.
  No deadlock: a waiting fc2 CTA exists only after every fc1 CTA has executed launch_dependents, i.e. every fc1 CTA
  is resident or finished; fc1 never waits on fc2, so every awaited counter reaches 8. Tiles with no work (tile map
  -1) neither increment nor wait. No cooperative launch, no grid barrier, no extra stream, no host sync.
  fc1 tile order. FC1_ORDER = "n_fastest" (grid (8, max_tiles): the 8 N tiles of an M tile adjacent) was measured and
  rejected: fc1 alone became 13-113 us slower (K9b n0 vs K8a). Hypothesis (unverified -- Nsight counters are not
  readable in the job sandbox): a token's 8 expert uses are then spread over the whole fc1 run in expert order, so its
  x row is evicted from L2 between uses, while the seed's M-fastest order keeps them within one N sweep. The seed
  order needs no change for this lever: fc2 CTAs only get slots as fc1's last-wave CTAs (N tile 7, ascending M) retire,
  in the same ascending-M order as fc2's own N tile 0 sweep, so the fc2 tile that takes a freed slot almost always
  finds its M tile complete.
  Measured (Atrex full Evaluate, us, shapes 2048 / 4096 / 7646 / 8192 / 7646 skewed):
    K8a seed                         936.0 1060.2 1531.9 1598.8 1578.2   geomean 1308.5
    m0  seed order, no overlap       935.3 1063.7 1533.2 1600.0 1579.2   geomean 1309.7  (scaffolding only: control)
    n0  N-fastest fc1, no overlap    948.8 1111.5 1585.9 1656.7 1691.3   geomean 1362.0
    n1  N-fastest fc1 + overlap      924.5 1068.1 1558.7 1628.1 1648.0   geomean 1328.0
    m1  seed order + overlap (this)  922.5 1026.6 1508.8 1570.9 1552.5   geomean 1283.6

Step K8a: K7b with FC2's mainloop synchronised by per-stage full/empty mbarriers (FC2 mainloop only).

Step K8a (one lever: FC2 mainloop synchronisation; K6a's FC1 mechanism applied to FC2). K7b's FC2 took, per K tile,
one cp.async.wait_group (each thread's own copies of tile kt) + one bar.sync over the block's 128 threads, which both
published tile kt and retired the slot of tile kt-1 (16 block-wide rendezvous per tile, K = 512). Now each of the
STAGES ring slots has two mbarriers in FC2's shared memory (48 B in the launch's 256 B slack; size and 2 CTAs / SM
unchanged):
  full[s]   init count = 128 (every thread): after issuing its 16 B cp.async copies of K tile nk into slot s, each
            thread executes cp.async.mbarrier.arrive.noinc full[s]; consumers spin on mbarrier.try_wait.parity full[s]
            (acquire, no suspend-time hint; K3b measured the 10 ms hint of cute.arch.mbarrier_wait as slower).
  empty[s]  init count = 4 (one per warp): after its last ldmatrix of slot s (bar.warp.sync orders the 32 lanes'
            reads), lane 0 of each warp arrives (release). The all-thread producer step for K tile kt+2 waits on
            empty[(kt-1) % 3] before re-filling the slot.
FC2_PRODUCE_AT = "mid" (as FC1): the producer step runs after tile kt's kb1 ldmatrix + slot release and before the kb1
MMAs. Barriers per K tile: K7b 1 bar.sync (128 threads) + 1 wait_group + 1 commit_group per thread; K8a 0 bar.sync,
0 wait_group: 1 full wait per thread, 1 bar.warp.sync + 1 elected empty arrive per warp, 1 cp.async->mbarrier arrive
per thread (K tiles 0..13 issue tiles 2..15) and 1 empty wait per thread (K tiles 1..13). The bar.sync that publishes
the pair ids also publishes the mbarrier init; the epilogue's barriers are unchanged.
Measured alternatives (Atrex full Evaluate / ABBA): producer at "top" (the K7b position) and "bottom" (after both
MMAs) were no better than K7b; a dedicated producer warp (160 threads, launch bound 2 CTAs / SM, 4 MMA warps only
consuming) was ~0.9% slower than "mid". A 4-deep ring does not fit 2 CTAs / SM (4 x 16 KiB + 0.6 KiB = 65.4 KiB per
CTA), so STAGES stays 3.

Step K7b (one lever: the route kernel's serial phase). The route kernel was K6a's; fc1, fc2, the tile map format, the
sorted-row layout and the launch shapes of the GEMMs were K6a's, so the output was bitwise equal.

Step K7b (one lever: the route kernel's serial phase). K3a..K6a routed with ONE 1024-thread block: a shared-memory
atomic histogram over all n x 8 ids (60 dependent global-load rounds at n = 7646), a 256-step serial scan by thread 0,
one thread per expert for padding rows and tiles, and a second 60-round pass scattering pair ids (Nsight Compute,
K6a: 50.7 us at 7646 tokens with 0.9% of the SMs' cycles active). Now two kernels, one token per thread:
  route_hist_kernel   ceil(n / 256) blocks x 256 threads: each thread loads its token's 8 ids (32 B), the block
                      builds a 256-bin shared-memory histogram and writes hist[b, :]; each thread also does K4a's
                      cnt[t, bn] = 8 - (valid slots) initialisation (and zero row) for its token.
  route_place_kernel  ceil(n / 256) blocks x 256 threads (thread = token for the ids, = expert for the scan): every
                      block reduces the whole hist redundantly (<= 32 rows, all loads in flight): total[e] and its own
                      prefix[b, e] = rows of e in blocks < b; warp-shuffle exclusive scans of the padded rows and the
                      tile counts give start[e] / tstart[e]; pair id p = token * 8 + slot goes to
                      start[e] + prefix[b, e] + (shared-memory atomic rank inside the block). Block e mod nb writes
                      expert e's padding rows (-1); the tile map is split over the blocks (expert found by binary
                      search over the tile starts; -1 past the used tiles).
Counts, segment starts, padding, the tile map and cnt are exactly K6a's; only the order of pair ids inside one expert
segment differs, which K6a already left to shared-memory atomic order (rows are computed independently and the final
sum runs in slot order k = 0..7), so the output is bitwise unchanged. RT_USE_PDL launches route_place with
programmatic dependent launch (its ids are loaded before griddepcontrol.wait, hist after it).
Extra buffer: hist (ceil(n / 256) x 256 int32), fully rewritten on every call.

Step K6a (one lever: FC1 mainloop synchronisation). K5a's FC1 took one bar.sync per K tile (64 per tile): every warp
waited there for the slowest warp of the block (the cp.async.wait_group of every thread, then the barrier, retired the
previous tile's slot). Now each of the STAGES ring slots has two mbarriers in shared memory (48 B in the launch's
256 B slack; the shared-memory size and 2 CTAs / SM are unchanged):
  full[s]   init count = 256 (every thread): after issuing its 16 B cp.async copies of a K tile into slot s, each
            thread executes cp.async.mbarrier.arrive.noinc full[s]; the phase completes when ALL threads' copies of
            that tile have landed. Consumers spin on mbarrier.try_wait.parity full[s] (acquire; no suspend-time hint).
  empty[s]  init count = 8 (one per warp): after its last ldmatrix of slot s (a warp barrier orders the 32 lanes'
            reads), lane 0 of each warp arrives (release). The all-thread producer step for K tile kt+STAGES-1 waits on
            empty[(kt-1) % STAGES] (the slot's previous tile, kt-1) before re-filling the slot.
Barriers per K tile: K5a 1 bar.sync (block-wide, 256 threads) + 1 cp.async.wait_group per thread; K6a 0 bar.sync,
0 wait_group; 1 full wait per thread, 1 empty arrive per warp, 1 cp.async->mbarrier arrive per thread, 1 empty wait
per thread (from the 4th K tile on). The one remaining bar.sync per tile publishes the row ids and the mbarrier init.
A warp is no longer held until every warp has finished all of tile kt-1: it needs tile kt's data and, for its
producer step, only that every warp has finished READING tile kt-1 (ldmatrix), not its MMAs.
FC1_PRODUCE_AT chooses where in iteration kt the producer step runs (see its comment).

Step K5a: K4a with FC2's per-slot stores packed, one 32-bit
st.global per pair of adjacent bf16 columns of an mma.sync C fragment instead of one 2-byte store per accumulator
element (half the store instructions; the rest of K4a, including the last-arriver epilogue, is unchanged).

Step K4a: K3a with the finalize pass fused into FC2 by a
deterministic "last arriver sums" epilogue (rung 3: no separate pass re-reading every per-slot row from DRAM).

  out[t] = sum_k topk_weights[t, k] * ( w2[e] @ ( silu(w13[e, :512] @ x[t]) * (w13[e, 512:] @ x[t]) ) ),  e = topk_ids[t, k]

Every GPU computation below is a self-authored CuTe DSL kernel (nvidia-cutlass-dsl 4.8.0). torch is used only to
allocate the output and scratch buffers and to read the current CUDA stream; no torch math runs in forward().

Kernels launched per call (all on the current stream, one compiled launch plan for every n):
  1. route_hist_kernel, route_place_kernel (step K7b, above): per-expert row counts, their
                      exclusive prefix sum padded to a multiple of ROW_GRANULE = 32 rows, the per-expert list of pair
                      ids p = token * 8 + slot (sorted by expert, padding rows = -1), the M-tile map: tile t -> (first
                      sorted row, expert, row class) packed in one int32 (-1 = no work), and the 16 arrival counters
                      cnt[t, bn] = 8 - (valid slots of t) per token (output row zeroed for a token with no valid slot).
  2. fc1_kernel       grid (max_m_tiles, 8) (K9b: + readiness release per tile, PDL trigger at entry). Gathers its token rows straight from x by index, multiplies
                      by the matching 64 gate rows and 64 up rows of w13[e] (two accumulators), applies silu(gate) * up
                      in the epilogue and writes the bf16 intermediate in sorted-row order.
  3. fc2_kernel       grid (max_m_tiles, 16), K9b: PDL launch + per-tile readiness wait. intermediate @ w2[e]^T for the tile's rows (K8a: mbarrier-synchronised
                      mainloop); the epilogue writes each row to the per-(token, slot) buffer row p (bf16), skipping
                      padding rows (unchanged), then runs the K4a last-arriver sum below.
  (K3a's finalize_kernel, grid n, is gone.)

Step K4a (one lever: remove the finalize pass's DRAM round trip). After its per-slot stores, every fc2 thread issues
fence.acq_rel.gpu and the block synchronises (release of the tile's 128 x 128 bf16 slot rows). One thread per tile
row then adds 1 to the integer counter cnt[token, bn] (atom.add.relaxed.gpu). The add that returns 7 is the token's
last slot for this N tile: all 8 slot rows of (token, bn) are written and released, so the block compacts those
tokens into shared memory (fence.acq_rel.gpu + barrier as the acquire side) and sums them right away, 16 threads per
token row, each 16 B (8 columns): acc = 0; for k = 0..7: if ids[t, k] >= 0: acc = acc + w[t, k] * float(slot[t, k]);
out = bf16(acc) -- exactly finalize's fp32 expression and slot order, so the output is bitwise equal to K3a. The
8 slot rows were written moments earlier in the same N-tile sweep, so they are read from L2, not DRAM.
Determinism: the integer atomics only decide WHICH block sums a token row, never the values or their order.
Extra buffer: cnt (n x 16 int32 = 64 n bytes), re-initialised by the route on every call (CUDA-graph safe).
fc2's shared memory stays K3a's 49.9 KB launch size (the 16 B list counter fits in its 256 B slack): 2 CTAs / SM.

Mainloop (FC2 until K7b, FC1 until K5a; see K6a / K8a above for the mbarrier version): a STAGES-deep cp.async ring global->shared (16 B per copy). A prologue
fills STAGES-1 slots (one commit group per K tile); each K iteration waits for its tile (wait_group STAGES-2), takes
ONE barrier, issues the loads for K tile kt+STAGES-1 into the slot freed by tile kt-1, then runs ldmatrix
shared->registers and mma.sync m16n8k16 BF16->FP32 on tile kt while the later tiles' loads are in flight.
BLOCK_N 128, BLOCK_K 32, STAGES 3, K-major Swizzle<2,3,3> shared-memory tiles (bank-conflict free ldmatrix and
16 B cp.async stores); 3 x (128 + 128) x 32 bf16 = 48 KiB of ring + 512 B of row ids per CTA, 2 CTAs per SM.

Step K3a (one lever: M-tile granularity per expert). K2 padded every expert's row segment to a multiple of 128 and
both GEMMs multiplied the padding rows (real routing: 2.16x the real rows at n = 2048, 1.28x at 7646). Now an expert
with c rows gets floor(c / 128) full 128-row tiles plus, when r = c mod 128 > 0, ONE remainder tile of
roundup(r, 32) rows (class 32, 64 or 96; r > 96 keeps a 128-row tile). The tile count per expert is unchanged
(ceil(c / 128)), so every tile still streams the same weight slice once (same L2 -> SM weight traffic as K2); only
the padding rows' MMAs and A loads are dropped: MMA rows issued = roundup(c, 32) per expert. One launch per GEMM
serves all classes: the block reads its tile's class and runs one of four compile-time specialisations of the same
mainloop. 128-row tiles run exactly K2's code (FC1 4 x 2 warps, warp tile 32 x (32 gate + 32 up); FC2 2 x 2 warps,
warp tile 64 x 64). Remainder tiles keep every warp busy with a re-shaped warp grid: FC1 2 (M) x 4 (N) warps, warp
tile (rows / 2) x (16 gate + 16 up); FC2 1 x 4 warps, warp tile rows x 32. Threads per block, BLOCK_N, BLOCK_K, the
ring, the barrier structure, the epilogue math and the per-element K accumulation order are unchanged, so the
output is bitwise equal to K2. Max M tiles = ceil(8n / 128) + 256 depends only on n (as in K2); blocks whose tile
has no expert do nothing. Deterministic: atomics only decide a row's position inside its expert segment.
"""
import weakref

import torch
import torch.nn as nn

import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import make_ptr
from cutlass._mlir.dialects import llvm as _llvm
import cuda.bindings.driver as cuda

E = 256          # experts
TOPK = 8         # experts per token
H = 2048         # hidden size (FC1 K, FC2 N)
I = 512          # expert intermediate size (FC1 N / 2, FC2 K)

BM = 128         # BLOCK_M (rows of one expert)
BN = 128         # BLOCK_N
BK = 32          # BLOCK_K (K0: 64; halved so a 3-deep ring fits at 2 CTAs per SM)
STAGES = 3       # cp.async ring depth (K0: 1)
# step K2 lever: 8 warps per FC1 block (K1: 4 warps, 2 x 2, 64 x 64 warp tile). Same 128 x 128 block tile; each warp
# owns half the accumulators, so a thread needs about half the registers and 2 blocks x 8 warps fit per SM.
FC1_THREADS = 256
FC1_WARPS = (4, 2)       # warps along (M, N): 4 x 2 -> warp tile 32 rows x (32 gate + 32 up) columns
FC1_MIN_BLOCKS = 2       # launch bound: 2 resident blocks per SM -> ptxas register cap 65536 / (256 x 2) = 128
# step K12a lever (fc2 resident warps): K1..K10a ran fc2 at 128 threads (2 x 2 warps, warp tile 64 x 64, no launch
# bound, 188 registers) = 2 CTAs x 4 warps per SM. Now 256 threads, 2 (M) x 4 (N) warps, warp tile 64 x 32, launch
# bound 2 CTAs / SM (ptxas register cap 65536 / (256 x 2) = 128): 2 CTAs x 8 warps per SM, same 128 x 128 CTA tile.
FC2_THREADS = 256
FC2_WARPS = (2, 4)
FC2_MIN_BLOCKS = 2
HALF_N = BN // 2           # FC1: 64 gate columns + the matching 64 up columns
FC1_N_TILES = I // HALF_N  # 8
FC2_N_TILES = H // BN      # 16
FC1_K_TILES = H // BK      # 64
FC2_K_TILES = I // BK      # 16
# step K7b lever: routing spread over ceil(n / RT_TOK) blocks (K3a: one 1024-thread block did all of it)
RT_THREADS = 256                   # == E: one histogram bin (route_hist) / one expert (route_place) per thread
RT_TOK = RT_THREADS                # tokens per route_hist / route_place block: one token per thread
PLACE_ROWS = 32                    # hist rows route_place loads fully unrolled (n <= 8192: ceil(n / 256) <= 32)
PLACE_SMEM_BYTES = (4 * E + 2 + 2 * (E // 32)) * 4 + 256
RT_USE_PDL = False                 # programmatic dependent launch of route_place after route_hist
assert RT_THREADS == E and RT_TOK == RT_THREADS
SUM_THREADS_PER_ROW = BN // 8   # K4a last-arriver sum: 16 threads x 16 B cover one row's 128 columns
DISCARD_SUMMED_ROWS = True      # K4a: discard the summed per-slot rows' L2 lines (no DRAM write-back of dead rows)

# step K3a lever: M-tile granularity. Expert segments are padded to ROW_GRANULE rows (K2: BM); an expert's last tile
# covers roundup(rows mod BM, ROW_GRANULE) rows. Tile map entry = row0 * TILE_ROW_MULT + expert * 4 + class code,
# class code = tile rows / ROW_GRANULE - 1 (0: 32, 1: 64, 2: 96, 3: 128 rows).
ROW_GRANULE = 32
TILE_ROW_MULT = 1024
FC1_SMALL_WARPS = (2, 4)   # remainder tiles: warp tile (rows / 2) x (16 gate + 16 up), 256 threads as in K2
FC2_SMALL_WARPS = (2, 4)   # remainder tiles: K12a 256 threads, warp tile (rows / 2) x 32 (K2..K10a: 1 x 4, rows x 32)
# step K14a lever (MMA row granularity), both GEMMs: 16 = a warp issues ldmatrix A + mma.sync only for its m16
# fragments holding at least one real row (a tile's last 16 rows, when all padding, are skipped by the warps that own
# them, warp-uniformly); 32 = K12a (every m16 fragment of the 32-row-granular tile is issued).
MMA_ROW_GRANULE = 16
# step K14a: warp order of the grids that can carry a skipped fragment. "n_major" = K12a's (warp w -> warp row
# w % warps_m: with 2 x 4 warps the 4 warps owning a tile's last rows are w = 1, 3, 5, 7, i.e. SMSPs w % 4 = 1 and 3
# only, so the skip shortens no SMSP that also hosts full-work warps); "m_major" = warp w -> warp row w // warps_n
# (warp column w % warps_n), so each SMSP hosts one warp of each warp row and the skip shortens every SMSP's work.
PAD_WARP_ORDER = "m_major"
# step K14a: a 128-class tile whose last 16 rows are padding (97..112 real rows) runs the remainder grid
# (FC*_SMALL_WARPS in PAD_WARP_ORDER) instead of the full-tile grid; tiles with >= 113 real rows keep K12a's path.
PAD128_REMAINDER_GRID = True
# step K14a option: padding rows issue no A cp.async in either GEMM; their shared-memory rows (every ring stage) are
# zeroed once per tile instead, so every row ldmatrix reads is defined (False: K12a's copies -- FC1 copies x row 0 for
# a padding row, FC2 copies the padding row of the intermediate).
PAD_A_SKIP = True


def _pad_m_major() -> bool:
    """Step K14a: remainder / padded tiles use the m_major warp order (trace-time constant)."""
    return MMA_ROW_GRANULE == 16 and PAD_WARP_ORDER == "m_major"


def _pad_a_skip() -> bool:
    """Step K14a: padding rows issue no A copies (trace-time constant)."""
    return MMA_ROW_GRANULE == 16 and PAD_A_SKIP


def _pad128_grid() -> bool:
    """Step K14a: 128-class tiles with >= 16 padding rows take the remainder grid (trace-time constant)."""
    return MMA_ROW_GRANULE == 16 and PAD128_REMAINDER_GRID

CHUNKS_PER_ROW = BK // 8                   # 16 B chunks per K-major smem row
SWIZZLE_BITS = {16: 1, 32: 2, 64: 3}[BK]   # Swizzle<B,3,3>: B = log2(chunks per row)

# step K6a lever (FC1 only): per-stage full/empty mbarriers replace FC1's per-K-tile cp.async.wait_group + bar.sync.
# FC1_PRODUCE_AT places the (all-thread) producer step for K tile kt+STAGES-1 inside iteration kt:
#   "top": before tile kt's consumer work (the seed's position), "mid": after tile kt's last ldmatrix (slot released)
#   and before its second k-block of MMAs, "bottom": after all of tile kt's MMAs.
FC1_PRODUCE_AT = "mid"
FC1_WARPS_PER_BLOCK = FC1_THREADS // 32    # consumer warps arriving on an empty barrier (one elected lane each)
# step K8a lever (FC2 only): the same per-stage full/empty mbarriers replace FC2's per-K-tile cp.async.wait_group +
# bar.sync. FC2_PRODUCE_AT places FC2's all-thread producer step for K tile kt+STAGES-1 inside iteration kt, with the
# same meaning as FC1_PRODUCE_AT ("top" = the seed's position, "mid" = between the kb0 and kb1 MMAs, "bottom").
FC2_PRODUCE_AT = "mid"

# step K9b lever (inter-kernel overlap): fc2 tiles start as soon as their M tile's fc1 output is complete.
#   FC1_ORDER    "m_fastest": the seed's grid (max_tiles, 8), blockIdx.x = M tile (selected). "n_fastest": grid
#                (8, max_tiles), blockIdx.x = fc1 N tile, so the 8 tiles of one M tile are adjacent and finish together
#                (measured 13-113 us slower in fc1 alone; see the K9b notes at the top).
#   FC2_OVERLAP  per-M-tile readiness counters ready[m] (zeroed by route_place with the tile map; each fc1 tile:
#                stores -> bar.sync -> thread 0 red.release.gpu ready[m] += 1; each fc2 tile: thread 0 spins on
#                ld.acquire.gpu ready[m] until 8, then the tile's existing pair-id bar.sync publishes it) + fc2 launched
#                as a programmatic dependent of fc1 (every fc1 CTA executes griddepcontrol.launch_dependents at entry,
#                so fc2 CTAs become resident in the slots freed during fc1's last wave; fc2 never calls
#                griddepcontrol.wait: the counters are its only dependency on fc1).
#   FC2_SPIN_NS  nanosleep between two polls of a not-yet-ready counter.
FC1_ORDER = "m_fastest"
FC2_OVERLAP = True
FC2_SPIN_NS = 64

# step K10a lever (weight-read granularity), per weight: "tile_packed" = the GEMM's B operand is read from the one-time
# tile-contiguous repack (8 KiB per ring stage); "given" = K9b's row-segment reads of the weight as passed (control).
W13_LAYOUT = "given"     # fc1's B operand
W2_LAYOUT = "given"      # fc2's B operand
REPACK_THREADS = 256

# dynamic shared memory per GEMM CTA: STAGES x (A 128xBK + B 128xBK) bf16 tiles + 128 row ids (+ alignment slack).
# 3 x 16 KiB + 512 B + 256 B = 49920 B; two CTAs (+1 KiB reserved each) fit in the SM's 100 KiB.
# K6a: FC1's 2 x STAGES mbarriers (48 B) sit in the 256 B slack after the row ids; the launch size is unchanged.
# K8a: FC2's 2 x STAGES mbarriers (48 B) sit after its pair ids and the 16 B list counter (49728 B used of 49920 B).
GEMM_SMEM_BYTES = STAGES * (BM + BN) * BK * 2 + BM * 4 + 256


def _smem_layout(rows: int):
    """K-major (rows x BK x STAGES) bf16 ring: Swizzle<B,3,3> over an 8 x BK row-major atom, one slab per stage."""
    atom = cute.make_composed_layout(cute.make_swizzle(SWIZZLE_BITS, 3, 3), 0,
                                     cute.make_layout((8, BK), stride=(BK, 1)))
    return cute.tile_to_shape(atom, (rows, BK, STAGES), (0, 1, 2))


def _g2s_tiled_copy(num_threads: int):
    """cp.async 16 B per copy; (threads / chunks) x chunks threads cover a (threads / chunks) x BK bf16 slab per step.
    256 threads: a 64 x BK slab per step, so each thread issues half the copies it did at 128 (same bytes per stage)."""
    atom = cute.make_copy_atom(
        cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL),
        cutlass.BFloat16,
        num_bits_per_copy=128,
    )
    thr = cute.make_layout((num_threads // CHUNKS_PER_ROW, CHUNKS_PER_ROW), stride=(CHUNKS_PER_ROW, 1))
    return cute.make_tiled_copy_tv(atom, thr, cute.make_layout((1, 8)))


def _tiled_mma(warps_mn, m_major: bool = False):
    """mma.sync m16n8k16 BF16 -> FP32 over a (wm x wn) warp grid; each warp takes 1 atom in M and 2 atoms in N per
    MMA tile (16 wm x 16 wn x 16), as K1's 2 x 2 grid did (32 x 32 x 16). Warp w sits at warp row w % wm (K12a) or,
    with m_major (step K14a), at warp row w // wn, warp column w % wn."""
    wm, wn = warps_mn
    op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
    atoms = cute.make_layout((wm, wn, 1), stride=(wn, 1, 0)) if m_major else cute.make_layout((wm, wn, 1))
    return cute.make_tiled_mma(op, atoms, permutation_mnk=(16 * wm, 16 * wn, 16))


def _ldmatrix_atom():
    return cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)


def _a_copy_threads(bm_rows: int, num_threads: int) -> int:
    """Threads issuing the A-tile cp.async copies: all of them when (threads / 4) rows per step divide the tile,
    else 128 threads (32 rows per step), e.g. 32- and 96-row tiles at 256 threads."""
    return num_threads if bm_rows % (num_threads // CHUNKS_PER_ROW) == 0 else 32 * CHUNKS_PER_ROW


# --------------------------------------------------------------------------------------------------------------
# step K10a: global views of the weights. "tile_packed": every (expert, N tile, K tile) B operand of one ring stage is
# one contiguous 128 x BK bf16 block (8 KiB), K tiles of one N tile adjacent (see the K10a notes at the top).
# --------------------------------------------------------------------------------------------------------------
W13_TILE_ELEMS = 2 * HALF_N * BK                 # one fc1 stage: 64 gate rows + 64 up rows x BK = 4096 bf16
W2_TILE_ELEMS = BN * BK                          # one fc2 stage: 128 w2 rows x BK = 4096 bf16
W13P_STRIDE = (2 * I * H, HALF_N * BK, FC1_K_TILES * W13_TILE_ELEMS, BK, 1, W13_TILE_ELEMS)
W2P_STRIDE = (H * I, FC2_K_TILES * W2_TILE_ELEMS, BK, 1, W2_TILE_ELEMS)


def _w13_tensor(ptr):
    """w13 as read by fc1. tile_packed: (e, gate|up, fc1 N tile, row of the half tile, column in K tile, K tile)."""
    if W13_LAYOUT == "tile_packed":
        return cute.make_tensor(ptr, cute.make_layout((E, 2, FC1_N_TILES, HALF_N, BK, FC1_K_TILES),
                                                      stride=W13P_STRIDE))
    return cute.make_tensor(ptr, cute.make_layout((E, 2 * I, H), stride=(2 * I * H, H, 1)))


def _w2_tensor(ptr):
    """w2 as read by fc2. tile_packed: (e, fc2 N tile, row of the N tile, column in K tile, K tile)."""
    if W2_LAYOUT == "tile_packed":
        return cute.make_tensor(ptr, cute.make_layout((E, FC2_N_TILES, BN, BK, FC2_K_TILES), stride=W2P_STRIDE))
    return cute.make_tensor(ptr, cute.make_layout((E, H, I), stride=(H * I, I, 1)))


def _fc1_b_tiles(mW13, e, bn):
    """(HALF_N, BK, FC1_K_TILES) views of the gate rows [64 bn, 64 bn + 64) and up rows [512 + 64 bn, ...) of w13[e]
    (the same elements in both layouts; only their addresses differ)."""
    if W13_LAYOUT == "tile_packed":
        return mW13[e, 0, bn, None, None, None], mW13[e, 1, bn, None, None, None]
    return (cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn, None)),
            cute.local_tile(mW13[e, None, None], (HALF_N, BK), (bn + FC1_N_TILES, None)))


def _fc2_b_tile(mW2, e, bn):
    """(BN, BK, FC2_K_TILES) view of rows [128 bn, 128 bn + 128) of w2[e]."""
    if W2_LAYOUT == "tile_packed":
        return mW2[e, bn, None, None, None]
    return cute.local_tile(mW2[e, None, None], (BN, BK), (bn, None))


@cute.kernel
def repack_w13_kernel(mSrc: cute.Tensor, mDst: cute.Tensor):
    """One-time w13 -> w13p copy, one 16 B chunk per thread: block = one w13 row (e * 1024 + n), thread = chunk
    (kt * 4 + kc). Both views are (e, gate|up, bn, r, kt, kc, 8); only their strides differ."""
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    r = row % HALF_N
    bn = (row // HALF_N) % FC1_N_TILES
    g = (row // I) % 2
    e = row // (2 * I)
    kc = tid % CHUNKS_PER_ROW
    kt = tid // CHUNKS_PER_ROW
    cute.autovec_copy(mSrc[e, g, bn, r, kt, kc, None], mDst[e, g, bn, r, kt, kc, None])


@cute.kernel
def repack_w2_kernel(mSrc: cute.Tensor, mDst: cute.Tensor):
    """One-time w2 -> w2p copy, one 16 B chunk per thread (I / 8 = 64 chunks per w2 row, 4 rows per block). Both
    views are (e, bn, r, kt, kc, 8); only their strides differ."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    q = bid * REPACK_THREADS + tid
    row = q // (I // 8)
    c = q % (I // 8)
    r = row % BN
    bn = (row // BN) % FC2_N_TILES
    e = row // H
    kc = c % CHUNKS_PER_ROW
    kt = c // CHUNKS_PER_ROW
    cute.autovec_copy(mSrc[e, bn, r, kt, kc, None], mDst[e, bn, r, kt, kc, None])


@cute.jit
def repack_w13(src_ptr: cute.Pointer, dst_ptr: cute.Pointer, stream: cuda.CUstream):
    shape = (E, 2, FC1_N_TILES, HALF_N, FC1_K_TILES, CHUNKS_PER_ROW, 8)
    mS = cute.make_tensor(src_ptr, cute.make_layout(shape, stride=(2 * I * H, I * H, HALF_N * H, H, BK, 8, 1)))
    mD = cute.make_tensor(dst_ptr, cute.make_layout(shape, stride=(2 * I * H, HALF_N * BK, FC1_K_TILES * W13_TILE_ELEMS,
                                                                   BK, W13_TILE_ELEMS, 8, 1)))
    repack_w13_kernel(mS, mD).launch(grid=[E * 2 * I, 1, 1], block=[FC1_K_TILES * CHUNKS_PER_ROW, 1, 1],
                                     stream=stream)


@cute.jit
def repack_w2(src_ptr: cute.Pointer, dst_ptr: cute.Pointer, stream: cuda.CUstream):
    shape = (E, FC2_N_TILES, BN, FC2_K_TILES, CHUNKS_PER_ROW, 8)
    mS = cute.make_tensor(src_ptr, cute.make_layout(shape, stride=(H * I, BN * I, I, BK, 8, 1)))
    mD = cute.make_tensor(dst_ptr, cute.make_layout(shape, stride=(H * I, FC2_K_TILES * W2_TILE_ELEMS, BK,
                                                                   W2_TILE_ELEMS, 8, 1)))
    repack_w2_kernel(mS, mD).launch(grid=[E * H * (I // 8) // REPACK_THREADS, 1, 1], block=[REPACK_THREADS, 1, 1],
                                    stream=stream)


# --------------------------------------------------------------------------------------------------------------
# 1. routing (step K7b: two parallel kernels instead of K3a's one-block route)
#    route_hist_kernel   grid ceil(n / RT_TOK), one token per thread: the token's 8 ids (one 32 B load), per-block
#                        expert histogram (shared-memory atomics) -> hist[b, e]; K4a's cnt / zero-row initialisation.
#    route_place_kernel  grid ceil(n / RT_TOK), the same token partition. Every block redundantly reduces the whole
#                        hist (<= 32 rows, all loads in flight): per-expert totals and its own exclusive prefix over
#                        the blocks before it; padded-row / tile prefix sums over the 256 experts (warp-shuffle scan);
#                        then it places its pair ids at start[e] + prefix[b, e] + (shared-memory atomic rank inside
#                        the block) and writes its share of the padding rows (-1) and of the tile map.
#    The counts, segment starts, padding rows, tile map and cnt values are exactly K3a's; only the order of pair ids
#    inside one expert segment differs (it was already atomic-order dependent and changes no value).
# --------------------------------------------------------------------------------------------------------------
@cute.kernel
def route_hist_kernel(mIdsT: cute.Tensor, mHist: cute.Tensor, mCnt: cute.Tensor, mOutV: cute.Tensor,
                      n: cutlass.Int32, use_pdl: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_launch_dependents()   # route_place may launch now; it waits for our completion
    smem = cutlass.utils.SmemAllocator()
    sH = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    t = bid * RT_TOK + tid                              # one token per thread
    ev = cute.make_rmem_tensor(cute.make_layout(TOPK), cutlass.Int32)
    for ja in cutlass.range_constexpr(TOPK):
        ev[ja] = cutlass.Int32(-1)
    if t < n:
        cute.autovec_copy(mIdsT[t, None], ev)           # ids[t, 0:8], 32 B
    sH[tid] = cutlass.Int32(0)                          # RT_THREADS == E: one bin per thread
    cute.arch.sync_threads()
    nv = cutlass.Int32(0)
    for jb in cutlass.range_constexpr(TOPK):
        if ev[jb] >= 0:
            nv = nv + 1
            if ev[jb] < E:
                cute.arch.atomic_add(sH.iterator + ev[jb], cutlass.Int32(1))
    # step K4a's arrival counters (unchanged values): cnt[t, bn] = TOPK - (valid slots of t); a token with no valid
    # slot gets no FC2 row, so its output row is zeroed here.
    if t < n:
        init = cute.make_rmem_tensor(cute.make_layout(FC2_N_TILES), cutlass.Int32)
        for jc in cutlass.range_constexpr(FC2_N_TILES):
            init[jc] = TOPK - nv
        cute.autovec_copy(init, mCnt[t, None])
        if nv == 0:
            zero = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
            for jz in cutlass.range_constexpr(8):
                zero[jz] = cutlass.BFloat16(0.0)
            for c in cutlass.range(H // 8):
                cute.autovec_copy(zero, mOutV[t, c, None])
    cute.arch.sync_threads()
    mHist[bid, tid] = sH[tid]


@cute.kernel
def route_place_kernel(mIdsT: cute.Tensor, mHist: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor,
                       mReady: cute.Tensor, n: cutlass.Int32, nb: cutlass.Int32, max_tiles: cutlass.Int32,
                       use_pdl: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    smem = cutlass.utils.SmemAllocator()
    sCnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    sStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E + 1), 16)
    sTStart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E + 1), 16)
    sCur = smem.allocate_tensor(cutlass.Int32, cute.make_layout(E), 16)
    sWarp = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * (E // 32)), 16)
    # this block's tokens' ids (an input, not written by route_hist), loaded before the dependency wait
    t = bid * RT_TOK + tid
    ev = cute.make_rmem_tensor(cute.make_layout(TOPK), cutlass.Int32)
    for ja in cutlass.range_constexpr(TOPK):
        ev[ja] = cutlass.Int32(-1)
    if t < n:
        cute.autovec_copy(mIdsT[t, None], ev)
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()                # hist[] of every route_hist block is complete and visible

    # column e of hist: total over all blocks and the exclusive prefix over blocks < bid (PLACE_ROWS loads in flight;
    # n <= 8192 needs at most 32 rows, larger n continues in a loop)
    e = tid
    hv = cute.make_rmem_tensor(cute.make_layout(PLACE_ROWS), cutlass.Int32)
    for j1 in cutlass.range_constexpr(PLACE_ROWS):
        hv[j1] = cutlass.Int32(0)
        if j1 < nb:
            hv[j1] = mHist[j1, e]
    tot = cutlass.Int32(0)
    pre = cutlass.Int32(0)
    for j2 in cutlass.range_constexpr(PLACE_ROWS):
        tot = tot + hv[j2]
        if j2 < bid:
            pre = pre + hv[j2]
    for bt in cutlass.range(PLACE_ROWS, nb):
        hx = mHist[bt, e]
        tot = tot + hx
        if bt < bid:
            pre = pre + hx

    # padded rows and tile count of expert e; exclusive prefix sums over the 256 experts (8 warps: warp-shuffle
    # inclusive scan, then the preceding warps' totals)
    sCnt[e] = tot
    rows = (tot + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
    tl = (tot + (BM - 1)) // BM
    lane = tid % 32
    w = tid // 32
    xr = rows
    xt = tl
    for i1 in cutlass.range_constexpr(5):
        yr = cute.arch.shuffle_sync_up(xr, 1 << i1)
        yt = cute.arch.shuffle_sync_up(xt, 1 << i1)
        if lane >= (1 << i1):
            xr = xr + yr
            xt = xt + yt
    if lane == 31:
        sWarp[w] = xr
        sWarp[E // 32 + w] = xt
    cute.arch.sync_threads()
    pr = cutlass.Int32(0)
    pt = cutlass.Int32(0)
    for k2 in cutlass.range_constexpr(E // 32 - 1):
        if k2 < w:
            pr = pr + sWarp[k2]
            pt = pt + sWarp[E // 32 + k2]
    start = pr + xr - rows
    sStart[e] = start
    sTStart[e] = pt + xt - tl
    if e == E - 1:
        sStart[E] = pr + xr
        sTStart[E] = pt + xt
    sCur[e] = start + pre
    cute.arch.sync_threads()

    # per-expert list of pair ids p = token * 8 + slot (order inside an expert is irrelevant to the arithmetic)
    for jb in cutlass.range_constexpr(TOPK):
        if ev[jb] >= 0:
            if ev[jb] < E:
                mSorted[cute.arch.atomic_add(sCur.iterator + ev[jb], cutlass.Int32(1))] = t * TOPK + jb

    # padding rows of expert e's segment (-1), written by block e mod nb
    if e % nb == bid:
        for r in cutlass.range(start + tot, start + rows):
            mSorted[r] = cutlass.Int32(-1)

    # M-tile map, this block's share: tile tt belongs to the expert ex with tstart[ex] <= tt < tstart[ex + 1]
    # (binary search over the non-decreasing tile starts); entries past the used tiles are -1
    used_tiles = sTStart[E]
    for tt in cutlass.range(bid * RT_THREADS + tid, max_tiles, nb * RT_THREADS):
        val = cutlass.Int32(-1)
        if tt < used_tiles:
            lo = cutlass.Int32(0)
            for k4 in cutlass.range_constexpr(8):
                if sTStart[lo + (1 << (7 - k4))] <= tt:
                    lo = lo + (1 << (7 - k4))
            jt = tt - sTStart[lo]
            left = sCnt[lo] - jt * BM
            trows = cutlass.Int32(BM)
            if left < BM:
                trows = (left + (ROW_GRANULE - 1)) // ROW_GRANULE * ROW_GRANULE
            val = (sStart[lo] + jt * BM) * TILE_ROW_MULT + lo * 4 + (trows // ROW_GRANULE - 1)
        mTile[tt] = val
        mReady[tt] = cutlass.Int32(0)        # step K9b: fc1 -> fc2 readiness counter of M tile tt (reset per call)

# --------------------------------------------------------------------------------------------------------------
# 2. FC1: gathered x rows @ [gate | up] tile of w13[e]^T, silu(gate) * up -> bf16 intermediate (sorted rows)
# --------------------------------------------------------------------------------------------------------------
def _ir(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _smem_addr(ptr):
    """Shared-memory address of an mbarrier for inline PTX: (value, constraint) -- 32-bit "r" or 64-bit "l"."""
    a = _ir(ptr.toint())
    return a, ("r" if str(a.type) == "i32" else "l")


def _mbar_wait(ptr, parity):
    """Spin until the phase of parity `parity` of the mbarrier completes: mbarrier.try_wait.parity WITHOUT a
    suspend-time hint (K3b: cute.arch.mbarrier_wait passes a 10 ms hint and was slower). Acquire semantics (default)
    make the producers' cp.async data visible to this thread."""
    a, c = _smem_addr(ptr)
    _llvm.inline_asm(None, [a, _ir(cutlass.Int32(parity))],
                     "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1;\n"
                     "@!P1 bra LAB_WAIT;\n}",
                     c + ",r,~{memory}", has_side_effects=True)


def _mbar_arrive(ptr):
    """One arrival (release semantics, CTA scope) on the mbarrier."""
    a, c = _smem_addr(ptr)
    _llvm.inline_asm(None, [a], "{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [$0];\n}",
                     c + ",~{memory}", has_side_effects=True)


def _cp_async_arrive_noinc(ptr):
    """The mbarrier receives this thread's arrival once all of its prior cp.async copies have landed (.noinc: the
    arrival counts against the init count, so every producer thread arrives exactly once per phase)."""
    a, c = _smem_addr(ptr)
    _llvm.inline_asm(None, [a], "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", c + ",~{memory}",
                     has_side_effects=True)


def _warp_sync():
    _llvm.inline_asm(None, [], "bar.warp.sync -1;", "~{memory}", has_side_effects=True)


def _red_release_add(ptr, val: int):
    """Step K9b: red.release.gpu.global.add.s32 [ptr], val -- the release side of the fc1 -> fc2 readiness counter
    (cumulative: the block's stores ordered before this thread by bar.sync are released with it)."""
    a = _ir(ptr.toint())
    _llvm.inline_asm(None, [a, _ir(cutlass.Int32(val))], "red.release.gpu.global.add.s32 [$0], $1;",
                     "l,r,~{memory}", has_side_effects=True)


def _spin_until_ge(ptr, target: int, sleep_ns: int):
    """Step K9b: poll ld.acquire.gpu.global.s32 [ptr] until it is >= target (nanosleep between polls) -- the acquire
    side of the readiness counter."""
    a = _ir(ptr.toint())
    _llvm.inline_asm(None, [a, _ir(cutlass.Int32(target))],
                     "{\n.reg .pred P1;\n.reg .s32 V1;\nLAB_SPIN:\nld.acquire.gpu.global.s32 V1, [$0];\n"
                     "setp.ge.s32 P1, V1, $1;\n@P1 bra LAB_DONE;\nnanosleep.u32 " + str(int(sleep_ns)) + ";\n"
                     "bra LAB_SPIN;\nLAB_DONE:\n}",
                     "l,r,~{memory}", has_side_effects=True)


@cute.jit
def _copy_a_rows_pred(tiled_g2s_a, mX: cute.Tensor, sTok: cute.Tensor, tAcA, tAgDummy, tAsA, k_tile, slot):
    """Step K14a (PAD_A_SKIP): _copy_a_rows without the chunks of padding rows (sTok = -1)."""
    for m in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
        crd = tAcA[(0, 0), m, 0]
        row_tok = sTok[crd[0]]
        if row_tok >= 0:
            src_ptr = mX[row_tok, k_tile * CHUNKS_PER_ROW + crd[1] // 8, None].iterator
            src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
            cute.copy(tiled_g2s_a, src, tAsA[None, m, 0, slot])


@cute.jit
def _zero_a_row(sA: cute.Tensor, r: cutlass.Int32):
    """Step K14a (PAD_A_SKIP): zero row r of every ring stage of the A buffer (a padding row, never copied)."""
    for st in cutlass.range_constexpr(STAGES):
        for k in cutlass.range_constexpr(BK):
            sA[r, k, st] = cutlass.BFloat16(0.0)


def _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, k_tile, slot):
    """cp.async this thread's 16 B chunks of the gathered A rows for K tile k_tile into ring slot `slot`
    (unrolled at trace time; the gmem side is one 16 B chunk of x row sTok[row])."""
    if PAD_A_SKIP and MMA_ROW_GRANULE == 16:
        _copy_a_rows_pred(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, k_tile, slot)
        return
    for m in range(cute.size(tAsA, mode=[1])):
        crd = tAcA[(0, 0), m, 0]
        row_tok = sTok[crd[0]]
        src_ptr = mX[row_tok, k_tile * CHUNKS_PER_ROW + crd[1] // 8, None].iterator
        src = cute.make_tensor(src_ptr, tAgDummy[None, m, 0].layout)
        cute.copy(tiled_g2s_a, src, tAsA[None, m, 0, slot])


def _m_prefix(t, m: int):
    """Step K14a: fragments 0 .. m-1 along mode 1 (M) of a register fragment (same registers, same strides)."""
    shp = t.layout.shape
    return cute.make_tensor(t.iterator, cute.make_layout((shp[0], m) + tuple(shp[2:]), stride=t.layout.stride))


def _s2r_a(s2r_A, tXsA, tXrA, kb: int, rs, m_frags: int, mma_m: int):
    """Step K14a: ldmatrix of k-block kb's A fragments 0 .. m_frags-1 of ring slot rs (m_frags = mma_m: K12a's copy)."""
    if m_frags == mma_m:
        cute.copy(s2r_A, tXsA[None, None, kb, rs], tXrA[None, None, kb])
    else:
        for m in range(m_frags):
            cute.copy(s2r_A, tXsA[None, m, kb, rs], tXrA[None, m, kb])


def _mma(tiled_mma, acc, tCrA, tCrB, kb: int, m_frags: int, mma_m: int):
    """Step K14a: mma.sync of k-block kb for A fragments 0 .. m_frags-1 (m_frags = mma_m: K12a's gemm). The skipped
    fragments' accumulators are untouched (they stay 0); every issued (m, n) atom sees the seed's operands."""
    if m_frags == mma_m:
        cute.gemm(tiled_mma, acc, tCrA[None, None, kb], tCrB[None, None, kb], acc)
    else:
        c = _m_prefix(acc, m_frags)
        cute.gemm(tiled_mma, c, _m_prefix(tCrA[None, None, kb], m_frags), tCrB[None, None, kb], c)


@cute.jit
def _fc1_produce(mX: cute.Tensor, sTok: cute.Tensor, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg,
                 tBgBu, tBsBu, full, empty, nk: cutlass.Int32, tid: cutlass.Int32, a_threads: cutlass.Constexpr,
                 num_threads: cutlass.Constexpr):
    """K6a producer step (every thread): K tile nk into slot nk % STAGES once all warps released that slot's previous
    tile (empty barrier), then arm the slot's full barrier with this thread's cp.async completion."""
    if nk < FC1_K_TILES:
        ws = nk % STAGES
        if nk >= STAGES:
            _mbar_wait(empty + ws, (nk // STAGES - 1) % 2)
        if cutlass.const_expr(a_threads == num_threads):
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
        else:
            if tid < a_threads:
                _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, nk, ws)
        cute.copy(tiled_g2s, tBgBg[None, None, None, nk], tBsBg[None, None, None, ws])
        cute.copy(tiled_g2s, tBgBu[None, None, None, nk], tBsBu[None, None, None, ws])
        _cp_async_arrive_noinc(full + ws)


@cute.jit
def _fc1_mainloop(mX: cute.Tensor, sTok: cute.Tensor, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg,
                  tBgBu, tBsBu, full, empty, tid: cutlass.Int32, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg,
                  tXsBu, tXrBu, tCrA, tCrBg, tCrBu, accG: cute.Tensor, accU: cute.Tensor,
                  a_threads: cutlass.Constexpr, num_threads: cutlass.Constexpr, m_frags: cutlass.Constexpr,
                  mma_m: cutlass.Constexpr):
    """FC1's K loop (K6a ring, K12a order). Step K14a: this warp issues ldmatrix A + mma.sync for its A fragments
    0 .. m_frags-1 only (m_frags = mma_m: K12a's loop; 0: no ldmatrix / mma.sync at all). Every warp still waits on the
    full barrier, releases the slot and runs the producer step exactly as in K12a."""
    lane = cute.arch.lane_idx()
    for kt in cutlass.range(FC1_K_TILES):
        rs = kt % STAGES
        nk = kt + (STAGES - 1)
        if cutlass.const_expr(FC1_PRODUCE_AT == "top"):
            _fc1_produce(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                         full, empty, nk, tid, a_threads, num_threads)

        # consumer: wait for tile kt's data (every producer thread's copies landed), no block-wide barrier
        _mbar_wait(full + rs, (kt // STAGES) % 2)
        # shared -> registers -> mma.sync on slot rs; MMA order along K (kb 0 then kb 1, gate then up) is the seed's
        if cutlass.const_expr(m_frags > 0):
            _s2r_a(s2r_A, tXsA, tXrA, 0, rs, m_frags, mma_m)
            cute.copy(s2r_B, tXsBg[None, None, 0, rs], tXrBg[None, None, 0])
            cute.copy(s2r_B, tXsBu[None, None, 0, rs], tXrBu[None, None, 0])
            _mma(tiled_mma, accG, tCrA, tCrBg, 0, m_frags, mma_m)
            _mma(tiled_mma, accU, tCrA, tCrBu, 0, m_frags, mma_m)
            _s2r_a(s2r_A, tXsA, tXrA, 1, rs, m_frags, mma_m)
            cute.copy(s2r_B, tXsBg[None, None, 1, rs], tXrBg[None, None, 1])
            cute.copy(s2r_B, tXsBu[None, None, 1, rs], tXrBu[None, None, 1])
        # this warp's last read of slot rs is done: release it (one elected lane after a warp barrier)
        _warp_sync()
        if lane == 0:
            _mbar_arrive(empty + rs)
        if cutlass.const_expr(FC1_PRODUCE_AT == "mid"):
            _fc1_produce(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                         full, empty, nk, tid, a_threads, num_threads)
        if cutlass.const_expr(m_frags > 0):
            _mma(tiled_mma, accG, tCrA, tCrBg, 1, m_frags, mma_m)
            _mma(tiled_mma, accU, tCrA, tCrBu, 1, m_frags, mma_m)
        if cutlass.const_expr(FC1_PRODUCE_AT == "bottom"):
            _fc1_produce(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                         full, empty, nk, tid, a_threads, num_threads)


@cute.jit
def _fc1_tile(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mInter: cute.Tensor, sA128: cute.Tensor,
              sBg: cute.Tensor, sBu: cute.Tensor, sTok: cute.Tensor, sBar: cute.Tensor, sFlag: cute.Tensor,
              e: cutlass.Int32, row0: cutlass.Int32, bn: cutlass.Int32, tid: cutlass.Int32, bm_rows: cutlass.Constexpr,
              num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr,
              m_major: cutlass.Constexpr):
    """One FC1 tile: sorted rows [row0, row0 + bm_rows) of expert e, gate/up columns [64 bn, 64 bn + 64).
    The A ring of a smaller tile is a (bm_rows x BK x STAGES) view of the 128-row ring buffer (same base)."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))
    # K6a: full[s] = sBar[s] (num_threads cp.async arrivals per phase), empty[s] = sBar[STAGES + s] (one arrival per
    # warp per phase). Initialised by thread 0 and published by the row-id barrier below (no extra barrier).
    full = sBar.iterator
    empty = sBar.iterator + STAGES
    if tid == 0:
        for s in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(full + s, num_threads)
            cute.arch.mbarrier_init(empty + s, num_threads // 32)

    # token of each of the tile's sorted rows (padding rows read token 0; their results are never used)
    pad_tok = -1 if _pad_a_skip() else 0     # step K14a (PAD_A_SKIP): padding rows marked -1, rows zeroed
    if cutlass.const_expr(num_threads == bm_rows):
        p = mSorted[row0 + tid]
        tok = cutlass.Int32(pad_tok)
        if p >= 0:
            tok = p // TOPK
        sTok[tid] = tok
        if cutlass.const_expr(_pad_a_skip()):
            if p < 0:
                _zero_a_row(sA, tid)
    else:
        if tid < bm_rows:
            p = mSorted[row0 + tid]
            tok = cutlass.Int32(pad_tok)
            if p >= 0:
                tok = p // TOPK
            sTok[tid] = tok
            if cutlass.const_expr(_pad_a_skip()):
                if p < 0:
                    _zero_a_row(sA, tid)
    if cutlass.const_expr(MMA_ROW_GRANULE == 16):
        # step K14a: are the tile's last 16 rows all padding? (padding rows are the suffix of an expert's segment)
        if tid == bm_rows - 16:
            f = cutlass.Int32(0)
            if mSorted[row0 + bm_rows - 16] < 0:
                f = cutlass.Int32(1)
            sFlag[0] = f
    cute.arch.sync_threads()

    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    # A copy: num_threads cover (num_threads / 4) rows per step; when that does not divide the tile (32 / 96 rows at
    # 256 threads) the first 128 threads copy A, 32 rows per step (same 16 B cp.async per row chunk).
    a_threads = _a_copy_threads(bm_rows, num_threads)
    tiled_g2s_a = _g2s_tiled_copy(a_threads)
    thr_g2s_a = tiled_g2s_a.get_slice(tid)

    # A: gathered rows. The smem side is partitioned as usual; the gmem side is one 16 B row chunk per copy.
    tAsA = thr_g2s_a.partition_D(sA)                                      # ((8,1), M, 1, STAGES)
    tAcA = thr_g2s_a.partition_S(cute.make_identity_tensor((bm_rows, BK)))  # (row, k) of each copy
    gDummy = cute.make_tensor(mX.iterator, cute.make_layout((bm_rows, BK), stride=(0, 1)))
    tAgDummy = thr_g2s_a.partition_S(gDummy)                              # layout of one 16 B chunk

    # B: gate rows [64*bn, 64*bn + 64) and up rows [512 + 64*bn, ...) of w13[e] (K10a: from the tile-packed copy,
    # one contiguous 8 KiB block per K tile; same elements, same thread partition, same smem positions)
    gBg, gBu = _fc1_b_tiles(mW13, e, bn)
    tBgBg = thr_g2s.partition_S(gBg)                                      # (CPY, 1, 1, FC1_K_TILES)
    tBsBg = thr_g2s.partition_D(sBg)                                      # (CPY, 1, 1, STAGES)
    tBgBu = thr_g2s.partition_S(gBu)
    tBsBu = thr_g2s.partition_D(sBu)

    # MMA partitions (register fragments cover one BK slab; the stage is selected at ldmatrix time)
    tiled_mma = _tiled_mma((warps_m, warps_n), m_major)
    thr_mma = tiled_mma.get_slice(tid)
    mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((bm_rows, I), stride=(I, 1)))
    gI = cute.local_tile(mIt, (bm_rows, HALF_N), (0, bn))
    tCgI = thr_mma.partition_C(gI)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
    tCrBg = tiled_mma.make_fragment_B(thr_mma.partition_B(sBg[None, None, 0]))
    tCrBu = tiled_mma.make_fragment_B(thr_mma.partition_B(sBu[None, None, 0]))
    accG = tiled_mma.make_fragment_C(tCgI)
    accU = tiled_mma.make_fragment_C(tCgI)
    accG.fill(0.0)
    accU.fill(0.0)

    s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
    s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
    thr_s2r_A = s2r_A.get_slice(tid)
    thr_s2r_B = s2r_B.get_slice(tid)
    tXsA = thr_s2r_A.partition_S(sA)                                      # (CPY, M, K, STAGES)
    tXrA = thr_s2r_A.retile(tCrA)
    tXsBg = thr_s2r_B.partition_S(sBg)
    tXrBg = thr_s2r_B.retile(tCrBg)
    tXsBu = thr_s2r_B.partition_S(sBu)
    tXrBu = thr_s2r_B.retile(tCrBu)

    # prologue: K tiles 0 .. STAGES-2 into slots 0 .. STAGES-2; each thread's copies of a tile are tracked by that
    # slot's full barrier (cp.async.mbarrier.arrive.noinc, no commit groups)
    for s in cutlass.range_constexpr(STAGES - 1):
        if cutlass.const_expr(a_threads == num_threads):
            _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        else:
            if tid < a_threads:
                _copy_a_rows(tiled_g2s_a, mX, sTok, tAcA, tAgDummy, tAsA, s, s)
        cute.copy(tiled_g2s, tBgBg[None, None, None, s], tBsBg[None, None, None, s])
        cute.copy(tiled_g2s, tBgBu[None, None, None, s], tBsBu[None, None, None, s])
        _cp_async_arrive_noinc(full + s)

    # step K14a: the warps owning the tile's last m16 fragment (fragment mma_m - 1 of warp row warps_m - 1) skip it
    # when it holds padding rows only (warp-uniform: warp index + one shared flag); every other warp runs K12a's loop
    mma_m = bm_rows // (16 * warps_m)
    if cutlass.const_expr(MMA_ROW_GRANULE == 16):
        skip = cutlass.Int32(0)
        if cutlass.const_expr(m_major):
            wrow = (tid // 32) // warps_n
        else:
            wrow = (tid // 32) % warps_m
        if wrow == warps_m - 1:
            skip = sFlag[0]
        skip = cute.arch.make_warp_uniform(skip)
        if skip != 0:
            _fc1_mainloop(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                          full, empty, tid, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg, tXsBu, tXrBu, tCrA,
                          tCrBg, tCrBu, accG, accU, a_threads, num_threads, mma_m - 1, mma_m)
        else:
            _fc1_mainloop(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                          full, empty, tid, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg, tXsBu, tXrBu, tCrA,
                          tCrBg, tCrBu, accG, accU, a_threads, num_threads, mma_m, mma_m)
    else:
        _fc1_mainloop(mX, sTok, tiled_g2s, tiled_g2s_a, tAcA, tAgDummy, tAsA, tBgBg, tBsBg, tBgBu, tBsBu,
                      full, empty, tid, tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsBg, tXrBg, tXsBu, tXrBu, tCrA,
                      tCrBg, tCrBu, accG, accU, a_threads, num_threads, mma_m, mma_m)

    # epilogue: silu(gate) * up, rounded once to bf16 (as vLLM does before FC2)
    g = accG.load()
    u = accU.load()
    act = g / (1.0 + cute.math.exp(-g)) * u
    tCrO = cute.make_rmem_tensor(accG.layout, cutlass.BFloat16)
    tCrO.store(act.to(cutlass.BFloat16))
    cute.autovec_copy(tCrO, tCgI)


@cute.kernel
def fc1_kernel(mX: cute.Tensor, mW13: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mInter: cute.Tensor,
               mReady: cute.Tensor, num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr,
               warps_n: cutlass.Constexpr, s_warps_m: cutlass.Constexpr, s_warps_n: cutlass.Constexpr,
               n_fastest: cutlass.Constexpr, overlap: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    if cutlass.const_expr(n_fastest):
        bn, bm, _ = cute.arch.block_idx()     # step K9b: the 8 N tiles of M tile bm are adjacent in dispatch order
    else:
        bm, bn, _ = cute.arch.block_idx()
    if cutlass.const_expr(overlap):
        # step K9b: fc2 (programmatic dependent) may be scheduled once every fc1 CTA has reached this point, i.e.
        # once every fc1 CTA is resident or done -- a waiting fc2 CTA can never keep an fc1 CTA from running.
        cute.arch.griddepcontrol_launch_dependents()
    tile = mTile[bm]
    if tile >= 0:
        # shared memory is allocated once, sized for a 128-row tile (K2's 49.9 KB); every class uses these buffers
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sBg = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sBu = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(HALF_N), 128)
        sTok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2 * STAGES), 8)   # K6a: full/empty mbarriers
        sFlag = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)   # K14a: last-16-rows padding flag
        row0 = tile // TILE_ROW_MULT
        e = (tile // 4) % E
        code = tile % 4                       # tile rows = (code + 1) * ROW_GRANULE
        pmaj = _pad_m_major()                 # step K14a: padded-tile warp order
        if code == 3:                         # 128-row class
            if cutlass.const_expr(_pad128_grid()):
                if mSorted[row0 + BM - 16] < 0:   # step K14a: 97..112 real rows -> remainder grid (2 x 4 warps)
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid, BM,
                              num_threads, s_warps_m, s_warps_n, pmaj)
                else:                         # full 128-row tile: K2's code path (4 x 2 warps)
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid, BM,
                              num_threads, warps_m, warps_n, False)
            else:
                _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid, BM,
                          num_threads, warps_m, warps_n, False)
        else:                                 # remainder tile: 32 / 64 / 96 rows, 2 x 4 warps
            if code == 0:
                _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid, ROW_GRANULE,
                          num_threads, s_warps_m, s_warps_n, pmaj)
            else:
                if code == 1:
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid,
                              2 * ROW_GRANULE, num_threads, s_warps_m, s_warps_n, pmaj)
                else:
                    _fc1_tile(mX, mW13, mSorted, mInter, sA, sBg, sBu, sTok, sBar, sFlag, e, row0, bn, tid,
                              3 * ROW_GRANULE, num_threads, s_warps_m, s_warps_n, pmaj)
        if cutlass.const_expr(overlap):
            # step K9b release: every thread's intermediate stores of this tile -> bar.sync (CTA scope) -> one
            # red.release.gpu by thread 0 (cumulative over the stores the barrier ordered before it)
            cute.arch.sync_threads()
            if tid == 0:
                _red_release_add(mReady.iterator + bm, 1)


# --------------------------------------------------------------------------------------------------------------
# 3. FC2: intermediate rows @ w2[e]^T tile -> per-(token, slot) rows (bf16)
# --------------------------------------------------------------------------------------------------------------
@cute.jit
def _fc2_copy_a_rows_pred(tiled_g2s_a, tAgA, tAsA, tAcA, sPair: cute.Tensor, k_tile, slot):
    """Step K14a (PAD_A_SKIP): this thread's A chunks of K tile k_tile except those of padding rows (sPair = -1)."""
    for m in cutlass.range_constexpr(cute.size(tAsA, mode=[1])):
        if sPair[tAcA[(0, 0), m, 0][0]] >= 0:
            cute.copy(tiled_g2s_a, tAgA[None, m, None, k_tile], tAsA[None, m, None, slot])


@cute.jit
def _fc2_copy_a(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, k_tile, slot, tid: cutlass.Int32, a_threads: cutlass.Constexpr,
                num_threads: cutlass.Constexpr):
    """Step K12a: this thread's cp.async chunks of A (intermediate rows) for K tile k_tile into ring slot `slot`.
    When (num_threads / 4) rows per step do not divide the tile (32 / 96 rows at 256 threads) only the first a_threads
    threads copy A (as FC1 does); the smem destinations of every chunk are unchanged."""
    if cutlass.const_expr(_pad_a_skip()):
        if cutlass.const_expr(a_threads == num_threads):
            _fc2_copy_a_rows_pred(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, k_tile, slot)
        else:
            if tid < a_threads:
                _fc2_copy_a_rows_pred(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, k_tile, slot)
    else:
        if cutlass.const_expr(a_threads == num_threads):
            cute.copy(tiled_g2s_a, tAgA[None, None, None, k_tile], tAsA[None, None, None, slot])
        else:
            if tid < a_threads:
                cute.copy(tiled_g2s_a, tAgA[None, None, None, k_tile], tAsA[None, None, None, slot])


@cute.jit
def _fc2_produce(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, nk: cutlass.Int32,
                 tid: cutlass.Int32, a_threads: cutlass.Constexpr, num_threads: cutlass.Constexpr):
    """K8a producer step (every thread, as FC1's K6a step): K tile nk of A (intermediate rows) and B (w2 rows) into
    slot nk % STAGES once all warps released that slot's previous tile (empty barrier), then arm the slot's full
    barrier with this thread's cp.async completion (threads without A chunks still arrive: count = num_threads)."""
    if nk < FC2_K_TILES:
        ws = nk % STAGES
        if nk >= STAGES:
            _mbar_wait(empty + ws, (nk // STAGES - 1) % 2)
        _fc2_copy_a(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, nk, ws, tid, a_threads, num_threads)
        cute.copy(tiled_g2s, tBgB[None, None, None, nk], tBsB[None, None, None, ws])
        _cp_async_arrive_noinc(full + ws)


@cute.jit
def _fc2_mainloop(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, tid: cutlass.Int32,
                  tiled_mma, s2r_A, s2r_B, tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc: cute.Tensor,
                  a_threads: cutlass.Constexpr, num_threads: cutlass.Constexpr, m_frags: cutlass.Constexpr,
                  mma_m: cutlass.Constexpr):
    """FC2's K loop (K8a ring, K12a order). Step K14a: as _fc1_mainloop, this warp issues ldmatrix A + mma.sync for
    its A fragments 0 .. m_frags-1 only (m_frags = mma_m: K12a's loop; 0: no ldmatrix / mma.sync at all)."""
    lane = cute.arch.lane_idx()
    for kt in cutlass.range(FC2_K_TILES):
        rs = kt % STAGES
        nk = kt + (STAGES - 1)
        if cutlass.const_expr(FC2_PRODUCE_AT == "top"):
            _fc2_produce(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, nk, tid,
                         a_threads, num_threads)
        # consumer: wait for tile kt's data (every producer thread's copies landed), no block-wide barrier
        _mbar_wait(full + rs, (kt // STAGES) % 2)
        # shared -> registers -> mma.sync on slot rs; MMA order along K (kb 0 then kb 1) is the seed's
        if cutlass.const_expr(m_frags > 0):
            _s2r_a(s2r_A, tXsA, tXrA, 0, rs, m_frags, mma_m)
            cute.copy(s2r_B, tXsB[None, None, 0, rs], tXrB[None, None, 0])
            _mma(tiled_mma, acc, tCrA, tCrB, 0, m_frags, mma_m)
            _s2r_a(s2r_A, tXsA, tXrA, 1, rs, m_frags, mma_m)
            cute.copy(s2r_B, tXsB[None, None, 1, rs], tXrB[None, None, 1])
        # this warp's last read of slot rs is done: release it (one elected lane after a warp barrier)
        _warp_sync()
        if lane == 0:
            _mbar_arrive(empty + rs)
        if cutlass.const_expr(FC2_PRODUCE_AT == "mid"):
            _fc2_produce(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, nk, tid,
                         a_threads, num_threads)
        if cutlass.const_expr(m_frags > 0):
            _mma(tiled_mma, acc, tCrA, tCrB, 1, m_frags, mma_m)
        if cutlass.const_expr(FC2_PRODUCE_AT == "bottom"):
            _fc2_produce(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, nk, tid,
                         a_threads, num_threads)


@cute.jit
def _fc2_tile(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mSlotW: cute.Tensor, mSlotV: cute.Tensor,
              mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mCnt: cute.Tensor, sA128: cute.Tensor,
              sB: cute.Tensor, sPair: cute.Tensor, sNum: cute.Tensor, sBar: cute.Tensor, e: cutlass.Int32,
              row0: cutlass.Int32, bn: cutlass.Int32, tid: cutlass.Int32, bm_rows: cutlass.Constexpr,
              num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr, warps_n: cutlass.Constexpr,
              mReady: cute.Tensor, bm: cutlass.Int32, overlap: cutlass.Constexpr, m_major: cutlass.Constexpr):
    """One FC2 tile: sorted rows [row0, row0 + bm_rows) of expert e, output columns [128 bn, 128 bn + 128).
    The A ring of a smaller tile is a (bm_rows x BK x STAGES) view of the 128-row ring buffer (same base)."""
    sA = cute.make_tensor(sA128.iterator, _smem_layout(bm_rows))
    # K8a: full[s] = sBar[s] (num_threads cp.async arrivals per phase), empty[s] = sBar[STAGES + s] (one arrival per
    # warp per phase). Initialised by thread 0 and published by the pair-id barrier below (no extra barrier).
    full = sBar.iterator
    empty = sBar.iterator + STAGES
    if tid == 0:
        for s in cutlass.range_constexpr(STAGES):
            cute.arch.mbarrier_init(full + s, num_threads)
            cute.arch.mbarrier_init(empty + s, num_threads // 32)

    if cutlass.const_expr(num_threads == bm_rows):
        pp = mSorted[row0 + tid]
        sPair[tid] = pp
        if cutlass.const_expr(_pad_a_skip()):
            if pp < 0:
                _zero_a_row(sA, tid)      # step K14a (PAD_A_SKIP): the padding row's A is never copied
    else:
        if tid < bm_rows:
            pp = mSorted[row0 + tid]
            sPair[tid] = pp
            if cutlass.const_expr(_pad_a_skip()):
                if pp < 0:
                    _zero_a_row(sA, tid)  # step K14a (PAD_A_SKIP): the padding row's A is never copied
    if cutlass.const_expr(overlap):
        # step K9b acquire: all FC1_N_TILES fc1 tiles of M tile bm have stored and released their intermediate
        # columns; the bar.sync below extends this thread's acquire to the whole block (its cp.async reads of mInter
        # all come after it).
        if tid == 0:
            _spin_until_ge(mReady.iterator + bm, FC1_N_TILES, FC2_SPIN_NS)
    cute.arch.sync_threads()

    tiled_g2s = _g2s_tiled_copy(num_threads)
    thr_g2s = tiled_g2s.get_slice(tid)
    # step K12a: A copy threads (all of them when (num_threads / 4) rows per step divide the tile, else 128)
    a_threads = _a_copy_threads(bm_rows, num_threads)
    tiled_g2s_a = _g2s_tiled_copy(a_threads)
    thr_g2s_a = tiled_g2s_a.get_slice(tid)
    mIt = cute.make_tensor(mInter[row0, None].iterator, cute.make_layout((bm_rows, I), stride=(I, 1)))
    gA = cute.local_tile(mIt, (bm_rows, BK), (0, None))                # (rows, BK, FC2_K_TILES)
    gB = _fc2_b_tile(mW2, e, bn)                                        # (128, BK, FC2_K_TILES); K10a: packed
    tAgA = thr_g2s_a.partition_S(gA)
    tAsA = thr_g2s_a.partition_D(sA)                                   # (CPY, rows / (a_threads / 4), 1, STAGES)
    tAcA = thr_g2s_a.partition_S(cute.make_identity_tensor((bm_rows, BK)))   # step K14a: (row, k) of each A chunk
    tBgB = thr_g2s.partition_S(gB)
    tBsB = thr_g2s.partition_D(sB)

    tiled_mma = _tiled_mma((warps_m, warps_n), m_major)
    thr_mma = tiled_mma.get_slice(tid)
    cC = cute.make_identity_tensor((bm_rows, BN))
    tCcC = thr_mma.partition_C(cC)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[None, None, 0]))
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB[None, None, 0]))
    acc = tiled_mma.make_fragment_C(tCcC.shape)
    acc.fill(0.0)

    s2r_A = cute.make_tiled_copy_A(_ldmatrix_atom(), tiled_mma)
    s2r_B = cute.make_tiled_copy_B(_ldmatrix_atom(), tiled_mma)
    thr_s2r_A = s2r_A.get_slice(tid)
    thr_s2r_B = s2r_B.get_slice(tid)
    tXsA = thr_s2r_A.partition_S(sA)
    tXrA = thr_s2r_A.retile(tCrA)
    tXsB = thr_s2r_B.partition_S(sB)
    tXrB = thr_s2r_B.retile(tCrB)

    # K8a prologue: K tiles 0 .. STAGES-2 into slots 0 .. STAGES-2; each thread's copies of a tile are tracked by
    # that slot's full barrier (cp.async.mbarrier.arrive.noinc, no commit groups)
    for s in cutlass.range_constexpr(STAGES - 1):
        _fc2_copy_a(tiled_g2s_a, tAgA, tAsA, tAcA, sPair, s, s, tid, a_threads, num_threads)
        cute.copy(tiled_g2s, tBgB[None, None, None, s], tBsB[None, None, None, s])
        _cp_async_arrive_noinc(full + s)

    # step K14a: as FC1, the warps owning the tile's last m16 fragment skip it when it holds padding rows only
    # (sPair holds -1 for padding rows; published by the barrier above)
    mma_m = bm_rows // (16 * warps_m)
    if cutlass.const_expr(MMA_ROW_GRANULE == 16):
        skip = cutlass.Int32(0)
        if cutlass.const_expr(m_major):
            wrow = (tid // 32) // warps_n
        else:
            wrow = (tid // 32) % warps_m
        if wrow == warps_m - 1:
            if sPair[bm_rows - 16] < 0:
                skip = cutlass.Int32(1)
        skip = cute.arch.make_warp_uniform(skip)
        if skip != 0:
            _fc2_mainloop(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, tid, tiled_mma,
                          s2r_A, s2r_B,
                          tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, a_threads, num_threads, mma_m - 1, mma_m)
        else:
            _fc2_mainloop(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, tid, tiled_mma,
                          s2r_A, s2r_B,
                          tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, a_threads, num_threads, mma_m, mma_m)
    else:
        _fc2_mainloop(tiled_g2s, tiled_g2s_a, tAgA, tAsA, tAcA, sPair, tBgB, tBsB, full, empty, tid, tiled_mma,
                      s2r_A, s2r_B,
                      tXsA, tXrA, tXsB, tXrB, tCrA, tCrB, acc, a_threads, num_threads, mma_m, mma_m)

    # epilogue: row r of the tile is pair p = sPair[r]; padding rows (p = -1) are dropped.
    # Step K5a: the mma.sync C fragment holds each (row, column pair 2c, 2c+1) as two consecutive values (flat
    # indices 2j, 2j+1 of ((2,2), MMA_M, MMA_N)). Viewed as Int32, value j is that bf16 pair, so one st.global.b32
    # writes both columns (K4a: two 2-byte stores). Same values, same addresses: the output is bitwise unchanged.
    accB = cute.make_rmem_tensor(acc.layout, cutlass.BFloat16)
    accB.store(acc.load().to(cutlass.BFloat16))
    accW = cute.recast_tensor(accB, cutlass.Int32)
    for j in cutlass.range_constexpr(cute.size(accW)):
        crd = tCcC[2 * j]                     # even column of the pair
        pr = sPair[crd[0]]
        if pr >= 0:
            mSlotW[pr, bn * (BN // 2) + crd[1] // 2] = accW[j]

    _last_arriver_sum(mSlotV, mOutV, mTw, mIds, mCnt, sPair, sNum, bn, tid, bm_rows, num_threads)


def _discard_l2_line(ptr):
    """discard.global.L2 [ptr], 128: invalidate one 128 B L2 line without writing it back (sm_80+)."""
    addr = ptr.toint()
    addr = addr.ir_value() if hasattr(addr, "ir_value") else addr
    _llvm.inline_asm(None, [addr], "discard.global.L2 [$0], 128;", "l", has_side_effects=True)


@cute.jit
def _last_arriver_sum(mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor,
                      mCnt: cute.Tensor, sPair: cute.Tensor, sNum: cute.Tensor, bn: cutlass.Int32,
                      tid: cutlass.Int32, bm_rows: cutlass.Constexpr, num_threads: cutlass.Constexpr):
    """Step K4a: publish this tile's per-slot rows (columns [128 bn, 128 bn + 128)) and, for every token whose
    TOPK slots are now all written for this N tile, sum them here (finalize's exact fp32 math, slot order 0..7)."""
    # 1. release: every thread's slot stores are visible at gpu scope before any arrival of this block
    pr = cutlass.Int32(-1)
    if tid < bm_rows:
        pr = sPair[tid]
    if tid == 0:
        sNum[0] = cutlass.Int32(0)
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # 2. arrive: one integer increment per (token, N tile); the increment returning TOPK - 1 is the last slot.
    #    Last tokens are compacted into sPair (each thread read its own entry before the barrier); a token occurs at
    #    most once per tile (its TOPK experts are distinct), and list order never changes any value.
    if pr >= 0:
        tok = pr // TOPK
        old = cute.arch.atomic_add(mCnt.iterator + tok * FC2_N_TILES + bn, cutlass.Int32(1), sem="relaxed",
                                   scope="gpu")
        if old == TOPK - 1:
            pos = cute.arch.atomic_add(sNum.iterator, cutlass.Int32(1))
            sPair[pos] = tok
    # 3. acquire: the other slots' rows (written by other blocks before their release) are visible below
    cute.arch.fence_acq_rel_gpu()
    cute.arch.sync_threads()
    # 4. sum: 16 threads per token row (16 B = 8 columns each), num_threads / 16 rows per pass
    nl = sNum[0]
    c = tid % SUM_THREADS_PER_ROW
    chunk = bn * SUM_THREADS_PER_ROW + c
    for j in cutlass.range(tid // SUM_THREADS_PER_ROW, nl, num_threads // SUM_THREADS_PER_ROW):
        t = sPair[j]
        vals = cute.make_rmem_tensor(cute.make_layout((TOPK, 8), stride=(8, 1)), cutlass.BFloat16)
        for k in cutlass.range_constexpr(TOPK):
            cute.autovec_copy(mSlotV[t * TOPK + k, chunk, None], vals[k, None])
        res = cute.make_rmem_tensor(cute.make_layout(8), cutlass.BFloat16)
        for h in cutlass.range_constexpr(8):
            acc = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(TOPK):
                if mIds[t * TOPK + k] >= 0:
                    acc = acc + mTw[t, k] * vals[k, h].to(cutlass.Float32)
            res[h] = acc.to(cutlass.BFloat16)
        cute.autovec_copy(res, mOutV[t, chunk, None])
    # 5. the summed slot rows are dead: drop their L2 lines without a DRAM write-back (discard.global.L2, 128 B).
    #    The barrier orders every thread's reads of a line before any thread's discard of it. Each (slot row, N tile)
    #    segment is 256 B = 2 lines owned by this (token, bn) alone; a token row owns TOPK x 2 = 16 lines.
    if cutlass.const_expr(DISCARD_SUMMED_ROWS):
        cute.arch.sync_threads()
        for q in cutlass.range(tid, nl * (2 * TOPK), num_threads):
            t = sPair[q // (2 * TOPK)]
            r = q % (2 * TOPK)
            _discard_l2_line(mSlotV[t * TOPK + r // 2, bn * SUM_THREADS_PER_ROW + (r % 2) * 8, None].iterator)


@cute.kernel
def fc2_kernel(mInter: cute.Tensor, mW2: cute.Tensor, mSorted: cute.Tensor, mTile: cute.Tensor, mSlotW: cute.Tensor,
               mSlotV: cute.Tensor, mOutV: cute.Tensor, mTw: cute.Tensor, mIds: cute.Tensor, mCnt: cute.Tensor,
               mReady: cute.Tensor, num_threads: cutlass.Constexpr, warps_m: cutlass.Constexpr,
               warps_n: cutlass.Constexpr, s_warps_m: cutlass.Constexpr, s_warps_n: cutlass.Constexpr,
               overlap: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    bm, bn, _ = cute.arch.block_idx()
    tile = mTile[bm]
    if tile >= 0:
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BM), 128)
        sB = smem.allocate_tensor(cutlass.BFloat16, _smem_layout(BN), 128)
        sPair = smem.allocate_tensor(cutlass.Int32, cute.make_layout(BM), 16)
        sNum = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), 16)   # K4a: 16 B inside K3a's 256 B slack
        sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(2 * STAGES), 8)   # K8a: full/empty mbarriers
        row0 = tile // TILE_ROW_MULT
        e = (tile // 4) % E
        code = tile % 4
        pmaj = _pad_m_major()                 # step K14a: padded-tile warp order
        if code == 3:                         # 128-row class
            if cutlass.const_expr(_pad128_grid()):
                if mSorted[row0 + BM - 16] < 0:   # step K14a: 97..112 real rows -> remainder grid / warp order
                    _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum,
                              sBar, e, row0, bn, tid, BM, num_threads, s_warps_m, s_warps_n, mReady, bm, overlap,
                              pmaj)
                else:                         # full 128-row tile: FC2_WARPS (K12a: 2 x 4 warps)
                    _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum,
                              sBar, e, row0, bn, tid, BM, num_threads, warps_m, warps_n, mReady, bm, overlap, False)
            else:
                _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, sBar,
                          e, row0, bn, tid, BM, num_threads, warps_m, warps_n, mReady, bm, overlap, False)
        else:                                 # remainder tile: 32 / 64 / 96 rows, FC2_SMALL_WARPS (K12a: 2 x 4)
            if code == 0:
                _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum, sBar,
                          e, row0, bn, tid, ROW_GRANULE, num_threads, s_warps_m, s_warps_n, mReady, bm, overlap, pmaj)
            else:
                if code == 1:
                    _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum,
                              sBar, e, row0, bn, tid, 2 * ROW_GRANULE, num_threads, s_warps_m, s_warps_n, mReady,
                              bm, overlap, pmaj)
                else:
                    _fc2_tile(mInter, mW2, mSorted, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, sA, sB, sPair, sNum,
                              sBar, e, row0, bn, tid, 3 * ROW_GRANULE, num_threads, s_warps_m, s_warps_n, mReady,
                              bm, overlap, pmaj)


# --------------------------------------------------------------------------------------------------------------
# host-side launch plan (compiled once; n and max_tiles are runtime arguments)
# --------------------------------------------------------------------------------------------------------------
def _launch_route(mIdsT, mHist, mSorted, mTile, mReady, mCnt, mOutV, n, nb, max_tiles, stream, use_pdl: bool):
    """Step K7b (called while tracing a @cute.jit launch plan): per-block histograms, then per-block placement (each
    block redundantly scans hist), two launches on `stream`; use_pdl launches route_place as a programmatic
    dependent of route_hist."""
    route_hist_kernel(mIdsT, mHist, mCnt, mOutV, n, use_pdl).launch(
        grid=[nb, 1, 1], block=[RT_THREADS, 1, 1], smem=E * 4 + 128, stream=stream)
    route_place_kernel(mIdsT, mHist, mSorted, mTile, mReady, n, nb, max_tiles, use_pdl).launch(
        grid=[nb, 1, 1], block=[RT_THREADS, 1, 1], smem=PLACE_SMEM_BYTES, stream=stream, use_pdl=use_pdl)


@cute.jit
def moe_forward(x_ptr: cute.Pointer, w13_ptr: cute.Pointer, w2_ptr: cute.Pointer, tw_ptr: cute.Pointer,
                ids_ptr: cute.Pointer, out_ptr: cute.Pointer, sorted_ptr: cute.Pointer, tile_ptr: cute.Pointer,
                inter_ptr: cute.Pointer, slot_ptr: cute.Pointer, slot32_ptr: cute.Pointer, cnt_ptr: cute.Pointer,
                hist_ptr: cute.Pointer, ready_ptr: cute.Pointer, n: cutlass.Int32, max_tiles: cutlass.Int32,
                stream: cuda.CUstream):
    cap = max_tiles * BM
    mIds = cute.make_tensor(ids_ptr, cute.make_layout(n * TOPK))
    mTw = cute.make_tensor(tw_ptr, cute.make_layout((n, TOPK), stride=(TOPK, 1)))
    mX = cute.make_tensor(x_ptr, cute.make_layout((n, H // 8, 8), stride=(H, 8, 1)))    # rows as 16 B chunks
    mW13 = _w13_tensor(w13_ptr)      # step K10a: tile-packed copy of w13 (W13_LAYOUT "given": w13 as passed)
    mW2 = _w2_tensor(w2_ptr)         # step K10a: tile-packed copy of w2
    mSorted = cute.make_tensor(sorted_ptr, cute.make_layout(cap))
    mTile = cute.make_tensor(tile_ptr, cute.make_layout(max_tiles))
    mReady = cute.make_tensor(ready_ptr, cute.make_layout(max_tiles))     # step K9b readiness counters
    mInter = cute.make_tensor(inter_ptr, cute.make_layout((cap, I), stride=(I, 1)))
    # K5a: the per-slot rows viewed as Int32 words (one word = 2 adjacent bf16 columns) for fc2's packed stores
    mSlotW = cute.make_tensor(slot32_ptr, cute.make_layout((n * TOPK, H // 2), stride=(H // 2, 1)))
    # K4a: 16 B-chunk views of the per-slot rows and of the output for the last-arriver sum, and the arrival counters
    mSlotV = cute.make_tensor(slot_ptr, cute.make_layout((n * TOPK, H // 8, 8), stride=(H, 8, 1)))
    mOutV = cute.make_tensor(out_ptr, cute.make_layout((n, H // 8, 8), stride=(H, 8, 1)))
    mCnt = cute.make_tensor(cnt_ptr, cute.make_layout((n, FC2_N_TILES), stride=(FC2_N_TILES, 1)))

    # step K7b: per-block histograms -> per-block placement
    nb = (n + RT_TOK - 1) // RT_TOK
    mIdsT = cute.make_tensor(ids_ptr, cute.make_layout((n, TOPK), stride=(TOPK, 1)))   # a token's 8 ids (32 B)
    mHist = cute.make_tensor(hist_ptr, cute.make_layout((nb, E), stride=(E, 1)))
    _launch_route(mIdsT, mHist, mSorted, mTile, mReady, mCnt, mOutV, n, nb, max_tiles, stream, RT_USE_PDL)
    n_fastest = FC1_ORDER == "n_fastest"
    fc1_grid = [FC1_N_TILES, max_tiles, 1] if n_fastest else [max_tiles, FC1_N_TILES, 1]
    fc1_kernel(mX, mW13, mSorted, mTile, mInter, mReady, FC1_THREADS, FC1_WARPS[0], FC1_WARPS[1],
               FC1_SMALL_WARPS[0], FC1_SMALL_WARPS[1], n_fastest, FC2_OVERLAP).launch(
        grid=fc1_grid, block=[FC1_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC1_MIN_BLOCKS)
    fc2_kernel(mInter, mW2, mSorted, mTile, mSlotW, mSlotV, mOutV, mTw, mIds, mCnt, mReady, FC2_THREADS,
               FC2_WARPS[0], FC2_WARPS[1], FC2_SMALL_WARPS[0], FC2_SMALL_WARPS[1], FC2_OVERLAP).launch(
        grid=[max_tiles, FC2_N_TILES, 1], block=[FC2_THREADS, 1, 1], smem=GEMM_SMEM_BYTES, stream=stream,
        min_blocks_per_mp=FC2_MIN_BLOCKS, use_pdl=FC2_OVERLAP)


def _ptr(t: torch.Tensor, dtype):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


_COMPILED = {}   # one compiled launch plan per device; n is a runtime argument (no per-n JIT)

# step K10a: one-time weight repack, cached by tensor identity (data_ptr, shape, stride, dtype, device) as vLLM does at
# load time; never redone for a weight already seen. Entry = (weakref to the source tensor, its version counter at
# pack time, packed copy). A dead source (its address may be reused by a different tensor) or an in-place update
# (version counter moved) forces a repack; the weakref callback drops the entry (and frees the copy) with the source.
_PACKED = {}
REPACK_COUNT = [0]   # diagnostic: number of repack launches so far (a timed call must not increase it)


def _evict_packed(key, ref):
    ent = _PACKED.get(key)
    if ent is not None and ent[0] is ref:
        del _PACKED[key]


def _version_of(w: torch.Tensor) -> int:
    try:
        return w._version
    except RuntimeError:     # inference tensors carry no version counter (and cannot be updated in place)
        return -1


def _packed_weight(w: torch.Tensor, kind: str, dev, stream) -> torch.Tensor:
    if (W13_LAYOUT if kind == "w13" else W2_LAYOUT) != "tile_packed":
        return _aligned(w)
    key = (kind, w.data_ptr(), tuple(w.shape), tuple(w.stride()), w.dtype, dev.index)
    ent = _PACKED.get(key)
    if ent is not None and ent[0]() is not None and ent[1] == _version_of(w):
        return ent[2]
    src = _aligned(w)
    packed = torch.empty(src.numel(), dtype=torch.bfloat16, device=dev)
    ckey = ("repack_" + kind, dev.index)
    fn = repack_w13 if kind == "w13" else repack_w2
    args = (_ptr(src, cutlass.BFloat16), _ptr(packed, cutlass.BFloat16), stream)
    compiled = _COMPILED.get(ckey)
    if compiled is None:
        compiled = cute.compile(fn, *args)
        _COMPILED[ckey] = compiled
    compiled(*args)
    REPACK_COUNT[0] += 1
    ref = weakref.ref(w, lambda r, k=key: _evict_packed(k, r))
    _PACKED[key] = (ref, _version_of(w), packed)
    return packed


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, topk_weights: torch.Tensor,
                topk_ids: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        dev = x.device
        stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        if tuple(w13.shape) != (E, 2 * I, H) or tuple(w2.shape) != (E, H, I):
            raise ValueError("contract: w13 (256, 1024, 2048), w2 (256, 2048, 512)")
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
            raise TypeError("contract: x, w13, w2 bfloat16")
        x = _aligned(x)
        w13 = _packed_weight(w13, "w13", dev, stream)   # step K10a: tile-packed copy (repacked once per weight)
        w2 = _packed_weight(w2, "w2", dev, stream)
        if topk_weights.dtype != torch.float32 or topk_ids.dtype != torch.int32:
            raise TypeError("contract: topk_weights float32, topk_ids int32")
        tw = _aligned(topk_weights)
        ids = _aligned(topk_ids)

        max_tiles = (TOPK * n + BM - 1) // BM + E      # upper bound on sum_e ceil(rows_e / BM); depends only on n
        cap = max_tiles * BM
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        sorted_rows = torch.empty(cap, dtype=torch.int32, device=dev)
        tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
        inter = torch.empty(cap, I, dtype=torch.bfloat16, device=dev)
        slot = torch.empty(n * TOPK, H, dtype=torch.bfloat16, device=dev)
        cnt = torch.empty(n, FC2_N_TILES, dtype=torch.int32, device=dev)   # K4a arrival counters (route sets them)
        nb = (n + RT_TOK - 1) // RT_TOK
        hist = torch.empty(nb, E, dtype=torch.int32, device=dev)   # K7b: per-block expert histograms
        ready = torch.empty(max_tiles, dtype=torch.int32, device=dev)   # K9b: readiness counters (route zeroes them)

        args = (
            _ptr(x, cutlass.BFloat16), _ptr(w13, cutlass.BFloat16), _ptr(w2, cutlass.BFloat16),
            _ptr(tw, cutlass.Float32), _ptr(ids, cutlass.Int32), _ptr(out, cutlass.BFloat16),
            _ptr(sorted_rows, cutlass.Int32), _ptr(tile_expert, cutlass.Int32), _ptr(inter, cutlass.BFloat16),
            _ptr(slot, cutlass.BFloat16), _ptr(slot, cutlass.Int32), _ptr(cnt, cutlass.Int32),
            _ptr(hist, cutlass.Int32), _ptr(ready, cutlass.Int32), cutlass.Int32(n),
            cutlass.Int32(max_tiles),
            stream,
        )
        key = dev.index if dev.index is not None else torch.cuda.current_device()
        compiled = _COMPILED.get(key)
        if compiled is None:
            compiled = cute.compile(moe_forward, *args)
            _COMPILED[key] = compiled
        compiled(*args)
        return out
