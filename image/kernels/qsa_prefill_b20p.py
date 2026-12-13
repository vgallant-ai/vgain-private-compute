"""Qwen4 QSA prefill sparse attention -- track B, step B20p: padding rows (token_to_req < 0) handled
inside the kernel (correctness / integration, no new optimisation): the union kernel treats a row
whose request is negative as a row without tokens (one select on the request word it already loads),
so such a row adds nothing to its group's union, no block_table / kv load is formed for it, its indices
and position are ignored and its output row is +0.0; output bitwise equal to the seed B19w on every
input without padding rows (notes in "B20p" before the domain notes).

Step B19w: KV addressing correct for kv buffers of
2^31 elements or more (correctness / integration, no new optimisation): the 2^31-element refusal is
removed and every global KV address is formed with the row index widened to 64 bits BEFORE the multiply
(Int64(row) * 1024, not Int64(row * 1024)); output bitwise equal to the seed B18i (notes in "B19w" before
the domain notes).

Step B18i: the per-item boundary (epilogue + next
item + item start).  The next item's ticket / order / permutation / count / tile-0 metadata are
fetched during the current epilogue (NXT 3), its Q rows, unit 0 of tile 0 and tile-1 metadata are
issued from the epilogue (NXU 2), the gate copy is issued in the last tile (GATE pv1), and the
epilogue's IEEE gate division runs as a checked straight-line form (EDV 1); output bitwise equal to
the seed B17s (notes in "B18i" before the domain notes).

Step B17s: the softmax block's membership mask
built from 4 warp ballots per tile (SMK "bits": one constant-bit test + select per element instead
of a 64-bit mask-word load / shift / test); softmax arithmetic unchanged, output bitwise equal to the
seed B16c (notes in "B17s" before the domain notes).

Step B16c: B15r's register-resident K / V
ldmatrix lane offsets (LDA "off") ported onto B15c, with B15r's next lever LDZ 2 (the gather /
zero-fill destinations made opaque the same way; output bitwise equal to both parents; notes in
"B16c" before the domain notes).

Step B15c: B14m's O-rescale placement (SMX 3: the softmax's O rescale moved to each P V chunk's
first step) ported onto B14c; B14m's S_PRE 2 measured and not kept (output bitwise equal to both
parents; notes in "B15c" before the domain notes).

Step B15r (second parent, on B14c): the K / V ldmatrix class offsets made opaque once per CTA so
the tile loop stops rebuilding them from the lane id (LDA "off"; notes in "B15r").

Step B14c: B13w's K/V ring changes (REL_FORM "all",
EREL 1, ISSUE i23, PV_PRE 1) ported onto B13c (output bitwise equal to both parents; notes in "B14c"
before the domain notes).

Step B13c: B12e's staged epilogue (EPI "stage",
EROW 1) ported onto B12g (output bitwise equal to both parents; notes in "B13c" before the domain
notes).

Step B12g: the ring refill's issue cost on the
MMA warps (hoisted per-tile gather sources, no per-refill commit; see "B12g" below) on step
B11c: B10s's shared-memory operand change
(W_PRE = 2 + Q_RES = 1 in _GroupedAttention's S phase) ported onto step B10p, whose prep chain in
front of the attention kernel is shortened (ItemOrder + RowPerm fused into one launch with a cheaper exact
permutation search, PDL on the UnionPrep -> prep-tail edge) on B9c (B8r's membership-aware row ->
warp assignment on B7c: B6z's cp.async zero fill + B6s's membership-sparse MMA skipping on the B5m
mbarrier ring; B4p: persistent longest-first CTA scheduling).

Contract: see reference.py (the spec).  Self-authored CuTe DSL kernels, launched back to back on
the current stream.  B9c: four (UnionPrep, ItemOrder, RowPerm (B8r), GroupedAttention); B10p
(selected): three (UnionPrep, OrderPerm = ItemOrder + RowPerm, GroupedAttention):

1. ``_UnionPrep`` (grid = groups, 512 threads): for every group of 16 consecutive query rows it
   builds the union of the rows' tokens as a sorted list of distinct 4-token blocks plus, per
   union entry, a 64-bit token-membership mask (bit 4*row + j = "row uses token j of the block")
   and the kv row of the block's first token.  ``slot`` separates rows of different requests in
   one group (slot = first row of the group with the same token_to_req); an entry's value is
   ``slot << 23 | block`` (= the seed's sort key >> 4), and entries are in ascending value order.
   B2p method (replaces the seed's 8192-key bitonic sort, 91 barrier-separated passes): per window
   of 32768 entry values (one window covers every value of a 128K-token context; larger ranges
   take further windows starting at the smallest remaining value, found with an atomic min):
     C1 one bit per selected value and per open tail block in a shared-memory bitmap
        (red.shared.or: order-independent, so deterministic);
     C2 popcount of the bitmap words + block exclusive scan -> rank of every union entry
        (= its position in the ascending union, identical to the seed's sort + tail merge);
     C3 every selection ORs its row bit and the entry's window offset into a per-entry word
        found by rank (the open tail blocks OR a tail flag instead);
     C4 one thread per entry (coalesced stores): kv row of token 0 and the 64-bit mask
        (15 per selecting row, (1 << tail) - 1 per row whose open block it is).
   5 block barriers per window instead of 91 + 21; ~41 KB shared memory.  Outputs unchanged in
   B4p; block 0 thread 0 additionally zeroes the attention kernel's work counter (``mCtr``), which
   is safe because the attention kernel follows in stream order (also under CUDA-graph replay).

2. ``_ItemOrder`` (B4p, grid = ceil(groups / 256), 256 threads): work item = (group, KV head).
   Each group's rank in (union count desc, group asc) is computed by comparison against all keys
   staged through shared memory (deterministic, no atomics, ~6-8 us); layout "head" (selected)
   writes order[rank] = (g, head 0) and order[groups + rank] = (g, head 1): KV head 0 of every group
   longest-first, then KV head 1 longest-first.  Keeping one head's K/V working set (~70-80 MiB at
   the deep shapes) resident in the 128 MiB L2 measured 2-3 % faster than pure LPT (layout "pair",
   heads adjacent) on d23k-d114k.

3. ``_GroupedAttention`` (B4p: persistent, grid = SM count (188), 256 threads = 8 warps, 1 CTA/SM;
   was grid = (groups, 2 KV heads) = 952 CTAs for 476 groups).  Each CTA takes work items from a
   global atomic counter (thread 0, atom.global.add, broadcast through shared memory) in the
   ``_ItemOrder`` sequence until the counter passes groups * 2; Q tile, accumulators and softmax
   state are re-initialised per item, everything inside an item is the seed's code.  Item (g, h)
   computes the 16 rows x 8 query heads = 128 MMA rows of KV head h over the group's union in
   tiles of 64 tokens (16 union blocks); S = Q K^T and O += P V with mma.sync m16n8k16 bf16 ->
   fp32, fp32 online softmax, membership-mask -inf, epilogue O / sum -> bf16 -> * sigmoid(gate)
   in fp32 -> bf16; empty rows -> 0.  MMA loop bodies, softmax and epilogue are B1's.
   B3k (one lever: gather latency hiding): the 32 KB K/V buffer is the seed's 64 x 256 tile, stored
   as four 8 KB 64-column swizzle atoms.  S k-steps 4a..4a+3 read only atom a and P V chunk c reads
   only atom c, so the buffer is used as a ring of NSLOT column units (unit = 256 / NSLOT columns of
   the 64-token K or V tile; K unit j and V unit j both live in slot j).  The gather stream per tile
   is K unit 0..NSLOT-1, V unit 0..NSLOT-1; before consuming a unit every thread waits for its own
   cp.async group and the block passes ONE barrier, which also frees the slot consumed just before;
   that slot immediately receives the gather NSLOT - 1 units ahead (crossing into the next tile).
   So NSLOT - 1 units of K/V are in flight during every MMA phase and the softmax.  The per-tile
   metadata (kv row of token 0, membership mask of the 16 union entries) is double-buffered and
   fetched by cp.async (threads 0-15, one entry each, zero-filled past the union) together with
   the next tile's first K unit.  NSLOT = 2 (16 KB units, 4 barriers per tile vs the seed's 5,
   255 registers, no spill); NSLOT = 4 measured slower (8 barriers per tile) and spills 4 B.
   MMA order per accumulator element is unchanged, so the output is bitwise equal to B2p's.
   B4p measured (probe, graph replay after L2 flush, us, seed -> B4p): d0k 1549 -> 1290,
   d23k 3473 -> 3247, d46k 4022 -> 3645, d69k 3703 -> 3537, d91k 3397 -> 3215, d114k 4434 -> 4008;
   output bitwise equal to B3k.  Alternatives kept selectable (``Model(sched=..., layout=...)``):
   sched "launch" (persistent, counter in launch order), "static" (snake assignment of the ordered
   list, no counter; 8 B stack frame) -- both slower.  254 registers, no spill.
   B5m (one lever: ring synchronisation): the 4 per-tile block barriers are replaced by two
   mbarriers per ring slot (64 B of shared memory).  FULL[s] (count 256 + 8) completes when the
   unit placed in slot s has landed: every thread issues cp.async.mbarrier.arrive.noinc after its
   gathers ("async" form: the hardware arrives when the thread's earlier cp.async have completed),
   then one elected lane per warp arrives (release) after __syncwarp, which orders the lanes'
   zero-fill st.shared.  EMPTY[s] (count 8) gets one elected arrive per warp after the warp's last
   ldmatrix of the unit.  Issuers wait EMPTY (parity of the slot's previous use), consumers wait
   FULL (parity (b // NSLOT) & 1; every slot is used twice per tile, so parities are static).
   The refill of slot s is issued inside the MMA loop of the unit consumed before it, after
   ISSUE = "i42" (MMA step 4 of 8 of a K unit, step 2 of 8 of a V unit) instead of at the unit
   start: warps then drift by up to ~half a unit without stalling each other.  Q and tile metadata
   (cp.async) are covered by the FULL arrive of the next unit; the metadata slot's reuse (tile
   t + 2 into slot t & 1) is ordered by the EMPTY wait that precedes it.  Block barriers left: 2
   per item (tile-0 metadata, item hand-out), 0 per tile (B4p: 4 per tile + 2 per item).  250
   registers, no spill.  Gathers, MMA order, softmax and epilogue are B4p's: output bitwise equal.
   Measured (probe, graph replay after 512 MiB flush, unlocked clocks, attention main time,
   B4p -> B5m): d0k 1226 -> 1138, d23k 3204 -> 3018, d46k 3605 -> 3403, d69k 3497 -> 3304,
   d91k 3171 -> 3002, d114k 3964 -> 3742 us (-5.9 % geomean); issuing at unit start costs +3 %,
   the "wait" FULL form (cp.async.wait_group + per-warp arrive) +13 %, NSLOT = 4 +4..18 %.
   B6s (one lever: membership-sparse MMA skipping; ring form, issue point, gathers, item order,
   softmax, P bf16, epilogue and both prep kernels unchanged).  Warp w's MMA rows are query rows
   2w, 2w + 1, i.e. membership-mask byte w.  Once per tile and warp, one vote.ballot over the
   tile's 16 entries gives the 4-bit set of used 16-token pairs (pair j = entries 4j..4j+3); lanes
   l and l + 16 read entry l & 15.  The tile's metadata slot is valid there: it was cp.async'd with
   K unit 0 of tile t - 1 and covered by that unit's FULL phase (tile 0: the item's block barrier),
   and is overwritten only after the EMPTY phase of tile t's V unit 0, which needs this warp's
   release after the read.  Selected form (S_FORM = PV_FORM = "two", DTHR = VTHR = 3): a warp that
   uses >= 3 pairs runs the seed's dense k-outer unit (S) / chunk-outer unit (P V); a warp using
   <= 2 pairs runs the used pairs only: S pair-major (Q ldmatrix per pair, 8 k-steps of the pair's
   2 MMAs), P V slice-outer (per used k16 slice all of the unit's O chunks).  Every skip block is a
   warp-uniform once-loop (while go: body; go = again, `again` a runtime-false ballot identity) so
   ptxas keeps branches instead of predicated HMMA.  The ring refill (issue_unit) is at a static
   position outside the skip blocks, once in each of the two complementary paths: every warp issues
   every unit exactly once and the FULL wait / EMPTY release stay where B5m has them (dense path:
   after k-step 4 of 8 / P V step 2 of 8; skip path: before pair 2 of 4 / slice 1 of 4).
   Exactness: a skipped S pair stays 0 and is then masked to -inf for both of the warp's rows (as a
   computed one); a skipped slice has P == 0 in all of the warp's rows; the per-element k order is
   unchanged -> output bitwise equal to B5m (all shapes and gate cases checked).
   Measured (probe, graph replay after 512 MiB flush, full call, us, B5m ->
   B6s): d0k 1176 -> 1165, d23k 3062 -> 2938, d46k 3449 -> 3307, d69k 3345 -> 3207, d91k 3045 ->
   2902, d114k 3786 -> 3628 (-3.7 % geomean); prep (UnionPrep + ItemOrder) unchanged (42-47 us).
   232 registers (B5m 250), no spill; SASS HMMA 256 -> 512, LDSM 144 -> 336 (two code paths).
   Forms measured (geomean vs B5m): "pair"/"kc" (B4s form, DTHR = VTHR = 4) +1.0 %; "pairq"/"kc"
   -0.6 %; "two"/"kc" -1.6 %; "two"/"two" -1.9 % (DTHR 4) / -3.7 % (3) / -3.3 % (2, VTHR 3);
   S-only "two"/"dense" +0.6 %; P V-only "dense"/"two" -2.1 % (VTHR 4) / -1.1 % (3); "kp" (k-outer,
   per-(k, pair) branch) +33 %; "twokp" +23 %; "twoq" -1.6 %; "cmp" (compacted slots) -2.2 / -2.5 %.
   The executed-MMA cut (thr 4: 31-35 % at depth) turns into little time because the tile pace is
   set by the most loaded SMSP (warps k, k + 4): its per-tile share falls only to 0.82-0.86, and the
   pair-major S path has 2 dependent 8-MMA accumulator chains per pair (2 warps per SMSP cannot
   hide the latency), so 3-pair warps run slower than the dense unit; with DTHR = 3 the executed
   share is 0.72-0.76 and the SMSP tile maximum 0.90-0.92 at depth.
   B7c (combine step, no new lever: B6z's zero fill ported onto B6s; persistent CTAs, work counter,
   item order, _UnionPrep / _ItemOrder (byte-identical), skip forms and thresholds (S = PV = "two",
   DTHR = VTHR = 3), EMPTY form, unit and gather order, Q in shared memory, MMA, softmax, P bf16
   and epilogue unchanged).  ZFILL = "select": every lane issues one cp.async.cg per 16 B of each
   of its gather rows with src-size = used ? 16 : 0; the source is the kv row when the token is
   used, else kv row 0 (in bounds) at the lane's own column of the same K / V part (never read:
   src-size 0 zero-fills).  The unused rows thus land through the async proxy like the used ones,
   so FULL[s] needs only the 256 cp.async.mbarrier.arrive.noinc (count 256 + 8 -> 256) and the
   per-warp bar.warp.sync + elected release arrive is gone.  The lane's destination / row base
   (z_dst, z_tok, kv_src) is computed once per kernel.  Q's st.shared fill is still ordered by the
   tile-0 block barrier.  Attention kernel SASS (B6s -> B7c): 232 -> 232 registers, 0 stack, no
   spill (B6z alone: 255 + 8 B stack, 1 STL / 1 LDL); BAR 3 -> 3; SYNCS 43 -> 34 (ARRIVE 13 -> 4,
   PHASECHK 26, EXCH 4); STS 59 -> 23 (STS.128 52 -> 16: the K/V zero-fill stores are gone, Q's remain);
   LDGSTS 58 -> 58 (44 predicated + 8 -> 16 predicated + 36 unpredicated .128: src-size in a
   register); HMMA 512, LDSM 336, ARRIVES.LDGSTSBAR 9 unchanged; 7245 -> 7181 instructions.
   The dense issue point was re-measured with the zero fill: ISSUE "i44" (K unit: after MMA step
   4 of 8 as before; V unit: after step 4 of 8 = between the two O chunks, was step 2), and the
   pair-major S skip path refills before pair 1 of 4 (PIS = 1, B6s: 2); P V skip slice KIS = 1.
   Output bitwise equal to B6s on all six shapes and every gate case (n = 1, 2, 7, 127, 128, 129,
   1000, 4097, 7616, 8192, chunk at position 0, permuted block table, two requests, q x 8,
   determinism, CUDA-graph replay with new indices / positions in the same buffers).
   Measured (probe, graph replay after 512 MiB flush, unlocked clocks,
   full call, us, B6s -> B7c): d0k 1165 -> 1115, d23k 2937 -> 2802, d46k 3306 -> 3156, d69k 3205
   -> 3065, d91k 2897 -> 2778, d114k 3623 -> 3467 (-4.4 % geomean; main = full - prep -4.4 %);
   prep 39-43 us, unchanged.  Configurations (zero fill / issue / PIS / KIS, geomean vs B6s):
   B6z alone +0.6 %; select i42 -1.5..-1.8 % (i41 +2.1 %, i41 KIS 0 +2.5 %, i32 -0.6 %, i52
   +1.0 %, i43 -3.2 %, i44 -4.0..-4.1 %, i45 -0.6 %, i46 +3.2 %); "branch" (CuTe copy + src-size 0
   cp.async for unused rows only, 236 registers) i42 +0.6 %; select i42 KIS 2 -1.5 %, i43 KIS 0
   -3.3 % / KIS 2 -2.8 %, i44 KIS 0 -4.2 % / KIS 2 -3.5 %, i44 PIS 1 -4.4 % / PIS 3 -3.4 %; the
   seed's st.shared fill at i42 +0.0 % (port control) and at i44 -2.2 %.  So the zero fill alone
   is worth ~-1.8 % on top of B6s at the seed's issue point, and the later V issue point ~-2.2 %
   on its own (with the st.shared fill); together -4.1 % (PIS 1: -4.4 %), i.e. the two add.  B6z
   (B5m + zero fill, no MMA skipping: HMMA 256, 255 registers + 8 B stack) measured +0.6 % vs
   B6s, so the combination beats both parents: -4.4 % vs B6s, -5.0 % vs B6z.
   B8r (one lever on B6s: work balance across warps / SMSPs by a per-group permutation of the 16
   query rows).  ``_RowPerm`` (kernel 1c, grid = groups, 256 threads, after ``_ItemOrder``) writes
   perm[g] (int64): nibble s = group-local query row computed in MMA rows 8s .. 8s + 7, so warp w
   holds rows nibble(2w), nibble(2w + 1) and SMSP k holds warps k, k + 4.  Rule "full": cost model =
   the B6s skip forms (a warp using n of a tile's 4 pairs executes n if n < 3 else 4 pairs, for S
   and for P V); C[a][b] = sum over tiles of the cost of rows a, b in one warp; rows -> 8 units by
   greedy min-cost matching + 2 passes of partner exchange; units -> SMSPs by all 105 pairings,
   minimising the sum over tiles of the maximum SMSP cost (ties -> lowest index; integer work, no
   atomics: deterministic).  Applied in the attention kernel per item: the Q tile stays in shared
   memory in original row order and the warp's ldmatrix row addresses select rows nibble(2w) /
   nibble(2w + 1) (same swizzle class, row & 7 = lane & 7); the ballot reads the two rows' mask
   nibbles, the -inf masking each accumulator row's own nibble, softmax state follows the row, and
   the epilogue writes MMA row m to query row r0 + nibble(m >> 3) with that row's gate.  A row's bits
   do not depend on which warp / path computes it (fixed per-element k order; skipped S pairs are
   masked to -inf as computed ones are; skipped P V slices have P == 0), so the output is unchanged.
   B9c (combine step, no new lever: B8r's _RowPerm and its use in _GroupedAttention ported exactly
   (rule "full", 2 exchange passes) onto B7c; ring, gathers, zero fill, issue code, item order,
   _UnionPrep / _ItemOrder (byte-identical), skip forms, DTHR = VTHR = 3, softmax, P bf16 and
   epilogue arithmetic unchanged).  Probe (graph replay after a 512 MiB
   flush, unlocked clocks, median of 30-40, paired/interleaved with the seed in one process):
   Output bitwise equal to B7c on all six shapes and every gate case (n = 1, 2, 7, 127, 128, 129,
   1000, 4097, 7616, 8192, chunk at position 0, permuted block table (= identity table bits), two
   requests with a straddling group, q x 8, repeat determinism, CUDA-graph replay with new q /
   indices / positions / gate in the captured buffers); every perm[g] is a permutation of 0..15.
   Registers (cuobjdump): attention 232 -> 244 (B8r on B6s: 232 -> 240), 0 stack / STL / LDL; RowPerm
   40, UnionPrep 44, ItemOrder 26, no spill; HMMA 512, LDSM 336, LDGSTS 58, BAR 3, SYNCS 34 unchanged.
   Shares (dense = 1; d0k / d23k / d46k / d69k / d91k / d114k), B7c -> B9c: max-SMSP 0.990 / 0.917 /
   0.903 / 0.898 / 0.904 / 0.903 -> 0.986 / 0.859 / 0.851 / 0.826 / 0.838 / 0.850; executed 0.965 /
   0.757 / 0.726 / 0.729 / 0.731 / 0.716 -> 0.957 / 0.702 / 0.684 / 0.661 / 0.669 / 0.676; max-warp
   0.994 / 0.997 x 5 unchanged (same as B8r: the permutation depends only on the selections).
   Issue positions with the permutation (full-call geomean vs B7c in the same probe): ISSUE i42
   +1.23 %, i43 -0.17 %, i44 -1.08 %, i45 +2.05 % (PIS = KIS = 1); at i44: PIS 0 -0.77 %, 1 -1.04 %,
   2 -0.62 %, 3 +0.31 %; KIS 0 -1.27 % / -1.29 % / -1.25 % (two probes, duplicated instance), 1
   -1.04 % / -1.05 % / -1.04 %, 2 -0.59 %.  Selected: ISSUE i44, PIS 1 (seed's), KIS 0 (seed: 1).
   Selected config, us, B7c -> B9c (full call): d0k 1117.2 -> 1127.4, d23k 2804.7 -> 2766.8, d46k
   3154.2 -> 3111.9, d69k 3065.0 -> 2991.1, d91k 2776.1 -> 2717.7, d114k 3466.2 -> 3418.1 (+0.9 /
   -1.4 / -1.3 / -2.4 / -2.1 / -1.4 %, geomean -1.3 %); main (full - prep) 1075.2 -> 1075.2,
   2760.7 -> 2702.3, 3106.1 -> 3041.3, 3020.4 -> 2922.5, 2732.0 -> 2653.2, 3420.2 -> 3344.4 (0.0 /
   -2.1 / -2.1 / -3.2 / -2.9 / -2.2 %, geomean -2.1 %); prep 42.0 / 44.0 / 48.1 / 44.5 / 44.0 / 46.1
   -> 52.2 / 64.5 / 70.7 / 68.6 / 64.5 / 73.7 us, of which RowPerm 10.3 / 20.5 / 24.6 / 22.5 / 20.5 /
   27.6 (UnionPrep + ItemOrder unchanged).  B8r on B6s: main -0.7 / -2.4 / -2.4 / -3.4 / -3.2 /
   -2.3 % (geomean -2.4 %), full -1.5 %: the main-time gain carries over to B7c nearly unchanged
   (about 40 % of the max-SMSP cut, as on B6s); the full-call gain is a little smaller because the
   fixed RowPerm cost is a larger share of the shorter B7c call, and d0k (max-SMSP 0.990 -> 0.986)
   only pays the RowPerm cost.

   B10p (one lever: the time the prep chain UnionPrep -> ItemOrder -> RowPerm adds in front of
   _GroupedAttention; the attention kernel's work (items, order, permutation rule and result,
   ring, zero fill, issue positions, skip forms / thresholds, softmax, P bf16, epilogue), the
   UnionPrep outputs and the ItemOrder order are unchanged -- only the prep launches changed).
   Selected (``Model(prep="fused", perm_impl="v2", pdl="prep")``): ``_OrderPerm`` (kernel 1d,
   grid = ceil(groups / 512) + groups, 512 threads, minctasm 3 -> 40 registers, ~21.8 KB shared:
   3 CTAs / SM, all 477 CTAs resident in one wave): block 0 ranks the groups exactly like
   _ItemOrder (same keys, same order[]), blocks 1.. compute perm[g] exactly like _RowPerm "full"
   (same tile words, same C[a][b], same greedy + 2-opt sequence, same unit costs, same 105-pairing
   objective and (objective << 7 | index) argmin) with a different work split (perm_part_v2):
     R1 thread = one 16-token pair (4 coalesced 8 B loads), warp = 8 tiles: one vote.ballot per row
        gives the row's 8-tile nibble stream word directly, 2 shuffles OR the tile word;
     R2 C[a][b] = sum of an exact nibble-SWAR _pair_cost over 8 tiles per word (4 threads / pair);
     R3 the seed's greedy + 2-opt with the 4 candidate keys per lane loaded once and the winner
        decoded from a 120-entry table;
     R4 unit costs as bytes, PRMT gathers the 4 SMSPs' (u1, u2) bytes per pairing, byte max.
   Integer sums are order-independent, so every intermediate equals the seed's.  PDL "prep":
   UnionPrep (normal launch) executes griddepcontrol.launch_dependents as its first instruction;
   OrderPerm is launched with the PDL attribute and executes griddepcontrol.wait before anything
   else -- before the wait only its shared-memory carve-up and thread / block indices (no global
   load or store); it triggers nothing, so GroupedAttention is a normal stream-ordered launch
   (its griddepcontrol.wait is compiled out) and reads perm / order / counts / masks / Q only
   after OrderPerm has completed (which implies UnionPrep has completed: OrderPerm's wait).
   Graph-capturable, default stream, no host sync, no atomics added; deterministic.
   Bitwise: output, count, urow, umask, order and perm buffers equal to the seed (B9c) on all six
   shapes and every gate case (n = 1, 2, 7, 127, 128, 129, 1000, 4097 at position 1000; n = 1, 7,
   129, 1000 with the chunk at position 0; n = 7616, 8192; q x 8; permuted block table; two
   requests; repeat determinism; CUDA-graph replay with new q / indices / positions / gate in the
   captured buffers); every perm[g] a permutation of 0..15.  Same for every measured variant.
   Registers / shared memory (cuobjdump; shared = SharedStorage), B9c -> B10p: UnionPrep 44 / ~41.6
   KB -> 44 / ~41.6 KB (PDL trigger only); ItemOrder 26 / 8 KB + RowPerm 40 / ~7.3 KB -> OrderPerm 40
   / 22,320 B (keys 8 KB, tile words 4 KB, row streams 4 KB, unit costs 4 KB, C 1 KB, small 0.7 KB);
   GroupedAttention 244 / ~97 KB unchanged; 0 stack / LOCAL on all.
   Probe (CUPTI trace: kernel @ start + duration, us; time: full call, CUDA
   graph replay after a 512 MiB flush, unlocked clocks, median of 30 (80 in the PDL run),
   interleaved with the seed in one process).  Shapes d0k / d23k / d46k / d69k / d91k / d114k.
     seed (B9c):  UnionPrep 29.8 / 31.1 / 33.9 / 31.2 / 32.0 / 32.8, ItemOrder 6.5 / 6.8 / 6.4 /
                  6.5 / 6.5 / 6.4, RowPerm 11.5 / 21.8 / 24.2 / 22.1 / 20.2 / 25.7; prep end 48.0 /
                  59.9 / 64.3 / 60.2 / 58.8 / 65.3; attention 1127.7 / 2803.0 / 3048.7 / 2924.6 /
                  2677.4 / 3356.9; full 1123.3 / 2766.8 / 3109.9 / 2993.2 / 2715.1 / 3417.1
                  (geomean 2539.8).
     B10p:        UnionPrep 30.4 / 30.5 / 35.0 / 32.8 / 33.0 / 33.7, OrderPerm launched at 20.6 /
                  21.0 / 21.9 / 21.8 / 21.4 / 23.1 (waits during UnionPrep wave 2), active after
                  UnionPrep 11.5 / 14.2 / 14.9 / 14.2 / 13.3 / 14.9; prep end 41.9 / 44.7 / 49.9 /
                  47.0 / 46.3 / 48.6 (seed's tail after UnionPrep 18.2 / 28.8 / 30.4 / 29.0 /
                  26.8 / 32.5 -> 11.5 .. 14.9: -37 .. -54 %); attention 1125.8 / 2725.2 / 3040.9 /
                  2925.6 / 2652.9 / 3346.7; full 1116.7 / 2751.5 / 3091.5 / 2977.8 / 2699.3 /
                  3398.7 (-0.59 / -0.56 / -0.59 / -0.51 / -0.58 / -0.54 %, geomean 2525.5, -0.56 %).
                  Main = full - prep end: 1075.3 / 2706.9 / 3045.6 / 2933.0 / 2656.3 / 3351.8 ->
                  1074.8 / 2706.8 / 3041.6 / 2930.8 / 2653.0 / 3350.1 (unchanged within noise).
   Options measured (full-call geomean vs the seed in the same probe; prep end in us):
     "split" (RowPerm v1 work split, ItemOrder separate): -0.02 %; prep end 48.1 / 57.8 / 63.1 /
        58.5 / 57.6 / 63.1.  Plain coalescing alone hardly moves the RowPerm time.
     "fused" v1 (ItemOrder + RowPerm in one launch, thread-split loops, no PDL): -0.26 / -0.28 %;
        OrderPerm 13.3 / 21.0 / 21.7 / 21.0 / 19.4 / 23.2, prep end 43.0 / 52.0 / 54.3 / 54.5 /
        51.5 / 57.1.  Phase clocks (instrumented): the SM is issue / MIO bound (12 shuffles per
        entry in R1) and the serial R3 of the slowest CTAs (22-25K cycles) sets the kernel end.
     "fused" v1 + PDL chain (UnionPrep -> OrderPerm -> attention, triggers at CTA start): -0.19 %;
        prep end 43.2 / 53.9 / 59.3 / 55.7 / 52.6 / 57.4.  + early-out: -0.13 %.
     "fused" v2, no PDL: -0.52 / -0.47 / -0.48 / -0.48 % (four probes); OrderPerm 12.2 / 14.3 /
        14.8 / 14.2 / 13.8 / 15.2; prep end 41.5 / 45.2 / 47.2 / 47.9 / 45.1 / 48.1.
     v2 + PDL "chain": -0.48 / -0.53 / -0.53 / -0.49 %: d0k -3..-8 us but d46k..d114k +1..+6 us
        (attention CTAs that launch early run the item list slower at depth).
     v2 + PDL "attn" (only OrderPerm -> attention, trigger after the CTA's last write): -0.47 /
        -0.48 %, same per-shape pattern as chain.
     v2 + PDL "prep" (selected): -0.52 / -0.59 %; better than no PDL on every shape in both probes
        (80-rep probe: off 1118.2 / 2753.5 / 3095.6 / 2980.9 / 2705.4 / 3402.8 -> prep 1116.2 /
        2752.0 / 3094.5 / 2976.8 / 2701.3 / 3398.7).
   Early-out (option ``early_out``; exact, not selected): when every query row uses >= 3 of the
   4 pairs of every tile (popc(nibble) >= 3 everywhere, incl. padding rows and the zero-filled
   tail) every warp costs the dense 8 per tile, so all C are equal: greedy takes the lowest pair
   index each round (units (2u, 2u + 1)), 2-opt never swaps (o1 = o2 = cur, strict <), every
   pairing has objective 16 * ntiles -> pairing 0 -> PERM_FLAT_WORD, the seed's word; so writing
   it and skipping R2-R4 cannot change perm[g] or the output.  It fires (scratch diagnostic on the
   seed's buffers) for 76 of 476 groups at d0k and for none at d23k..d114k (partial tail tiles
   with <= 8 entries and sparse rows break the condition); the kernel end is set by the long
   groups, which never fire, and the flatness check costs: v2 + prep + early-out -0.43 % vs -0.50 %
   without (same probe; d0k 1117.2 vs 1115.1 us); output and perm bitwise equal.
   Not implemented: RowPerm in UnionPrep's per-group tail (UnionPrep runs 2 waves at 2 CTAs / SM,
   smem-bound; ~10+ us of per-group search on each CTA would lengthen both waves); fewer threads /
   less shared memory for UnionPrep (smem is the occupancy limit, a single wave needs a restructure).
   Next lever (not folded in): UnionPrep in one wave (476 CTAs at 2 / SM = 2 waves; needs < 33 KB
   shared or 2 groups per CTA); UnionPrep phase A idx loads (~15.6 MB, DRAM bound); the serial R3
   greedy + 2-opt in OrderPerm (largest per-CTA phase); why early-launched attention CTAs (PDL
   chain / attn) run slower at depth; RowPerm work can move into UnionPrep only with that
   restructure.

   B11c (combine step, no new lever: B10s's selected attention-kernel change ported onto B10p; prep
   kernels and their launch (SASS byte-identical to B10p), persistent CTAs, counter, item order,
   permutation rule and result, ring, zero fill, unit and gather order, Q in shared memory as the
   source, cp.async, mma.sync m16n8k16, skip forms / thresholds (S = PV = "two", DTHR = VTHR = 3,
   unchanged for the separate B11t re-tune), softmax, P bf16 and epilogue unchanged).
   Ported verbatim from B10s (Q_RES / W_PRE, plus its S_PRE / PV_PRE options, all compile-time):
   (a) Q_RES 1: the Q fragment of k-step 0 (4 registers) is loaded once per item, right after tile
   0's first FULL wait (Q has landed), and stays in registers for every tile of the item; no S path
   reloads it.  (b) W_PRE 2: the Q fragment of the second S unit's first k-step (k = 8) is loaded
   before that unit's FULL wait (Q is resident in smem since tile 0) and reused by the dense unit and
   by every used pair of the pair path (seed: once per pair).  Code that changed: the MMA helpers
   (_pv_load / _pv_step(load) / _mi_load_q(force) / _mi_s_dense_load / _mi_s_dense_step(load,
   skip_q) / _mi_s_pair_unit(skip_q0) / _mi_pv(load) / _mi_pv_load: identical text to B10s),
   _MmaIssue(q_res), the S-phase FULL-wait block and the "two" dense / pair calls, and the P V "two"
   dense call (PV_PRE hook, 0 = off).  Not ported: B10s's clock-profile build (prof, _clock,
   _red_add_global, wait_full_p, the pbase argument): diagnostic only, compiled out in B10s.  The
   only textual difference left between the two _GroupedAttention classes is B10p's pdl flag
   (griddepcontrol.wait, compiled out because pdl = "prep" launches the attention kernel normally).
   Every place matched B10s's code; nothing had to be adapted.
   SASS (cuobjdump; probe): attention B10p -> B11c REG 244 -> 242, 0
   stack / STL / LDL; LDSM.16.M88.4 208 -> 200, LDSM.16.MT88.4 128, HMMA 512, LDGSTS 58, BAR 3,
   SYNCS 34, 8192 -> 8224 instructions; the attention SASS is IDENTICAL to B10s's (same hash) and the
   W_PRE 0 + Q_RES 0 build of this file is identical to B10p's (= B9c's) attention; UnionPrep (44
   registers) and OrderPerm (40) SASS identical to B10p's.  Variant registers: W_PRE 1 238, W_PRE 2
   244, Q_RES 1 248, W_PRE 1 + Q_RES 1 242, W_PRE 2 + Q_RES 1 242 (same as B10s's).
   Bitwise: output equal to B10p on all six shapes and every gate case (n = 1, 2, 7, 127, 128, 129,
   1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000 with the chunk at position 0; n = 7616 x 6
   shapes, 8192; permuted block table (= identity bits); two requests with a straddling group; q x 8;
   repeat determinism; CUDA-graph replay with new q / indices / positions / gate in the captured
   buffers, = eager = B10p), and every measured variant below equal to B10p on the six shapes; rel
   L2 vs reference.py 0.0024-0.0026 on the shapes (q x 8: 0.0009), allclose everywhere.
   Probe (CUDA-graph replay after a 512 MiB flush, unlocked clocks, median of
   40-60, all variants interleaved in one process, order alternating per repetition; prep = graph
   of the prep launches only, main = full - prep), full-call geomean vs B10p (two probes):
     W_PRE 2 + Q_RES 1 (selected) -0.69 / -0.68 %; W_PRE 1 + Q_RES 1 -0.49 / -0.48 %; W_PRE 1 alone
     -0.42 / -0.38 %; W_PRE 2 alone -0.15 / -0.13 %; Q_RES 1 alone -0.16 / -0.19 %; W_PRE 0 + Q_RES 0
     (port control, SASS = B10p) -0.05 / -0.02 %.  Same ranking as B10s on B9c: still the best.
   Issue points re-measured with fused prep + PDL on the selected build (geomean vs B11c, two
   probes): ISSUE i43 +0.84 / +0.89 %, i45 +2.72 / +2.82 %, i34 +1.85 / +1.85 %, i54 +3.45 / +3.47 %;
   PIS 0 +0.58 / +0.54 %, PIS 2 +0.49 / +0.52 %; KIS 1 +0.51 / +0.49 %: ISSUE i44, PIS 1, KIS 0
   (the seed's) still best.
   B10p / B11c / B10s / B9c (B10s file, W_PRE 0 + Q_RES 0) in one probe, us, d0k / d23k / d46k /
   d69k / d91k / d114k:  full B10p 1116.2 / 2751.5 / 3096.1 / 2980.9 / 2705.9 / 3400.7 (geomean
   2527.7); B11c 1105.9 / 2735.1 / 3076.1 / 2957.3 / 2686.0 / 3380.2 (2509.6, -0.71 % vs B10p,
   -0.53 % vs B10s); B10s 1115.1 / 2747.4 / 3089.4 / 2970.6 / 2700.3 / 3397.6 (2523.1); B9c 1121.3
   / 2762.3 / 3107.8 / 2990.1 / 2716.7 / 3416.1 (2537.7).  Prep B10p = B11c 43-51 us, B10s = B9c
   51-70 us.  Main B11c vs B10p -0.95 / -0.68 / -0.66 / -0.73 / -0.83 / -0.61 % (geomean -0.74 %);
   main B11c vs B10s -0.10 / +0.08 / +0.17 / +0.18 / -0.16 / +0.03 % (same kernel: noise).  So the
   two parents' gains add: B10s's main-time cut carries over unchanged and B10p's shorter prep
   comes on top (B11c vs B9c: -1.11 % full).
   Next lever (not folded in): the refill address chain (~21 % of a tile, B10s profile): per-tile
   precomputed gather rows / addresses or a refill split between k-steps; FULL waits (~12 %): ring
   depth / earlier refill; epilogue (~2 % of an item: scattered 2-byte gate loads / output stores):
   vectorised or prefetched gate / output; item prologue; B11t's skip-threshold re-tune to be
   combined with this kernel; operand traffic itself is nearly exhausted (B10s bound: removing ~7/8
   of the Q ldmatrix gains < 1 %).

   B12g (one lever: the ring refill's issue cost on the MMA warps -- the gather address chain and
   the two warps of an SMSP hitting it at the same k-step).  Held fixed (all unchanged from B11c):
   persistent CTAs, counter, item order, permutation rule and result, prep kernels and their launch
   (UnionPrep / OrderPerm SASS byte-identical), ring form, NSLOT 2, zero
   fill, which bytes land in which slot, unit and gather order, ISSUE i44 / PIS 1 / KIS 0, Q
   handling, cp.async, mma.sync m16n8k16, skip forms / thresholds, softmax, P bf16, epilogue and
   item start.  Selected: REF_FORM "hoist", REF_AT "u3", REF_COMMIT False (all compile-time).
   (a) B11c's refill re-derives the thread's 2 gather rows in each of the 4 refills of a tile: 2
   mask LDS.64 -> used bit -> predicated row LDS -> row * 1024 + which * 256 -> 64-bit address ->
   src-size -> 4 LDGSTS -> arrive -> commit; two dependent shared loads sit inside the MMA stream
   and both warps of an SMSP run the chain at the same k-step.  The rows are the same for all 4
   units of a tile (tok = z_tok + 32 m), so "hoist" computes tile t + 1's two 64-bit K sources
   (V adds 512 B as an immediate) and src-size flags once per tile into 6 registers, right after
   unit 3's issue (V1 of tile t, inside P V unit 0): tile t + 1's metadata has been visible since
   tile t's K0 FULL wait, and the registers are rewritten only after all 4 units of tile t + 1
   are issued (at the last tile they are computed from stale rows and never used).  Tile 0's are
   computed before the item's first refill.  The src-size must be re-selected from a compare at
   the use site (16 / 0 constants): kept as a register value, ptxas emits LDGSTS.ZFILL with a
   re-derived address (-1.31 % instead of -2.08 %, 244 registers).  (b) REF_COMMIT False: the
   per-refill cp.async.commit_group (LDGDEPBAR) is dropped.  FULL ("async") tracks every copy of
   the thread through cp.async.mbarrier.arrive.noinc regardless of groups; the only group wait
   (wait_group 0 at the item end) is preceded by one commit.  The prologue's and Q's commits stay.
   SASS (cuobjdump, attention kernel), B11c -> B12g: REG 242 -> 238, 0 stack / LDL / STL; 8224 ->
   8032 instructions; HMMA 512, LDSM 200 + 128 and LDGSTS 58 unchanged (4 of them now .ZFILL in the
   item prologue); LDS 92 -> 53, LDS.64 27 -> 15, LDGDEPBAR 10 -> 3, LOP3 -37, IADD -35.
   Refill instructions per warp per unit (non-MMA SASS from the EMPTY TRYWAIT to ARRIVES, plus
   LDGDEPBAR; dense / skip path), B11c -> B12g:
     unit 1 (K1, in S unit 0) 53 / 54 -> 16 / 20; unit 2 (V0, in S unit 1) 55 / 56 -> 16 / 20;
     unit 3 (V1, in P V unit 0) 55 / 56 -> 13 / 20; unit 4 (K0 of t + 1 + metadata of t + 2, in
     P V unit 1) 73 / 69 -> 36 / 37; item prologue 72 -> 77 (once per item); plus the hoist block
     once per tile (~30: 2 LDS.64, 2 predicated LDS, shifts / LOP3 / ISETP / IMAD / LEA / SEL,
     interleaved by ptxas with P V unit 0's HMMA / LDSM after unit 3's issue).  Dense tile: ~236
     -> ~111.  B11c had 10 LDS per refill (4 real + 6 ptxas `@!PT LDS RZ` padding), B12g 3 padding
     only.  A dense refill is now: TRYWAIT, 2 UIADD3, BRA, 2 ISETP, UIADD3, 3 LDS pad, 4 LDGSTS,
     NOP, ARRIVES, NOP.
   Bitwise: output equal to B11c (the seed) on all six shapes and every gate case (n = 1, 2, 7,
   127, 128, 129, 1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000 with the chunk at position 0;
   n = 7616 x 6 shapes, 8192; permuted block table; two requests; q x 8; repeat determinism;
   CUDA-graph replay with new q / indices / positions / gate in the captured buffers = eager =
   seed), for every measured variant below; rel L2 vs reference.py 0.0024-0.0026 (q x 8 0.0009),
   allclose everywhere.  Official Evaluate PASS (max abs err 0.0078).
   Per-phase cycles (clock-profile build prof = 1: %clock pairs, lane 0 red.add per warp; cycles
   per tile per warp, all 8 warps of all CTAs; the clocks perturb scheduling and serialise the
   hoist block, so use the differences; profile builds 238 / 239 registers), B11c -> B12g:
     d46k:  S 4394 -> 4079, softmax 945 -> 962, P V 4057 -> 3942, epilogue 224 -> 222, item start
            50 -> 50, next item 18 -> 19, total 9965 -> 9559 (-4.1 %); inside S / P V: refill
            658 -> 141 / 665 -> 173 (2 units each), hoist 0 -> 130, EMPTY wait 178 -> 204 / 183
            -> 275, FULL wait 583 -> 600 / 626 -> 541.
     d114k: S 4414 -> 4089, P V 4059 -> 3938, total 9967 -> 9544 (-4.2 %); refill 658 -> 142 /
            665 -> 172, hoist 129, EMPTY 178 -> 205 / 184 -> 275, FULL 607 -> 623 / 637 -> 552.
     d0k:   S 4589 -> 4484, P V 4249 -> 4227, epilogue 703 -> 694, item start 162 -> 157, total
            10990 -> 10880 (-1.0 %); refill 672 -> 133 / 665 -> 166, hoist 141, EMPTY 111 -> 118 /
            112 -> 138, FULL 303 -> 343 / 317 -> 270.
     Warps 0-3 vs 4-7 (same SMSP pairs): refill equal (B11c 659 / 656, B12g 144 / 139 in S at
     d46k); warps 0-3 wait longer on FULL in both builds (B11c 620 / 546, B12g 627 / 572).
     So ~880 of the ~1320 refill cycles per tile leave the issue stream, ~410 of them show up as
     a shorter tile; the rest reappears as EMPTY / FULL waits (the ring is now more exposed).
   Candidates (probe: CUDA-graph replay after a 512 MiB flush, unlocked
   clocks, median, variants interleaved; full-call geomean vs B11c; all bitwise equal to B11c):
     probe p5 (40 reps; hoist forms with the src-size in a register = LDGSTS.ZFILL):
       hoist u3 -1.31 % (244 reg); hoist u4 (rows computed at unit 4, before its EMPTY wait)
       -1.10 % (244); "rowpar" (seed form, the row LDS unconditional so both LDS are independent)
       +0.60 % (238); STAG "i33" (warps 4-7 refill one k-step later than warps 0-3 in S and P V)
       +7.66 % (238; 8808 instructions, BRA 267 -> 351); SPLIT "i66" (the m = 1 half of each
       dense refill two k-steps later) +7.38 % (246); hoist u3 + STAG i33 +0.99 % (236).
     probe p6 (40 reps; predicate form): hoist u3 -2.08 % (238); + REF_COMMIT False -2.48 % (238);
       hoist u3 + S_PRE 1 -1.88 % (239), + PV_PRE 1 -1.96 % (238), + both -1.99 % (239), + S_PRE 2
       -2.50 % (238).
     probe p8 (60 reps, confirmation): hoist u3 -2.11 %; hoist u3 + REF_COMMIT False (SELECTED)
       -2.60 % (main -2.66 %); + S_PRE 2 -2.80 %; hoist u4 + REF_COMMIT False -1.54 %; all 238
       registers, 0 spills.
     Stagger and split lose: every extra issue point is a warp-index branch region that splits a
     basic block, and ptxas never moves an LDSM above an LDGSTS, so each region adds an LDSM bubble
     to the MMA stream; the SMSP collision they target is small once the refill is short.
   Main / prep per shape (probe p8, us, d0k / d23k / d46k / d69k / d91k / d114k):
     full B11c 1109.0 / 2734.1 / 3073.0 / 2961.4 / 2684.9 / 3377.2 (2510.2); B12g 1103.9 / 2665.5
       / 2986.0 / 2862.1 / 2591.7 / 3278.3 (2445.0)
     prep B11c 44.0 / 50.2 / 52.2 / 51.2 / 52.2 / 54.3; B12g 46.1 / 49.2 / 53.2 / 51.2 / 50.2 /
       53.2 (same kernels, SASS identical: noise)
     main B11c 1065.0 / 2683.9 / 3020.8 / 2910.2 / 2632.7 / 3322.9 (2456.7); B12g 1057.8 /
       2616.3 / 2932.7 / 2810.9 / 2541.6 / 3225.1 (2391.3): -0.68 / -2.52 / -2.92 / -3.41 / -3.46
       / -2.94 %.  d0k gains least: fewer tiles per item, epilogue + item start ~8 % of its tile.
   Official (harness, locked 2250 MHz), us: Evaluate 1144.0 / 2698.6 /
     3092.7 / 2965.8 / 2671.7 / 3307.2 (geomean 2510.3; B11c record: 1147.9 /
     2825.9 / 3177.8 / 3064.2 / 2779.4 / 3491.2, 2596.6).  ABBA vs B11c in one allocation
     (2 repeats): 1144.8 / 2740.3 / 3045.4 / 2911.4 / 2682.5 / 3332.5
     (2507.6) vs 1149.0 / 2820.0 / 3181.3 / 3021.0 / 2780.2 / 3420.6 (2581.7): -0.36 / -2.83 /
     -4.27 / -3.63 / -3.51 / -2.57 % (geomean -2.87 %, speedup 1.030).
   Against the task's references (Evaluate above): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8
     / 5621.7 / 5627.3 -> 4.23 / 2.08 / 1.82 / 1.90 / 2.10 / 1.70 x faster (geomean 2.18 x; B11c
     2.11 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.30 / 1.12 /
     1.15 / 1.15 / 1.16 / 1.15 x the floor (geomean 1.17; B11c 1.21).
   Next lever (not folded in): S_PRE 2 on the hoisted build (another -0.20 / -0.42 % in two probes,
   same registers; B10s's LDSM placement knob, a separate lever) -> re-tune S_PRE / PV_PRE / W_PRE
   and the issue points ISSUE / PIS / KIS now that the refill is ~4x shorter; the LDSM bubble
   after each LDGSTS and the 3 `@!PT LDS RZ` + 2 NOP ptxas padding per refill (5 of 13-20
   instructions); unit 4's metadata path (36-37 instructions, the global row / mask loads of tile
   t + 2); FULL / EMPTY waits (~17 % of a tile after B12g: ring depth or earlier issue); a stagger
   that does not split blocks (the warp-index choice in data, not control flow); the item
   prologue's ZFILL refill (77, once per item); epilogue / item start (B12e).

B13c (COMBINE, one lever: B12e's per-item epilogue on the B12g kernel).  Seed = B12g.
   Held fixed (all from B12g): persistent CTAs, counter, item order, permutation rule and result,
   prep kernels and launch (UnionPrep / OrderPerm SASS byte-identical in every build), ring, NSLOT 2, refill (REF_FORM hoist, REF_AT u3, REF_COMMIT False), FULL / EMPTY
   barriers, zero fill, unit / gather order, Q handling, cp.async, mma.sync m16n8k16, skip forms /
   thresholds, softmax, P bf16, epilogue arithmetic (same 1/l, bf16 rounding, sigmoid gate multiply,
   element order).  Only the epilogue's data movement differs from B12g.
   Ported from B12e, verbatim: the helpers _lds_b32 / _sts_b32 / _lds_stg_v4 / _laneid_v / _opq32 /
   _opq64 / _words; _GroupedAttention.gate_stage and out_store (including the ELOC branches); the
   prologue's sQ base and trace-time fragment-order assert; the epilogue body (tile-less item block
   barrier, gate cp.async into the warp's dead sQ rows, LDS.32 gate pairs, STS.32 results in fragment
   order, __syncwarp, LDS.128 + STG.128); the glue's clone of a gate not 16-B aligned.  Switches EPI
   ("seed" | "stage"), ELOC, EROW next to REF_COMMIT; selected EPI "stage", ELOC 0, EROW 1 (as B12e).
   Not ported: B12e's unselected options (vec, GATE_AT, TK_AT, NMETA, GPF, QPF) and their helpers
   (_ldg_b32, _stg_b32, _prefetch_l2_bulk, _shfl_idx0), its PROF stamps (B12g's PH_* profile kept).
   Where the code did not match: B12g ends an item with one cp.async commit before the
   wait_group 0 (B12e has no such commit); the staged gate copy follows it unchanged.  B12e's dead
   values (row_ok / roff, wq0, gate_b, out_b) were dropped; the model's option dict is _b12e.  New:
   EROW 2 (rows re-read from mPerm[g] after the loop; see forms).
   Bitwise: torch.equal of B13c, B12g, B12e and both port controls (ctl_g = EPI seed; ctl_e = this
   file with B11c's refill, = B12e) on every case: n = 1, 2, 7, 127, 128, 129, 1000, 4097 at row
   1000 of d46k; n = 1, 7, 129, 1000 with the chunk at position 0; misaligned gate (cloned); n = 7616
   on all six shapes; 8192; d69k with a permuted block table; two requests; q x 8; repeat
   determinism; CUDA-graph replay with new inputs in the captured buffers (= eager B12g): 0 bad
   cases (probe p1).  rel L2 vs reference.py 0.0014-0.0027 (q x 8 0.0009; d0k
   n = 1 exact), max abs <= 0.0078 (q x 8 0.031), allclose everywhere.  The unselected forms below
   (ELOC 1, EROW 0 / 2) were timed and profiled, not bitwise-checked.
   SASS (attention kernel; cuobjdump; 0 stack / local / LDL / STL in every build):
     B12g 238 reg, 8032 instr, tile loop 2249, post-loop item region 5132 (SASS = ctl_g's);
     B12e 238 reg, 6544, loop 2473, post-loop 3423 (SASS = ctl_e's);
     B13c 224 reg, 6352, loop 2254, post-loop 3426.
   Kernel-wide vs B12g: LDG -129, STG -112, IMAD -577, LEA -266, PRMT -248, LOP3 -153, MOV -120;
   LDS +82, STS +64, LDGSTS +16, F2F +128 (the same epilogue code as B12e's: post-loop region
   3426 vs 3423).  HMMA 512 and LDSM unchanged.  B12e's loop lost BRA.U / UISETP (51 BRA / ISETP)
   and re-read the gather base (LDC 10); B13c keeps B12g's 51 BRA.U and 5 LDC.
   Tile loop B12g -> B13c, +5 instructions; not text-identical (opcode similarity 0.90; register
   assignment differs; 224 instead of 238 registers):
     (a) the four 64-bit mask bits 1 << (qsh + col) that B12g keeps live across the loop (8
         registers) are rematerialised per tile at the masking start (S2R, SHF / LOP3 / IADD, MOV 1,
         4 SHF.L.U32 + 4 SHF.L.U64.HI): EROW 1 keeps qsh_l live to the epilogue, so ptxas keeps qsh
         rather than both qsh and the masks;
     (b) the hoist block recomputes the sRow / sMask smem bases in the uniform datapath (~12 USHF /
         ULOP3 / UIADD3 / ULEA / LEA / IMAD.SHL; LDS.64 [UR6 + 0x18080] instead of B12g's [R190 +
         0x18080]; the predicated row LDS use VOTEU.ANY + ULEA addresses instead of per-thread
         IMAD / LOP3 / IADD);
     (c) ~10 fewer register-shuffle MOVs (B12g's 10-MOV block before the softmax is gone).
     Opcode delta: SHF.L.U32 +5 / IMAD.SHL -5, SHF.L.U64.HI +4, ULEA +4, IADD +3, UIADD3 +3, CS2R +2,
     VOTEU.ANY +2, UISETP.NE +2, ULOP3 / USHF / UP2UR +1, MOV -8, LOP3 -3, IMAD -2, IADD3 -2, LEA -2,
     S2R -1.
   Per-phase cycles (prof = 1 build, cycles per tile per warp over all warps / CTAs, probe p3;
   registers 239 / 232 / 225 / 236 in prof builds B12g / ctl_e / B13c / erow2), B12g -> B13c:
     d46k:  S 4082.5 -> 4077.2, softmax 961.9 -> 967.9, P V 3942.6 -> 3956.2 (tile body 8987.0 ->
            9001.3, +0.16 %); epilogue 221.1 -> 104.4, item start 53.9 -> 56.6, next item 18.6 ->
            7.3; total 9566.3 -> 9447.5 (-1.24 %).  Inside: refill 141.6 / 172.5 -> 146.9 / 168.6,
            hoist 129.7 -> 173.6, EMPTY 206.9 / 276.6 -> 208.5 / 287.0, FULL 599.2 / 539.0 ->
            600.5 / 491.3.  ctl_e (B12e's form): body 9449.3, total 9928.3.
     d114k: body 8985.6 -> 9003.7 (+0.20 %), total 9541.3 -> 9434.9 (-1.12 %).
     d0k:   body 9667.5 -> 9656.9 (-0.11 %), total 10877.9 -> 10461.3 (-3.83 %).
     d23k:  body 9028.3 -> 9041.1 (+0.14 %), total 9636.4 -> 9505.3 (-1.36 %).
     d69k / d91k totals 9519.8 -> 9404.9 / 9602.4 -> 9471.1.
   Per item (cycles per warp; d0k / d46k / d114k; 47.9 / 146.0 / 156.5 tiles per item):
     epilogue   B12g 33248 / 32268 / 32434; ctl_e 15956 / 15502 / 15401; B13c 15701 / 15240 /
                15193 (-53 %; = B12e's cost); erow2 15926 / 15595 / 15556
     item start B12g 7617 / 7867 / 7129; ctl_e 8637 / 9044 / 8466; B13c 8046 / 8256 / 7748
                (+400-620 vs B12g); erow2 7781 / 7955 / 7424
     next item  B12g 2763 / 2711 / 2764; ctl_e 1014 / 1044 / 1051; B13c 1051 / 1072 / 1076
   The merge costs the tile body <= 0.2 % in the profile, which is below the profile's resolution
   (see EROW 2); per item it saves ~17k (epilogue) + ~1.7k (next item) and adds ~0.4-0.6k (item start).
   Forms (probe: CUDA-graph replay after a 512 MiB flush, median of 60,
   variants interleaved and rotated per rep; full-call geomean vs B12g in the same probe, main =
   full - prep):
     B13c EPI stage + EROW 1 (SELECTED)   -1.62 % (main -1.68) p2; -1.58 % (main -1.62) p3; 224 reg
     ELOC 1 (laneid / sQ base opaque)     -1.47 % (p2); 224 reg, loop 2253
     EROW 0 (rowA / rowB live)            -0.64 % (p2); 236 reg, loop 2445 (+196: LOP3 +68, IADD +44,
                                          LEA +40, IMAD +30 address arithmetic re-done at use sites)
     EROW 2 (rows from mPerm[g] after the loop; qsh dead after the loop)
                                          -1.33 % (p3); 236 reg, loop 2239 (-10 vs B12g, no mask
                                          remat; profile body 8976.8 at d46k, the best) but slower
                                          in time than EROW 1 on every shape but d0k
     ELOC 1 + EROW 2                      -1.41 % (p3); 236 reg, loop 2230
     B12e (the parent, on B11c's refill)  +1.23 % (p2) / +1.28 % (p3)
   Every form compiled and ran.  EROW 2 is the form that keeps the loop text closest to
   B12g's, but it times 0.25 % behind EROW 1; why (236 vs 224 registers, the mPerm reload on the
   epilogue path, or scheduling the profile cannot show) is unresolved.  The merge keeps both
   gains: B12e's epilogue was -1.29 % on B11c; on B12g it is -1.6 %.
   Main / prep per shape (us, d0k / d23k / d46k / d69k / d91k / d114k, geomean; probe p2):
     full B12g 1103.4 / 2667.8 / 2987.1 / 2866.1 / 2589.7 / 3279.9 (2445.8)
          B12e 1074.5 / 2702.5 / 3046.4 / 2928.8 / 2654.2 / 3349.5 (2475.9)
          B13c 1070.2 / 2628.7 / 2950.4 / 2826.1 / 2552.8 / 3240.4 (2406.1)
     prep B12g 43.1 / 49.0 / 51.3 / 51.0 / 49.2 / 53.2; B12e 43.2 / 49.2 / 51.3 / 50.4 / 47.1 /
          53.2; B13c 43.2 / 51.2 / 53.3 / 50.7 / 49.2 / 51.2 (same kernels, same SASS: noise)
     main B12g 1060.3 / 2618.7 / 2935.8 / 2815.1 / 2540.5 / 3226.6 (2393.7)
          B12e 1031.2 / 2653.3 / 2995.1 / 2878.4 / 2607.1 / 3296.3 (2423.7)
          B13c 1027.0 / 2577.5 / 2897.1 / 2775.4 / 2503.7 / 3189.2 (2353.5)
     main B13c vs B12g -3.14 / -1.57 / -1.32 / -1.41 / -1.45 / -1.16 % (geomean -1.68 %);
          vs B12e -0.41 / -2.86 / -3.27 / -3.58 / -3.97 / -3.25 % (geomean -2.90 %).
     p3 repeats it: B13c vs B12g main -3.00 / -1.57 / -1.30 / -1.45 / -1.45 / -0.95 % (-1.62 %).
   Official (harness, us, d0k .. d114k): Evaluate PASS
     (max abs err 0.0078)
     1108.1 / 2727.0 / 2948.0 / 2918.3 / 2641.5 / 3342.5, geomean 2474.4 (B12g record 2510.3: -3.14 / +1.05 / -4.68 / -1.60 / -1.13 / +1.07 %, geomean -1.43 %).
     ABBA vs B12g (2 repeats): 1105.6 / 2720.6 / 3037.9 / 2919.5 / 2642.4 /
     3290.7 (2478.8) vs 1141.1 / 2750.7 / 3025.7 / 2959.4 / 2678.1 / 3370.4 (2516.0): -3.11 / -1.10
     / +0.40 / -1.35 / -1.33 / -2.37 %, improvement 1.50 %, speedup 1.015.  d46k is +0.4 % in the
     ABBA, -4.7 % in the Evaluate vs the record and -1.2 / -1.3 % in both interleaved probes: that
     shape's harness swing (B12g itself 3092.7 in its record, 3025.7 here) is larger than the effect;
     not resolved.
   Against the task's references (Evaluate above): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8
     / 5621.7 / 5627.3 -> 4.37 / 2.06 / 1.91 / 1.93 / 2.13 / 1.68 x faster (geomean 2.22 x; B12g
     2.18 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.26 / 1.14 / 1.10
     / 1.13 / 1.15 / 1.16 x the floor (geomean 1.15; B12g 1.17).
   Next lever (not folded in): (1) the tile loop's mask remat / hoist-address changes (a): the
   EROW 2 SASS shows the loop can lose 15 instructions vs B13c; find why it still times slower
   (stall sampling B13c vs EROW 2) before trying a rows-in-smem form; (2) item start is now ~8k
   cycles per item (half the epilogue): B12e's NMETA 2 (-1.3k cycles there) on the 224-register
   build; (3) S_PRE 2 on the hoisted build (B12g's next lever); (4) FULL / EMPTY waits (~17 % of a
   tile; B13w); (5) the epilogue left is arithmetic (IEEE 1/l, sigmoid exp2 / division ~15k
   cycles per item), e.g. the gate copy issued inside the last tile (B12e's GATE_AT pv1).

B14c (COMBINE: B13w's ring-wait changes on the B13c kernel).  Seed = B13c.  Second parent B13w (B12g + REL_FORM "all", EREL 1, ISSUE i23,
PV_PRE 1).
   Held fixed (all from B13c): persistent CTAs, counter, item order, permutation rule and result,
   prep kernels and launch (UnionPrep / OrderPerm SASS identical in every build, 44 / 40 registers), NSLOT 2, refill (REF_FORM hoist, REF_AT u3, REF_COMMIT False),
   FULL barriers, zero fill, unit / gather order, Q handling, cp.async, mma.sync m16n8k16, skip forms /
   thresholds (PIS 1, KIS 0), softmax, P bf16, B13c's staged epilogue (EPI "stage", ELOC 0, EROW 1)
   and its arithmetic.  Instruction order inside the MMA units is the seed's except at the three
   points B13w's options move: the release point, the PV_PRE V ldmatrix and the refill issue point.
   Ported from B13w, verbatim where the code matched: REL_FORMS / REL_FORM and EREL with their
   comments; _GroupedAttention's erel / rel_form arguments, the erel_s / erel_p flags and the EREL
   assert (S / P V forms "two", no STAG / SPLIT); release() with the "all" form (every thread
   arrives on EMPTY[s], no bar.warp.sync / lane-0 branch) and the EMPTY init count (256 for "all",
   8 for "branch"); the dense S unit's EREL form (the last k-step's K ldmatrix, then release(),
   then that k-step's MMAs with load=False) and the dense P V unit's (the last V ldmatrix, then
   release(), then the MMAs); the S / P V skip paths' release before `go_h / go_hv = again`; the
   unit-end release under `not erel_s / erel_p`; Model's erel / rel_form arguments as the option dict
   _b13.  ISSUE i23 and PV_PRE 1 were already options of the seed (B12g / B11c code): only the
   defaults changed.
   Not ported (B13w's unselected options): REL_FORM "pred" (_mbar_arrive_lane0), LOOK, FSPLIT
   (wait_full2), the per-unit clock profile (PH_FU / EU / RU / LU, prof_lite).  Where the code did
   not match: B13w issues ring unit u + lk with lk = LOOK or NSLOT - 1; here the seed's u + ns - 1
   (equal at B13w's default LOOK 0); wait_full keeps the seed's signature (B13w added a
   profile-only argument); REL_FORMS is ("branch", "all").  The epilogue is B13c's throughout (B13w
   has B12g's).
   SASS (attention kernel, cuobjdump, probes p1 / p2; 0 stack / local / LDL / STL in every build;
   instruction counts without the trailing NOP padding, with it in parentheses; the probe's loop
   finder = the smallest back edge around all HMMA, post-loop region up to the item back edge):
     seed B13c 224 reg, 6343 (6352) instr, tile loop 2254, post-loop 3430;
     B14c      225 reg, 6339 (6352),       tile loop 2254, post-loop 3430;
     B13w      246 reg, 7907 (7920),       tile loop 2127, post-loop 5146;
     B12g      238 reg, 8023 (8032),       tile loop 2249, post-loop 5136.
   Registers: +1 (B13w on B12g: +8).  Kernel-wide vs the seed: SYNCS 34 -> 42 (EREL: the dense and
   skip paths release at separate sites, as in B13w), ISETP -5, NOP -4, UIADD3 +3, SEL -2, USHF -2,
   CS2R / UMOV -1; HMMA 512, LDSM 328, LDGSTS 74, BRA 257 unchanged.
   Tile loop vs the seed: the same 2254 instructions (SYNCS.ARRIVE +8, UIADD3 +4, ISETP.NE -5, NOP
   -4, SEL -2, CS2R -1; opcode similarity 0.88).  Split at the SYNCS waits / arrives, the loop has
   B13w's 25 segments (seed 17) with B13w's HMMA / LDSM count in every segment, except one HMMA
   scheduled on the other side of one P V release.
   Tile loop vs B13w: +127.  LOP3 +97, SHF.R.U32.HI +20, IMAD.SHL +14 (MOV -14, IADD -7) are the
   lane-only ldmatrix swizzle terms (lane >> 3, (lane * 4 & 0x40) | (lane * 8 & 0x38) and the four
   XOR-swizzled row offsets), recomputed at every address block of a unit.  B12g and B13c both
   rematerialise them (loop LOP3 329 / 326); B13w's changes on B12g made ptxas keep them live
   (LOP3 229, loop -122, 246 registers); the same source changes on B13c do not (LOP3 326, 225
   registers).  The rest is B13c's own loop difference (SHF.L +5, SHF.L.U64.HI +4, ULEA +4, ...).  So
   the port reproduces B13w's release / issue order but not its loop saving.
   Control: this file with the seed's options (ISSUE i44, PV_PRE 0, EREL 0, "branch") has SASS
   identical to the seed and times +0.01 % (p1).
   Forms (probes: CUDA-graph replay after a 512 MiB flush, unlocked clocks,
   median, variants interleaved with the order rotated / reversed per rep; main = full - prep
   geomean vs the seed in the same probe; registers in parentheses; every form compiled, ran and
   is bitwise equal to the seed).  p1 (60 reps) / p2 (100 reps):
     (a) i23 + PV_PRE 1 + "all" + EREL 1 (B13w's selection)   -1.35 / -1.38 %  (225)  selected
     (b) i44, release change only ("all" + EREL 1)            -0.06 / -0.06 %  (224)
     (c) i23 + "all" + EREL 1, no PV_PRE                      -0.08 / -0.11 %  (225)
     i22 + PV_PRE 1 + "all" + EREL 1                          -1.39 / -1.41 %  (225)
     i24 + PV_PRE 1 + "all" + EREL 1                          -0.85 %          (225)
     (a) with the seed's release ("branch") + EREL 1          -0.80 %          (226)
     (a) with EREL 0 ("all")                                  -0.74 %          (225)
     B13w (on B12g)                                           -0.85 / -0.83 %  (246)
     B12g                                                     +1.67 % (p2)     (238)
   (a) is the fastest of the three requested forms.  i22 ties with it (-0.04 % in p2, per shape
   -0.30 .. +0.11 %); that is inside the noise and i22 is not B13w's selection, so the port keeps
   i23.  On this base the gain needs PV_PRE: (b) and (c) are within noise of the seed (B13w on B12g:
   "all" + EREL alone at i44 -0.48 %, i23 without PV_PRE -1.19 %).
   Bitwise: torch.equal vs the seed for every built form (also B13w and B12g) on n = 1, 2, 7, 127,
   128, 129, 1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000 at position 0 (d0k); a misaligned
   gate (n = 1000); 7616 on all six shapes; 8192 (d114k + 576 rows of d91k); d69k with a permuted
   block table (also equal to the identity-table output); two requests (600 + 600 rows, d0k and d23k
   contexts, one group straddling them); q x 8 (d46k); repeat determinism (d46k); CUDA-graph replay
   with new q / indices / positions / gate in the captured buffers (d46k, 4097 rows from row 0 ->
   row 2000 and back): 0 mismatches in p1 and p2.  rel L2 vs reference.py 0.0014-0.0027 (q x 8
   0.0009; d0k n = 1 exact), max abs <= 0.0078 (q x 8 0.0156), allclose everywhere.
   Main / prep per shape (probe p2, 100 reps, us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     full seed 1071.1 / 2628.7 / 2953.2 / 2829.3 / 2557.0 / 3246.0 (2408.7)
          B14c 1059.9 / 2590.9 / 2917.5 / 2789.4 / 2518.0 / 3200.0 (2376.3)
          B13w 1084.4 / 2601.0 / 2920.5 / 2793.6 / 2526.1 / 3198.1 (2389.0)
          B12g 1104.9 / 2667.5 / 2993.2 / 2868.2 / 2593.3 / 3278.9 (2447.9)
     prep 43.2 / 49.2 / 52.7 / 52.2 / 49.2 / 55.2 (one prep graph; the same kernels / SASS in every
          build)
     main seed 1027.9 / 2579.5 / 2900.5 / 2777.1 / 2507.8 / 3190.8 (2355.8)
          B14c 1016.7 / 2541.8 / 2864.8 / 2737.2 / 2468.8 / 3144.8 (2323.4)
          B13w 1041.2 / 2551.8 / 2867.8 / 2741.4 / 2476.9 / 3142.8 (2336.3)
          B12g 1061.7 / 2618.4 / 2940.5 / 2816.0 / 2544.1 / 3223.7 (2395.1)
     main B14c vs B13c -1.09 / -1.46 / -1.23 / -1.44 / -1.56 / -1.44 % (geomean -1.38 %);
          vs B13w -2.35 / -0.39 / -0.10 / -0.15 / -0.33 / +0.06 % (-0.55 %; p1 -0.50 %);
          vs B12g -2.99 %.  The two levers do not add: B13c -1.65 % and B13w -2.46 % vs B12g in
          the same probe, merged -2.99 %; B13w's options are worth -1.38 % on B13c, not -2.46 %
          (consistent with the missing loop saving above; not proven).
   Official (harness, us, d0k .. d114k; this code before these notes): Evaluate PASS (max abs err 0.0078)
     1099.0 / 2681.1 / 2910.0 / 2888.1 / 2610.8 / 3195.5, geomean 2431.4 (incumbent B13c record 2442.4: -1.00 / +2.18 / -4.74 / +2.27 / +0.04 / -1.29 %, geomean
     -0.45 %).  Single Evaluates swing by several % per shape (B13c notes); the interleaved probes
     above are the controlled comparison.  The brief's baselines (B13c 2579.2, B13w 2555.8, B12g
     2618.5 geomean) were measured under other conditions and are not compared.
   Against the task's references (Evaluate above): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8
     / 5621.7 / 5627.3 -> 4.40 / 2.10 / 1.93 / 1.95 / 2.15 / 1.76 x faster (geomean 2.26 x; B13c
     2.22 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.25 / 1.12 / 1.08
     / 1.12 / 1.14 / 1.11 x the floor (geomean 1.13; B13c 1.15).
   Next lever (not folded in): (1) the lane-only swizzle remat in the loop (~130 LOP3 / SHF /
   IMAD.SHL per tile, ~6 % of the loop's instructions): B13w's changes removed it on B12g at 246
   registers; here ptxas keeps it at 225.  Compute the per-lane swizzle offsets once per item behind
   _opq32 so they cannot be rematerialised, and measure whether the 246-register form is faster on
   this base; (2) ISSUE i22 / i23 tie here: retune ISSUE (and S_PRE 2) together with (1) because the
   optimum moved with the base; (3) B13c's remaining levers (NMETA 2 at item start, epilogue
   arithmetic); (4) the instruction order inside the MMA units (B14m, separate step).

B15c (COMBINE: B14m's MMA-unit instruction placement on the B14c kernel).  Seed = B14c.  Second parent B14m (B13c + SMX 3 + S_PRE 2, at
B13c's ISSUE i44 / PV_PRE 0 / EREL 0 / "branch").
   Held fixed (all from B14c): persistent CTAs, counter, item order, permutation, prep kernels and
   launch (UnionPrep / OrderPerm SASS identical in every build, 40 / 44 registers), ring, NSLOT 2, ISSUE i23, PV_PRE 1, EREL 1 + REL_FORM "all",
   refill hoist / no per-refill commit, zero fill, unit / gather order, Q handling (W_PRE 2, Q_RES 1),
   cp.async, mma.sync m16n8k16, skip forms / thresholds, softmax arithmetic, P bf16, the staged
   epilogue, the ldmatrix address computation (B15r is a separate step).
   Ported from B14m, verbatim: _rescale_chunks (the seed's per-row acc_O *= corr FMULs, emitted where
   the caller places them); SMX with its comment; _GroupedAttention's smx argument and its two
   asserts; the corr_r register tensor (the tile's corr per row); the softmax's rescale loop under
   SMX 0, else corr_r[r] = corr; the SMX 2 site before the P V unit's FULL wait, the SMX 1 site at the
   start of the dense P V once-loop, the SMX 3 site at the start of each chunk cq of the dense unit
   and the SMX 1 / 3 site at the start of the kc (skip) unit; Model's smx argument as the option dict
   _b14.  S_PRE 2 was already an option of the seed (B10s / B11c code): only measured, default 0.
   Not ported: B14m's profile brackets (PH_DS_*, NPH 32); the seed's PH_* profile is kept.
   Where the code did not match: nothing in the ported lines (the SMX sites sit in the same
   once-loops, identical text).  The surrounding unit differs: B14m's S refill is after k-step 3
   (i44) and its P V refill after step 3 without a V preload; here the S refill is after k-step 1
   (i23), so S_PRE 2 preloads k-step 2's Q (B14m: k-step 4's), and the P V refill is after step 2
   with step 3's V ldmatrix preloaded (PV_PRE 1) and the slot released after step 7's ldmatrix
   (EREL 1).  SMX 3 puts chunk 0's FMULs before step 0 and chunk 1's before step 4: in source order
   none sits between the PV_PRE preload / refill (after step 2) or the release (step 7) and their
   neighbours (ptxas schedules them freely).
   SASS (attention kernel, cuobjdump, probes p1 / p2; 0 stack / local /
   LDL / STL in every build; instruction counts without the trailing NOP padding, with it in
   parentheses; tile loop = the smallest back edge around all HMMA):
     seed B14c 225 reg, 6340 (6352) instr, tile loop 2254;
     B15c      225 reg, 6495 (6504),       tile loop 2409;
     B14m      224 reg, 6500 (6512),       tile loop 2410.
   Registers: 225, unchanged (B14m on B13c: 224, unchanged).  Tile loop vs B14c +155: FMUL +134,
   FSEL / FFMA / MUFU +7 each, FSETP +5, LEA +2, SHF / CS2R +1, MOV -6, IMAD -3 (kernel-wide the same
   deltas; HMMA 512, LDSM 328 unchanged).  As in B14m, ptxas emits the 128 rescale FMULs once per
   P V path (dense and kc) and recomputes corr per path (the +7 MUFU / FFMA / FSEL); one path runs
   per unit, so the executed count changes far less than the static one.  Tile loop vs B14m -1:
   SYNCS +8, UIADD3 +4, MOV -6, ISETP -5, NOP -4, SEL -2 (B14c's ring changes over B13c), MUFU /
   FFMA / FSEL / UP2UR / UISETP +1, FSETP -1.
   Control: this file with the seed's options (SMX 0) has SASS identical to the seed and times +0.03 % (p1).
   Forms (probes: full-call CUDA graphs after a 512 MiB flush, unlocked
   clocks, median, variants interleaved with the order rotated / reversed per rep; main = full - prep
   (prep-only graph); full / main geomean vs the seed in the same probe; every form compiled, ran and
   is bitwise equal to the seed, 225 registers, 0 spills; no form failed).  p1 (30 reps) / p2 (40 reps), all at ISSUE i23 / PV_PRE 1 unless
   noted:
     SMX 3                              -1.40 / -1.43 % (p1)   -1.33 / -1.36 % (p2)   selected
     SMX 3 + S_PRE 2                    -0.75 / -0.77 %        -0.76 / -0.78 %
     SMX 3 + S_PRE 2, ISSUE i22         -1.00 / -1.02 %        -0.94 / -0.97 %
     SMX 3 + S_PRE 2, ISSUE i24         +0.95 / +0.97 %        +0.93 / +0.96 %
     S_PRE 2 (SMX 0)                    +0.27 / +0.27 %        +0.32 / +0.33 %
     control (SMX 0, S_PRE 0)           +0.03 / +0.04 %        (SASS = the seed's)
     B14m (on B13c, 224 reg)            +0.63 / +0.64 %        +0.65 / +0.66 %
     diagnostic (ISSUE re-tune, not a requested form): SMX 3 at i22 -1.53 / -1.56 % (p2; vs SMX 3
     at i23 main -0.31 / -0.16 / -0.14 / -0.15 / -0.25 / -0.23 % per shape), at i24 +0.36 / +0.37 %.
   SMX 3 alone is the fastest requested form.  B14m's pair does not add on this base: on B13c S_PRE 2
   was -0.21 .. -0.29 % and SMX 3 -0.45 .. -0.50 % (B14m notes); here S_PRE 2 costs +0.3 % alone and
   +0.6 % on top of SMX 3, and moving the refill (i22 / i24) does not recover it.  SMX 3 is worth
   -1.4 % here vs -0.5 % on B13c.
   Clock profile (prof = 1 builds, 225 registers, tile loop 2614 / 2777 for SMX 0 / 3; cycles per
   tile per warp, all warps; diagnostic only), d46k seed -> B15c: softmax 973.4 -> 813.9, S 4097.2
   -> 4098.5, P V 4041.2 -> 4127.2 (FULL wait in P V 555.3 -> 500.1), tile 9549.1 -> 9472.6 (-0.8
   %); d0k 10552.0 -> 10459.4, d114k 9545.3 -> 9470.7.  S_PRE 2 raises the S units' FULL wait:
   d46k 547.4 -> 619.7 (SMX 0), 565.7 -> 730.2 (SMX 3; d0k 250.3 -> 565.4); S phase +64 / +146.
   So on this base the Q preload before the refill delays the data the next S unit waits for (the
   mechanism inside ptxas's schedule is not established).
   Bitwise: torch.equal vs the seed for every built form (also B14m) on n = 1, 2, 7, 127, 128, 129,
   1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000 at position 0 (d0k); a misaligned gate (n =
   1000); 7616 on all six shapes; 8192 (d114k + 576 rows of d91k); d69k with a permuted block table;
   two requests (600 + 600 rows, d0k and d23k); q x 8 (d46k); repeat determinism (d46k); CUDA-graph
   replay with new inputs in the captured buffers (4097 rows, sources 2000 / 0 / 3519): 0 mismatches
   in p1 and p2.  rel L2 vs reference.py 0.0015-0.0026 (q x 8 0.0009; d0k n = 1 exact), max abs <=
   0.0078 (q x 8 0.0156), allclose everywhere.
   Main / prep per shape (probe p2, 40 reps, us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     full seed 1060.9 / 2592.8 / 2918.4 / 2788.4 / 2522.1 / 3199.0 (2377.5)
          B15c 1046.5 / 2559.0 / 2876.4 / 2749.4 / 2490.4 / 3160.1 (2345.9)
          B14m 1062.4 / 2612.2 / 2937.9 / 2808.8 / 2540.5 / 3226.6 (2392.9)
     prep 46.1 / 50.2 / 53.2 / 52.7 / 51.2 / 53.8 (one prep graph; the same kernels / SASS in every
          build)
     main seed 1014.8 / 2542.6 / 2865.2 / 2735.6 / 2470.9 / 3145.2 (2323.1)
          B15c 1000.4 / 2508.8 / 2823.2 / 2696.7 / 2439.2 / 3106.3 (2291.5)
          B14m 1016.3 / 2562.0 / 2884.6 / 2756.1 / 2489.3 / 3172.9 (2338.4)
     main B15c vs B14c -1.41 / -1.33 / -1.47 / -1.42 / -1.28 / -1.24 % (geomean -1.36 %; p1 -1.43 %);
          vs B14m -1.56 / -2.08 / -2.13 / -2.15 / -2.02 / -2.10 % (-2.01 %).
   Official (harness, us, d0k .. d114k; this code before these notes): Evaluate PASS (max abs err 0.0078)
     1082.2 / 2645.9 / 2975.7 / 2840.8 / 2569.9 / 3266.5, geomean 2424.6 (incumbent B14c record 2452.1: -1.25 / -1.16 / -1.14 / -1.39 / -0.33 / -1.43 %, geomean -1.12 %).
     Single Evaluates swing by several % per shape (B13c / B14m notes); the interleaved probes above
     are the controlled comparison.
   Against the task's references (Evaluate above): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8
     / 5621.7 / 5627.3 -> 4.47 / 2.12 / 1.89 / 1.98 / 2.19 / 1.72 x faster (geomean 2.26 x; B14c
     record 2.24 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.23 / 1.10
     / 1.11 / 1.10 / 1.12 / 1.13 x the floor (geomean 1.13; B14c record 1.14).
   Next lever (not folded in): (1) ISSUE re-tune on top of SMX 3: i22 measured -0.21 % vs i23 in p2
   (every shape -0.14 .. -0.31 %; one probe; i22 / i23 tied on B14c without SMX), re-measure with a
   second probe and an ABBA before adopting; (2) the ldmatrix address rematerialisation (B15r,
   separate step), then re-tune S_PRE / PV_PRE / ISSUE together on that base; (3) the S units' FULL
   wait (~566 cycles per tile at d46k, the largest wait): the refill position and form (S_PRE 2 shows
   it is sensitive); (4) the softmax is still the largest HMMA-free block (~814 cycles per tile):
   its mask and exp2 / sum (B14m next lever 1); (5) the kc path applies both chunks at unit start
   (SMX 3); per-slice placement is untried; (6) B13c's remaining levers (NMETA 2 at item start,
   epilogue arithmetic).


B15r (one lever: the lane-only ldmatrix address arithmetic re-done inside the tile loop).  Seed =
B14c.
   Held fixed (all from B14c): persistent CTAs, counter, item order, permutation rule and result,
   prep kernels and launch (UnionPrep / OrderPerm SASS identical in every build), ring, NSLOT 2, release form (EREL 1, REL_FORM "all"), refill (REF_FORM hoist,
   ISSUE i23, PV_PRE 1, REF_COMMIT False), zero fill, unit / gather order, Q handling (Q_RES 1, W_PRE
   2, Q's ldmatrix bases), cp.async and its address arithmetic, mma.sync m16n8k16, skip forms /
   thresholds, softmax, P bf16, the staged epilogue.  HMMA order, softmax / rescale placement, refill
   issue point and prefetch positions are the seed's in the source (only ldmatrix address operands
   changed; ptxas schedules the shorter units on its own).
   Diagnosis: offK / offV (tok * 8 + ((2 j + mid) ^ (lane & 7)), 16-B units) are computed once per CTA
   in the source, but the PTX already recomputes the whole lane chain (shr / and / xor / or / shl /
   add from the lane id) in front of every K / V ldmatrix group inside the loop (seed PTX xor.b32
   123, B15r 43): LLVM sinks the address arithmetic to its uses; ptxas only schedules it.  So the
   brief's "ptxas rematerialises" is LLVM-level sinking, and _opq32's volatile mov is enough to stop
   it (form "offm" below).  Q's 4 bases depend on the item's mPerm load and were already
   register-resident ([R] / [R+imm] from 4 registers).
   Change (LDA "off", compile-time): the same 8 K / V offsets, same units, each passed once per CTA
   through an identity shfl (_shfl_self: shfl.sync.idx from the lane's own id; neither LLVM nor
   ptxas can rebuild the value from the lane id); smem base + 16 * offset is then computed once
   outside the loop (8 resident registers) and every ldmatrix is [R + imm] with the unit / k-step /
   pair / chunk part in the immediate.  Byte addresses are the seed's expressions on the same values
   (the shfl is an identity), so every ldmatrix reads the same shared-memory bytes.
   SASS (attention kernel, cuobjdump, probes p3 / p9; 0 stack / local / LDL / STL; the probe's loop =
   the smallest back edge around all HMMA; counts without NOP, with NOP in parentheses):
     seed B14c 225 reg, 6177 instr, tile loop 2237 (2254);
     B15r      231 reg, 5811,       tile loop 1836 (1853).
   Tile loop: integer ops (IMAD / IADD / LOP3 / SHF / LEA / MOV / ISETP / uniform / S2R ...) 917 ->
   516 (41.0 % -> 28.1 % of the loop); address-type ops (the same without compares / predicates)
   840 -> 438 (37.6 % -> 23.9 %).  LOP3 326 -> 96, LEA 98 -> 28, MOV 92 -> 66, IMAD 66 -> 39, SHF 52
   -> 40, IADD 51 -> 16; HMMA 512, LDSM 328, LDS 44, SHFL 4, FMUL 130, BRA 68 unchanged.  LDSM forms:
   seed [R+imm] 312 + [R] 16 from 24 distinct base registers (the 4 K / 4 V class bases rebuilt per
   address block in whatever registers are free); B15r [R+imm] 312 + [R] 16 from 12 (4 Q, 4 K, 4 V,
   resident).  Registers +6, no spill (budget 255 at 1 CTA x 256 threads per SM).
   Pressure trigger (the brief's suspect): not the staged epilogue.  The seed form with EPI "seed"
   (246 registers) still rebuilds the bases in the loop (loop LOP3 229, 24 LDSM base registers);
   LDA "off" with EPI "seed" holds them at 248 registers (loop 1818).  The rebuild is the sinking
   above, independent of pressure.
   Forms (probes: CUDA-graph replay after a 512 MiB flush, unlocked clocks,
   median, variants interleaved with the order rotated / reversed per rep; full / main = full - prep
   geomean vs the seed in the same probe; registers, loop instructions; every form compiled, ran and
   is bitwise equal to the seed):
     "off"  (selected) -1.59 / -1.63 % (p4) -1.60 / -1.57 (p5) -1.58 / -1.61 (p7) -1.59 / -1.60 (p8)
            -1.59 / -1.64 (p9)                                                     231, 1836
     "offm" ("off" through _opq32's volatile mov) -1.60 / -1.60 % (p7)             231, 1836
            (same opcode counts, other register assignment: equal; the shfl is kept because ptxas
            cannot rematerialise it either, the mov form relies on ptxas not doing so)
     "reg"  4 byte addresses per stream (base included, cute.make_ptr) -1.16 / -1.22 % (p4)  231, 1838
     "xor"  1 byte address per stream, class kk = A ^ 32 kk -1.12 / -1.14 % (p4)   226, 1898 (+60 LOP3)
     "reg" + LDAQ "reg"  -1.33 / -1.38 % (p4), -1.32 / -1.29 % (p5)                 231, 1837
     "xor" + LDAQ "xor"  -1.17 / -1.23 % (p4)                                       226, 1925
     "off" + LDAQ "off"  -1.39 / -1.37 % (p5)                                       231, 1836
     control: this file with LDA "seed" (SASS identical to the seed)
            0.00 / -0.02 % (p4), +0.01 / -0.00 % (p9)                               225, 2237
     diagnostic: EPI "seed" +0.51 / +0.55 % (246); "off" + EPI "seed" +0.07 / +0.13 % (248)
   "reg" / "xor" / the Q forms lose 0.2-0.5 % to "off" with the same or fewer loop instructions: ptxas
   schedule / register assignment differences (not analysed further).  Not built: an smem offset
   table or uniform registers -- the lane terms have no warp-uniform part except the smem base,
   which is already a uniform register (UR4); a 1 KB smem table (32 lanes x 8 offsets) would add an
   LDS per address block where "off" has none, at 231 of 255 registers.
   Per-phase profile (prof = 1 builds, 225 / 232 registers, cycles per tile per warp, seed -> B15r):
     d46k  S 4099.7 -> 4087.4 (-0.3 %), softmax 973.5 -> 974.7, P V 4041.1 -> 3960.2 (-2.0 %), FULL
           wait S 550.4 -> 586.2 (+6.5 %), FULL wait P V 555.7 -> 569.1, EMPTY wait P V 249.6 ->
           268.3, refill S / P V 150.9 / 168.2 -> 153.5 / 173.2, hoist 174.4 -> 164.4, total 9553.4
           -> 9470.8 (-0.9 %);
     d114k S -0.5 %, P V -2.0 %, FULL wait S 567.4 -> 601.2 (+6.0 %), total 9543.4 -> 9455.1 (-0.9 %);
     d0k   S 4438.0 -> 4542.4 (+2.4 %), P V -2.1 %, FULL wait S 213.9 -> 289.7, total 10547.1 ->
           10559.0 (+0.1 %; the prof build is a different binary, the timed build is -1.5 % at d0k).
   The MMA phases issue ~18 % fewer loop instructions but part of the saving reappears as FULL
   waits: the warps reach the next unit earlier and wait on its gather.
   Bitwise: torch.equal vs the seed on the B14c gate list (n = 1, 2, 7, 127, 128, 129, 1000, 4097 at
   row 1000 of d46k; n = 1, 7, 129, 1000 at position 0; a misaligned gate; 7616 on all six shapes;
   8192; d69k with a permuted block table (= the identity-table output); two requests; q x 8;
   repeat determinism; CUDA-graph replay with new q / indices / positions / gate in the captured
   buffers): 0 mismatches for every form (p2, p5, p7, p8, p9).  rel L2 vs reference.py 0.0026 /
   0.0020 / 0.0009 (d46k n = 129 / position 0 / q x 8), max abs 0.00098 / 0.0078 / 0.0156, allclose.
   Main / prep per shape (probe p9, 120 reps, us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     full seed 1060.9 / 2592.0 / 2918.7 / 2787.3 / 2518.0 / 3201.0 (2376.9)
          B15r 1044.7 / 2550.8 / 2869.3 / 2743.3 / 2479.1 / 3149.8 (2339.1)
     prep seed 44.5 / 48.5 / 52.5 / 51.2 / 49.2 / 53.3 (49.8); B15r 44.4 / 48.4 / 52.2 / 52.2 / 49.2
          / 55.3 (50.2) -- the same kernels (SASS hashes above)
     main seed 1016.4 / 2543.5 / 2866.2 / 2736.1 / 2468.9 / 3147.8 (2324.0)
          B15r 1000.3 / 2502.4 / 2817.0 / 2691.1 / 2430.0 / 3094.5 (2285.9)
     main B15r vs seed -1.58 / -1.62 / -1.72 / -1.65 / -1.58 / -1.69 % (geomean -1.64 %); full -1.52
          / -1.59 / -1.69 / -1.58 / -1.55 / -1.60 % (-1.59 %).
   Official (harness, us, d0k .. d114k; this code before the official-number lines): Evaluate PASS (max abs err 0.0078)
     1081.6 / 2613.1 / 2976.8 / 2734.8 / 2531.5 / 3137.5, geomean 2382.2.  ABBA vs the incumbent
     B14c (2 repeats, both PASS): B15r 1082.2 / 2610.6 / 2972.2 / 2834.8 /
     2566.0 / 3140.1 (2401.4) vs B14c 1100.0 / 2640.9 / 3008.0 / 2877.0 / 2608.4 / 3252.8 (2444.4):
     -1.62 / -1.15 / -1.19 / -1.47 / -1.63 / -3.46 % (geomean -1.76 %, harness improvement 1.79 %).
     The brief's B14c baseline (2779.1 .. 3431.0) was measured under other conditions; not compared.
   Against the task's references (Evaluate above): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8 /
     5621.7 / 5627.3 -> 4.47 / 2.15 / 1.89 / 2.06 / 2.22 / 1.79 x faster (geomean 2.30 x; probe p9
     2.34 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.23 / 1.09 / 1.11 /
     1.06 / 1.10 / 1.09 x the floor (geomean 1.11; ABBA 1.12, probe p9 1.09).
   Next lever (not folded in): (1) the same LLVM sinking on the refill's cp.async destination (z_dst:
   ~7 lane ops at each of the 8 issue sites) -- LDZ 1 (z_dst through the shfl) measured -1.89 /
   -1.93 % vs the seed (-0.30 % on top of B15r, loop 1783, 230 registers), LDZ 2 (also z_tok) -1.94
   / -1.98 % (235) in probe p8; the loop also re-reads SR_TID.X 5 times; (2) the FULL waits grew
   (+6 % in S at d46k): ring depth / earlier refill, and an ISSUE / PIS retune on this faster loop;
   (3) B14c's remaining items (NMETA 2 at item start, epilogue arithmetic, MMA-unit instruction
   order -- B15c runs in parallel).

B16c (COMBINE: B15r's register-resident ldmatrix lane offsets on the B15c kernel).  Seed = V0 =
B15c.  Second
parent B15r (B14c + LDA "off"); common ancestor B14c.
   Held fixed (all from B15c): persistent CTAs, counter, item order, permutation rule and result,
   prep kernels and launch (UnionPrep / OrderPerm SASS identical in every build, 44 / 40 registers), ring, NSLOT 2, release form (EREL 1, REL_FORM
   "all"), refill (hoist, ISSUE i23, PV_PRE 1, no per-refill commit), the FULL / EMPTY barrier form
   and positions (B16f measures those), zero fill, unit / gather order, Q handling (Q_RES 1, W_PRE 2,
   Q's ldmatrix bases: LDAQ "seed"), cp.async, mma.sync m16n8k16, skip forms / thresholds, softmax
   arithmetic, SMX 3, P bf16, the staged epilogue.
   Ported from B15r (3-way merge seed / B14c / B15r): every code hunk merged without a conflict;
   conflicts only in the docstring header / notes, the option block, the two signatures
   (_GroupedAttention and Model: smx next to lda / ldaq / ldz) and Model's option-dict line (**_b14
   next to **_b15).  Verbatim: _shfl_self; _LdA and _ldm_src's "off" path; the isinstance(offX, _LdA)
   branches of _load_q / _load_k / _pv_load / _mi_load_k_slot; the per-CTA offK / offV block; the
   LDAQ "off" branch of the per-item Q offsets; the LDZ block (z_dst / z_tok through _shfl_self);
   options LDA / LDAQ / LDZ and Model's _b15 dict.  Trimmed to what "off" needs: B15r's "reg" /
   "xor" / "offm" forms (_LdA.byte, _ldm_src's make_ptr path, kv_b, the xor / reg Q branches, the
   offm _opq32 path) are not carried over (LDA_FORMS = ("seed", "off")).  Where the code did not
   match: nothing in the ported lines -- B15c changed the softmax rescale (SMX) and the P V
   once-loops, B15r only ldmatrix source operands, the per-CTA offset block and the gather
   destinations; the hunks interleave but do not overlap.
   Selected: LDA "off" + LDZ 2 (z_dst and z_tok through the identity shfl), LDAQ "seed".
   SASS (attention kernel, cuobjdump, probes p1 / p3; 0 stack / local / LDL /
   STL in every build; counts without the trailing NOP padding, with it in parentheses; tile loop =
   the smallest back edge around all HMMA; int = integer ops incl. compares / uniform / S2R, addr =
   the same without compares / predicates):
     seed B15c          225 reg, 6495 (6504), loop 2392 (2409), int 902 (37.7 %), addr 828 (34.6 %)
     B15r (on B14c)     231 reg, 5974 (5984), loop 1836 (1853), int 505 (27.5 %), addr 431 (23.5 %)
     "off"              232 reg, 6129 (6144), loop 1992 (2009), int 501 (25.2 %), addr 427 (21.4 %)
     "off" + LDZ 1      230 reg, 6087 (6096), loop 1939 (1956), int 447 (23.1 %), addr 373 (19.2 %)
     "off" + LDZ 2      235 reg, 6081 (6096), loop 1939 (1956), int 447 (23.1 %), addr 373 (19.2 %)
                        (selected)
   Both parents' savings are kept: "off" = seed loop - 400 (B15r saved 401 on B14c) and = B15r loop +
   156 (B15c added 155 on B14c: the SMX 3 FMULs, FMUL 264 vs B15r's 130).  Loop opcodes seed -> "off"
   -> selected: LOP3 326 -> 96 -> 82, LEA 100 -> 30 -> 19, MOV 86 -> 62 -> 62, IMAD 63 -> 37 -> 20, SHF
   53 -> 40 -> 32; HMMA 512, LDSM 328, LDS 44, LDGSTS 36, SHFL 4, FMUL 264, BRA 68, SYNCS 24 unchanged;
   S2R 4 -> 5.  LDZ 1 / 2 = B15r's LDZ 1 loop (1783) + 156, same additivity.  Registers: 235 of 255 (1
   CTA x 256 threads per SM), +10 vs B15c, +4 vs B15r, no spill; the LDAQ "off" variants 232 / 230 /
   237.
   Forms (probes: full-call CUDA graphs after a 512 MiB flush, unlocked clocks,
   median, variants interleaved with the order rotated / reversed per rep, 2 warm-up reps dropped;
   main = full - prep (prep-only graph); full / main geomean vs the seed in the same probe; every form
   compiled, ran and is bitwise equal to the seed; no form failed).  p1 (60 reps)
   / p2 (150 reps) / p3 (250 reps):
     LDA "off"                        -1.53 / -1.61 % (p1)  -1.58 / -1.64 (p2)  -1.58 / -1.61 (p3)
     LDA "off" + LDZ 1                -1.84 / -1.86         -1.80 / -1.87       -1.85 / -1.86
     LDA "off" + LDZ 2   (selected)   -1.87 / -1.89         -1.95 / -2.02       -1.94 / -2.02
     LDA "off" + LDAQ "off"           -1.39 / -1.45         -1.46 / -1.53
     LDA "off" + LDZ 1 + LDAQ "off"   -1.84 / -1.89         -1.85 / -1.89
     LDA "off" + LDZ 2 + LDAQ "off"                                             -1.92 / -1.97
     B15r (on B14c, no SMX 3)         -0.18 / -0.15         -0.24 / -0.26
     control (LDA "seed": SASS = the seed's)  +0.02 / +0.00 (p1)
   LDA "off" is worth -1.6 % main here (B15r on B14c: -1.64 %): fully additive with SMX 3.  On top of it LDZ 1
   adds -0.22 .. -0.31 % and LDZ 2 -0.28 .. -0.41 % (full / main, three probes; B15r on B14c: -0.30 /
   -0.35 %).  LDZ 2 vs LDZ 1: -0.03 / -0.15 / -0.09 %
   full in p1 / p2 / p3 (p3 main ahead on 5 of 6 shapes) at 5 more registers: small but the same sign
   in all three probes, so the fastest form is kept; LDZ 1 is the fallback if a later combine needs
   the registers.  LDAQ "off" loses 0.1-0.15 % alone and is neutral to slightly worse on top of LDZ
   (Q's bases depend on the item's mPerm load and are already register-resident; B15r: the same).
   Bitwise: torch.equal vs the seed for every built form (also B15r) on n = 1, 2, 7, 127, 128, 129,
   1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000 at position 0 (d0k); a misaligned gate (n =
   1000); 7616 on all six shapes; 8192 (d114k + 576 rows of d91k); d69k with a permuted block table
   (= the identity-table output); two requests (600 + 600 rows, d0k and d23k); q x 8 (d46k); repeat
   determinism; CUDA-graph replay with new inputs in the captured buffers (4097 rows, sources 2000 /
   0 / 3519): 0 mismatches (p1; p4 with the selected defaults).  rel L2 vs reference.py 0.0026 / 0.0020 /
   0.0009 (d46k n = 129 / position 0 n = 129 / q x 8; d0k n = 1 exact; two requests 0.0026), max abs
   0.00098 / 0.0078 / 0.0156, allclose -- identical to the seed's (same bits).
   Main / prep per shape (us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     p3 (250 reps):
     full seed B15c 1047.6 / 2555.0 / 2874.4 / 2747.4 / 2485.2 / 3156.0 (2343.8)
          B16c      1029.2 / 2505.8 / 2820.0 / 2692.2 / 2434.0 / 3092.5 (2298.3)
     prep seed 43.2 / 49.1 / 53.2 / 49.2 / 47.1 / 55.3 (49.4); B16c 44.4 / 51.3 / 51.2 / 49.2 / 51.2 /
          51.7 (49.8) -- the same kernels (SASS hashes above), differences are noise
     main seed B15c 1004.4 / 2505.9 / 2821.3 / 2698.2 / 2438.1 / 3100.7 (2291.6)
          B16c       984.8 / 2454.6 / 2768.8 / 2643.0 / 2382.8 / 3040.8 (2245.4)
     main B16c vs B15c -1.95 / -2.05 / -1.86 / -2.05 / -2.27 / -1.93 % (geomean -2.02 %); full -1.76 /
          -1.92 / -1.89 / -2.01 / -2.06 / -2.01 % (-1.94 %).
     p2 (150 reps, with B15r):
     main B15r 1001.1 / 2501.7 / 2819.0 / 2689.4 / 2428.1 / 3093.5 (2285.8), prep 43.2 / 48.0 / 51.3 /
          50.0 / 51.2 / 53.2 (49.4); B16c 984.3 / 2455.3 / 2768.5 / 2641.0 / 2385.7 / 3039.8 (2245.4),
          prep 43.8 / 51.2 / 51.4 / 51.3 / 49.2 / 51.6 (49.7)
     main B16c vs B15r -1.68 / -1.86 / -1.79 / -1.80 / -1.75 / -1.74 % (-1.77 %); full -1.55 / -1.69 /
          -1.75 / -1.72 / -1.79 / -1.76 % (-1.71 %); vs B15c main -2.02 %, full -1.95 %.
   Confirmation probe p4 (40 reps, this code with the selected defaults): SASS: 235 registers, 0 spills, the gate list above bitwise equal to the seed, full /
     main -1.93 / -1.95 % vs the seed.
   Official (harness, us, d0k .. d114k; this code before these lines): Evaluate PASS (max abs err 0.0078) 1068.0 / 2599.0
     / 2920.7 / 2777.9 / 2510.8 / 3082.4, geomean 2363.5 (B15c's Evaluate 2424.6:
     -2.5 %).  ABBA vs the incumbent B15c (2 repeats, both PASS): B16c 1068.0
     / 2500.3 / 2810.3 / 2755.1 / 2479.1 / 3199.0 (2339.5) vs B15c 1085.6 / 2628.0 / 2938.2 / 2834.4
     / 2574.1 / 3205.9 (2410.3): -1.62 / -4.86 / -4.35 / -2.80 / -3.69 / -0.22 % (geomean -2.94 %,
     harness improvement 3.03 %).  Single harness runs swing by several % per shape; the
     interleaved probes above (-1.9 % full) are the controlled comparison.
   Against the task's references: best existing 4838.3 / 5617.1 / 5621.1 / 5622.8 / 5621.7 / 5627.3
     -> Evaluate 4.53 / 2.16 / 1.92 / 2.02 / 2.24 / 1.83 x faster (geomean 2.32 x; ABBA 2.34 x, probe
     p3 2.39 x); grouped floor 877.8 / 2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> Evaluate 1.22 /
     1.08 / 1.09 / 1.07 / 1.09 / 1.07 x the floor (geomean 1.10; ABBA 1.09, probe p3 1.07; B15c's ABBA
     run 1.12).
   Next lever (not folded in): (1) B16f's ring FULL waits on this loop -- B15r measured the S units'
   FULL wait +6 % with LDA "off" (the warps reach the next unit earlier and wait on its gather);
   after that combine re-tune ISSUE (i22 was -0.21 % on B15c, one probe) / PV_PRE / S_PRE together
   on the shorter loop; (2) the loop's remaining integer ops (LOP3 82, MOV 62, SHF 32, IMAD 20, LEA
   19; S2R SR_TID re-read 5 times): not attributed yet; (3) the softmax block, the largest HMMA-free
   block (~814 cycles per tile at d46k in B15c's profile): mask and exp2 / sum; (4) the kc path's
   per-slice rescale placement (SMX 3 applies both chunks at unit start); (5) NMETA 2 at item start,
   epilogue arithmetic.

B17s (one lever: the instruction cost of the softmax block -- membership mask -> row max -> exp2 /
row sum -> P bf16, between the last S HMMA and the first P V HMMA of a tile).  Seed = B16c.
   Held fixed: everything outside the mask code of the softmax block -- persistent CTAs, counter,
   item order, permutation rule and result, prep kernels and their launch (source unchanged: every
   diff hunk is in the helpers above _GroupedAttention, the option block, _GroupedAttention and
   Model's kwargs), ring, NSLOT 2, release form, refill (hoist, ISSUE i23, PV_PRE 1, commit form),
   FULL / EMPTY barrier form and positions, zero fill, unit / gather order, Q handling, LDA "off" /
   LDZ 2, cp.async, ldmatrix addressing, mma.sync m16n8k16 and HMMA order, skip forms / thresholds,
   SMX 3 rescale placement, the staged epilogue, and the softmax arithmetic (same max, same exp2
   inputs, same ADD order, same bf16 rounding: the FP32 / MUFU / F2FP instructions of the block are
   the seed's, opcode for opcode).
   Selected: SMK "bits" -- the -inf mask from 4 warp ballots per tile instead of per-element 64-bit
   mask-word loads / shifts.  Lane l loads entry (l & 15)'s mask word and extracts the 4-bit nibble of
   row A (lanes 0-15) / row B (16-31); ballot k has bit 16 r + e = "row r uses token k of entry e";
   each thread keeps 2 words xw[t] = ballot(2 (lane & 1) + t) >> ((lane >> 1) & 1), and value (r, c)
   is kept iff bit 16 r + (off >> 2) of xw[off & 3] is set (off = its column offset, a trace-time
   constant): one LOP3.P + one predicated MOV -inf per element.
   SASS (attention kernel, cuobjdump; counts without NOP padding; tile loop =
   the smallest back edge around all HMMA; "softmax region" = last S HMMA .. first P V HMMA, which also
   holds the FULL wait (SYNCS), 5 LDSM and the 26 SMX 3 rescale FMULs of the first P V chunk):
                     registers  kernel  tile loop  softmax region
     seed B16c       235, 0 spill  5918   1939        353
     B17s "bits"     234, 0 spill  5900   1922        336
   Tile loop by category seed -> B17s: int 390 -> 365, mov 62 -> 77, mem 87 -> 80; ctl 94, ldsm 328,
   hmma 512, fp32 397, shfl 4, mufu 41, f2fp 16 unchanged.  Softmax region seed -> B17s: int 95 -> 70,
   MOV 42 -> 57, mem (LDS) 9 -> 2, FP32 142, MUFU 35, SHFL 4, F2FP 16, ctl 5, LDSM 5 unchanged.
   Opcode attribution of the seed's block: mask = 8 LDS.64 + 64 LOP3 (the 64-bit membership test is 2
   chained LOP3 per element) + 32 predicated MOV -inf + shifts (SHF.L.U32 / .U64.HI 10, IADD 4) + ~8
   register-copy MOVs; max = 30 FMNMX.NAN (reduce tree) + 4 SHFL.BFLY + 6 FSETP.GT / FSEL (shuffle
   steps, m_new); exp2 / sum = 32 FFMA (s * SCALE_LOG2 - ms is already one FFMA) + 34 MUFU.EX2 (one
   per element + 2 corr; no denormal fix-up) + 30 FADD (sequential chain in column order) + the
   row_sum FFMA; pack = 16 F2FP.BF16.F32.PACK_AB reading the MUFU results directly (no MOV).
   B17s mask: 1 LDS.64 + SHF.R.S64 / SHF.R / SEL (nibble, lane parity) + 4 VOTE.ANY + 32 LOP3 tests +
   32 predicated MOV -inf, LOP3 68 -> 41, LDS.64 8 -> 1; ptxas still emits ~25 register-copy MOVs
   around the predicated -inf moves (MOV 42 -> 57).
   Clock profile (prof build, cycles per tile per warp, mean over warps and tiles; probe p4):
     softmax  seed 786.7 / 809.6 / 808.9 / 811.0 / 807.9 / 810.0  (d0k / d23k / d46k / d69k / d91k / d114k)
              B17s 721.0 / 737.2 / 736.6 / 738.0 / 735.5 / 737.2  (-65.7 .. -73.0 cycles, -8.4 .. -9.0 %)
     tile     seed 10400.2 / 9405.5 / 9341.8 / 9264.4 / 9335.3 / 9327.0
              B17s 10343.5 / 9341.8 / 9276.0 / 9195.7 / 9270.7 / 9262.8  (-0.55 .. -0.74 %)
     S / P V phases unchanged within 0.1 %.  Sub-brackets (psub build; each bracket serializes the
     block, so the parts add to ~1470 instead of ~810) at d46k, seed -> B17s: drain 14.4 -> 14.3, mask
     349.7 -> 284.4, max 471.2 -> 468.9, exp2 / sum 466.4 -> 465.4, pack 99.3 -> 98.9 (every shape
     within 3 cycles of d46k except d0k: mask 337.0 -> 279.4).  The mask is the only part that moved.
   Candidates (probes: full-call CUDA graphs after a 512 MiB flush, unlocked
   clocks, variants interleaved with the order rotated per rep, median; main = full - prep; geomean
   main vs the seed in the same probe; p1 / p2 / p3 20 reps, p4 40 reps; noise ~ +-0.1 %, identical
   SASS measured up to 0.15 % apart; all forms bitwise equal to the seed unless stated):
     SMK "bits" (selected)                   -0.80 (p1) -0.79 (p2) -0.86 (p3) -0.77 main / -0.79 full (p4)
     SMD 1 (bits; skip the selects of a row whose 16 x 4 tokens are all used, warp-uniform branch)
                                             +3.74 (p1): loop 2002 -- the branch splits the block and
                                             ptxas duplicates the FP32 path (softmax 416); failed
     SMF 1 (max.f32 shuffle steps / m_new)   -0.03 (p1), loop 1937: noise
     SMP 1 (per-row bf16 pack)               +0.01 (p1): SASS identical to the seed (ptxas already
                                             packs per row); with bits -0.71 (p3), SASS = bits
     SMF + SMI (two rows interleaved, batched shuffles)  +0.15 (p1); with bits -0.87 (p3), loop 1916
     bits + SMD + SMF + SMP + SMI            +3.49 (p1)
     SM3 1 (three-input max.f32 tree; on sm_120 each is 2 FMNMX, no FMNMX3)  with bits -0.83 (p2) /
                                             -0.81 (p3) / -0.81 main, -0.82 full (p4): loop 1916, same
                                             registers; within noise of bits alone, not kept
     SM3 2 (the tree, compare + select shuffle steps)    with bits -0.48 (p2)
     SMS 1 (row-sum chain without the leading 0.0 + p0; exact, p0 >= +0)  with bits -0.67 (p2), with
                                             bits + SM3 -0.80 (p2); loop -2: no gain
     SMN 1 (opaque -inf register, to stop the copy MOVs)  with bits -0.75 (p3), with bits + SM3 -0.81:
                                             the same instruction counts; the copies stay
     SMO 1 (row r's selects right before row r's max)    with bits -0.74 (p3): SASS = bits (ptxas
                                             reschedules), with SMN -0.84 (SASS = bits + SMN)
     "init" (S accumulator started at -inf for the unused values, no select)  +0.79 (p2), loop 2167,
                                             237 registers, NOT bitwise: 23 of 25 gate cases differ (max
                                             abs 4.7) -- likely because the membership-skip path computes
                                             pairs into compacted slots and moves them to their columns
                                             afterwards, so the initial -inf pattern lands in the wrong
                                             columns; removed from the source
     Already optimal in the seed (no change possible): s * SCALE_LOG2 - ms is one FFMA, exp2 one
     MUFU.EX2, p_row feeds the FADD chain and the F2FP pack without MOVs.
   Bitwise: torch.equal vs the seed on the 25-case gate list (n = 1, 2, 7, 127, 128, 129, 1000, 4097
   at row 1000 of d46k; n = 1, 7, 129, 1000 at position 0 of d0k; misaligned gate n = 1000; 7616 on
   all six shapes; 8192 (d114k + 576 rows of d91k); d69k with a permuted block table; two requests;
   q x 8; repeat determinism; CUDA-graph replay with new inputs in the captured buffers): 0
   mismatches for "bits" and every other form except "init" (p1 .. p4; p4 with this file's
   defaults).  rel L2 vs reference.py identical to the seed's (same bits).
   Main / prep per shape (probe p4, 40 reps, us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     full seed 1031.2 / 2507.3 / 2817.0 / 2692.1 / 2436.1 / 3094.5 (2299.4)
          B17s 1023.0 / 2485.8 / 2795.0 / 2671.1 / 2417.7 / 3070.0 (2281.2)
     prep seed 45.1 / 51.2 / 53.2 / 51.2 / 51.2 / 53.2; B17s 45.1 / 49.2 / 53.2 / 51.2 / 49.2 / 51.2
          (the same prep kernels; differences are timer resolution / noise)
     main seed 986.1 / 2456.1 / 2763.8 / 2640.9 / 2384.9 / 3041.3 (2245.6)
          B17s 977.9 / 2436.6 / 2741.8 / 2619.9 / 2368.5 / 3018.8 (2228.2)
     main B17s vs seed -0.83 / -0.79 / -0.80 / -0.80 / -0.69 / -0.74 % (geomean -0.77 %); full -0.79 %.
   The main-time gain (-0.77 %) matches the tile-loop cycle gain (-0.55 .. -0.74 %) and the
   instruction gain (-17 of 1939, -0.9 %): the loop is issue-bound.
   Against the task's references (probe p4 full times): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8 / 5621.7 / 5627.3 -> 4.73 /
   2.26 / 2.01 / 2.11 / 2.33 / 1.83 x faster (geomean 2.40 x; seed 2.39 x); grouped floor 877.8 /
   2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.165 / 1.035 / 1.039 / 1.032 / 1.052 / 1.064 x the
   floor (geomean 1.064; seed 1.072).
   Next lever (not folded in): (1) the ~25 register-copy MOVs ptxas places around the 32 predicated
   -inf moves (SMN / SMO did not remove them; an FSEL form or selects issued into a fresh register
   array may); (2) the row-max path is now the largest part (~470 bracketed cycles: 15 FMNMX.NAN per
   row as a dependent tree + 2 shuffle round trips per row) -- a dense-row skip is only worth it
   branch-free (SMD's branch cost +3.7 %); (3) exp2 of values that are -inf (masked) still issues a
   MUFU: 35 MUFU per tile on a pipe of 1/4 rate, the exp2 / sum part ~465 bracketed cycles; (4) the
   SYNCS FULL wait sits inside the softmax region; (5) B16c's open items (ring FULL waits, ISSUE /
   PV_PRE retune on the shorter loop, the loop's remaining integer ops, epilogue arithmetic).

B18i (one lever: the per-item boundary cost the tile loop does not hide -- epilogue, next-item fetch,
item start).  Seed = V0 = B17s.  Only code that runs once per item (before tile 0 / after the last tile) changed; the
tile loop (ring, NSLOT 2, release, refill hoist / ISSUE i23 / PV_PRE 1 / commit, zero fill, unit /
gather order, Q handling inside the loop, LDA off / LDZ 2, cp.async, mma.sync, skips, softmax incl.
SMK bits, SMX 3, P bf16), persistent CTAs, counter semantics, item order, the permutation, the prep
kernels and the launch are unchanged; the epilogue arithmetic is the same (IEEE 1 / l, bf16(O / l),
the same sigmoid o / (1 + ex2(-g log2 e)) with the IEEE quotient, the same bf16 rounding).
   Selected: NXT 3, NXI "mid", NXU 2, GATE "pv1", EDV 1 (NXP 0, NXB 0).
   Per-item breakdown (clock profile, pitem build, cycles per item per warp, d46k; other shapes
   within ~5 %, d0k item start 8.56k -> 0.72k, epilogue 16.0k -> 11.6k):
                       seed B17s                          B18i
     item start        8.12k                              0.73k
       counter / order   0.52k (atomic, then mOrder[t])     0.16k (sItem read: fetched last epilogue)
       perm / count      0.51k + 1.15k (dependent loads)    0.14k + 0.18k (sItem)
       metadata + bar    warp 0 5.37k (tile-0 metadata DRAM 0.08k (published by META in the
                         loads), warps 1-7 wait at the      epilogue; no block barrier)
                         barrier (0.79k + 5.07k prologue)
       prologue (Q, unit 0 issue)  0.58k                    0.10k (only FULL[0] arrive: Q / unit 0 /
                                                            meta 1 were issued in the epilogue)
     tile-0 FULL wait  0.76k                              4.04k (the moved loads land here: the
                                                            item's DRAM latency is only partly hidden)
     epilogue          15.65k                             11.29k (warp 0 11.85k)
       ring drain wait 0.07k                              0.55k
       gate issue / wait 0.56k / 1.71k                    0.31k / 0.10k (issued in the last tile)
       O chunks        12.57k                             7.89k (EDV 1; warp 0 8.48k incl. the
                                                            next-item order / perm / meta / store)
       output store    0.67k                              1.65k (incl. META wait + unit 0 / meta 1)
       next-item Q issue  -                               0.69k
     next item         1.07k                              0.74k (warp 0 0.19k)
     sum               25.6k                              16.8k  (-8.8k per item, ~5 items per CTA)
   What the seed's item start waits on: thread 0's counter atomic -> mOrder load -> mPerm / mCount
   loads (each a dependent global round trip), then warp 0's tile-0 metadata loads (the largest part,
   ~5.4k) behind the block barrier, then the Q copies and unit 0 issue, then tile 0's FULL wait.
   Ordering proofs (NXT 3 / NXU): (a) warp 0 writes slot-0 metadata and the sItem half of the next
   item only after waiting EMPTY[0] parity 1, which completes when all 8 warps released V0 of the
   last tile -- after all their metadata reads of the item (items without tiles pass immediately);
   (b) every warp waits META (phase it_k) before issuing, so it reads the published sItem / metadata;
   (c) a warp issues Q only into its own staging rows (sQ rows 8q + h for its query rows rA_e / rB_e,
   read in the S phase only by that warp) after _syncwarp() following its own output-store reads;
   (d) unit 0 goes into ring slot 0 after EMPTY[0] parity 1 (same as the prologue's wait); tile-1
   metadata goes into slot 1, free since the last tile's metadata reads precede (a); (e) every copy
   is tracked by FULL[0] (noinc arrive at the item start), so tile 0's FULL wait orders all of them.
   EDV 1 (the epilogue instruction lever): the seed's o / (1 + e) compiles to MUFU.RCP + 5 FFMA +
   FCHK + a slow-path CALL per element, each in its own BSSY / BSYNC region, so a thread's 128
   divisions run one after another (latency bound, ~98 cycles each).  EDV 1 computes per element a
   branch-free candidate (rcp.approx, q0 = a y, r = fma(-b, q0, a), q = fma(y, r, q0)) and PROVES it
   is the IEEE quotient: |q| >= 2^-100 and |fma(-b, q, a)| < RZ(b h) with h = half the gap below |q|
   (see _fdiv_ok: RN is monotone and RZ(b h) is a float <= b h, so |a / b - q| < h, which makes q the
   unique nearest float); a chunk with any unproven element recomputes its 32 quotients with the
   original division (a side-effecting empty asm keeps LLVM from turning that branch into selects --
   without it both forms ran, see p4).  Result bits are the IEEE quotients either way.
   Registers / spills / shared memory per CTA (attention kernel; smem = sum of the struct fields):
     seed B17s   234, 0 spill, 5900 instr, 98,768 B (sQ 65,536 + sKV 32,768 + sRow 128 + sMask 256 +
                 sItem 16 + sBar 64)
     B18i        242, 0 spill, 7913 instr, 98,816 B (sItem 64: two 8-word
                 halves; the META mbarrier uses a spare sBar word)
   Candidates (probes, main = full - prep, 12 reps after a 512 MiB L2 flush, geomean vs the seed
   in the same run; all bitwise equal to the seed on the gate list unless noted):
     NXT 1 (ticket fetched in the epilogue)                    236 reg  +0.03 %
     NXT 2 mid (+ order / perm / count to sItem)               238 reg  +0.02 %
     NXT 3 mid (+ tile-0 metadata, no item-start barrier)      241 reg  +0.12 % (item start 1.85k but
                                                               tile-0 FULL wait 0.76k -> 5.6k: moved)
     NXT 3 pre (stages back to back at the epilogue start)     240 reg  +0.16 %
     NXT 3 + NXP 3 (bulk L2 prefetch of next Q / tile-0 K/V)   241 reg  +0.22 % (warp 0 epilogue 20.3k)
     GATE pv1 alone (gate copy in the last tile)               234 reg  +0.04 % (gate wait 1.7k -> 0.1k)
     GATE l2s / l2t (L2 prefetch of the gate rows)             234 reg  +0.29 % / +0.56 %
     NXU 1 (NXT 3; Q + unit 0 + meta 1 after the out stores)   242 reg  -0.27 %
     NXU 1, NXI pre                                            242 reg  -0.19 %
     NXU 1 + pv1                                               239 reg  -0.45 % (p2), -0.41 % (p3)
     NXU 2 + pv1 (unit 0 / meta 1 before the out stores)       239 reg  -0.46 % (p3), -0.40 / -0.33 %
                                                                         (p4 / p5)
     NXU 2 + pv1 + NXB 1 (no next-item barrier)                239 reg  -0.36 %
     NXU 2 + pv1 + NXP 4 (per-thread L2 prefetch of next Q)    240 reg  -0.44 %
     NXU 2 + pv1 + NXB 1 + NXP 4                               240 reg  -0.40 %
     NXU 1 + pv1 + NXB 1 + NXP 4                               240 reg  -0.28 %
     EDV 1 on NXU 2 + pv1, branch flattened by LLVM (p4)       254 reg, 5 spill  +2.01 % (both forms ran)
     EDV 1 on the seed's boundary code (p4 / p5)               255 reg, 28 / 22 spill  +2.97 / +2.11 %
     EDV 1 on NXU 2 + pv1 (selected)                           242 reg  -0.82 % (p5), -0.89 % (p6)
     Vectorised gate loads / output stores: not tried -- the global side is already 16 B in the
     seed's staged epilogue (B12e: gate rows by 16-B cp.async, output rows by LDS.128 + STG.E.128);
     the remaining 32-bit LDS / STS move MMA-fragment words whose swizzled addresses are 16 B apart,
     so they cannot be widened without changing the staging layout.  NMETA 2 (next item's tile
     metadata early) is what NXT 3 / NXU do for tiles 0 / 1.
   Bitwise: equal (int16 views, so +-0 and NaN payloads count) to the seed on 33 cases (p6, this
   file's defaults): n = 1, 2, 7, 127, 128, 129, 1000, 4097 at row 1000 of d46k; n = 1, 7, 129, 1000
   at position 0 of d0k; misaligned gate n = 1000; 7616 on all six shapes; 8192 (d114k + 576 rows of
   d91k); d69k with a permuted block table; two requests; q x 8; EDV special values (gate x 60, gate
   with -inf / inf / NaN / +-0 entries, kv = 0, kv x 2^-100 / 2^-120 / 2^-126 / 2^-133, d0k kv x
   2^100); repeat determinism; CUDA-graph replay with new q / kv / gate / indices / positions in the
   captured buffers.  rel L2 vs reference.py 0.00204 / 0.00263 / 0.00260 (d0k@0 n=129 / d46k n=1000 /
   d114k n=512), the seed's (same bits).
   Main / prep per shape (probe p6, us, d0k / d23k / d46k / d69k / d91k / d114k, geomean):
     full seed 1020.9 / 2487.3 / 2796.5 / 2674.7 / 2418.7 / 3072.0 (2281.7)
          B18i 1006.6 / 2467.8 / 2779.1 / 2656.3 / 2398.2 / 3050.5 (2262.6)
     prep seed 45.1 / 50.2 / 53.2 / 52.4 / 51.2 / 56.3; B18i 47.1 / 50.2 / 53.2 / 53.2 / 51.2 / 54.4
          (the same prep kernels and launch; differences are timer resolution / noise)
     main seed 975.8 / 2437.1 / 2743.3 / 2622.3 / 2367.5 / 3015.7 (2227.5)
          B18i 959.5 / 2417.6 / 2725.9 / 2603.1 / 2347.0 / 2996.1 (2207.6)
     main B18i vs seed -1.67 / -0.80 / -0.63 / -0.73 / -0.87 / -0.65 % (geomean -0.89 %); full -1.40 /
     -0.78 / -0.62 / -0.69 / -0.85 / -0.70 % (geomean -0.84 %).  The gain is ~8.8k cycles per item
     (5 items per CTA): largest at d0k (48 tiles / item) and ~0.6-0.9 % at the long shapes.
   Against the task's references (probe p6 full times): best existing 4838.3 / 5617.1 / 5621.1 / 5622.8 / 5621.7 / 5627.3 -> 4.81 /
   2.28 / 2.02 / 2.12 / 2.34 / 1.85 x faster (geomean 2.42 x; seed 2.40 x); grouped floor 877.8 /
   2400.9 / 2690.1 / 2588.3 / 2298.7 / 2884.8 -> 1.147 / 1.028 / 1.033 / 1.026 / 1.043 / 1.057 x the
   floor (geomean 1.055; seed 1.064).
   Next lever (not folded in): (1) tile 0's FULL wait is now ~4.0k per item: the moved Q / unit-0
   loads are issued only ~2k cycles before the item starts; issuing them earlier needs a free Q
   region (no smem for a second sQ: 98.8 KB of 99 KB) or splitting Q by warp ownership earlier in the
   epilogue; (2) the O chunks still take ~7.9k (issue bound now: ~13 instr per checked quotient +
   EX2 / F2F / pack); a chunk-pair form or a cheaper proof (exponent-only bound) would trim it, but
   registers are at 242; (3) the 4 chunk-level fallback branches still split the epilogue into
   scheduling regions; (4) the kernel is ~3-5 % above the grouped floor on the long shapes and 15 %
   at d0k, where the boundary is ~3.5 % of an item: further boundary work pays mostly at d0k.

B19w (one lever, correctness / integration: KV addressing correct for kv buffers of >= 2^31 elements;
no new optimisation).  Seed = V0 = B18i.  The seed formed every KV gather address as Int64(row * 1024 + part) * 2: the
element offset row * 1024 is an Int32 product that wraps for row >= 2^21 (physical page >= 1928, i.e.
kv buffers of >= 2^31 elements = 4 GiB), so Model.forward refused such buffers.  Persistent CTAs, the
counter, item order, the permutation, the prep kernels, the tile loop, the epilogue arithmetic, the
launch and the shared-memory layout are unchanged.
   Sites changed (each now widens the kv row to Int64 BEFORE the multiply; same byte address
   whenever the seed's fit, so the output is bitwise the seed's):
   (1) hoist_rows -- the hot path (REF_FORM "hoist"): the per-tile cp.async sources of the 2 kv rows
       a thread gathers (kv head kvh), hoisted before the tile's K / V issue and used by load_unit_h
       (also for NXU's unit 0 issued from the epilogue).  KVA "mad" (selected):
       (kv_src + Int64(kvh * 1024)) + Int64(row) * 2048, i.e. a 64-bit per-tile base (kv_src already
       holds the lane's 16-byte column) plus one 32x32 -> 64 IMAD.WIDE + IADD.64 per row.  KVA "wide"
       (the brief's literal form, kept selectable): kv_src + (Int64(row) * 1024 + Int64(kvh * 512)) * 2.
   (2) load_unit "select" (compiled only when REF_FORM != "hoist"): kv_src + (Int64(row) * 1024
       + Int64(which * 256)) * 2.
   (3) load_unit "store" / "branch" CuTe-copy path (ZFILL != "select"): was mKV[row, which, None]
       (the layout's Int32 row * 1024 offset); now a gmem pointer built by cute.make_ptr from the
       64-bit byte address mKV.iterator + (Int64(row) * 1024 + Int64(which * 256)) * 2, then the same
       tiled_divide / cute.copy.
   (4) nx_store's NXP bit-1 L2 prefetch of the next item's rows (NXP 0 selected: not compiled by
       default): kv0 + (Int64(rb + j) * 1024 + Int64(kvo)) * 2.
   (5) Model.forward: the kv4.numel() >= 2^31 ValueError is removed.
   Left as is (checked): zero-fill sources (row 0: kv_src + which * 512 B + a * 128); UnionPrep's kv
   row mURow = block_table * 1088 + offset (Int32 row index in urow / sRow, as the brief allows);
   q / gate / out element offsets (r * 16 + h) * 256 (< 2^31 for n < 524,288 rows), idx n * 512,
   urow / umask g * UMAX + e, order / perm / count: Int32 products bounded by n (public domain
   n <= 8192), not by the kv buffer size, widened after the multiply as before.
   Remaining limits: the Int32 kv row index page * 1088 + token % 1088 < 2^31 -> physical pages
   < 1,973,790 (a 4.4 TB bf16 buffer; block_table is int32 too); request-relative positions < 2^25
   (domain notes); n < 524,288 rows per call for the q / gate / out offsets.
   Evidence (probes p1 ("wide" default), p2 (seed /
   wide / seed again / mad, rotated order), p3 (this code, KVA "mad")):
   Large buffers (kv NaN-filled except the used pages, copied from the sample's pages to random
   distinct physical pages incl. forced ones; block_table remapped; compared to reference.py on the
   big input and bitwise to the seed's output on the original small input):
     L1 d114k, kv (1991, 1088, 1024) = 2,218,196,992 elements (4.13 GiB), 112 pages, max page 1990
        (the last), 9 pages >= 1928, max row 2,166,207, 1,568,800 used rows beyond 2^31 elements:
        rel L2 0.002611, max abs 0.000977, 0 tolerance violations, 0 NaN; bitwise == seed (small).
     L2 d114k, kv (3900, 1088, 1024) = 4,345,036,800 elements (8.09 GiB), max page 3899, 61 pages
        >= 1928, 8 pages >= 3855 (beyond 2^32 elements), 2,351,792 used rows beyond 2^32: same
        errors, 0 violations, 0 NaN; bitwise == seed (small).
     L3 d0k, 3900 pages, 7 pages incl. 3899: max element offset 4,345,036,799 (the buffer's last),
        9,767,924 used rows beyond 2^32: rel L2 0.002372, max abs 0.007812, 0 violations, 0 NaN;
        bitwise == seed (small).
     Negative control: the seed with only the refusal removed -> cudaErrorIllegalAddress on L1.
     Non-default paths on L2: D1 (nxu 0, ref_form "seed": site 2), D2 (+ zfill "branch": site 3,
        250 registers), D3 (nxp 2: site 4): bitwise == default, 0 NaN.
   Bitwise == seed on 26 cases: six shapes (n 7616); d46k n 1, 2, 7, 127, 128, 129, 1000, 4097; d0k
   n 1, 7, 129, 1000; misaligned gate; n 8192; permuted block table; two requests; q x 8;
   determinism; CUDA graph replay (first inputs, then new inputs written into the captured buffers).
   Registers / spills: attention 242 / 0 stack / 0 local (seed 242 / 0 / 0); attention SASS 7906
   instructions (seed 7913; "wide" 7917: +11 LEA.HI.X / +8 MOV.64 at the hoist).  UnionPrep (44 reg)
   and OrderPerm (40 reg) SASS identical to the seed's.  Shared memory per CTA unchanged (98,816 B).
   Time per shape (us; CUDA graph replay after a 512 MiB flush, median; main = full - prep-only;
   p2, rotated order with a seed A/A control):
                  d0k     d23k    d46k    d69k    d91k    d114k   geomean main
     seed main    962.5   2419.7  2725.9  2604.0  2347.5  3000.4  2209.8
     wide main    +0.58%  +0.80%  +0.64%  +0.63%  +0.63%  +0.68%  +0.66 %
     seed A/A     -0.21%   0.00%  -0.04%  -0.08%  -0.07%  -0.04%  -0.07 %
     mad main     962.5   2420.7  2725.4  2604.0  2350.0  3001.4  +0.03 %
     prep         45.1    49.2    53.2    49.2    49.2    53.2    (prep kernels unchanged)
   p3 (fixed order seed -> new): main +0.10 / +0.09 / +0.19 / +0.16 / +0.43 / +0.17 % (geomean
   +0.19 %), prep seed 45.1 / 49.2 / 51.2 / 50.2 / 51.2 / 53.2, new 45.1 / 50.2 / 51.2 / 51.2 / 47.1 /
   52.2 (event-resolution noise).  The literal "wide" form costs ~0.66 % in the refill path, so the
   widened form is kept but hoisted ("mad"), which is at the noise level.  A 3900-page scattered
   buffer times like the compact one (d114k 3057.7 vs 3056.6 us).
   Next lever (not folded in): (1) the B18i next levers stand (tile-0 FULL wait ~4.0k per item, O
   chunk issue cost, epilogue fallback branches, the d0k boundary); (2) buffers beyond 1,973,790
   pages would need a 64-bit or (page, offset) split row in urow / sRow (smem is at 98.8 of 99 KB);
   (3) q / gate / out offsets would need the same widening only if n >= 524,288 became possible.

B20p (one lever, correctness / integration: padding rows -- token_to_req < 0 -- handled inside the
kernel; no new optimisation).  Seed = V0 = B19w.  The seed used a row's request as a block-table row
whatever its sign: a padding row with a visible position kept its selection columns and its open tail,
so the union kernel formed block_table[request] with a negative request (a read in front of the block
table) and gathered kv rows through whatever page numbers it found there.  Measured on the seed: the
warm-up form gives 524,286 of 524,288 output elements nonzero; the mixed form under memcheck gives
invalid 4-byte global reads in UnionPrep 192 bytes in front of the 196-byte block table, then a launch
failure.  Persistent CTAs, the counter, item order and the permutation, the tile loop, the per-item
boundary, the 64-bit KV addressing, the epilogue, the launch and the shared-memory layouts are
unchanged.
   Where a row's request is used (every site; token_to_req, block_table, positions and indices are
   read by UnionPrep only -- OrderPerm and the attention kernel see counts, kv rows and masks):
   (1) UnionPrep phase A, threads 0-15 (one per row of the group) -- THE SITE CHANGED.  The thread
       already loads the row's request (for the slot search of (2)).  Now, if the request is < 0, the
       row's visible-block count and tail length (vis, tl) are set to 0, as for a row past n: a select
       on the request word already in a register (1 compare + 2 predicated selects in the machine
       code; no extra load, no branch, no extra pass).  Everything below follows from unchanged code:
       nsel = 0, so phase B drops all 512 selection columns of the row (its index words are loaded
       with the group's and discarded; none becomes a union entry); tl = 0, so there is no tail
       entry, no tail match value and an empty tail-bit word; the position word is loaded and its
       value discarded.  The row therefore adds no entry, owns no mask bit and no entry carries its
       slot.
   (2) UnionPrep phase A slot search (first row of the group with the same request): unchanged.  A
       real row (request >= 0) can only match a real row; a padding row's slot is never used because
       slots reach (3) only through entries, and a padding row has none.
   (3) UnionPrep C4 (kv row of an entry = block_table[request of the entry's slot][page] * 1088 +
       offset): unchanged.  Entries now come from real rows only, so the request is always >= 0: no
       block_table load is formed for a padding row.
   (4) Count / order / permutation (OrderPerm): unchanged.  A group of 16 padding rows has count 0 and
       becomes two items of 0 tiles; the permutation stays valid (already the case for groups of
       rows without tokens).
   (5) Attention kernel, causal tail, epilogue and gate path: unchanged (machine code byte-identical
       to the seed's).  A padding row is a row without mask bits: every score is replaced by -inf by
       the membership select, P = +0, row sum 0, inv 0, O * 0 = +0, bf16 +0, and +0 / (e_g + 1) = +0.0
       for any finite or infinite gate; no kv row is gathered for it (an all-padding group has 0
       tiles; in a mixed group the tiles are the real rows').  The row's own q / gate words (valid
       memory of the call) are the only data of a padding row the attention kernel may still read.
   Left as is: Model.forward (no host-side test, no extra tensor), the 0-tile item path, zero fill.
   Evidence (this code without these notes; "zero" = bf16 bit pattern 0x0000 on every
   element of the row; the reference is the fp32 reference model; "poisoned" = the same input with
   the memory in front of the block table made a block-table row naming a NaN-filled kv page appended
   to kv, so any use of block_table[-1] shows up as NaN instead of a fault):
   Padding test 1, the warm-up form (n = 128, token_to_req -1, indices -1, positions alternating
   0 / 1, block table 64 x 122 all zero, kv = the first 2 pages of d0k, q / gate random normal): all
   524,288 output elements zero, bitwise equal to the reference, union count 0 in all 8 groups,
   poisoned: all zero.  Same result for: positions all 0; all 1; indices randint(-1, 2^20) with
   positions randint(0, 2^22); requests drawn from {-1, -2, -77, -2^31}; n = 1; n = 17; n = 8192
   (1024 items of 0 tiles).
   Padding test 2, the mixed form (the first 2048 d46k rows, request 0, plus 133 padding rows with
   random normal q / gate, indices randint(-1, 2^20), positions randint(0, 2^22): at rows 5, 300,
   1031, 1032, 2040 and the last 128; n = 2181, 8 whole groups of padding at the end): 0 of the
   544,768 padding-row elements nonzero; real rows vs the reference rel L2 0.002624, max abs
   0.000977, 0 tolerance violations, 0 NaN (same numbers over all rows); 0 padding rows own a mask
   bit, 0 real rows lost theirs, count 0 in the 8 all-padding groups; a second call and the poisoned
   input are bitwise equal.  Output bitwise equal to the SEED's output on the equivalent input
   without padding (each padding row replaced by a real row without tokens: a request of its own
   with an all-zero block-table row, indices -1, position 3), and the prep outputs (counts, kv rows,
   masks, order, permutation) equal the seed's there.
   Further forms, each with the four checks (padding rows zero; all rows within the gate vs the
   reference; bitwise == seed on the equivalent input incl. prep outputs; poisoned): whole groups of
   padding between real groups (4 of 11 groups, n 176); a group with 15 padding rows, runs of 2, 3
   and 8 adjacent ones, first and last rows of groups (n 335); 100 random padding rows in 1000 with
   requests from {-1, -5, -2^31}; the same with NaN / inf q and +-inf gate on the padding rows; d0k
   from position 0 with 50 random padding rows in 1000 and n = 9 (7 rows + padding rows 0 and 8);
   two requests (one with a permuted block-table row) + 100 random padding rows in 1000; n = 8192
   (the 7616 d114k rows + 512 random padding rows + 64 at the end).  All pass: 0 nonzero padding
   elements, rel L2 <= 0.002628, max abs <= 0.007812 (d0k), 0 violations, 0 NaN, all bitwise == seed.
   CUDA graph captured on the n = 8192 form: replay == direct call; then new token_to_req / indices /
   positions / q / gate (576 padding rows at other rows, requests from {-1, -3}) written into the
   captured buffers: replay == direct call on those inputs, padding rows zero, rel L2 0.002611.
   Memcheck (compute-sanitizer, every tensor its own device allocation so that an access outside a
   tensor is outside any allocation; host API-error reports off -- with them on the only messages
   are 40 driver version probes of the runtime): test 1 with its 7 variants 0 errors; test 2
   0 errors.  Control: the seed on test 2 under the same tool -> 837 errors (the invalid reads
   above); the seed on test 1 is not flagged (the row in front of the block table lies inside a
   neighbouring allocation) but returns the nonzero output above.
   Bitwise == seed on inputs without padding, 27 of 27 cases: six shapes (n 7616; prep outputs equal
   too); d46k n 1, 2, 7, 127, 128, 129, 1000, 4097; d0k from position 0 n 1, 7, 129, 1000; gate not
   16-B aligned; determinism (repeat call); q x 8; permuted block table; two requests (n 1000, and
   n 8192 = d114k + 576 d91k rows as a second request); CUDA graph replay (first inputs, then new
   q / indices / positions / gate written into the captured buffers); the large-buffer case (kv of
   1991 pages = 2,218,196,992 elements, NaN outside the used pages, pages scattered incl. the last:
   also equal to the compact input's output, 0 NaN).
   Registers / spills (resource usage of the kept cubins, both sources compiled under one module
   name): attention 242 registers / 0 stack / 0 local and OrderPerm 40 / 0 / 0, both cubins
   byte-identical to the seed's; UnionPrep 44 / 0 / 0 (seed 44 / 0 / 0), 1488 instructions (seed
   1488): the request test is one ISETP.GE on the request register plus two predicated SEL, the
   global loads are the seed's.  Shared memory per CTA unchanged: attention 98,816 B, UnionPrep
   41,552 B (sum of the struct fields; no field added or resized).
   Time per shape (us; CUDA graph replay after a 512 MiB flush; seed and candidate interleaved in
   one process, rotated order; full / main: median of 40, main = full - prep-only):
                  d0k     d23k    d46k    d69k    d91k    d114k   geomean
     seed full    1057.4  2503.2  2780.8  2654.2  2400.4  3051.8  2287.1
     new full     1058.1  2495.1  2780.7  2654.6  2399.4  3053.0  2286.1  (-0.04 %)
     seed main    1012.4  2454.7  2729.8  2602.8  2351.6  3000.3  2234.8
     new main     1012.7  2445.9  2729.1  2604.3  2350.3  3000.1  2233.5  (-0.06 %)
     main delta   +0.03%  -0.36%  -0.03%  +0.06%  -0.06%  -0.01%
   Prep-only (UnionPrep + OrderPerm; 300 replays each, 10 % trimmed mean, two captures per source
   as an A/A control; last column = mean of the six):
     seed A       44.47   49.70   53.70   50.22   49.03   52.27   49.90
     seed B       44.56   48.68   51.95   50.55   49.19   52.49   49.57
     new A        44.47   49.52   51.81   51.12   49.83   53.46   50.04
     new B        45.11   48.93   51.41   50.77   49.06   52.77   49.68
   new - seed = +0.13 us in the mean (+0.25 %) with the seed's own two captures 0.33 us apart (up
   to 1.75 us on one shape): no measurable change in prep, main or full time.  The absolute level
   is this run's: the seed's main reads 1012 us at d0k and 2455 us at d23k here against 962.5 and
   2420.7 in the B19w table (the other four shapes within 0.2 %); not analysed, both sources were
   measured alike.
   Not measured: a NaN gate on a padding row (the gate division would propagate it); a non-finite
   kv value cannot reach a padding row (nothing is gathered for it).
   Next lever (not folded in): (1) an all-padding group still becomes two 0-tile items (ticket,
   epilogue writing zeros) and a padding row inside a real group still occupies its 8 MMA rows;
   dropping such groups from the order or compacting rows would change the item order /
   permutation; (2) UnionPrep still loads a padding row's 512 index words and its position word
   before discarding them (~2 KB of DRAM traffic per padding row); skipping the loads needs the
   request before the index loads, a dependent load on the prep kernel's critical path -- measure
   first; (3) forcing a padding row's output to +0.0 even for a NaN gate would need a per-row flag
   in the epilogue; (4) the B18i / B19w next levers stand.

Domain notes: selected block IDs are assumed distinct within a row's valid prefix (top-k output)
and < 2^23, positions < 2^25 (request-relative: a request context of < 2^25 tokens = 30,840 pages; B19w:
this no longer follows from the kv buffer size, which is now unrestricted up to 1,973,790 physical
pages = kv rows < 2^31, the Int32 kv row index).  Inside that domain the prep output (order, masks, kv
rows, counts) equals the seed's.  B20p: these assumptions bind rows with token_to_req >= 0 only; a
padding row's index words and position may hold any value.
"""
import math

import torch
import torch.nn as nn

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

HQ, HKV, D, PAGE, RATIO, TOPK = 16, 2, 256, 1088, 4, 512
GROUP = 16                       # query rows per group
UMAX = GROUP * (TOPK + 1)        # 8208 = max union entries per group (selections + tails)
BLOCKS_PER_PAGE = PAGE // RATIO  # 272 (a 4-token block never straddles a page)
INT_MAX = 0x7FFFFFFF
TOKEN_REP = 0x1111111111111111   # bit j of every row nibble
SCALE_LOG2 = math.log2(math.e) / 16.0   # softmax scale 1/sqrt(256) folded into exp2
NEG_LOG2E = -math.log2(math.e)
PREP_THREADS = 512
WIN_BITS = 32768                 # entry values per bitmap window (15-bit offsets)
WIN_WORDS = WIN_BITS // 32       # 1024 bitmap words (64-bit slots: word | rank prefix << 32)
WORDS_PER_THREAD = WIN_WORDS // PREP_THREADS
TAIL_FLAG = -(1 << 31)           # bit 31 of an entry word: some row's open (tail) block
ROW_BIT = [1 << k for k in range(GROUP)] + [TAIL_FLAG]
ATTN_THREADS = 256
BLOCK_N = 64                     # tokens per tile = 16 union blocks
MMA_M = GROUP * (HQ // HKV)      # 128 MMA rows per CTA
O_CHUNK = 64                     # O columns per accumulator chunk (B1: register budget)
N_OCHUNK = D // O_CHUNK          # 4 chunks of the 256-wide O accumulator
NSLOT = 2                        # B3k: K/V ring units per 64-token tile (column slices of the 32 KB buffer)


def _rmem(layout_or_shape, dtype):
    fn = getattr(cute, "make_rmem_tensor", None) or getattr(cute, "make_fragment")
    return fn(layout_or_shape, dtype)


def _rmem_like(t, dtype):
    fn = getattr(cute, "make_rmem_tensor_like", None) or getattr(cute, "make_fragment_like")
    return fn(t, dtype)


def _acc_mn_view(acc):
    """View an mma.sync accumulator ((2,2), M, N) as ((2, M), (2, N)) = (rows, cols) per thread."""
    lay = cute.make_layout(acc.layout.shape)
    mn = cute.make_layout(
        ((lay.shape[0][1], lay.shape[1]), (lay.shape[0][0], lay.shape[2])),
        stride=((lay.stride[0][1], lay.stride[1]), (lay.stride[0][0], lay.stride[2])),
    )
    return cute.make_tensor(acc.iterator, cute.composition(acc.layout, mn))


# B6s: straight-line MMA emitters (plain Python, traced inline; no dynamic control flow inside), the
# B4s helpers.  The skip once-loops in the kernel call only these, so their bodies assign no Python
# values (the ring's issue_unit is called OUTSIDE the once-loops, at static positions).
class _LdA:
    """B15r: per-lane ldmatrix source addresses of one operand stream (LDA / LDAQ != "seed").
      "off": vals = the 4 class offsets in 16-B units (the seed's values, opaque)
    (B16c ports only B15r's selected form "off"; its "reg" / "xor" forms are not carried over)"""

    def __init__(self, form, vals):
        self.form = form
        self.vals = vals


def _ldm_src(sp, offs, kk, cst, lay, dyn=None):
    """B15r: ldmatrix source tensor of swizzle class kk + compile-time constant cst (16-B units)
    [+ dynamic dyn 16-B units] in the stream's _LdA form."""
    assert offs.form == "off"
    o = offs.vals[kk] + cst if dyn is None else offs.vals[kk] + dyn + cst
    return cute.make_tensor(sp[None, o].iterator, lay)


def _load_q(stc_Q, sQ_p, offQ, lay_q, tSrQ_v, n_m, k):
    """Q ldmatrix.x4 of k16 step k (folded per-thread swizzle-class base + constant)."""
    for m in range(n_m):
        if isinstance(offQ, _LdA):
            cute.copy(stc_Q, _ldm_src(sQ_p, offQ, k % 4, m * 128 + (k // 4) * (MMA_M * 8), lay_q),
                      tSrQ_v[None, m, k])
            continue
        cute.copy(stc_Q, cute.make_tensor(
            sQ_p[None, offQ[k % 4] + m * 128 + (k // 4) * (MMA_M * 8)].iterator, lay_q),
            tSrQ_v[None, m, k])


def _load_k(stc_K, sKV_p, offK, lay_k, tSrK_v, k, j):
    """K ldmatrix.x4 of 16-token pair j at k16 step k."""
    if isinstance(offK, _LdA):
        cute.copy(stc_K, _ldm_src(sKV_p, offK, k % 4, j * 128 + (k // 4) * (BLOCK_N * 8), lay_k),
                  tSrK_v[None, j, k])
        return
    cute.copy(stc_K, cute.make_tensor(
        sKV_p[None, offK[k % 4] + j * 128 + (k // 4) * (BLOCK_N * 8)].iterator, lay_k),
        tSrK_v[None, j, k])


def _pair_split(t, mode):
    """View t with its N mode (8 fragments of 8 tokens) split as (2, 4): fragment 2j+i -> (i, j)."""
    tiler = [None, None, None]
    tiler[mode] = 2
    return cute.make_tensor(t.iterator, cute.logical_divide(t.layout, tuple(tiler)))


def _s_pair(tiled_mma, accS_p, tSrQ, tSrK_p, k, j):
    """The 2 m16n8k16 MMAs of pair j (8-token fragments 2j, 2j+1) at k16 step k."""
    acc_j = accS_p[None, None, (None, j)]
    cute.gemm(tiled_mma, acc_j, tSrQ[None, None, k], tSrK_p[None, (None, j), k], acc_j)


def _pv_load(stc_V, sKV_p, offV, lay_v, n_nn, tOrVt_v, c, k):
    """V ldmatrix.x4 (transposed) of chunk c, k16 slice k."""
    for nn in range(n_nn):
        if isinstance(offV, _LdA):
            cute.copy(stc_V, _ldm_src(sKV_p, offV, nn, k * 128 + c * (BLOCK_N * 8), lay_v), tOrVt_v[None, nn, k])
            continue
        cute.copy(stc_V, cute.make_tensor(
            sKV_p[None, offV[nn] + k * 128 + c * (BLOCK_N * 8)].iterator, lay_v),
            tOrVt_v[None, nn, k])


def _pv_step(tiled_mma, stc_V, sKV_p, offV, lay_v, n_nn, tOrVt_v, tOrVt, tOrS, acc_Oc, c, k, load=True):
    """V ldmatrix.x4 (transposed) of chunk c, k16 slice k, then O[c] += P[:, k] V[k, c].
    B10s: load=False when the fragments were loaded earlier (PV_PRE)."""
    if load:
        _pv_load(stc_V, sKV_p, offV, lay_v, n_nn, tOrVt_v, c, k)
    cute.gemm(tiled_mma, acc_Oc, tOrS[None, None, k], tOrVt[None, None, k], acc_Oc)


def _rescale_chunks(acc_O_mn, corr_r, chunks):
    """B14m SMX: the softmax's O rescale (acc_O[c] *= corr per row) for the given chunks: the seed's
    FMULs (same values, same per-element operation), emitted where the caller places them."""
    for c in chunks:
        for r in range(cute.size(acc_O_mn[c], mode=[0])):
            acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * corr_r[r])


class _MmaIssue:
    """B6s: operands of the S / P V emitters (a plain Python record, read-only inside the kernel)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _mi_load_q(mi, k, force=False):
    """Q fragment of k-step k.  B10s: none for the item-resident k-steps (k < Q_RES) unless force."""
    if k < mi.q_res and not force:
        return
    _load_q(mi.stc_Q, mi.sQ_p, mi.offQ, mi.lay_q, mi.tSrQ_v, mi.n_qm, k)


def _mi_load_k(mi, k, js):
    _load_k(mi.stc_K, mi.sKV_p, mi.offK, mi.lay_k, mi.tSrK_v, k, js)


def _mi_load_k_slot(mi, k, slot, joff):
    """K ldmatrix.x4 of the pair at dynamic 16-B-unit offset joff (= pair * 128) at k16 step k into
    the register fragment of pair position `slot` (static)."""
    if isinstance(mi.offK, _LdA):
        cute.copy(mi.stc_K, _ldm_src(mi.sKV_p, mi.offK, k % 4, (k // 4) * (BLOCK_N * 8), mi.lay_k, joff),
                  mi.tSrK_v[None, slot, k])
        return
    cute.copy(mi.stc_K, cute.make_tensor(
        mi.sKV_p[None, mi.offK[k % 4] + joff + (k // 4) * (BLOCK_N * 8)].iterator, mi.lay_k),
        mi.tSrK_v[None, slot, k])


def _mi_s_dense_load(mi, k, skip_q=False):
    """ldmatrix of the seed's k-outer S step k: Q (unless skip_q: loaded earlier), the 4 pairs' K."""
    if not skip_q:
        _mi_load_q(mi, k)
    for js in range(mi.n_pair):
        _mi_load_k(mi, k, js)


def _mi_s_dense_step(mi, acc_S, k, load=True, skip_q=False):
    """The seed's k-outer S step k: Q ldmatrix, the 4 pairs' K ldmatrix, 8 MMAs.  B10s: load=False
    when the step's fragments were loaded earlier (S_PRE)."""
    if load:
        _mi_s_dense_load(mi, k, skip_q)
    cute.gemm(mi.tiled_mma, acc_S, mi.tSrQ[None, None, k], mi.tSrK[None, None, k], acc_S)


def _mi_s_pair_unit(mi, accS_p, u, js, skip_q0=False):
    """Pair js over unit u's k-steps (Q ldmatrix re-issued per pair).  B10s: skip_q0 -> the unit's
    first Q fragment was loaded before the unit (W_PRE 2)."""
    for kq in range(mi.kpu):
        k = u * mi.kpu + kq
        if not (skip_q0 and kq == 0):
            _mi_load_q(mi, k)
        _mi_load_k(mi, k, js)
        _s_pair(mi.tiled_mma, accS_p, mi.tSrQ, mi.tSrK_p, k, js)


def _mi_load_q_unit(mi, u):
    for kq in range(mi.kpu):
        _mi_load_q(mi, u * mi.kpu + kq)


def _mi_s_pair_unit_noq(mi, accS_p, u, js):
    """Pair js over unit u's k-steps (the unit's Q fragments already loaded)."""
    for kq in range(mi.kpu):
        k = u * mi.kpu + kq
        _mi_load_k(mi, k, js)
        _s_pair(mi.tiled_mma, accS_p, mi.tSrQ, mi.tSrK_p, k, js)


def _mi_pv(mi, acc_O, tOrS, u, cqs, k, load=True):
    """O[c] += P[:, k] V[k, c] for the unit's chunks c = u * cpu + cq, cq in cqs."""
    for cq in cqs:
        c = u * mi.cpu + cq
        _pv_step(mi.tiled_mma, mi.stc_V, mi.sKV_p, mi.offV, mi.lay_v, mi.n_nn, mi.tOrVt_v, mi.tOrVt, tOrS,
                 acc_O[c], c, k, load)


def _mi_pv_load(mi, u, cq, k):
    """B10s PV_PRE: V ldmatrix of chunk u * cpu + cq, slice k (its MMAs follow with load=False)."""
    c = u * mi.cpu + cq
    _pv_load(mi.stc_V, mi.sKV_p, mi.offV, mi.lay_v, mi.n_nn, mi.tOrVt_v, c, k)


# ----------------------------------------------------------------------------------------------
# Kernel 1: per-group union of blocks + per-row token membership masks (B2p: bitmap union build)
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def _popc(x, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], "popc.b32 $0, $1;", "=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _shfl_up(x, s: int, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "shfl.sync.up.b32 $0, $1, " + str(s) + ", 0, 0xffffffff;", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _red_or_shared(addr, val, *, loc=None, ip=None):
    # order-independent shared-memory OR (result is the same for any arrival order)
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "red.shared.or.b32 [$0], $1;", "r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _red_min_shared(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "red.shared.min.s32 [$0], $1;", "r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


def _spread16(x):
    """16-bit row set -> 64-bit word with bit 4*r set for every row r in the set."""
    v = cutlass.Int64(x) & cutlass.Int64(0xFFFF)
    v = (v | (v << 24)) & cutlass.Int64(0x000000FF000000FF)
    v = (v | (v << 12)) & cutlass.Int64(0x000F000F000F000F)
    v = (v | (v << 6)) & cutlass.Int64(0x0303030303030303)
    v = (v | (v << 3)) & cutlass.Int64(0x1111111111111111)
    return v


class _UnionPrep:
    """pdl (B10p): every CTA executes griddepcontrol.launch_dependents first, so the PDL-launched
    prep tail can be scheduled as soon as the last UnionPrep CTA is resident (its CTAs then block in
    griddepcontrol.wait until this grid has completed and flushed).  UnionPrep itself is a normal
    launch: it starts after the previous kernel in the stream has completed."""

    def __init__(self, pdl: bool = False):
        self.pdl = pdl

    @cute.jit
    def __call__(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mCtr: cute.Tensor,
                 stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            # window bitmap: 64-bit slot per 32 IDs, low half = bitmap word, high half = rank prefix
            bits: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, WIN_WORDS], 16]
            # per union entry of the window: rows (bits 0-15) | offset in window << 16 | tail flag (bit 31)
            mem: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, UMAX], 16]
            wsum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, PREP_THREADS // 32], 16]
            ctl: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]
            req: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            nsel: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            kbase: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tins: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tmatch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            tbits: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, GROUP], 16]

        num_groups = (mIdx.shape[0] + GROUP - 1) // GROUP
        self.kernel(mIdx, mPos, mBT, mReq, mCount, mURow, mUMask, mCtr, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PREP_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mIdx: cute.Tensor, mPos: cute.Tensor, mBT: cute.Tensor, mReq: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mCtr: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        n = mIdx.shape[0]
        r0 = g * GROUP
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()

        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sBits = st.bits.get_tensor(cute.make_layout(WIN_WORDS))
        sMem = st.mem.get_tensor(cute.make_layout(UMAX))
        sWsum = st.wsum.get_tensor(cute.make_layout(PREP_THREADS // 32))
        sCtl = st.ctl.get_tensor(cute.make_layout(4))
        sReq = st.req.get_tensor(cute.make_layout(GROUP))
        sNsel = st.nsel.get_tensor(cute.make_layout(GROUP))
        sKb = st.kbase.get_tensor(cute.make_layout(GROUP))
        sTins = st.tins.get_tensor(cute.make_layout(GROUP))
        sTm = st.tmatch.get_tensor(cute.make_layout(GROUP))
        sTb = st.tbits.get_tensor(cute.make_layout(GROUP))
        bits_addr = sBits.iterator.toint()
        mem_addr = sMem.iterator.toint()
        ctl_addr = sCtl.iterator.toint()

        # ---- A: selection loads (row k, column tid) issued first; bitmap clear; row metadata --
        braw = []
        for k in cutlass.range_constexpr(GROUP):
            bv = cutlass.Int32(-1)
            if r0 + k < n:
                bv = mIdx[r0 + k, tid]
            braw.append(bv)
        for wj in cutlass.range_constexpr(WORDS_PER_THREAD):
            sBits[tid * WORDS_PER_THREAD + wj] = cutlass.Int64(0)
        if tid == 0:
            sCtl[0] = cutlass.Int32(INT_MAX)
            if g == 0:
                # B4p: reset the attention kernel's work counter (runs before it in stream order)
                mCtr[0] = cutlass.Int32(0)
        if tid < GROUP:
            r = r0 + tid
            vis = cutlass.Int32(0)
            tl = cutlass.Int32(0)
            rq = cutlass.Int32(-1)
            if r < n:
                seq = mPos[r] + 1
                if seq < 0:
                    seq = cutlass.Int64(0)
                vis = cutlass.Int32(seq >> 2)
                tl = cutlass.Int32(seq & 3)
                rq = mReq[r]
                if rq < 0:
                    # B20p: padding row (token_to_req < 0) = a row without tokens, like a row past n:
                    # no visible block and no open tail, whatever its position word holds.  nsel = 0
                    # below then drops every selection column of the row in phase B (its index words
                    # never become entries), tins / tm stay -1 / -2 (no tail entry, no tail bits), so
                    # the row adds nothing to the union, owns no mask bit and no entry carries its
                    # slot: C4 never forms block_table[rq] or a kv row for it.
                    vis = cutlass.Int32(0)
                    tl = cutlass.Int32(0)
            # slot = first row of the group with the same request (rows past n have request -1)
            sl = tid
            for jx in cutlass.range_constexpr(GROUP):
                jj = GROUP - 1 - jx
                rqj = cutlass.Int32(-1)
                if r0 + jj < n:
                    rqj = mReq[r0 + jj]
                if rqj == rq:
                    if jj <= tid:
                        sl = cutlass.Int32(jj)
            nsel = vis
            if nsel > TOPK:
                nsel = cutlass.Int32(TOPK)
            et = (sl << 23) | vis
            tins = cutlass.Int32(-1)       # open block inserted into the union (0-3 tail tokens)
            tm = cutlass.Int32(-2)         # entry value that receives this row's tail bits
            if tl > 0:
                if et != INT_MAX:
                    tins = et
                if (vis >> 23) == 0:
                    tm = et
            sReq[tid] = rq
            sNsel[tid] = nsel
            sKb[tid] = (sl << 27) | tid
            sTins[tid] = tins
            sTm[tid] = tm
            sTb[tid] = cutlass.Int64((cutlass.Int32(1) << tl) - 1) << cutlass.Int64(4 * tid)
        cute.arch.barrier()

        # ---- B: entry value per selection: (slot << 23 | block) = key >> 4 of the sort key ------
        ents = []
        for k in cutlass.range_constexpr(GROUP):
            e = cutlass.Int32(-1)
            if tid < sNsel[k]:
                bb = braw[k]
                if bb >= 0:
                    key = sKb[k] | (bb << 4)
                    if key != INT_MAX:
                        e = key >> 4
            ents.append(e)
        te = cutlass.Int32(-1)
        if tid < GROUP:
            te = sTins[tid]
        ents.append(te)                    # value GROUP: this thread's row tail (threads < 16)

        # ---- C: windows of WIN_BITS entry values, ascending; one window covers 128K contexts ---
        base = cutlass.Int32(0)
        total = cutlass.Int32(0)
        while base != INT_MAX:
            # C1: set one bit per selected value in the window (atomic OR: order-independent);
            # values past the window give the next window's base (atomic min)
            nxt = cutlass.Int32(INT_MAX)
            for wk in cutlass.range_constexpr(GROUP + 1):
                w_e = ents[wk]
                if w_e >= base:
                    w_d = w_e - base
                    if w_d < WIN_BITS:
                        _red_or_shared(bits_addr + ((w_d >> 5) << 3), cutlass.Int32(1) << (w_d & 31))
                    else:
                        if w_e < nxt:
                            nxt = w_e
            for ws in cutlass.range_constexpr(5):
                w_o = cute.arch.shuffle_sync_bfly(nxt, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                if w_o < nxt:
                    nxt = w_o
            if lane == 0:
                if nxt != INT_MAX:
                    _red_min_shared(ctl_addr, nxt)
            cute.arch.barrier()
            nbase = sCtl[0]

            # C2: popcount prefix over the bitmap words -> rank of every union entry
            w_b0 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD])
            w_b1 = cutlass.Int32(sBits[tid * WORDS_PER_THREAD + 1])
            w_c0 = _popc(w_b0)
            w_cnt = w_c0 + _popc(w_b1)
            w_inc = w_cnt
            for ws in cutlass.range_constexpr(5):
                w_v = _shfl_up(w_inc, 1 << ws)
                if lane >= (1 << ws):
                    w_inc = w_inc + w_v
            if lane == 31:
                sWsum[warp] = w_inc
            cute.arch.barrier()
            if tid == 0:
                sCtl[0] = cutlass.Int32(INT_MAX)
            w_off = cutlass.Int32(0)
            wcnt = cutlass.Int32(0)
            for wj in cutlass.range_constexpr(PREP_THREADS // 32):
                w_t = sWsum[wj]
                wcnt = wcnt + w_t
                if wj < warp:
                    w_off = w_off + w_t
            w_pre = w_off + w_inc - w_cnt
            sBits[tid * WORDS_PER_THREAD] = ((cutlass.Int64(w_b0) & cutlass.Int64(0xFFFFFFFF))
                                             | (cutlass.Int64(w_pre) << cutlass.Int64(32)))
            sBits[tid * WORDS_PER_THREAD + 1] = ((cutlass.Int64(w_b1) & cutlass.Int64(0xFFFFFFFF))
                                                 | (cutlass.Int64(w_pre + w_c0) << cutlass.Int64(32)))
            for wi in range((wcnt + PREP_THREADS - 1) // PREP_THREADS):
                w_u = wi * PREP_THREADS + tid
                if w_u < wcnt:
                    sMem[w_u] = cutlass.Int32(0)
            cute.arch.barrier()

            # C3: membership: each selection ORs its row bit (and the entry's window offset, the
            # same value for every contributor) into the entry found by rank
            for wk in cutlass.range_constexpr(GROUP + 1):
                w_e = ents[wk]
                if w_e >= base:
                    w_d = w_e - base
                    if w_d < WIN_BITS:
                        w_wv = sBits[w_d >> 5]
                        w_wb = cutlass.Int32(w_wv)
                        w_below = w_wb & ((cutlass.Int32(-1) << (w_d & 31)) ^ cutlass.Int32(-1))
                        w_rank = cutlass.Int32(w_wv >> cutlass.Int64(32)) + _popc(w_below)
                        _red_or_shared(mem_addr + (w_rank << 2), (w_d << 16) | ROW_BIT[wk])
            cute.arch.barrier()

            # C4: one thread per union entry (coalesced): kv row of token 0 + 64-bit token mask
            for wi in range((wcnt + PREP_THREADS - 1) // PREP_THREADS):
                w_u = wi * PREP_THREADS + tid
                if w_u < wcnt:
                    w_word = sMem[w_u]
                    w_ent = base + ((w_word >> 16) & 0x7FFF)
                    w_m64 = _spread16(w_word & 0xFFFF) * 15
                    if w_word < 0:
                        # open (tail) block of some row: tokens 4*vis .. p (0-3 tokens)
                        for wr in cutlass.range_constexpr(GROUP):
                            if sTm[wr] == w_ent:
                                w_m64 = w_m64 | sTb[wr]
                    w_blk = w_ent & 0x7FFFFF
                    w_rq = sReq[(w_ent >> 23) & (GROUP - 1)]
                    w_page = w_blk // BLOCKS_PER_PAGE
                    w_pc = w_page
                    if w_pc > mBT.shape[1] - 1:
                        w_pc = mBT.shape[1] - 1
                    mURow[g, total + w_u] = mBT[w_rq, w_pc] * PAGE + (w_blk - w_page * BLOCKS_PER_PAGE) * RATIO
                    mUMask[g, total + w_u] = w_m64
            for wj in cutlass.range_constexpr(WORDS_PER_THREAD):
                sBits[tid * WORDS_PER_THREAD + wj] = cutlass.Int64(0)
            total = total + wcnt
            base = nbase
            cute.arch.barrier()

        if tid == 0:
            mCount[g] = total


# ----------------------------------------------------------------------------------------------
# Kernel 1b (B4p): longest-first work list of (group, KV head) items, built on the device
# ----------------------------------------------------------------------------------------------
ORDER_THREADS = 256
ORDER_CHUNK = 1024               # keys staged in shared memory per pass (any number of groups)


class _ItemOrder:
    """Rank every group by the unique key (union count desc, group asc) -- deterministic, no
    atomics -- and write the work list mOrder[0 .. 2G) of items (g << 1 | kvh).
    layout "pair": the two KV heads of the rank-r group are items 2r, 2r + 1 (pure LPT order);
    layout "head": KV head 0 of every group longest-first, then KV head 1 longest-first."""

    def __init__(self, layout: str = "head"):
        assert layout in ("pair", "head")
        self.layout = layout

    @cute.jit
    def __call__(self, mCount: cute.Tensor, mOrder: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, ORDER_CHUNK], 16]

        num_groups = mCount.shape[0]
        self.kernel(mCount, mOrder, SharedStorage).launch(
            grid=[(num_groups + ORDER_THREADS - 1) // ORDER_THREADS, 1, 1], block=[ORDER_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mCount: cute.Tensor, mOrder: cute.Tensor, SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        num_groups = mCount.shape[0]
        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sKey = st.keys.get_tensor(cute.make_layout(ORDER_CHUNK))
        g = b * ORDER_THREADS + tid
        mine = cutlass.Int64(-1)
        if g < num_groups:
            mine = (cutlass.Int64(mCount[g]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - g)
        rank = cutlass.Int32(0)
        for base in range(0, num_groups, ORDER_CHUNK):
            for k in cutlass.range_constexpr(ORDER_CHUNK // ORDER_THREADS):
                j = base + k * ORDER_THREADS + tid
                key = cutlass.Int64(-1)          # padding: never greater than a real key
                if j < num_groups:
                    key = (cutlass.Int64(mCount[j]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - j)
                sKey[k * ORDER_THREADS + tid] = key
            cute.arch.barrier()
            for jj in range(ORDER_CHUNK):
                if sKey[jj] > mine:
                    rank = rank + 1
            cute.arch.barrier()
        if g < num_groups:
            if cutlass.const_expr(self.layout == "pair"):
                mOrder[2 * rank] = g * 2
                mOrder[2 * rank + 1] = g * 2 + 1
            else:
                mOrder[rank] = g * 2
                mOrder[num_groups + rank] = g * 2 + 1


# ----------------------------------------------------------------------------------------------
# Kernel 1c (B8r): membership-aware assignment of a group's 16 query rows to the 8 warps / 4 SMSPs
# ----------------------------------------------------------------------------------------------
PERM_THREADS = 256
MAX_TILES = (UMAX + 15) // 16    # 513 tiles of 16 union entries
N_ROWPAIRS = GROUP * (GROUP - 1) // 2   # 120 unordered row pairs
N_PAIRINGS = 105                 # pairings of 8 warps (units) into 4 SMSPs: 7 * 5 * 3
PERM_RULES = ("full", "greedy", "idpairs", "match")
PERM_RULE = "full"               # B8r default: greedy matching + 2-opt + exhaustive SMSP pairing
PERM_TWO_OPT = 2


# (branch-free helpers: traced inline from the kernels, plain integer arithmetic only)
def _ge(x, c):
    """1 if x >= c else 0 (|x|, |c| < 2^30)."""
    return ((c - 1 - x) >> 31) & 1


def _decode_rowpair(p):
    """Row pair index p in [0, 120) -> (a, b), a < b, in (0,1), (0,2) .. (0,15), (1,2) .. order."""
    a = cutlass.Int32(0)
    for x in range(1, GROUP - 1):
        a = a + _ge(p, 15 * x - (x * (x - 1)) // 2)
    b = a + 1 + p - (15 * a - ((a * (a - 1)) >> 1))
    return a, b


def _kth_bit(rem, k):
    """Index of the k-th (0-based) set bit of the 8-bit set rem (runtime k < popcount(rem))."""
    sel = cutlass.Int32(0)
    cnt = cutlass.Int32(0)
    for bb in range(8):
        bit = (rem >> bb) & 1
        z = cnt ^ k
        eq = ((z - 1) >> 31) & 1          # z == 0 (z >= 0)
        sel = sel + bb * (bit & eq)
        cnt = cnt + bit
    return sel


def _decode_pairing(p):
    """Pairing p in [0, 105) of the 8 units into 4 SMSP pairs (u1[k], u2[k]): the lowest remaining unit
    is paired with the i-th other remaining unit, i = p % 7, (p // 7) % 5, p // 35, 0."""
    rem = cutlass.Int32(0xFF)
    u1 = []
    u2 = []
    for k, ik in enumerate([p % 7, (p // 7) % 5, p // 35, cutlass.Int32(0)]):
        lo = _popc((rem & (0 - rem)) - 1)
        rem = rem ^ (cutlass.Int32(1) << lo)
        hi = _kth_bit(rem, ik)
        rem = rem ^ (cutlass.Int32(1) << hi)
        u1.append(lo)
        u2.append(hi)
    return u1, u2


def _pair_cost(n, dthr, vthr):
    """Executed 16-token pairs (S + P V) of a warp that uses n of a tile's 4 pairs (B6s "two" forms:
    the dense unit when n >= DTHR / VTHR, else the n used pairs)."""
    return n + (4 - n) * _ge(n, dthr) + n + (4 - n) * _ge(n, vthr)


class _RowPerm:
    """B8r (one lever: membership-aware row -> warp assignment).  One CTA per group writes mPerm[g]:
    nibble s (s = 0..15) = the group-local query row computed in MMA rows 8s .. 8s + 7, i.e. warp
    s >> 1 holds rows nibble(2w), nibble(2w + 1) and SMSP k holds warps k and k + 4.  Cost model = the
    B6s skip forms: per tile and warp, n used 16-token pairs (pair j = entries 4j..4j+3) execute
    (n if n < DTHR else 4) S pairs + (n if n < VTHR else 4) P V pairs.
      R1  per tile, per row: the 4-bit set of used pairs (64-bit word, nibble = row; entries past
          the union count are empty, as the attention kernel zero-fills them).
      R2  C[a][b] = sum over tiles of the cost of a warp holding rows a and b (120 pairs).
      R3  rows -> 8 units: greedy minimum-cost matching (smallest (C, pair index) among free rows,
          one warp-wide argmin per round), then `two_opt` passes of partner exchange between two
          units when it lowers C (fixed unit order: deterministic).
      R4  units -> SMSPs: all 105 pairings of the 8 units into 4 SMSPs (unit u1 -> warp k, u2 -> warp
          k + 4); objective sum over tiles of the maximum SMSP cost; argmin with ties to the lowest
          pairing index (block reduction on (objective << 7 | index)).
    rule "full" (R1-R4), "greedy" (R3 without the 2-opt passes, R4), "idpairs" (units = the seed's
    row pairs (2u, 2u + 1), R4 only), "match" (R3 only, unit u -> warp u).  Pure integer work, no
    atomics: deterministic.  The permutation only decides WHICH warp computes a row (the attention
    kernel's per-row arithmetic does not depend on it), so any rule gives the same output bits."""

    def __init__(self, rule: str = "full", two_opt: int = 2, dthr: int = -1, vthr: int = -1):
        assert rule in PERM_RULES
        self.rule = rule
        self.two_opt = two_opt if rule in ("full", "match") else 0
        self.dthr = dthr if dthr > 0 else DTHR
        self.vthr = vthr if vthr > 0 else VTHR

    @cute.jit
    def __call__(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            tr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_TILES], 16]
            tw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16]
            pc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP * GROUP], 16]
            unit: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, PERM_THREADS // 32], 16]

        num_groups = mCount.shape[0]
        self.kernel(mCount, mUMask, mPerm, SharedStorage).launch(
            grid=[num_groups, 1, 1], block=[PERM_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream)

    @cute.kernel
    def kernel(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sTR = st.tr.get_tensor(cute.make_layout(MAX_TILES))
        sTW = st.tw.get_tensor(cute.make_layout(MAX_TILES))
        sPC = st.pc.get_tensor(cute.make_layout(GROUP * GROUP))
        sUnit = st.unit.get_tensor(cute.make_layout(GROUP))
        sRed = st.red.get_tensor(cute.make_layout(PERM_THREADS // 32))
        count = mCount[g]
        ntiles = (count + 15) >> 4

        # ---- R1: per tile, nibble r = row r's used pairs (bit j = pair j) ----------------------
        for ti in range((ntiles + PERM_THREADS - 1) // PERM_THREADS):
            t = ti * PERM_THREADS + tid
            if t < ntiles:
                rw = cutlass.Int64(0)
                for j in cutlass.range_constexpr(4):
                    po = cutlass.Int64(0)
                    for i in cutlass.range_constexpr(4):
                        e = t * 16 + 4 * j + i
                        if e < count:
                            po = po | mUMask[g, e]
                    nz = (po | (po >> cutlass.Int64(1)) | (po >> cutlass.Int64(2)) | (po >> cutlass.Int64(3))) \
                        & cutlass.Int64(TOKEN_REP)
                    rw = rw | (nz << cutlass.Int64(j))
                sTR[t] = rw
        cute.arch.barrier()

        if cutlass.const_expr(self.rule != "idpairs"):
            # ---- R2: pair cost matrix (threads 0 .. 119, one row pair each) ---------------------
            if tid < N_ROWPAIRS:
                ra, rb = _decode_rowpair(tid)
                sha = cutlass.Int64(4 * ra)
                shb = cutlass.Int64(4 * rb)
                acc = cutlass.Int32(0)
                for t in range(ntiles):
                    rw = sTR[t]
                    x = cutlass.Int32(((rw >> sha) | (rw >> shb)) & cutlass.Int64(0xF))
                    acc = acc + _pair_cost(_popc(x), self.dthr, self.vthr)
                sPC[ra * GROUP + rb] = acc
                sPC[rb * GROUP + ra] = acc
            cute.arch.barrier()

            # ---- R3: greedy matching (warp 0, warp-uniform result), then 2-opt -------------------
            if warp == 0:
                cand = []
                for q in cutlass.range_constexpr(4):
                    p = lane + 32 * q
                    ca, cb = _decode_rowpair(p)
                    cand.append((p, ca, cb))
                used = cutlass.Int32(0)
                ua = []
                ub = []
                for m in cutlass.range_constexpr(GROUP // 2):
                    best = cutlass.Int32(INT_MAX)
                    for q in cutlass.range_constexpr(4):
                        p, ca, cb = cand[q]
                        if p < N_ROWPAIRS:
                            if ((used >> ca) & 1) == 0:
                                if ((used >> cb) & 1) == 0:
                                    key = (sPC[ca * GROUP + cb] << 7) | p
                                    if key < best:
                                        best = key
                    for ws in cutlass.range_constexpr(5):
                        o = cute.arch.shuffle_sync_bfly(best, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                        if o < best:
                            best = o
                    pa, pb = _decode_rowpair(best & 127)
                    used = used | (cutlass.Int32(1) << pa) | (cutlass.Int32(1) << pb)
                    ua.append(pa)
                    ub.append(pb)
                for ps in cutlass.range_constexpr(self.two_opt):
                    for x in cutlass.range_constexpr(GROUP // 2):
                        for y in cutlass.range_constexpr(x + 1, GROUP // 2):
                            a = ua[x]
                            b = ub[x]
                            c = ua[y]
                            d = ub[y]
                            cur = sPC[a * GROUP + b] + sPC[c * GROUP + d]
                            o1 = sPC[a * GROUP + c] + sPC[b * GROUP + d]
                            o2 = sPC[a * GROUP + d] + sPC[b * GROUP + c]
                            nbx = b
                            nay = c
                            nby = d
                            if o1 < cur:
                                if o1 <= o2:
                                    nbx = c
                                    nay = b
                                    nby = d
                            if o2 < cur:
                                if o2 < o1:
                                    nbx = d
                                    nay = b
                                    nby = c
                            ub[x] = nbx
                            ua[y] = nay
                            ub[y] = nby
                if lane == 0:
                    for m in cutlass.range_constexpr(GROUP // 2):
                        sUnit[m] = ua[m]
                        sUnit[GROUP // 2 + m] = ub[m]
        else:
            if tid < GROUP:
                sUnit[tid] = ((tid & 7) << 1) + (tid >> 3)    # unit u = rows (2u, 2u + 1)
        cute.arch.barrier()

        if cutlass.const_expr(self.rule == "match"):
            if tid == 0:
                pw = cutlass.Int64(0)
                for u in cutlass.range_constexpr(GROUP // 2):
                    pw = pw | (cutlass.Int64(sUnit[u]) << cutlass.Int64(8 * u)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u]) << cutlass.Int64(8 * u + 4))
                mPerm[g] = pw
        else:
            # ---- R4a: per tile, nibble u = cost of unit u ----------------------------------------
            ush = []
            for u in cutlass.range_constexpr(GROUP // 2):
                ush.append((cutlass.Int64(4 * sUnit[u]), cutlass.Int64(4 * sUnit[GROUP // 2 + u])))
            for ti in range((ntiles + PERM_THREADS - 1) // PERM_THREADS):
                t = ti * PERM_THREADS + tid
                if t < ntiles:
                    rw = sTR[t]
                    wc = cutlass.Int32(0)
                    for u in cutlass.range_constexpr(GROUP // 2):
                        sa, sb = ush[u]
                        x = cutlass.Int32(((rw >> sa) | (rw >> sb)) & cutlass.Int64(0xF))
                        wc = wc | (_pair_cost(_popc(x), self.dthr, self.vthr) << (4 * u))
                    sTW[t] = wc
            cute.arch.barrier()

            # ---- R4b: every pairing of the units into SMSPs (threads 0 .. 104) -------------------
            key = cutlass.Int32(INT_MAX)
            if tid < N_PAIRINGS:
                u1, u2 = _decode_pairing(tid)
                s1 = []
                s2 = []
                for k in cutlass.range_constexpr(4):
                    s1.append(4 * u1[k])
                    s2.append(4 * u2[k])
                obj = cutlass.Int32(0)
                for t in range(ntiles):
                    wc = sTW[t]
                    mx = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(4):
                        v = ((wc >> s1[k]) & 15) + ((wc >> s2[k]) & 15)
                        if v > mx:
                            mx = v
                    obj = obj + mx
                key = (obj << 7) | tid
            for ws in cutlass.range_constexpr(5):
                o = cute.arch.shuffle_sync_bfly(key, offset=16 >> ws, mask=-1, mask_and_clamp=31)
                if o < key:
                    key = o
            if lane == 0:
                sRed[warp] = key
            cute.arch.barrier()
            if tid == 0:
                bk = sRed[0]
                for wj in cutlass.range_constexpr(1, PERM_THREADS // 32):
                    if sRed[wj] < bk:
                        bk = sRed[wj]
                u1, u2 = _decode_pairing(bk & 127)
                pw = cutlass.Int64(0)
                for k in cutlass.range_constexpr(4):
                    # SMSP k: unit u1[k] -> warp k (slots 2k, 2k+1), unit u2[k] -> warp k + 4
                    pw = pw | (cutlass.Int64(sUnit[u1[k]]) << cutlass.Int64(8 * k)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u1[k]]) << cutlass.Int64(8 * k + 4)) \
                        | (cutlass.Int64(sUnit[u2[k]]) << cutlass.Int64(8 * (k + 4))) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + u2[k]]) << cutlass.Int64(8 * (k + 4) + 4))
                mPerm[g] = pw


# ----------------------------------------------------------------------------------------------
# Kernel 1d (B10p): ItemOrder + RowPerm in ONE launch (the prep tail)
# ----------------------------------------------------------------------------------------------
OP_THREADS = 512                 # threads per CTA of the fused kernel
OP_SPLIT = 4                     # threads per row pair (R2) and per SMSP pairing (R4b)
OP_R1_UNROLL = 4                 # coalesced umask loads in flight per thread in R1
OP_MINBLOCKS = 3                 # 3 CTAs / SM (<= 40 registers): every CTA resident in one wave
OP_WORDS = (MAX_TILES + 7) // 8  # 65 row-stream words (8 tiles each) per query row
PREP_MODES = ("seed", "split", "fused")
PREP_MODE = "fused"
PERM_IMPLS = ("v1", "v2")         # v1: thread-split loops; v2: ballot row streams + SWAR / PRMT
PERM_IMPL = "v2"
PDL_MODES = ("off", "chain", "attn", "prep")   # chain: UnionPrep -> OrderPerm -> attention all PDL
                                                # (trigger at CTA start); attn: only OrderPerm ->
                                                # attention (trigger after the CTA's last global
                                                # write); prep: only UnionPrep -> OrderPerm
PREP_PDL = "prep"
PERM_EARLY_OUT = False


def _flat_perm_word():
    """The seed's mPerm word when every pair cost is equal (proof in _OrderPerm): greedy units
    (2u, 2u + 1), no 2-opt swap, pairing 0 (u1 = 0, 2, 4, 6; u2 = 1, 3, 5, 7)."""
    slots = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]
    v = 0
    for s, r in enumerate(slots):
        v |= r << (4 * s)
    return v - (1 << 64) if v >= (1 << 63) else v


PERM_FLAT_WORD = _flat_perm_word()


def _bfly(x, off):
    return cute.arch.shuffle_sync_bfly(x, offset=off, mask=-1, mask_and_clamp=31)


@dsl_user_op
def _ballot(bit, *, loc=None, ip=None):
    """Warp ballot of (bit != 0), all 32 lanes."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(bit).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.u32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _prmt(a, b, sel, *, loc=None, ip=None):
    """Byte permute: result byte k = byte (sel >> 4k) & 7 of {b, a} (a = bytes 0-3)."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(a).ir_value(loc=loc, ip=ip), cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                  cutlass.Int32(sel).ir_value(loc=loc, ip=ip)],
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


def _swar_cost8(x, dthr, vthr):
    """Sum over the 8 nibbles of x (8 tiles, nibble = used-pair set of a warp's two rows) of
    _pair_cost(popc(nibble)) -- exact SWAR: per-nibble popcount n <= 4, ge = n >= thr via
    n + 8 - thr >= 8 (<= 11, no carry), cost = 2n + (4 - n)[n >= dthr] + (4 - n)[n >= vthr] <= 8
    (no carry), then a byte-wise horizontal sum (<= 64).  Arithmetic right shifts only move sign
    copies into bits that the masks drop."""
    n = x - ((x >> 1) & 0x55555555)
    n = (n & 0x33333333) + ((n >> 2) & 0x33333333)
    gd = ((n + (8 - dthr) * 0x11111111) >> 3) & 0x11111111
    gv = ((n + (8 - vthr) * 0x11111111) >> 3) & 0x11111111
    f = 0x44444444 - n
    c = (n << 1) + (f & (gd * 15)) + (f & (gv * 15))
    sb = (c & 0x0F0F0F0F) + ((c >> 4) & 0x0F0F0F0F)
    return ((sb * 0x01010101) >> 24) & 0xFF


class _OrderPerm:
    """B10p (one lever: the prep chain in front of the attention kernel).  Blocks [0, nob) rank the
    groups exactly like _ItemOrder (same keys, same mOrder); blocks [nob, nob + G) compute mPerm[g]
    exactly like _RowPerm "full" (same R1-R4 integer cost model, same greedy + 2-opt order, same
    argmin tie rule) -- only the work distribution differs:
      R1  coalesced: thread tid loads umask entry e = c * 2048 + k * 512 + tid (4 loads in flight);
          the 4 entries of a pair are OR-ed with lane shuffles (xor 1, 2), the 4 pairs of a tile
          with xor 4, 8 (a tile = 16 consecutive lanes); lane 16i writes the tile word.  The seed's
          thread-per-tile loop read 16 x 8 B from one 128 B line per thread (32 lines per warp load).
      R2  4 threads per row pair (tiles t = sub mod 4), partial sums added with shuffles.
      R3  unchanged (warp 0).
      R4  4 threads per SMSP pairing, partial objectives added with shuffles; same argmin keys.
    Integer sums are exact in any order, so every C[a][b], unit and objective equals the seed's.
    impl "v2" (selected): perm_part_v2 -- ballot row streams, SWAR pair costs, PRMT pairing sums
    (same integers; see its docstring).  impl "v1": perm_part, the thread-split loops above.
    with_order=False: only the permutation blocks (ItemOrder stays a separate launch).
    pdl: launched with the PDL attribute; every CTA executes griddepcontrol.wait first (before it
    only the shared-memory carve-up and thread / block indices run: no global load or store), then,
    if trigger_start, griddepcontrol.launch_dependents (the PDL attention grid may launch early).
    trigger_end: launch_dependents after the CTA's last global write (attention-edge-only PDL).
    early_out: if every query row uses >= 3 of the 4 pairs of every tile (popc(nibble) >= 3), every
    warp pair costs the dense 8 in every tile, so all C are equal: greedy takes the lowest pair index
    each round -> units (2u, 2u + 1); 2-opt never swaps (o1 = o2 = cur); every unit costs 8 per tile,
    so every pairing has objective 16 * ntiles and the argmin is pairing 0 -> PERM_FLAT_WORD, the
    seed's word.  The early-out writes it and skips R2-R4 (exact, not a heuristic)."""

    def __init__(self, layout: str = "head", with_order: bool = True, pdl: bool = False,
                 early_out: bool = False, two_opt: int = PERM_TWO_OPT, dthr: int = -1, vthr: int = -1,
                 minblocks: int = OP_MINBLOCKS, impl: str = PERM_IMPL, trigger_end: bool = False,
                 trigger_start: bool = True):
        assert layout in ("pair", "head")
        assert not (pdl and trigger_end)
        self.trigger_end = trigger_end
        self.trigger_start = trigger_start
        assert impl in PERM_IMPLS
        self.impl = impl
        self.layout = layout
        self.with_order = with_order
        self.pdl = pdl
        self.early_out = early_out
        self.two_opt = two_opt
        self.dthr = dthr if dthr > 0 else DTHR
        self.vthr = vthr if vthr > 0 else VTHR
        if impl == "v2":   # SWAR nibble cost: no carries for 1 <= thr <= 8; cost(0) = 0 (padding tiles)
            assert 1 <= self.dthr <= 8 and 1 <= self.vthr <= 8
        self.minblocks = minblocks

    @cute.jit
    def __call__(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, mOrder: cute.Tensor,
                 stream: cuda.CUstream):
        @cute.struct
        class SharedStorage:
            keys: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, ORDER_CHUNK], 16]
            tr: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, MAX_TILES], 16]
            tw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16]
            pc: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP * GROUP], 16]
            unit: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, GROUP], 16]
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, OP_THREADS // 32], 16]
            nf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, OP_THREADS // 32], 16]
            rs: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, OP_WORDS * GROUP], 16]
            twh: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, MAX_TILES], 16]
            pt: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 128], 16]

        num_groups = mCount.shape[0]
        nob = 0
        if cutlass.const_expr(self.with_order):
            nob = (num_groups + OP_THREADS - 1) // OP_THREADS
        self.kernel(mCount, mUMask, mPerm, mOrder, SharedStorage).launch(
            grid=[nob + num_groups, 1, 1], block=[OP_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream, use_pdl=self.pdl,
            min_blocks_per_mp=self.minblocks)

    @cute.kernel
    def kernel(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, mOrder: cute.Tensor,
               SharedStorage: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        num_groups = mCount.shape[0]
        smem = cutlass_utils.SmemAllocator()
        st = smem.allocate(SharedStorage)
        sKey = st.keys.get_tensor(cute.make_layout(ORDER_CHUNK))
        sTR = st.tr.get_tensor(cute.make_layout(MAX_TILES))
        sTW = st.tw.get_tensor(cute.make_layout(MAX_TILES))
        sPC = st.pc.get_tensor(cute.make_layout(GROUP * GROUP))
        sUnit = st.unit.get_tensor(cute.make_layout(GROUP))
        sRed = st.red.get_tensor(cute.make_layout(OP_THREADS // 32))
        sNf = st.nf.get_tensor(cute.make_layout(OP_THREADS // 32))
        sRS = st.rs.get_tensor(cute.make_layout(OP_WORDS * GROUP))
        sTWh = st.twh.get_tensor(cute.make_layout(MAX_TILES))
        sPT = st.pt.get_tensor(cute.make_layout(128))
        if cutlass.const_expr(self.pdl):
            # nothing above reads global memory: smem carve-up and thread indices only
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.trigger_start):
                cute.arch.griddepcontrol_launch_dependents()
        nob = cutlass.Int32(0)
        if cutlass.const_expr(self.with_order):
            nob = (num_groups + OP_THREADS - 1) // OP_THREADS
        if b < nob:
            self.order_part(mCount, mOrder, sKey, b, tid, num_groups)
        else:
            if cutlass.const_expr(self.impl == "v2"):
                self.perm_part_v2(mCount, mUMask, mPerm, sTR, sTW, sTWh, sRS, sPC, sPT, sUnit, sRed, sNf,
                                  b - nob, tid, lane, warp)
            else:
                self.perm_part(mCount, mUMask, mPerm, sTR, sTW, sPC, sUnit, sRed, sNf, b - nob, tid, lane, warp)
        if cutlass.const_expr(self.trigger_end):
            cute.arch.griddepcontrol_launch_dependents()   # after this CTA's last global write

    @cute.jit
    def order_part(self, mCount: cute.Tensor, mOrder: cute.Tensor, sKey: cute.Tensor, b: cutlass.Int32,
                   tid: cutlass.Int32, num_groups: cutlass.Int32):
        """_ItemOrder's ranking (key = count << 32 | INT_MAX - g, rank = #keys greater), the scan
        stopping at the last real key of a chunk instead of the -1 padding (never greater)."""
        g = b * OP_THREADS + tid
        mine = cutlass.Int64(-1)
        if g < num_groups:
            mine = (cutlass.Int64(mCount[g]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - g)
        rank = cutlass.Int32(0)
        for base in range(0, num_groups, ORDER_CHUNK):
            for k in cutlass.range_constexpr(ORDER_CHUNK // OP_THREADS):
                j = base + k * OP_THREADS + tid
                key = cutlass.Int64(-1)
                if j < num_groups:
                    key = (cutlass.Int64(mCount[j]) << cutlass.Int64(32)) | cutlass.Int64(INT_MAX - j)
                sKey[k * OP_THREADS + tid] = key
            cute.arch.barrier()
            lim = num_groups - base
            if lim > ORDER_CHUNK:
                lim = cutlass.Int32(ORDER_CHUNK)
            for jj in range(lim):
                if sKey[jj] > mine:
                    rank = rank + 1
            cute.arch.barrier()
        if g < num_groups:
            if cutlass.const_expr(self.layout == "pair"):
                mOrder[2 * rank] = g * 2
                mOrder[2 * rank + 1] = g * 2 + 1
            else:
                mOrder[rank] = g * 2
                mOrder[num_groups + rank] = g * 2 + 1

    @cute.jit
    def perm_part(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, sTR: cute.Tensor,
                  sTW: cute.Tensor, sPC: cute.Tensor, sUnit: cute.Tensor, sRed: cute.Tensor, sNf: cute.Tensor,
                  g: cutlass.Int32, tid: cutlass.Int32, lane: cutlass.Int32, warp: cutlass.Int32):
        count = mCount[g]
        ntiles = (count + 15) >> 4
        rep = cutlass.Int64(TOKEN_REP)

        # ---- R1 (coalesced): tile word, nibble r = row r's used pairs (bit j = pair j) --------
        nonflat = cutlass.Int32(0)
        chunk = OP_THREADS * OP_R1_UNROLL
        jsh = (tid >> 2) & 3                       # pair index of this lane's entry in its tile
        for c in range((count + chunk - 1) // chunk):
            vals = []
            for k in cutlass.range_constexpr(OP_R1_UNROLL):
                e = c * chunk + k * OP_THREADS + tid
                v = cutlass.Int64(0)
                if e < count:
                    v = mUMask[g, e]
                vals.append(v)
            for k in cutlass.range_constexpr(OP_R1_UNROLL):
                e = c * chunk + k * OP_THREADS + tid
                v = vals[k]
                lo = cutlass.Int32(v)
                hi = cutlass.Int32(v >> cutlass.Int64(32))
                lo = lo | _bfly(lo, 1)
                hi = hi | _bfly(hi, 1)
                lo = lo | _bfly(lo, 2)
                hi = hi | _bfly(hi, 2)
                lo = ((lo | (lo >> 1) | (lo >> 2) | (lo >> 3)) & 0x11111111) << jsh
                hi = ((hi | (hi >> 1) | (hi >> 2) | (hi >> 3)) & 0x11111111) << jsh
                lo = lo | _bfly(lo, 4)
                hi = hi | _bfly(hi, 4)
                lo = lo | _bfly(lo, 8)
                hi = hi | _bfly(hi, 8)
                t = e >> 4
                if (tid & 15) == 0:
                    if t < ntiles:
                        rw = (cutlass.Int64(hi) << cutlass.Int64(32)) | (cutlass.Int64(lo) & cutlass.Int64(0xFFFFFFFF))
                        sTR[t] = rw
                        if cutlass.const_expr(self.early_out):
                            ba = rw & rep
                            bb = (rw >> cutlass.Int64(1)) & rep
                            bc = (rw >> cutlass.Int64(2)) & rep
                            bd = (rw >> cutlass.Int64(3)) & rep
                            ge3 = (ba & bb & (bc | bd)) | (bc & bd & (ba | bb))
                            if ge3 != rep:
                                nonflat = cutlass.Int32(1)
        if cutlass.const_expr(self.early_out):
            for ws in cutlass.range_constexpr(5):
                nonflat = nonflat | _bfly(nonflat, 16 >> ws)
            if lane == 0:
                sNf[warp] = nonflat
        cute.arch.barrier()
        flat = cutlass.Int32(0)
        if cutlass.const_expr(self.early_out):
            flat = cutlass.Int32(1)
            for wj in cutlass.range_constexpr(OP_THREADS // 32):
                if sNf[wj] != 0:
                    flat = cutlass.Int32(0)
        if flat != 0:
            if tid == 0:
                mPerm[g] = cutlass.Int64(PERM_FLAT_WORD)
        else:
            # ---- R2: pair cost matrix, 4 threads per row pair --------------------------------
            p = tid >> 2
            sub = tid & 3
            ra, rb = _decode_rowpair(p)
            sha = cutlass.Int64(4 * ra)
            shb = cutlass.Int64(4 * rb)
            acc = cutlass.Int32(0)
            if p < N_ROWPAIRS:
                for t in range(sub, ntiles, OP_SPLIT):
                    rw = sTR[t]
                    x = cutlass.Int32(((rw >> sha) | (rw >> shb)) & cutlass.Int64(0xF))
                    acc = acc + _pair_cost(_popc(x), self.dthr, self.vthr)
            acc = acc + _bfly(acc, 1)
            acc = acc + _bfly(acc, 2)
            if p < N_ROWPAIRS:
                if sub == 0:
                    sPC[ra * GROUP + rb] = acc
                    sPC[rb * GROUP + ra] = acc
            cute.arch.barrier()

            # ---- R3: the seed's greedy matching + 2-opt (warp 0) -------------------------------
            if warp == 0:
                cand = []
                for q in cutlass.range_constexpr(4):
                    pq = lane + 32 * q
                    ca, cb = _decode_rowpair(pq)
                    cand.append((pq, ca, cb))
                used = cutlass.Int32(0)
                ua = []
                ub = []
                for m in cutlass.range_constexpr(GROUP // 2):
                    best = cutlass.Int32(INT_MAX)
                    for q in cutlass.range_constexpr(4):
                        pq, ca, cb = cand[q]
                        if pq < N_ROWPAIRS:
                            if ((used >> ca) & 1) == 0:
                                if ((used >> cb) & 1) == 0:
                                    key = (sPC[ca * GROUP + cb] << 7) | pq
                                    if key < best:
                                        best = key
                    for ws in cutlass.range_constexpr(5):
                        o = _bfly(best, 16 >> ws)
                        if o < best:
                            best = o
                    pa, pb = _decode_rowpair(best & 127)
                    used = used | (cutlass.Int32(1) << pa) | (cutlass.Int32(1) << pb)
                    ua.append(pa)
                    ub.append(pb)
                for ps in cutlass.range_constexpr(self.two_opt):
                    for x in cutlass.range_constexpr(GROUP // 2):
                        for y in cutlass.range_constexpr(x + 1, GROUP // 2):
                            a = ua[x]
                            bq = ub[x]
                            c = ua[y]
                            d = ub[y]
                            cur = sPC[a * GROUP + bq] + sPC[c * GROUP + d]
                            o1 = sPC[a * GROUP + c] + sPC[bq * GROUP + d]
                            o2 = sPC[a * GROUP + d] + sPC[bq * GROUP + c]
                            nbx = bq
                            nay = c
                            nby = d
                            if o1 < cur:
                                if o1 <= o2:
                                    nbx = c
                                    nay = bq
                                    nby = d
                            if o2 < cur:
                                if o2 < o1:
                                    nbx = d
                                    nay = bq
                                    nby = c
                            ub[x] = nbx
                            ua[y] = nay
                            ub[y] = nby
                if lane == 0:
                    for m in cutlass.range_constexpr(GROUP // 2):
                        sUnit[m] = ua[m]
                        sUnit[GROUP // 2 + m] = ub[m]
            cute.arch.barrier()

            # ---- R4a: per tile, nibble u = cost of unit u ----------------------------------------
            ush = []
            for u in cutlass.range_constexpr(GROUP // 2):
                ush.append((cutlass.Int64(4 * sUnit[u]), cutlass.Int64(4 * sUnit[GROUP // 2 + u])))
            for ti in range((ntiles + OP_THREADS - 1) // OP_THREADS):
                t = ti * OP_THREADS + tid
                if t < ntiles:
                    rw = sTR[t]
                    wc = cutlass.Int32(0)
                    for u in cutlass.range_constexpr(GROUP // 2):
                        sa, sb = ush[u]
                        x = cutlass.Int32(((rw >> sa) | (rw >> sb)) & cutlass.Int64(0xF))
                        wc = wc | (_pair_cost(_popc(x), self.dthr, self.vthr) << (4 * u))
                    sTW[t] = wc
            cute.arch.barrier()

            # ---- R4b: 4 threads per pairing of the units into SMSPs ------------------------------
            pr = tid >> 2
            u1, u2 = _decode_pairing(pr)
            s1 = []
            s2 = []
            for k in cutlass.range_constexpr(4):
                s1.append(4 * u1[k])
                s2.append(4 * u2[k])
            obj = cutlass.Int32(0)
            if pr < N_PAIRINGS:
                for t in range(sub, ntiles, OP_SPLIT):
                    wc = sTW[t]
                    mx = cutlass.Int32(0)
                    for k in cutlass.range_constexpr(4):
                        v = ((wc >> s1[k]) & 15) + ((wc >> s2[k]) & 15)
                        if v > mx:
                            mx = v
                    obj = obj + mx
            obj = obj + _bfly(obj, 1)
            obj = obj + _bfly(obj, 2)
            key = cutlass.Int32(INT_MAX)
            if pr < N_PAIRINGS:
                if sub == 0:
                    key = (obj << 7) | pr
            for ws in cutlass.range_constexpr(5):
                o = _bfly(key, 16 >> ws)
                if o < key:
                    key = o
            if lane == 0:
                sRed[warp] = key
            cute.arch.barrier()
            if tid == 0:
                bk = sRed[0]
                for wj in cutlass.range_constexpr(1, OP_THREADS // 32):
                    if sRed[wj] < bk:
                        bk = sRed[wj]
                v1, v2 = _decode_pairing(bk & 127)
                pw = cutlass.Int64(0)
                for k in cutlass.range_constexpr(4):
                    pw = pw | (cutlass.Int64(sUnit[v1[k]]) << cutlass.Int64(8 * k)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + v1[k]]) << cutlass.Int64(8 * k + 4)) \
                        | (cutlass.Int64(sUnit[v2[k]]) << cutlass.Int64(8 * (k + 4))) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + v2[k]]) << cutlass.Int64(8 * (k + 4) + 4))
                mPerm[g] = pw

    @cute.jit
    def perm_part_v2(self, mCount: cute.Tensor, mUMask: cute.Tensor, mPerm: cute.Tensor, sTR: cute.Tensor,
                     sTW: cute.Tensor, sTWh: cute.Tensor, sRS: cute.Tensor, sPC: cute.Tensor, sPT: cute.Tensor,
                     sUnit: cute.Tensor, sRed: cute.Tensor, sNf: cute.Tensor, g: cutlass.Int32,
                     tid: cutlass.Int32, lane: cutlass.Int32, warp: cutlass.Int32):
        """Same integers as _RowPerm "full", fewer instructions:
          R1  thread = one 16-token pair P (entries 4P .. 4P + 3): OR of its 4 masks -> 16 row bits
              (bit 4r).  A warp holds 32 consecutive pairs = 8 tiles, and pair P sits at lane
              P & 31 = 4 (tile & 7) + j, so ballot(row r's bit) IS row r's 8-tile nibble stream word
              (nibble i = tile 8w + i, bit j = pair j).  The tile word (nibble r = row r) is the
              lane's bits shifted by j, OR-ed over the 4 lanes of the tile (xor 1, 2).
          R2  C[a][b] = sum over row-stream words of _swar_cost8(RS[a] | RS[b]) (4 threads / pair).
          R3  the seed's greedy + 2-opt; candidate keys loaded once, pair decode from a table.
          R4a per tile: unit costs as bytes (units 0-3 / 4-7 in two words).
          R4b per tile and pairing: PRMT gathers the 4 SMSPs' (u1, u2) cost bytes, byte sums
              (<= 16), max of the 4 bytes (4 threads / pairing)."""
        count = mCount[g]
        ntiles = (count + 15) >> 4
        nwords = (ntiles + 7) >> 3
        rep = cutlass.Int64(TOKEN_REP)

        # ---- R1: pair-thread masks -> row streams (ballots) + tile words ---------------------
        nonflat = cutlass.Int32(0)
        chunk = OP_THREADS * 2
        jsh = lane & 3
        for c in range((nwords * 32 + chunk - 1) // chunk):
            vals = []
            for k in cutlass.range_constexpr(2):
                pp = c * chunk + k * OP_THREADS + tid
                for i in cutlass.range_constexpr(4):
                    v = cutlass.Int64(0)
                    if pp * 4 + i < count:
                        v = mUMask[g, pp * 4 + i]
                    vals.append(v)
            for k in cutlass.range_constexpr(2):
                pp = c * chunk + k * OP_THREADS + tid
                po = vals[4 * k] | vals[4 * k + 1] | vals[4 * k + 2] | vals[4 * k + 3]
                lo = cutlass.Int32(po)
                hi = cutlass.Int32(po >> cutlass.Int64(32))
                lo = (lo | (lo >> 1) | (lo >> 2) | (lo >> 3)) & 0x11111111
                hi = (hi | (hi >> 1) | (hi >> 2) | (hi >> 3)) & 0x11111111
                w = pp >> 5
                sel = cutlass.Int32(0)
                for r in cutlass.range_constexpr(GROUP):
                    src = lo
                    if cutlass.const_expr(r >= 8):
                        src = hi
                    bl = _ballot((src >> (4 * (r % 8))) & 1)
                    if lane == r:
                        sel = bl
                if lane < GROUP:
                    if w < nwords:
                        sRS[w * GROUP + lane] = sel
                tlo = lo << jsh
                thi = hi << jsh
                tlo = tlo | _bfly(tlo, 1)
                thi = thi | _bfly(thi, 1)
                tlo = tlo | _bfly(tlo, 2)
                thi = thi | _bfly(thi, 2)
                t = pp >> 2
                if jsh == 0:
                    if t < ntiles:
                        rw = (cutlass.Int64(thi) << cutlass.Int64(32)) | (cutlass.Int64(tlo) & cutlass.Int64(0xFFFFFFFF))
                        sTR[t] = rw
                        if cutlass.const_expr(self.early_out):
                            ba = rw & rep
                            bb = (rw >> cutlass.Int64(1)) & rep
                            bc = (rw >> cutlass.Int64(2)) & rep
                            bd = (rw >> cutlass.Int64(3)) & rep
                            ge3 = (ba & bb & (bc | bd)) | (bc & bd & (ba | bb))
                            if ge3 != rep:
                                nonflat = cutlass.Int32(1)
        if cutlass.const_expr(self.early_out):
            for ws in cutlass.range_constexpr(5):
                nonflat = nonflat | _bfly(nonflat, 16 >> ws)
            if lane == 0:
                sNf[warp] = nonflat
        cute.arch.barrier()
        flat = cutlass.Int32(0)
        if cutlass.const_expr(self.early_out):
            flat = cutlass.Int32(1)
            for wj in cutlass.range_constexpr(OP_THREADS // 32):
                if sNf[wj] != 0:
                    flat = cutlass.Int32(0)
        if flat != 0:
            if tid == 0:
                mPerm[g] = cutlass.Int64(PERM_FLAT_WORD)
        else:
            # ---- R2: SWAR pair costs over 8-tile row-stream words, 4 threads per row pair ------
            p = tid >> 2
            sub = tid & 3
            ra, rb = _decode_rowpair(p)
            acc = cutlass.Int32(0)
            if p < N_ROWPAIRS:
                for w in range(sub, nwords, OP_SPLIT):
                    acc = acc + _swar_cost8(sRS[w * GROUP + ra] | sRS[w * GROUP + rb], self.dthr, self.vthr)
            acc = acc + _bfly(acc, 1)
            acc = acc + _bfly(acc, 2)
            if p < N_ROWPAIRS:
                if sub == 0:
                    sPC[ra * GROUP + rb] = acc
                    sPC[rb * GROUP + ra] = acc
                    sPT[p] = ra | (rb << 4)
            cute.arch.barrier()

            # ---- R3: the seed's greedy matching + 2-opt (warp 0) -------------------------------
            if warp == 0:
                ckey = []
                cmask = []
                for q in cutlass.range_constexpr(4):
                    pq = lane + 32 * q
                    ca, cb = _decode_rowpair(pq)
                    kq = cutlass.Int32(INT_MAX)
                    if pq < N_ROWPAIRS:
                        kq = (sPC[ca * GROUP + cb] << 7) | pq
                    ckey.append(kq)
                    cmask.append((cutlass.Int32(1) << ca) | (cutlass.Int32(1) << cb))
                used = cutlass.Int32(0)
                ua = []
                ub = []
                for m in cutlass.range_constexpr(GROUP // 2):
                    best = cutlass.Int32(INT_MAX)
                    for q in cutlass.range_constexpr(4):
                        if (used & cmask[q]) == 0:
                            if ckey[q] < best:
                                best = ckey[q]
                    for ws in cutlass.range_constexpr(5):
                        o = _bfly(best, 16 >> ws)
                        if o < best:
                            best = o
                    pk = sPT[best & 127]
                    pa = pk & 15
                    pb = pk >> 4
                    used = used | (cutlass.Int32(1) << pa) | (cutlass.Int32(1) << pb)
                    ua.append(pa)
                    ub.append(pb)
                for ps in cutlass.range_constexpr(self.two_opt):
                    for x in cutlass.range_constexpr(GROUP // 2):
                        for y in cutlass.range_constexpr(x + 1, GROUP // 2):
                            a = ua[x]
                            bq = ub[x]
                            c = ua[y]
                            d = ub[y]
                            cur = sPC[a * GROUP + bq] + sPC[c * GROUP + d]
                            o1 = sPC[a * GROUP + c] + sPC[bq * GROUP + d]
                            o2 = sPC[a * GROUP + d] + sPC[bq * GROUP + c]
                            nbx = bq
                            nay = c
                            nby = d
                            if o1 < cur:
                                if o1 <= o2:
                                    nbx = c
                                    nay = bq
                                    nby = d
                            if o2 < cur:
                                if o2 < o1:
                                    nbx = d
                                    nay = bq
                                    nby = c
                            ub[x] = nbx
                            ua[y] = nay
                            ub[y] = nby
                if lane == 0:
                    for m in cutlass.range_constexpr(GROUP // 2):
                        sUnit[m] = ua[m]
                        sUnit[GROUP // 2 + m] = ub[m]
            cute.arch.barrier()

            # ---- R4a: per tile, byte u of (lo | hi) = cost of unit u -----------------------------
            ush = []
            for u in cutlass.range_constexpr(GROUP // 2):
                ush.append((cutlass.Int64(4 * sUnit[u]), cutlass.Int64(4 * sUnit[GROUP // 2 + u])))
            for ti in range((ntiles + OP_THREADS - 1) // OP_THREADS):
                t = ti * OP_THREADS + tid
                if t < ntiles:
                    rw = sTR[t]
                    wl = cutlass.Int32(0)
                    wh = cutlass.Int32(0)
                    for u in cutlass.range_constexpr(GROUP // 2):
                        sa, sb = ush[u]
                        x = cutlass.Int32(((rw >> sa) | (rw >> sb)) & cutlass.Int64(0xF))
                        cu = _pair_cost(_popc(x), self.dthr, self.vthr)
                        if cutlass.const_expr(u < 4):
                            wl = wl | (cu << (8 * u))
                        else:
                            wh = wh | (cu << (8 * (u - 4)))
                    sTW[t] = wl
                    sTWh[t] = wh
            cute.arch.barrier()

            # ---- R4b: 4 threads per pairing; PRMT gathers the SMSP unit-cost bytes ---------------
            pr = tid >> 2
            u1, u2 = _decode_pairing(pr)
            sel1 = u1[0] | (u1[1] << 4) | (u1[2] << 8) | (u1[3] << 12)
            sel2 = u2[0] | (u2[1] << 4) | (u2[2] << 8) | (u2[3] << 12)
            obj = cutlass.Int32(0)
            if pr < N_PAIRINGS:
                for t in range(sub, ntiles, OP_SPLIT):
                    wl = sTW[t]
                    wh = sTWh[t]
                    sm = _prmt(wl, wh, sel1) + _prmt(wl, wh, sel2)
                    m0 = sm & 0xFF
                    m1 = (sm >> 8) & 0xFF
                    m2 = (sm >> 16) & 0xFF
                    m3 = (sm >> 24) & 0xFF
                    if m1 > m0:
                        m0 = m1
                    if m3 > m2:
                        m2 = m3
                    if m2 > m0:
                        m0 = m2
                    obj = obj + m0
            obj = obj + _bfly(obj, 1)
            obj = obj + _bfly(obj, 2)
            key = cutlass.Int32(INT_MAX)
            if pr < N_PAIRINGS:
                if sub == 0:
                    key = (obj << 7) | pr
            for ws in cutlass.range_constexpr(5):
                o = _bfly(key, 16 >> ws)
                if o < key:
                    key = o
            if lane == 0:
                sRed[warp] = key
            cute.arch.barrier()
            if tid == 0:
                bk = sRed[0]
                for wj in cutlass.range_constexpr(1, OP_THREADS // 32):
                    if sRed[wj] < bk:
                        bk = sRed[wj]
                v1, v2 = _decode_pairing(bk & 127)
                pw = cutlass.Int64(0)
                for k in cutlass.range_constexpr(4):
                    pw = pw | (cutlass.Int64(sUnit[v1[k]]) << cutlass.Int64(8 * k)) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + v1[k]]) << cutlass.Int64(8 * k + 4)) \
                        | (cutlass.Int64(sUnit[v2[k]]) << cutlass.Int64(8 * (k + 4))) \
                        | (cutlass.Int64(sUnit[GROUP // 2 + v2[k]]) << cutlass.Int64(8 * (k + 4) + 4))
                mPerm[g] = pw


# ----------------------------------------------------------------------------------------------
# Kernel 2: grouped attention over the union
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def _cp_async_zfill(smem_addr, gmem_addr, src_bytes, size: int, *, loc=None, ip=None):
    # `size`-byte cp.async (4 / 8: .ca, 16: .cg); bytes past src_bytes (0..size) are written as zeros
    cache = "cg" if size == 16 else "ca"
    llvm.inline_asm(
        None, [cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
               cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
               cutlass.Int32(src_bytes).ir_value(loc=loc, ip=ip)],
        f"cp.async.{cache}.shared.global [$0], [$1], {size}, $2;", "r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _atom_add_global(addr, val, *, loc=None, ip=None):
    # relaxed gpu-scope fetch-and-add on a global int32; returns the old value
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.global.add.u32 $0, [$1], $2;", "=r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


# ---- B5m: K/V ring synchronisation by per-slot mbarriers (PTX; CTA-local, phase parity) ------
@dsl_user_op
def _mbar_init(addr, count: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_init_fence(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "fence.mbarrier_init.release.cluster;", "~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_arrive(addr, *, loc=None, ip=None):
    # arrive (default .release.cta): this thread's earlier shared-memory accesses are ordered before it
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b64 mbst;\n\tmbarrier.arrive.shared::cta.b64 mbst, [$0];\n\t}", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _cp_async_mbar_arrive_noinc(addr, *, loc=None, ip=None):
    # arrive-on triggered by the hardware once all of this thread's earlier cp.async have landed
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_wait(addr, parity: int, *, loc=None, ip=None):
    # spin until the phase with the given parity has completed (default .acquire.cta)
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred mbp;\n\tMBW_WAIT:\n\t"
        f"mbarrier.try_wait.parity.shared::cta.b64 mbp, [$0], {parity};\n\t"
        "@mbp bra MBW_DONE;\n\tbra MBW_WAIT;\n\tMBW_DONE:\n\t}", "r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _mbar_wait_r(addr, parity, *, loc=None, ip=None):
    # B18i: _mbar_wait with a run-time parity (0 / 1)
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(parity).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred mbp;\n\tMBR_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 mbp, [$0], $1;\n\t"
        "@mbp bra MBR_DONE;\n\tbra MBR_WAIT;\n\tMBR_DONE:\n\t}", "r,r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _syncwarp(*, loc=None, ip=None):
    # warp barrier with memory ordering among the warp's lanes
    llvm.inline_asm(
        None, [], "bar.warp.sync -1;", "~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


# ---- B12e: epilogue / item-start data movement (no arithmetic) ---------------------------------
# B13c: ported verbatim from B12e (only the helpers EPI "stage" uses)
@dsl_user_op
def _lds_b32(addr, *, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.b32 $0, [$1];", "=r,r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _sts_b32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [cutlass.Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;", "r,r,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _lds_stg_v4(saddr, gaddr, *, loc=None, ip=None):
    # 16 B shared -> registers -> global (lane l: bytes 16 l .. 16 l + 15 of one 512-B head row)
    llvm.inline_asm(
        None, [cutlass.Int32(saddr).ir_value(loc=loc, ip=ip), cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b32 sv0, sv1, sv2, sv3;\n\tld.shared.v4.b32 {sv0, sv1, sv2, sv3}, [$0];\n\t"
        "st.global.v4.b32 [$1], {sv0, sv1, sv2, sv3};\n\t}", "r,l,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _laneid_v(*, loc=None, ip=None):
    """%laneid through a volatile asm: values derived from it stay at their use (not hoisted above the
    item / tile loops by LICM, where they would hold registers across the tile loop)."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [], "mov.u32 $0, %laneid;", "=r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _opq32(x, *, loc=None, ip=None):
    """Opaque copy (volatile mov): keeps loop-invariant arithmetic on x at its use."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _shfl_self(x, *, loc=None, ip=None):
    """B15r: identity shuffle (every lane reads its own value).  Unlike _opq32's mov, ptxas cannot
    rematerialise the result from the lane id, so a value passed through it stays in its register."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .u32 sl;\n\tmov.u32 sl, %laneid;\n\tshfl.sync.idx.b32 $0, $1, sl, 31, -1;\n\t}", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _opq64(x, *, loc=None, ip=None):
    return cutlass.Int64(llvm.inline_asm(
        T.i64(), [cutlass.Int64(x).ir_value(loc=loc, ip=ip)], "mov.b64 $0, $1;", "=l,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


def _words(t):
    """32-bit word view of a bf16 register fragment (word k = elements 2k, 2k + 1)."""
    return cute.make_tensor(cute.recast_ptr(t.iterator, dtype=cutlass.Int32), cute.make_layout(cute.size(t) // 2))


# ---- B18i: per-item boundary helpers ----------------------------------------------------------
@dsl_user_op
def _prefetch_l2_bulk(gaddr, size: int, *, loc=None, ip=None):
    """L2 prefetch of `size` bytes (multiple of 16, 16-B aligned) at a global address: no shared-memory
    write, no cp.async group / mbarrier interaction (a hint; the data is copied later as usual)."""
    llvm.inline_asm(
        None, [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        f"cp.async.bulk.prefetch.L2.global [$0], {size};", "l,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _prefetch_l2_line(gaddr, *, loc=None, ip=None):
    """B18i: per-thread L2 prefetch of the 128-B line at a global address (LSU path, no data return)."""
    llvm.inline_asm(
        None, [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];", "l,~{memory}",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def _shfl_idx(x, src: int, *, loc=None, ip=None):
    """Lane src's 32-bit value broadcast to the warp (all 32 lanes must execute it)."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
        f"shfl.sync.idx.b32 $0, $1, {src}, 31, -1;", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _no_speculate(*, loc=None, ip=None):
    """B18i EDV: an empty side-effecting asm statement.  Placed in a rarely taken branch it stops LLVM
    from speculating the branch body (if -> select), which would execute it unconditionally."""
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT)


def _and_tree(xs):
    """B18i EDV: bitwise AND of a Python list of Int32 values as a balanced tree (trace-time Python)."""
    xs = list(xs)
    while len(xs) > 1:
        ys = [xs[j] & xs[j + 1] for j in range(0, len(xs) - 1, 2)]
        if len(xs) % 2 == 1:
            ys.append(xs[-1])
        xs = ys
    return xs[0]


@dsl_user_op
def _fdiv_q(a, b, *, loc=None, ip=None):
    """B18i EDV 1: straight-line candidate for the IEEE quotient a / b (no branch, so the 32 elements of
    an O chunk interleave): y = rcp.approx(b), q0 = a y, r = a - b q0 (fma), q = q0 + y r (fma).  Only a
    CANDIDATE; _fdiv_ok decides whether it is the correctly rounded quotient."""
    return cutlass.Float32(llvm.inline_asm(
        T.f32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .f32 fy, fq, fr, fnb;\n\trcp.approx.ftz.f32 fy, $2;\n\tneg.f32 fnb, $2;\n\t"
        "mul.rn.f32 fq, $1, fy;\n\tfma.rn.f32 fr, fnb, fq, $1;\n\tfma.rn.f32 $0, fy, fr, fq;\n\t}", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fdiv_ok(a, b, q, *, loc=None, ip=None):
    """B18i EDV 1: 1 iff q is PROVEN to be the IEEE round-to-nearest quotient a / b, else 0.
    Test: |q| >= 2^-100 (q normal and finite or inf; NaN fails) and |fma(-b, q, a)| < RZ(b h), where h =
    2^(E' - 24) with E' the exponent of the float just below |q| (bits(q) - 1), i.e. h = half of the
    gap below |q| (= half an ulp, or a quarter at a power of two), h <= the half gap on either side.
    Proof: R = |a - b q| exact; the fma returns RN(R) (one rounding, no flush); T = RZ(b h) is a float
    with T <= b h.  If R >= T then RN(R) >= T (RN is monotone and T is representable), so the test
    gives R < T <= b h (and T > 0 forces b > 0), i.e. |a / b - q| < h: q is the unique nearest float
    to a / b (strictly inside both half gaps; at FLT_MAX also below the overflow threshold) = the IEEE
    quotient.  |a / b| > 2^-101 then, so no subnormal result or flush case (the epilogue's b = 1 +
    ex2(..) >= 1 or NaN / inf; a subnormal a gives |q| < 2^-126 and fails).  q = +-inf: the remainder
    is inf / NaN and fails; b = inf / NaN: q or T is NaN and fails; q = +-0: fails the first test."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                  cutlass.Float32(q).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .f32 fr, fh, ft, fnb, faq;\n\t.reg .b32 qb, eb;\n\t.reg .pred pq, pk;\n\t"
        "neg.f32 fnb, $2;\n\tfma.rn.f32 fr, fnb, $3, $1;\n\tabs.f32 fr, fr;\n\t"
        "mov.b32 qb, $3;\n\tadd.s32 eb, qb, -1;\n\tand.b32 eb, eb, 0x7f800000;\n\t"
        "sub.s32 eb, eb, 0x0C000000;\n\tmov.b32 fh, eb;\n\tmul.rz.f32 ft, $2, fh;\n\t"
        "abs.f32 faq, $3;\n\tsetp.ge.f32 pq, faq, 0f0D800000;\n\tsetp.lt.and.f32 pk, fr, ft, pq;\n\t"
        "selp.u32 $0, 1, 0, pk;\n\t}", "=r,f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


# ---- B12g: clock profile build (diagnostic only; compiled out unless prof != 0) ----------------
@dsl_user_op
def _clock(*, loc=None, ip=None):
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [], "mov.u32 $0, %clock;", "=r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _clock_after(x, kind="f", *, loc=None, ip=None):
    """B17s profile (PSUB): %clock read predicated on a test of the 32-bit value x (kind "f": fp32,
    "i": int32), so it is issued only once x has been produced (ptxas cannot hoist it above x's
    producer)."""
    if kind == "f":
        xin = cutlass.Float32(x).ir_value(loc=loc, ip=ip)
        cons = "=r,f"
    else:
        xin = cutlass.Int32(x).ir_value(loc=loc, ip=ip)
        cons = "=r,r"
    mv = "mov.b32 xb, $1;"
    return cutlass.Int32(llvm.inline_asm(
        T.i32(), [xin],
        "{\n\t.reg .pred cp;\n\t.reg .b32 xb;\n\t.reg .u32 cc;\n\t" + mv +
        "\n\tsetp.ne.u32 cp, xb, 0x7fffffff;\n\tmov.u32 cc, 0;\n\t@cp mov.u32 cc, %clock;\n\t"
        "mov.u32 $0, cc;\n\t}", cons,
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fmax32(a, b, *, loc=None, ip=None):
    """B17s SMF: max.f32 (FMNMX).  For the finite / -inf scores of the softmax it returns the larger
    operand like the seed's compare-and-select, except possibly the sign of an equal zero, which never
    reaches an output bit (only exp2(+-0) = 1 and exact +-0 subtractions depend on it)."""
    return cutlass.Float32(llvm.inline_asm(
        T.f32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _shfl_self_f(x, *, loc=None, ip=None):
    """B17s SMN: identity shuffle of an fp32 value (opaque to ptxas, see _shfl_self)."""
    return cutlass.Float32(llvm.inline_asm(
        T.f32(), [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .u32 sl;\n\tmov.u32 sl, %laneid;\n\tshfl.sync.idx.b32 $0, $1, sl, 31, -1;\n\t}", "=f,f",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fmax3(a, b, c, *, loc=None, ip=None):
    """B17s SM3: three-input max.f32 (sm_100+ PTX form)."""
    return cutlass.Float32(llvm.inline_asm(
        T.f32(), [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                  cutlass.Float32(c).ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2, $3;", "=f,f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


def _max3_tree(vals):
    """B17s SM3 (trace time): max of vals with three-input max.f32, groups of 3 per level, leftovers
    carried to the next level (17 values: 5 + 2 + 1 = 8 instructions).  max is exact, so any grouping
    gives the seed's value (up to the sign of an equal zero)."""
    vals = list(vals)
    while len(vals) > 1:
        nxt = []
        i = 0
        while i + 3 <= len(vals):
            nxt.append(_fmax3(vals[i], vals[i + 1], vals[i + 2]))
            i += 3
        if len(vals) - i == 2 and not nxt:
            nxt.append(_fmax32(vals[i], vals[i + 1]))
        else:
            nxt.extend(vals[i:])
        vals = nxt
    return vals[0]


@dsl_user_op
def _red_add_u64_lane0(addr, val, lane, *, loc=None, ip=None):
    # lane 0 only: fire-and-forget global add of an unsigned 32-bit delta into a u64 counter
    llvm.inline_asm(
        None, [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Int32(val).ir_value(loc=loc, ip=ip),
               cutlass.Int32(lane).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .u64 rv;\n\t.reg .pred rp;\n\tsetp.eq.u32 rp, $2, 0;\n\tcvt.u64.u32 rv, $1;\n\t"
        "@rp red.relaxed.gpu.global.add.u64 [$0], rv;\n\t}", "l,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT)


# profile phases (per warp, summed over CTAs): cycles of the bracketed regions
PH_ITEM, PH_S, PH_SM, PH_PV, PH_EPI, PH_NEXT = 0, 1, 2, 3, 4, 5
PH_EW_S, PH_RI_S, PH_FW_S, PH_NT, PH_TOT, PH_EW_P, PH_RI_P, PH_FW_P = 6, 7, 8, 9, 10, 11, 12, 13
PH_NAMES = ["item_start", "s", "softmax", "pv", "epilogue", "next_item", "empty_wait_s", "refill_s",
            "full_wait_s", "tiles", "total", "empty_wait_pv", "refill_pv", "full_wait_pv", "hoist", "items",
            "sm_drain", "sm_mask", "sm_max", "sm_expsum", "sm_pack", "spare2", "spare3", "spare4",
            "is_order", "is_perm", "is_q_count", "is_meta_bar", "is_prologue", "fw_tile0",
            "ep_wait", "ep_gate_issue", "ep_gate_wait", "ep_chunks", "ep_store", "nx_chain",
            "nx_issue", "spare6", "spare7", "spare8"]
PH_HO = 14
PH_ITEMS = 15                    # B18i: items per warp (count, every prof build)
# B17s: softmax sub-brackets (PSUB builds only; clock reads gated on each phase's result, see _clock_after)
PH_DR, PH_MK, PH_MX, PH_EX, PH_PK = 16, 17, 18, 19, 20
# B18i: item-start / epilogue sub-brackets (PITEM builds only; clock reads gated on loaded values)
PH_I_ORD, PH_I_PRM, PH_I_Q, PH_I_MB, PH_I_PRO, PH_FW0 = 24, 25, 26, 27, 28, 29
PH_E_W, PH_E_G, PH_E_GW, PH_E_C, PH_E_S, PH_NX = 30, 31, 32, 33, 34, 35
PH_NU = 36
NPH = 40


SCHEDS = ("launch", "dynamic", "static")
FULL_MODES = ("async", "wait")
ISSUE_MODES = ("start", "mid")   # or "i<S><P>": issue before MMA step S of a K unit / step P of a V unit
ISSUE = "i23"                    # B13w: selected with REL_FORM "all" + EREL 1 + PV_PRE 1 (seed B12g: "i44",
                                 # B7c: dense V unit refill between the two O chunks, P V step 4 of 8)
                                 # B14c: ported onto B13c and re-measured (see the module docstring)
# B7c: the skip paths' refill positions are explicit constants instead of being derived from ISSUE, so
# the dense issue point can be re-measured with the skip paths fixed (B6s: pair 2 of 4 / slice 1 of 4).
# PIS = 1 measured -0.3 % vs 2 on every shape in two probes (p5, p6); KIS 0 vs 1 tie, 2 worse
# B9c: re-measured with the B8r row permutation: PIS 1 kept (0 / 2 / 3 slower); KIS 0 -0.24 % vs 1
# (faster on d23k..d114k in two probes, tie on d0k), so KIS = 0 (seed: 1)
PIS = 1
KIS = 0
ZFILL_MODES = ("store", "branch", "select")   # B7c (B6z's lever): zero fill of unused gather rows
#   "store":  the seed's (B5m / B6s) st.shared zero fill; FULL = 256 noinc + 8 elected release arrives
#   "branch": used rows keep the CuTe copy, unused rows one cp.async src-size 0 per 16 B; FULL = 256 noinc
#   "select": one cp.async per 16 B for every row, src-size = used ? 16 : 0; FULL = 256 noinc (B6z)
ZFILL = "select"
# B6s: membership-sparse MMA skipping (warp-uniform, per 16-token pair of the 64-token tile)
#   S_FORM  "dense": control, the seed's (B5m) k-outer S loop, no skipping
#           "pair":  pair-major over the warp's used pairs (the unit's 8 k-steps each, Q ldmatrix
#                    re-issued per pair); the ring refill is issued between pair PIS - 1 and pair PIS
#           "two":   >= DTHR pairs used -> the seed's dense k-outer unit (refill after k-step
#                    ISSUE[1]); otherwise "pair"
#           "pairq": "pair" with the unit's 8 Q fragments loaded once before the pair blocks
#           "kp":    the seed's k-outer order (Q ldmatrix once per k-step, refill after k-step
#                    ISSUE[1] as in the seed); per k-step each pair's K ldmatrix + 2 MMAs skipped
#                    when the pair is unused
#           "twokp": >= DTHR pairs used -> the seed's dense unit; otherwise "kp"
#           "twoq":  >= DTHR pairs used -> the seed's dense unit; otherwise "pairq"
#           "cmp":   >= DTHR pairs used -> the seed's dense unit; otherwise the m used pairs are
#                    compacted into accumulator slots 0..m-1 (K ldmatrix from the used pair's
#                    address) and run k-outer like the seed (2m independent accumulator chains,
#                    refill after k-step ISSUE[1]); once per tile, after both K units, slot i is
#                    moved to its pair position (slot i -> pair j_i >= i, descending targets)
#   ("two" / "twokp" / "twoq" / "cmp" take the dense unit when >= DTHR pairs are used (DTHR = 4:
#    dense only when nothing can be skipped).  The dense unit's extra MMAs give exactly the seed's
#    values: an unused pair is masked to -inf for both of the warp's rows / has P == 0.)
#   PV "two" takes the dense unit when >= VTHR slices are used.
#   PV_FORM "dense": control, the seed's chunk-outer P V loop, no skipping
#           "kc":    slice-outer within the unit: per k16 slice (entries 4k..4k+3 = pair k) the unit's
#                    O-chunk updates are skipped when the slice is unused; refill before slice KIS
#           "two":   >= VTHR slices used -> the seed's dense chunk-outer unit; otherwise "kc"
S_FORMS = ("dense", "pair", "two", "pairq", "kp", "twokp", "twoq", "cmp")
PV_FORMS = ("dense", "kc", "two")
S_FORM = "two"                   # B6s: measured best (see the module docstring)
PV_FORM = "two"
DTHR = 3                         # S: dense unit when >= 3 of the warp's 4 pairs are used
VTHR = 3                         # P V: dense unit when >= 3 of the 4 slices are used
# B10s: shared-memory operand traffic options of the attention kernel (B9c = all 0)
#   S_PRE  1: in the dense S unit, the ldmatrix of k-step ISSUE[1] (Q + 4 K) are issued before the
#             ring refill instead of after it (software-pipelined one k-step ahead across the refill)
#          2: only that k-step's Q ldmatrix before the refill
#   PV_PRE 1: the same for the dense P V unit (V ldmatrix of step ISSUE[2] before the refill)
#   W_PRE  1: the Q ldmatrix of the second S unit's first k-step is issued before its FULL wait
#          2: as 1, and the unit's pair (skip) path reuses that fragment too (1: reloads it per pair)
#   Q_RES  r: Q fragments of k-steps 0 .. r-1 stay in registers for the whole item (loaded once
#             per item after tile 0's first FULL wait; no Q ldmatrix for them in any S path)
# B11c: ported verbatim from B10s onto B10p (the B10s clock-profile build is not ported)
S_PRE = 0
PV_PRE = 1                       # B13w: selected (seed B12g: 0; measured, see the module docstring)
W_PRE = 2                        # B10s: selected (measured, see the module docstring)
Q_RES = 1
# B12g: issue cost of the ring refill on the MMA warps (all compile-time; what is copied where, the
# unit / gather order and the issue points' unit assignment are unchanged by every option)
#   REF_FORM "seed":   B11c, every refill recomputes its rows: mask LDS -> used -> row LDS -> address
#            "rowpar": as seed, but the row word is loaded unconditionally (both LDS independent)
#            "hoist":  the 2 gather rows of a thread are the same for all 4 units of a tile: their
#                      64-bit sources (K part; V adds 512 B) and src-sizes are computed once per tile
#                      into registers, so a refill is EMPTY wait + 4 cp.async + arrive + commit
#   REF_AT   (hoist) where tile t + 1's rows are computed: "u3" right after unit 3's (V1 of tile t)
#            issue, "u4" at unit 4's issue (K0 of tile t + 1) before its EMPTY wait
#   STAG     "": off; "iSP": warps 4-7 refill after dense step S (K unit) / P (V unit) instead of
#            ISSUE (warps k and k + 4 share an SMSP); STAG_PIS / STAG_KIS for the skip paths
#   SPLIT    "": off; "iSP": the m = 1 half (second gather row) of each dense-path refill is issued
#            after step S / P (the EMPTY wait and the m = 0 half stay at ISSUE); skip paths unsplit
#   PROF     0: off; otherwise the global address of a u64 [num_sms, 8, NPH] clock-profile buffer
REF_FORMS = ("seed", "rowpar", "hoist")
REF_FORM = "hoist"                # B12g: selected (measured, see the module docstring)
REF_AT = "u3"
STAG = ""
STAG_PIS = -1
STAG_KIS = -1
SPLIT = ""
#   REF_COMMIT False: no cp.async.commit_group per refill (FULL "async" tracks every copy through the
#            thread's noinc arrive; groups only serve the item-end wait, which then commits once)
REF_COMMIT = False                # B12g: selected with REF_FORM "hoist"
# B13c: B12e's per-item epilogue, ported (only the selected path and its two state-placement switches;
# B12e's vec / GATE_AT / TK_AT / NMETA / GPF / QPF options are not ported)
#   EPI   "seed":  the seed's (B12g / B11c) 2-byte scalar gate loads / output stores
#         "stage": the warp's own 16 sQ rows (dead after its last S-phase ldmatrix) stage the gate
#                  (cp.async 16 B per lane, 512 B contiguous per warp instruction) and the result
#                  (st.shared.b32 in fragment order, then ld.shared.v4 + st.global.v4: one 512-B
#                  head row per warp instruction)
#   ELOC   (EPI stage) 1: the epilogue's lane / smem / pointer bases come from a volatile %laneid read
#          and opaque movs at the use, so their item-invariant products are not hoisted above the item
#          loop (B12e: hoisted, they cost the tile loop its register-resident KV gather base)
#   EROW   (EPI stage) 1: the epilogue takes the warp's query rows from qsh_l (4 * row, live through
#          every tile's masking) instead of keeping rowA / rowB live across the loop
#          2 (B13c): the rows are recomputed after the tile loop from a reload of mPerm[g] (the seed
#          epilogue's load, the item start's nibble expression), so neither rows nor qsh_l are live
#          out of the loop
EPI_MODES = ("seed", "stage")
EPI = "stage"                     # B12e: selected (measured, see the module docstring)
ELOC = 0
EROW = 1
# B14c: B13w's K/V ring release options, ported (only the selected forms and the seed's: B13w's LOOK,
# FSPLIT, REL_FORM "pred" and its per-unit clock profile are not ported)
#   EREL    1: the dense S / P V unit releases its slot (EMPTY arrive) right after its last ldmatrix,
#           before that k-step's MMAs (the skip paths release after the unit, as the seed); 2: S units
#           only; 3: P V units only
#   REL_FORM EMPTY release of a unit: "branch" (seed) bar.warp.sync + `if lane == 0` arrive (count 8);
#           "all" every thread arrives after its own reads (no warp sync, no branch; count 256)
EREL = 1                          # B13w: selected (seed B12g / B13c: 0)
REL_FORMS = ("branch", "all")
REL_FORM = "all"                  # B13w: selected (seed B12g / B13c: "branch")
# B15c: B14m's placement of the softmax's O rescale, ported (acc_O *= corr, per row, all 4 chunks;
# identical FMULs, only their position in the instruction stream changes)
#   SMX 0: seed, in the softmax block (both warps of an SMSP run it in lockstep, tensor pipe idle)
#       1: unit u's two chunks at the start of each P V once-loop body (dense and skip path), so
#          ptxas interleaves them with that unit's ldmatrix / HMMA
#       2: unit u's two chunks right before its FULL wait (outside the once-loops)
#       3: as 1, but chunk cq's FMULs right before chunk cq's first step (dense path)
#   (B15c measured on this base with ISSUE i23 / PV_PRE 1, full call vs the seed: SMX 3 -1.40 %,
#   SMX 3 + S_PRE 2 -0.75 % (ISSUE i22 -1.00 %, i24 +0.95 %), S_PRE 2 alone +0.27 %; see the
#   module docstring)
SMX = 3                           # B15c: selected (seed B14c: 0)
# B15r: ldmatrix source-address form of the K / V streams (LDA) and of the Q stream (LDAQ); every form
# reads the same shared-memory bytes as the seed (see the module docstring, "B15r")
#   "seed" the seed's per-thread 16-B-unit class offsets (lane arithmetic, rematerialised by ptxas)
#   "off"  the seed's 16-B-unit class offsets, each passed once through an identity shfl (opaque)
#   (B16c: only B15r's selected form "off" is ported; B15r's "reg" / "xor" / "offm" are not)
LDA_FORMS = ("seed", "off")
LDA = "off"                       # B15r / B16c: selected (seed B15c: "seed")
LDAQ = "seed"                     # B15r / B16c: the seed's ("off" measured +0.1 % in B16c, not kept)
# B15r: the K/V gather / zero fill destination z_dst (1) and also z_tok (2) through the identity shfl,
# 0 = seed.  B16c: 2 selected (-0.4 % on top of LDA "off"; 1 within 0.1 % of 2), see "B16c"
LDZ = 2
# B17s: instruction forms of the softmax block (mask -> max -> exp2 / sum -> bf16 pack); every form
# computes the seed's values with the seed's arithmetic (same max, same exp2 inputs, same ADD order,
# same bf16 rounding), see the module docstring, "B17s"
#   SMK "seed": per element a 64-bit mask-word load / variable shift / test, then the -inf select
#       "bits": per tile 4 ballots of the 4 token bits of (entry lane & 15, row A | B) give each thread
#               2 words whose bit 16 r + E is the use bit of its value (row r, entry E); per element one
#               constant-bit test + select
#       (an "init" form -- the S accumulator started at -inf for unused values, no select -- measured
#        NOT bitwise equal to the seed (23 of 25 gate cases, max abs diff 4.7) and +0.8 % slower; removed)
#   SMD 1: (bits) skip the -inf selects of a row whose 16 entries x 4 tokens are all used (warp-uniform)
#   SMF 1: row max shuffle steps and m_new as max.f32 instead of compare + select
#   SMP 1: bf16 pack of each row right after its exp2 (instead of one pass over the tile)
#   SMI 1: the two rows interleaved (both row maxima with batched shuffles, then both exp2 / sums)
#   SM3 1: row max as a three-input max.f32 tree over m_prev and the 16 values (m_new = quad max of it),
#          shuffle steps max.f32;  2: the same tree, shuffle steps compare + select (seed form)
#   SMS 1: row sum as the seed's sequential chain p0 + p1 + ... + p15 without the leading 0.0 + p0
#          (exact: p0 >= +0, so 0.0 + p0 == p0)
SMK_FORMS = ("seed", "bits")
SMK = "bits"                      # B17s: selected (seed B16c: "seed")
SMD = 0
SMF = 0
SMP = 0
SMI = 0
SM3 = 0
SMS = 0
#   SMN 1: (bits) the -inf of the select held in a register made opaque once per CTA (identity shfl)
#   SMO 1: (bits) row r's selects issued right before row r's max (instead of all selects first)
SMN = 0
SMO = 0
# B18i: the per-item boundary (epilogue + next-item hand-out + item start; see the module docstring,
# "B18i").  Only code that runs once per item changes; the tile loop and the epilogue arithmetic are B17s's.
#   NXT 0: seed (B17s).  1: thread 0 takes the next ticket (one counter atomic, as the seed) at the start
#          of the epilogue instead of after it; the result stays in a register until the next-item barrier
#       2: + warp 0 loads the next item's order entry, row permutation and union count during its
#          epilogue and stores them in sItem (two halves, by the CTA's item parity); the item start
#          reads them from shared memory instead of 2 dependent global loads
#       3: + warp 0 lanes 0-15 load the next item's tile-0 metadata during the epilogue and store it in
#          metadata slot 0 after the EMPTY phase of the last tile's V unit 0 (every warp's metadata
#          reads of the item precede its release of that unit); the item start's metadata load and its
#          block barrier are gone (the next-item barrier publishes the metadata), and the Q zero fill of
#          rows past n is a cp.async src-size 0 (tracked by the FULL arrive like the gathers)
#   NXI  where warp 0 runs the NXT >= 2 loads: "pre" back to back at the epilogue start; "mid" spread
#          over its epilogue (order load after the gate wait, perm / count after O chunk 0, metadata
#          after chunk 1, stores after chunk 2)
#   NXP  L2 prefetch (cp.async.bulk.prefetch.L2) by warp 0 during the epilogue: bit 0 the next item's
#          16 Q rows (NXT >= 2); bit 1 the next item's tile-0 K/V token rows (NXT >= 3); bit 2 the next
#          item's 16 Q rows by per-thread prefetch.global.L2 (32 lanes x 16 lines, NXT >= 2)
#   GATE "seed": gate copy at the epilogue start; "l2s": + L2 prefetch of the item's gate rows at the
#          item start; "l2t": + L2 prefetch at the start of the item's last tile; "pv1": the gate copy
#          itself issued in the last tile before P V unit 1's FULL wait (the warp's sQ rows are dead
#          after its S phase)
#   NXU  1 (NXT 3): the next item's first loads move into the current epilogue.  Warp 0 publishes the
#          next item (sItem half + tile-0 metadata) by a META mbarrier (32 arrivals, one phase per
#          epilogue); after its own output stores every warp waits META and issues (a) the next item's
#          Q rows of its own staging rows (query rows rA_e / rB_e: dead after the stores, read by no
#          other warp), (b) after EMPTY[0] parity 1, its part of unit 0 of tile 0 (hoisted sources in
#          hsrc / hnb, as the prologue), (c) threads 0-15: tile 1's metadata (slot 1).  The item start
#          then only arrives on FULL[0] (which covers all of those cp.async).  The CTA's first item does
#          the same right after the first-item barrier (rows 2w, 2w + 1).
#        2: as 1, but the unit-0 / metadata part is issued before the output stores (after the last O
#          chunk); the Q part stays after them
#   NXB  1 (NXU >= 1): no next-item block barrier.  Everything it ordered is ordered otherwise: sItem /
#          slot-0 metadata by META (warp 0 writes them after EMPTY[0] parity 1, i.e. after every warp's
#          last release of the item, which follows all its reads of the previous contents), sQ rows by
#          ownership (a warp writes only its own staging rows) + FULL[0], ring slots by EMPTY / FULL
#   EDV  epilogue gate division o / (1 + e): 0 the compiler's IEEE division per element (FCHK + slow-path
#          call in its own branch region: the 128 divisions of a thread run one after another); 1 a
#          straight-line candidate per element (rcp.approx + one remainder correction) whose IEEE
#          correctness is CHECKED per element (exact remainder test, see _fdiv_ok); a chunk with any
#          unproven element recomputes all its 32 quotients with the original division.  The quotients
#          (and so the bf16 results) are the IEEE ones either way: no arithmetic change
NXT = 3
NXI = "mid"
NXP = 0
NXU = 2
NXB = 0
EDV = 1
# B19w KVA: form of the 64-bit gather source of the hoisted per-tile rows (hoist_rows; every form widens
# the row BEFORE the multiply, so all are correct for kv buffers of >= 2^31 elements and equal in value):
#   "wide": kv_src + (Int64(row) * 1024 + Int64(kvh * 512)) * 2   (the brief's literal form)
#   "mad" : (kv_src + Int64(kvh * 1024)) + Int64(row) * 2048       (one 32x32 -> 64 multiply-add per row)
KVA_FORMS = ("wide", "mad")
KVA = "mad"
GATE_FORMS = ("seed", "l2s", "l2t", "pv1")
GATE = "pv1"


class _GroupedAttention:
    """B4p: persistent CTAs (grid = num_sms, 1 CTA = 8 warps per SM) loop over (group, KV head)
    work items; the per-item attention is the seed's (B3k) code unchanged.
      sched "launch" : next item from a device atomic counter, seed launch order
                       (item i -> group i % G, KV head i // G, as blockIdx (x, y) of the seed grid)
      sched "dynamic": next item from the atomic counter, item = mOrder[i] (longest-first list)
      sched "static" : CTA b takes list positions j * num_sms + b (j even) / + num_sms - 1 - b (j odd)
    The counter is reset by _UnionPrep inside the call; atomics only decide WHICH CTA computes an
    item, never its values, so the output is bitwise equal to the seed's and deterministic."""

    def __init__(self, nslot: int = NSLOT, sched: str = "dynamic", num_sms: int = 188,
                 full: str = "async", issue: str = ISSUE, s_form: str = S_FORM, pv_form: str = PV_FORM,
                 pis: int = PIS, kis: int = KIS, dthr: int = DTHR, vthr: int = VTHR, zfill: str = ZFILL,
                 pdl: bool = False, s_pre: int = S_PRE, pv_pre: int = PV_PRE, w_pre: int = W_PRE,
                 q_res: int = Q_RES, ref_form: str = REF_FORM, ref_at: str = REF_AT, stag: str = STAG,
                 stag_pis: int = STAG_PIS, stag_kis: int = STAG_KIS, split: str = SPLIT,
                 ref_commit: bool = REF_COMMIT, epi: str = EPI, eloc: int = ELOC, erow: int = EROW,
                 prof: int = 0, erel: int = EREL, rel_form: str = REL_FORM, smx: int = SMX,
                 lda: str = LDA, ldaq: str = LDAQ, ldz: int = LDZ, smk: str = SMK, smd: int = SMD,
                 smf: int = SMF, smp: int = SMP, smi: int = SMI, sm3: int = SM3, sms: int = SMS,
                 smn: int = SMN, smo: int = SMO, psub: int = 0, nxt: int = NXT, nxi: str = NXI,
                 nxp: int = NXP, gate: str = GATE, pitem: int = 0, nxu: int = NXU, nxb: int = NXB,
                 edv: int = EDV, kva: str = KVA):
        assert nslot in (2, 4)
        assert edv in (0, 1) and (edv == 0 or epi == "stage")
        self.edv = edv
        assert kva in KVA_FORMS
        self.kva = kva
        assert nxu in (0, 1, 2) and nxb in (0, 1) and (nxb == 0 or nxu >= 1)
        self.nxb = nxb
        assert nxu == 0 or (nxt == 3 and epi == "stage" and erow == 1 and eloc == 0 and ref_form == "hoist"
                            and zfill == "select" and nslot == 2)
        self.nxu = nxu
        # B18i: per-item boundary options (see NXT); pitem = item-start / epilogue clock sub-brackets
        assert nxt in (0, 1, 2, 3) and nxi in ("pre", "mid") and 0 <= nxp <= 7 and gate in GATE_FORMS
        assert nxt == 0 or sched == "dynamic"
        assert (nxp & 5) == 0 or nxt >= 2
        assert (nxp & 2) == 0 or nxt >= 3
        assert gate == "seed" or (epi == "stage" and erow == 1)
        assert gate != "pv1" or (pv_form == "two" and nslot == 2 and eloc == 0)
        assert nxt < 3 or (full == "async" and nslot == 2)
        self.nxt = nxt
        self.nxi = nxi
        self.nxp = nxp
        self.gate = gate
        self.pitem = pitem if prof != 0 else 0
        assert smn in (0, 1) and smo in (0, 1)
        assert smk == "bits" or (smn == 0 and smo == 0)
        assert smo == 0 or (smd == 0 and smi == 0)
        self.smn = smn
        self.smo = smo
        assert sm3 in (0, 1, 2) and sms in (0, 1)
        assert smi == 0 or (sm3 == 0 and sms == 0)
        self.sm3 = sm3
        self.sms = sms
        # B17s: softmax block forms (see SMK); psub = clock sub-brackets of the softmax (prof builds)
        assert smk in SMK_FORMS and smd in (0, 1) and smf in (0, 1) and smp in (0, 1) and smi in (0, 1)
        assert smk == "bits" or smd == 0
        self.smk = smk
        self.smd = smd
        self.smf = smf
        self.smp = smp
        self.smi = smi
        self.psub = psub if prof != 0 else 0
        assert smx in (0, 1, 2, 3)
        assert smx in (0, 2) or pv_form == "two", "SMX 1 / 3 place the rescale in the 'two' P V form"
        self.smx = smx
        # B15r: ldmatrix source-address forms (see LDA)
        assert lda in LDA_FORMS and ldaq in LDA_FORMS
        self.lda = lda
        self.ldaq = ldaq
        assert ldz in (0, 1, 2)
        self.ldz = ldz
        assert rel_form in REL_FORMS
        self.rel_form = rel_form
        # B14c (B13w): ring release options (see EREL / REL_FORM)
        assert erel in (0, 1, 2, 3)
        self.erel_s = erel in (1, 2)
        self.erel_p = erel in (1, 3)
        self.erel = erel
        if erel:
            assert s_form == "two" and pv_form == "two" and stag == "" and split == ""
        self.pdl = pdl
        assert ref_commit or full == "async"
        self.ref_commit = ref_commit
        # B13c: B12e's epilogue options (see EPI .. EROW)
        assert epi in EPI_MODES and eloc in (0, 1) and erow in (0, 1, 2)
        self.epi = epi
        self.eloc = eloc
        self.erow = erow
        # B12g options (see REF_FORM .. SPLIT)
        assert ref_form in REF_FORMS and ref_at in ("u3", "u4")
        assert zfill == "select" or ref_form == "seed"
        self.ref_form = ref_form
        self.ref_at = ref_at
        self.prof = prof
        # B10s options (see S_PRE .. Q_RES)
        assert s_pre in (0, 1, 2) and pv_pre in (0, 1) and w_pre in (0, 1, 2) and 0 <= q_res <= 4
        self.s_pre = s_pre
        self.pv_pre = pv_pre
        self.w_pre = w_pre
        self.q_res = q_res
        assert zfill in ZFILL_MODES
        self.zfill = zfill
        assert 1 <= dthr <= 4 and 1 <= vthr <= 4
        self.dthr = dthr
        self.vthr = vthr
        assert sched in SCHEDS
        assert full in FULL_MODES
        assert s_form in S_FORMS and pv_form in PV_FORMS
        self.s_form = s_form
        self.pv_form = pv_form
        # B5m issue point: "start" issues the unit NSLOT - 1 ahead before the FULL wait of the current
        # unit; otherwise after MMA step ip_s - 1 of a K unit (kpu k-steps) / ip_p - 1 of a V unit
        # (cpu O chunks x 4 k-steps, chunk-major), i.e. once the warp has done that much work
        steps = (D // 16) // nslot
        if issue == "start":
            ip_s, ip_p = 0, 0
        elif issue == "mid":
            ip_s, ip_p = steps // 2, steps // 2
        else:
            assert issue[0] == "i" and len(issue) == 3, issue
            ip_s, ip_p = int(issue[1]), int(issue[2])
            assert 0 < ip_s < steps and 0 < ip_p < steps, issue
        self.nslot = nslot
        self.sched = sched
        self.num_sms = num_sms
        self.full = full
        self.issue_at = issue
        self.ip_s = ip_s
        self.ip_p = ip_p
        # B6s: refill position in the skipping forms, in units of the static skip blocks: before pair
        # PIS of a K unit (4 pairs x kpu k-steps) / before slice KIS of a V unit (4 slices x cpu
        # chunks).  Default = the same fraction of the unit's MMA work as the dense ISSUE point
        # (i42: pair 2 of 4 = k-step 4 of 8; slice 1 of 4 = step 2 of 8)
        self.pis = pis if pis >= 0 else (ip_s * 4) // steps
        self.kis = kis if kis >= 0 else (ip_p * 4) // steps
        assert 0 <= self.pis <= 4 and 0 <= self.kis <= 4
        # B12g stagger: issue points of warps 4-7 (= warps 0-3's when off)
        self.stag = stag != "" or stag_pis >= 0 or stag_kis >= 0
        self.ip_s2, self.ip_p2 = ip_s, ip_p
        if stag != "":
            assert stag[0] == "i" and len(stag) == 3, stag
            self.ip_s2, self.ip_p2 = int(stag[1]), int(stag[2])
            assert 0 < self.ip_s2 < steps and 0 < self.ip_p2 < steps, stag
        self.pis2 = stag_pis if stag_pis >= 0 else self.pis
        self.kis2 = stag_kis if stag_kis >= 0 else self.kis
        assert 0 <= self.pis2 <= 4 and 0 <= self.kis2 <= 4
        # B12g split: dense-path step after which the m = 1 half is issued (0 = unsplit)
        self.sp_s, self.sp_p = 0, 0
        if split != "":
            assert split[0] == "i" and len(split) == 3, split
            self.sp_s, self.sp_p = int(split[1]), int(split[2])
            assert ip_s < self.sp_s <= steps and ip_p < self.sp_p <= steps, split
        if self.stag or split != "":
            assert s_form == "two" and pv_form == "two" and s_pre == 0 and pv_pre == 0
            assert not (self.stag and split != ""), "stagger and split are measured separately"
        if s_form != "dense" or pv_form != "dense":
            assert ip_s > 0 and ip_p > 0, "skipping forms are written for issue inside the unit"
        # B5m FULL arrival count: "async" = one cp.async.mbarrier.arrive.noinc per thread (fires when the
        # thread's copies land) + one release arrive per warp (orders the warp's zero-fill st.shared);
        # "wait" = one release arrive per warp after its lanes' own cp.async.wait_group.
        # B7c (B6z's lever): with a cp.async zero fill ("branch" / "select") every write to the slot is a
        # cp.async covered by the thread's noinc arrive, so the per-warp release arrive is gone: 256
        if full == "async":
            self.full_count = ATTN_THREADS + ATTN_THREADS // 32 if zfill == "store" else ATTN_THREADS
        else:
            self.full_count = ATTN_THREADS // 32

    @cute.jit
    def __call__(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
                 mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mOrder: cute.Tensor,
                 mCtr: cute.Tensor, mPerm: cute.Tensor, stream: cuda.CUstream):
        dt = cutlass.BFloat16
        # 128 B swizzled rows (8 x 64 bf16 atom): conflict-free ldmatrix and 16 B cp.async stores
        atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0,
                                         cute.make_layout((8, 64), stride=(64, 1)))
        sQ_layout = cute.tile_to_shape(atom, (MMA_M, D), (0, 1))
        # B3k: the four 64-column atoms (8 KB each) of this buffer are the K/V ring's slots
        sKV_layout = cute.tile_to_shape(atom, (BLOCK_N, D), (0, 1))
        # B18i NXT >= 2: two 8-word halves (ticket, order entry, perm lo / hi, count) by item parity
        n_item_w = 16 if self.nxt >= 2 else 4

        @cute.struct
        class SharedStorage:
            sQ: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sQ_layout)], 1024]
            sKV: cute.struct.Align[cute.struct.MemRange[dt, cute.cosize(sKV_layout)], 1024]
            # B3k: tile metadata double-buffered (slot = tile & 1), 16 entries per slot
            sRow: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 32], 16]
            sMask: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 32], 16]
            # B4p: work item handed to the CTA by the atomic counter (thread 0 -> all threads)
            sItem: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, n_item_w], 16]
            # B5m: ring mbarriers, FULL[s] at 8 * s, EMPTY[s] at 8 * (NSLOT + s) bytes (s < NSLOT <= 4)
            sBar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 8], 16]

        copy_atom = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), dt, num_bits_per_copy=128)
        gmem_tiled_copy = cute.make_tiled_copy_tv(
            copy_atom, cute.make_layout((ATTN_THREADS // 8, 8), stride=(8, 1)), cute.make_layout((1, 8)))
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(dt, cutlass.Float32, (16, 8, 16)),
            (ATTN_THREADS // 32, 1, 1),
            permutation_mnk=(ATTN_THREADS // 32 * 16, 16, 16))
        # B4p: persistent grid, one CTA per SM (fixed: depends only on the device)
        self.kernel(mQ, mKV, mGate, mOut, mCount, mURow, mUMask, mOrder, mCtr, mPerm, sQ_layout, sKV_layout,
                    gmem_tiled_copy, tiled_mma, SharedStorage).launch(
            grid=[self.num_sms, 1, 1], block=[ATTN_THREADS, 1, 1],
            smem=SharedStorage.size_in_bytes(), stream=stream, use_pdl=self.pdl)

    @cute.jit
    def load_unit(self, mKV: cute.Tensor, which: cutlass.Int32, sRow: cute.Tensor, sMask: cute.Tensor,
                  gmem_tiled_copy: cute.TiledCopy, tKsK: cute.Tensor, tKcK: cute.Tensor,
                  k_lo: cutlass.Constexpr, k_n: cutlass.Constexpr, z_dst: cutlass.Int32,
                  z_tok: cutlass.Int32, kv_src: cutlass.Int64, ms: cutlass.Constexpr = None):
        """Gather one ring unit: 64-column atoms k_lo .. k_lo + k_n - 1 of a 64-token K or V tile
        (the seed's load_kv restricted to those atoms) with cp.async.  Tokens no row of the group
        uses (tail padding, entries past the union) are zero-filled.
        B7c (B6z's lever, ported unchanged): the zero fill is a cp.async with src-size 0 (16 zero bytes
        written by the copy engine, tracked by the thread's cp.async.mbarrier.arrive.noinc like the
        real gathers) instead of st.shared.  Its source operand is a fixed in-bounds address that is
        never read: kv row 0 (physical page 0, token 0) at this thread's column of the same K/V part.
          zfill "store":  the seed's CuTe copy for used rows, st.shared zero fill for unused rows.
          zfill "branch": used rows keep the seed's CuTe copy; unused rows cp.async src-size 0.
          zfill "select": one cp.async per 16 B for every row, src-size = used ? 16 : 0 and source
                          row = used ? kv row : 0 (no divergent branch).
        z_dst = this thread's swizzled smem byte address of (token z_tok, 16-B chunk lane & 7) in
        atom 0; token z_tok + 32 m adds 4096 B and atom a adds 8192 B.  kv_src = kv base + this
        thread's 16-B column chunk (lane & 7) * 16 B.
        B12g: ms = the gather rows m to issue (None: all; SPLIT issues the two halves separately);
        REF_FORM "rowpar" loads the row word before the used test (an always in-bounds smem read)."""
        m_list = [0, 1] if ms is None else ms
        assert cute.size(tKsK, mode=[1]) == 2
        for i_m in cutlass.range_constexpr(len(m_list)):
            m = m_list[i_m]
            if cutlass.const_expr(self.zfill == "select"):
                tok = z_tok + 32 * m
            else:
                tok = tKcK[0, m, 0][0]
            ent = tok >> 2
            j = tok & 3
            if cutlass.const_expr(self.ref_form == "rowpar"):
                rw = sRow[ent]
            used = (sMask[ent] >> cutlass.Int64(j)) & TOKEN_REP
            if cutlass.const_expr(self.zfill == "select"):
                row = cutlass.Int32(0)
                nb = cutlass.Int32(0)
                if used != 0:
                    if cutlass.const_expr(self.ref_form == "rowpar"):
                        row = rw + j
                    else:
                        row = sRow[ent] + j
                    nb = cutlass.Int32(16)
                # B19w: the row is widened BEFORE the multiply (row * 1024 overflows Int32 once
                # row >= 2^21, i.e. kv buffers of >= 2^31 elements); same address whenever the seed's fit
                src = kv_src + (cutlass.Int64(row) * (2 * HKV * D) + cutlass.Int64(which * D)) * 2
                for kk in cutlass.range_constexpr(k_n):
                    a = k_lo + kk
                    _cp_async_zfill(z_dst + m * 4096 + a * 8192, src + a * 128, nb, 16)
            else:
                if used != 0:
                    row = sRow[ent] + j
                    # B19w: the seed indexed mKV[row, which, None], whose row * 1024 element offset is
                    # formed in 32 bits; the row's K / V part is now addressed from a 64-bit byte address
                    g_ptr = cute.make_ptr(cutlass.BFloat16,
                                          cutlass.Int64(mKV.iterator.toint())
                                          + (cutlass.Int64(row) * (2 * HKV * D) + cutlass.Int64(which * D)) * 2,
                                          cute.AddressSpace.gmem, assumed_align=16)
                    g_row = cute.tiled_divide(cute.make_tensor(g_ptr, cute.make_layout(D)), (8,))
                    for kk in cutlass.range_constexpr(k_n):
                        ki = tKcK[0, 0, k_lo + kk][1] >> 3
                        cute.copy(gmem_tiled_copy, g_row[None, ki], tKsK[None, m, k_lo + kk])
                else:
                    if cutlass.const_expr(self.zfill == "store"):
                        for kk in cutlass.range_constexpr(k_n):
                            tKsK[None, m, k_lo + kk].fill(0)
                    else:
                        for kk in cutlass.range_constexpr(k_n):
                            a = k_lo + kk
                            _cp_async_zfill(z_dst + m * 4096 + a * 8192,
                                            kv_src + cutlass.Int64(which * D) * 2 + a * 128, 0, 16)

    @cute.jit
    def load_meta(self, mURow: cute.Tensor, mUMask: cute.Tensor, g: cutlass.Int32, tile: cutlass.Int32,
                  count: cutlass.Int32, srow_addr: cutlass.Int32, smask_addr: cutlass.Int32,
                  tidx: cutlass.Int32):
        """cp.async the tile's 16 union entries (kv row of token 0: 4 B, 64-bit mask: 8 B) into
        metadata slot tile & 1, one entry per thread 0-15; entries at or past count are zero-filled,
        as the seed's metadata load wrote them.  Both copies share one 32-bit element offset."""
        if tidx < 16:
            e = tile * 16 + tidx
            nb = cutlass.Int32(0)
            if e < count:
                nb = cutlass.Int32(1)
            off = g * UMAX + e
            sl = (tile & 1) * 16 + tidx
            _cp_async_zfill(srow_addr + sl * 4,
                            cutlass.Int64(mURow.iterator.toint()) + cutlass.Int64(off) * 4, nb * 4, 4)
            _cp_async_zfill(smask_addr + sl * 8,
                            cutlass.Int64(mUMask.iterator.toint()) + cutlass.Int64(off) * 8, nb * 8, 8)

    # ---- B5m ring synchronisation ----------------------------------------------------------
    # Slot s holds K unit s and V unit s of every tile, so each slot is used exactly twice per tile
    # and every item uses each slot an even number of times: the k-th use of a slot (counted over
    # the CTA's whole life) is use (b // NSLOT) of the current tile with parity (b // NSLOT) & 1,
    # independent of the tile and item.  FULL[s] phase k completes when the k-th unit placed in
    # slot s has landed; EMPTY[s] phase k completes when all 8 warps have released it.  Unit b
    # waits FULL parity (b // NSLOT) & 1; issuing unit v waits EMPTY parity 1 - ((v // NSLOT) & 1)
    # (release of the slot's previous unit; the very first use passes at once on the initial phase).
    @cute.jit
    def full_arrive_async(self, addr: cutlass.Int32, lane: cutlass.Int32):
        """FULL arrival of this thread for the unit it just issued ("async" form): the hardware
        arrives once all of the thread's earlier cp.async (this unit, Q, metadata) have landed.
        zfill "store" (seed): the warp's elected release arrive orders the lanes' zero-fill st.shared
        before it (count 256 + 8).  B7c ("branch" / "select", B6z's lever): every write to the slot
        (gathers and zero fill) is a cp.async, so the noinc arrive is the only one (count 256)."""
        _cp_async_mbar_arrive_noinc(addr)
        if cutlass.const_expr(self.zfill == "store"):
            _syncwarp()
            if lane == 0:
                _mbar_arrive(addr)

    # ---- B12g: per-tile hoisted gather sources (REF_FORM "hoist") and the clock profile ----------
    def ptime(self):
        """Profile build: this warp's clock (32-bit); a constant 0 otherwise (dead code)."""
        if self.prof != 0:
            return _clock()
        return cutlass.Int32(0)

    def pacc(self, ph, t0, lane):
        """Profile build: lane 0 adds clock - t0 to counter [block, warp, ph] (fire-and-forget)."""
        if self.prof != 0:
            d = _clock() - t0
            bid, _, _ = cute.arch.block_idx()
            w = cute.arch.warp_idx()
            addr = cutlass.Int64(self.prof) + cutlass.Int64(((bid * 8 + w) * NPH + ph) * 8)
            _red_add_u64_lane0(addr, d, lane)

    def pmark(self, ph, t0, x, kind, lane):
        """B17s PSUB build: clock once x is produced; lane 0 adds it - t0 to counter ph; returns it."""
        if self.psub != 0:
            t1 = _clock_after(x, kind)
            bid, _, _ = cute.arch.block_idx()
            w = cute.arch.warp_idx()
            addr = cutlass.Int64(self.prof) + cutlass.Int64(((bid * 8 + w) * NPH + ph) * 8)
            _red_add_u64_lane0(addr, t1 - t0, lane)
            return t1
        return t0

    def pstamp(self, ph, t0, x, kind, lane):
        """B18i PITEM build: clock once x is produced; lane 0 adds it - t0 to counter ph; returns it."""
        if self.pitem != 0:
            t1 = _clock_after(x, kind)
            bid, _, _ = cute.arch.block_idx()
            w = cute.arch.warp_idx()
            addr = cutlass.Int64(self.prof) + cutlass.Int64(((bid * 8 + w) * NPH + ph) * 8)
            _red_add_u64_lane0(addr, t1 - t0, lane)
            return t1
        return t0

    def pmid(self, ph, t0, lane):
        """B18i PITEM build: plain clock bracket (lane 0 adds clock - t0 to ph); returns the clock."""
        if self.pitem != 0:
            t1 = _clock()
            bid, _, _ = cute.arch.block_idx()
            w = cute.arch.warp_idx()
            addr = cutlass.Int64(self.prof) + cutlass.Int64(((bid * 8 + w) * NPH + ph) * 8)
            _red_add_u64_lane0(addr, t1 - t0, lane)
            return t1
        return t0

    # ---- B18i: the next item's hand-out chain, run by warp 0 inside the current item's epilogue ----
    # st[0] ticket (lane 0 after stage A; every lane of warp 0 after stage B), st[1] order entry,
    # st[2] union count, st[3] this lane's tile-0 entry kv row; m64[0] row permutation, m64[1] this
    # lane's tile-0 entry mask.  Stages B .. E are executed by every lane of warp 0 (warp-uniform).
    @cute.jit
    def nx_ticket(self, st: cute.Tensor, ctr_addr: cutlass.Int64, tidx: cutlass.Int32):
        """Stage A: the counter atomic (one per hand-out, as the seed); the result is consumed later."""
        if tidx == 0:
            st[0] = _atom_add_global(ctr_addr, 1)

    @cute.jit
    def nx_order(self, st: cute.Tensor, mOrder: cute.Tensor, nitems: cutlass.Int32, wq: cutlass.Int32):
        """Stage B: broadcast the ticket in warp 0 and load its order entry."""
        if wq == 0:
            tk = _shfl_idx(st[0], 0)
            st[0] = tk
            if tk < nitems:
                st[1] = mOrder[tk]

    @cute.jit
    def nx_perm(self, st: cute.Tensor, m64: cute.Tensor, mPerm: cute.Tensor, mCount: cute.Tensor,
                mQ: cute.Tensor, nitems: cutlass.Int32, n: cutlass.Int32, wq: cutlass.Int32,
                lane: cutlass.Int32):
        """Stage C: row permutation and union count of the next item's group (+ NXP bit 0: its Q rows
        to L2, lanes 16-31 one 4 KB row each = the 8 heads of the item's KV head)."""
        if wq == 0:
            if st[0] < nitems:
                g = st[1] >> 1
                m64[0] = mPerm[g]
                st[2] = mCount[g]
                if cutlass.const_expr((self.nxp & 1) != 0):
                    r = g * GROUP + lane - 16
                    if lane >= 16:
                        if r < n:
                            q0 = cutlass.Int64(mQ.iterator.toint())
                            _prefetch_l2_bulk(q0 + cutlass.Int64((r * HQ + (st[1] & 1) * 8) * D) * 2, 4096)
                if cutlass.const_expr((self.nxp & 4) != 0):
                    q0l = cutlass.Int64(mQ.iterator.toint()) + cutlass.Int64(lane * 128)
                    for i in cutlass.range_constexpr(GROUP):
                        r = g * GROUP + i
                        if r < n:
                            _prefetch_l2_line(q0l + cutlass.Int64((r * HQ + (st[1] & 1) * 8) * D) * 2)

    @cute.jit
    def nx_meta(self, st: cute.Tensor, m64: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor,
                nitems: cutlass.Int32, wq: cutlass.Int32, lane: cutlass.Int32):
        """Stage D (NXT >= 3): lanes 0-15 load tile-0 entry `lane` of the next item (0 past count)."""
        if wq == 0:
            if st[0] < nitems:
                rb = cutlass.Int32(0)
                mk = cutlass.Int64(0)
                if lane < st[2]:
                    if lane < 16:
                        g = st[1] >> 1
                        rb = mURow[g, lane]
                        mk = mUMask[g, lane]
                st[3] = rb
                m64[1] = mk

    @cute.jit
    def nx_store(self, st: cute.Tensor, m64: cute.Tensor, sItem: cute.Tensor, sRow2: cute.Tensor,
                 sMask2: cute.Tensor, mKV: cute.Tensor, half8: cutlass.Int32, nitems: cutlass.Int32,
                 bar_addr: cutlass.Int32, wq: cutlass.Int32, lane: cutlass.Int32, first: cutlass.Constexpr):
        """Stage E: publish the next item (sItem half) and (NXT >= 3) its tile-0 metadata in slot 0,
        after the EMPTY phase of the last tile's V unit 0 (parity 1, see B18i); NXP bit 1: the used
        token rows of tile 0 (K and V of the item's KV head, 1 KB each) to L2."""
        if wq == 0:
            tk = st[0]
            if cutlass.const_expr(self.nxt >= 3):
                if cutlass.const_expr(not first):
                    _mbar_wait(bar_addr + 8 * self.nslot, 1)
                if tk < nitems:
                    if lane < 16:
                        sRow2[lane, 0] = st[3]
                        sMask2[lane, 0] = m64[1]
                        if cutlass.const_expr((self.nxp & 2) != 0):
                            kv0 = cutlass.Int64(mKV.iterator.toint())
                            rb = st[3]
                            mk = m64[1]
                            kvo = (st[1] & 1) * (2 * D)
                            for j in cutlass.range_constexpr(RATIO):
                                if ((mk >> cutlass.Int64(j)) & TOKEN_REP) != 0:
                                    # B19w: row widened before the multiply (64-bit element offset)
                                    _prefetch_l2_bulk(kv0 + (cutlass.Int64(rb + j) * (2 * HKV * D)
                                                             + cutlass.Int64(kvo)) * 2, 1024)
            if lane == 0:
                sItem[half8] = tk
                sItem[half8 + 1] = st[1]
                pw = m64[0]
                sItem[half8 + 2] = cutlass.Int32(pw & cutlass.Int64(0xFFFFFFFF))
                sItem[half8 + 3] = cutlass.Int32(pw >> cutlass.Int64(32))
                sItem[half8 + 4] = st[2]
            if cutlass.const_expr(self.nxu != 0 and not first):
                _syncwarp()
                _mbar_arrive(bar_addr + 8 * (2 * self.nslot))    # B18i NXU: META (32 arrivals of warp 0)

    @cute.jit
    def nx_issue(self, mQ: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, sItem: cute.Tensor,
                 sRow2: cute.Tensor, sMask2: cute.Tensor, half8: cutlass.Int32, nitems: cutlass.Int32,
                 n: cutlass.Int32, sq_b: cutlass.Int32, rowA: cutlass.Int32, rowB: cutlass.Int32,
                 lane: cutlass.Int32, tidx: cutlass.Int32, bar_addr: cutlass.Int32, z_tok: cutlass.Int32,
                 z_dst: cutlass.Int32, kv_src: cutlass.Int64, hsrc: cute.Tensor, hnb: cute.Tensor,
                 srow_addr: cutlass.Int32, smask_addr: cutlass.Int32, part: cutlass.Constexpr = 0):
        """(part 0: all; 1: unit 0 + metadata only; 2: Q only)
        B18i NXU: the published next item's first loads, by every thread: the Q of the warp's sQ rows
        rowA / rowB (8 heads each; rows >= n zero-filled), then (count > 0) after EMPTY[0] parity 1 its
        part of unit 0 of tile 0 from the hoisted sources (the prologue's EMPTY wait / hoist / copies),
        and (count > 16) tile 1's metadata (threads 0-15).  All covered by the item start's FULL[0]
        arrive; no other wait on them."""
        tk = sItem[half8]
        if tk < nitems:
            w_it = sItem[half8 + 1]
            g = w_it >> 1
            kvh = w_it & 1
            count = sItem[half8 + 4]
            if cutlass.const_expr(part != 1):
                self.gate_stage(mQ, sq_b, g * GROUP, n, kvh, rowA, rowB, lane)
            if cutlass.const_expr(part != 2):
                if count > 0:
                    _mbar_wait(bar_addr + 8 * self.nslot, 1)
                    self.hoist_rows(sRow2[None, 0], sMask2[None, 0], kvh, z_tok, kv_src, hsrc, hnb)
                    self.load_unit_h(0, hsrc, hnb, 0, (D // 64) // self.nslot, z_dst, [0, 1])
                    if count > 16:
                        self.load_meta(mURow, mUMask, g, cutlass.Int32(1), count, srow_addr, smask_addr, tidx)
                    cute.arch.cp_async_commit_group()

    @cute.jit
    def gate_l2(self, mGate: cute.Tensor, r0: cutlass.Int32, n: cutlass.Int32, kvh: cutlass.Int32,
                rowA: cutlass.Int32, rowB: cutlass.Int32, lane: cutlass.Int32):
        """B18i GATE l2s / l2t: lanes 0 / 1 prefetch the warp's gate rows (4 KB = 8 heads each) to L2."""
        if lane < 2:
            q = rowA
            if lane == 1:
                q = rowB
            r = r0 + q
            if r < n:
                g0 = cutlass.Int64(mGate.iterator.toint())
                _prefetch_l2_bulk(g0 + cutlass.Int64((r * HQ + kvh * 8) * D) * 2, 4096)

    def pcount(self, ph, val, lane):
        if self.prof != 0:
            bid, _, _ = cute.arch.block_idx()
            w = cute.arch.warp_idx()
            addr = cutlass.Int64(self.prof) + cutlass.Int64(((bid * 8 + w) * NPH + ph) * 8)
            _red_add_u64_lane0(addr, cutlass.Int32(val), lane)

    @cute.jit
    def hoist_rows(self, sRow: cute.Tensor, sMask: cute.Tensor, kvh: cutlass.Int32, z_tok: cutlass.Int32,
                   kv_src: cutlass.Int64, hsrc: cute.Tensor, hnb: cute.Tensor):
        """B12g REF_FORM "hoist": this thread's 2 gather rows of a tile (tokens z_tok + 32 m, the same
        for all 4 units of the tile) -> the seed's 64-bit source of the K part (which = 2 kvh; the V
        part adds D * 2 B, atom a adds 128 a B) and the src-size (used ? 16 : 0), in registers.
        Identical values to load_unit's per-unit computation (ent = (z_tok >> 2) + 8 m, j = z_tok & 3)."""
        j = z_tok & 3
        for m in cutlass.range_constexpr(2):
            ent = (z_tok >> 2) + 8 * m
            used = (sMask[ent] >> cutlass.Int64(j)) & TOKEN_REP
            row = cutlass.Int32(0)
            nb = cutlass.Int32(0)
            if used != 0:
                row = sRow[ent] + j
                nb = cutlass.Int32(16)
            # B19w: the row is widened BEFORE the multiply (the seed's Int64(row * 1024 + ...) wrapped in
            # 32 bits for row >= 2^21); same byte address whenever the seed's fit (KVA: two equal forms)
            if cutlass.const_expr(self.kva == "mad"):
                hsrc[m] = (kv_src + cutlass.Int64(kvh * (2 * D * 2))) + cutlass.Int64(row) * (2 * HKV * D * 2)
            else:
                hsrc[m] = kv_src + (cutlass.Int64(row) * (2 * HKV * D) + cutlass.Int64(kvh * (2 * D))) * 2
            hnb[m] = nb

    @cute.jit
    def load_unit_h(self, vk: cutlass.Constexpr, hsrc: cute.Tensor, hnb: cute.Tensor, k_lo: cutlass.Constexpr,
                    k_n: cutlass.Constexpr, z_dst: cutlass.Int32, ms: cutlass.Constexpr):
        """B12g: load_unit ("select") from the hoisted sources: cp.async issue only (vk = 0 K, 1 V).
        The src-size is re-selected from constants (16 / 0) at the copy: with a plain register operand
        ptxas emits the general zero-fill form (5 extra ALU ops per row, measured in SASS); with the
        select it emits the ignore-src predicate form like the seed (1 ISETP per row)."""
        for i_m in cutlass.range_constexpr(len(ms)):
            m = ms[i_m]
            nb = cutlass.Int32(0)
            if hnb[m] != 0:
                nb = cutlass.Int32(16)
            for kk in cutlass.range_constexpr(k_n):
                a = k_lo + kk
                _cp_async_zfill(z_dst + m * 4096 + a * 8192, hsrc[m] + (vk * D * 2 + a * 128), nb, 16)

    @cute.jit
    def issue_unit(self, v: cutlass.Constexpr, t: cutlass.Int32, ntiles: cutlass.Int32, count: cutlass.Int32,
                   g: cutlass.Int32, kvh: cutlass.Int32, mKV: cute.Tensor, mURow: cute.Tensor,
                   mUMask: cute.Tensor, sRow_t: cute.Tensor, sMask_t: cute.Tensor, sRow_n: cute.Tensor,
                   sMask_n: cute.Tensor, srow_addr: cutlass.Int32, smask_addr: cutlass.Int32,
                   tidx: cutlass.Int32, lane: cutlass.Int32, bar_addr: cutlass.Int32,
                   gmem_tiled_copy: cute.TiledCopy, tKsK: cute.Tensor, tKcK: cute.Tensor,
                   z_dst: cutlass.Int32, z_tok: cutlass.Int32, kv_src: cutlass.Int64,
                   hsrc: cute.Tensor, hnb: cute.Tensor, part: cutlass.Constexpr = 0):
        """Issue ring unit v of tile t (v >= 2*NSLOT: unit v - 2*NSLOT of tile t + 1) into slot
        v % NSLOT, after every warp has released that slot's previous unit (EMPTY).  Same gather
        (and unit / gather order) as B3k's advance step, which issued it after a block barrier.
        B12g: part 0 = the whole refill; SPLIT: part 1 = EMPTY wait + gather row m = 0, part 2 =
        row m = 1 + (unit 4) metadata + FULL arrive + commit.  REF_FORM "hoist": the copies use the
        tile's hoisted sources; tile t + 1's are computed after unit 3's issue (REF_AT "u3") or at
        unit 4 before its EMPTY wait ("u4")."""
        ns = self.nslot
        apu = (D // 64) // ns
        hoist = self.ref_form == "hoist"
        ms = [0, 1] if part == 0 else ([0] if part == 1 else [1])
        ph_ew = PH_EW_S if v < 2 * ns - 1 else PH_EW_P
        ph_ri = PH_RI_S if v < 2 * ns - 1 else PH_RI_P
        if cutlass.const_expr(v < 2 * ns):
            s = v % ns
            tp0 = self.ptime()
            if cutlass.const_expr(part != 2):
                _mbar_wait(bar_addr + 8 * (ns + s), 1 - ((v // ns) & 1))
                self.pacc(ph_ew, tp0, lane)
            tp1 = self.ptime()
            if cutlass.const_expr(hoist):
                self.load_unit_h(v // ns, hsrc, hnb, s * apu, apu, z_dst, ms)
            else:
                self.load_unit(mKV, kvh * 2 + v // ns, sRow_t, sMask_t, gmem_tiled_copy, tKsK, tKcK,
                               s * apu, apu, z_dst, z_tok, kv_src, ms)
            if cutlass.const_expr(self.full == "async" and part != 1):
                self.full_arrive_async(bar_addr + 8 * s, lane)
            self.pacc(ph_ri, tp1, lane)
            if cutlass.const_expr(hoist and self.ref_at == "u3" and v == 2 * ns - 1 and part != 1):
                # tile t + 1's metadata slot is visible since tile t's K unit 0 FULL wait and is next
                # overwritten (tile t + 3's metadata) after the EMPTY phase of tile t + 1's V unit 0;
                # at the item's last tile it holds stale entries whose sources are never used
                tp2 = self.ptime()
                self.hoist_rows(sRow_n, sMask_n, kvh, z_tok, kv_src, hsrc, hnb)
                self.pacc(PH_HO, tp2, lane)
        else:
            v2 = v - 2 * ns
            s = v2 % ns
            if t + 1 < ntiles:
                if cutlass.const_expr(hoist and self.ref_at == "u4" and v2 == 0 and part != 2):
                    tp2 = self.ptime()
                    self.hoist_rows(sRow_n, sMask_n, kvh, z_tok, kv_src, hsrc, hnb)
                    self.pacc(PH_HO, tp2, lane)
                tp0 = self.ptime()
                if cutlass.const_expr(part != 2):
                    _mbar_wait(bar_addr + 8 * (ns + s), 1 - ((v2 // ns) & 1))
                    self.pacc(ph_ew, tp0, lane)
                tp1 = self.ptime()
                if cutlass.const_expr(hoist):
                    self.load_unit_h(v2 // ns, hsrc, hnb, s * apu, apu, z_dst, ms)
                else:
                    self.load_unit(mKV, kvh * 2 + v2 // ns, sRow_n, sMask_n, gmem_tiled_copy, tKsK, tKcK,
                                   s * apu, apu, z_dst, z_tok, kv_src, ms)
                if cutlass.const_expr(v2 == 0 and part != 1):
                    # metadata of tile t + 2 rides with tile t + 1's first unit into tile t's metadata
                    # slot: its last readers (tile t's mask, the gathers of tile t's units, the last
                    # issued before V unit 0's release) precede the EMPTY phase waited on above
                    if t + 2 < ntiles:
                        self.load_meta(mURow, mUMask, g, t + 2, count, srow_addr, smask_addr, tidx)
                if cutlass.const_expr(self.full == "async" and part != 1):
                    self.full_arrive_async(bar_addr + 8 * s, lane)
                self.pacc(ph_ri, tp1, lane)
        if cutlass.const_expr(part != 1 and self.ref_commit):
            cute.arch.cp_async_commit_group()

    @cute.jit
    def wait_full(self, b: cutlass.Constexpr, lane: cutlass.Int32, bar_addr: cutlass.Int32):
        """Before consuming unit b of the tile: wait until its slot's FULL phase has completed."""
        ns = self.nslot
        s = b % ns
        if cutlass.const_expr(self.full == "wait"):
            # "wait" form: this thread's copies of unit b (all but the newer groups: NSLOT - 1 when
            # the next unit was issued at this unit's start, NSLOT - 2 when issued inside unit b - 1)
            # have landed; the warp's elected lane arrives (release) once every lane has waited
            cute.arch.cp_async_wait_group(ns - 1 if self.ip_s == 0 else ns - 2)
            _syncwarp()
            if lane == 0:
                _mbar_arrive(bar_addr + 8 * s)
        tp0 = self.ptime()
        _mbar_wait(bar_addr + 8 * s, (b // ns) & 1)
        self.pacc(PH_FW_S if b < ns else PH_FW_P, tp0, lane)

    @cute.jit
    def release(self, b: cutlass.Constexpr, lane: cutlass.Int32, bar_addr: cutlass.Int32):
        """After the warp's last read (ldmatrix) of unit b: one elected arrive on EMPTY (count 8).
        B13w REL_FORM "all": every thread arrives (256)."""
        ns = self.nslot
        if cutlass.const_expr(self.rel_form == "all"):
            _mbar_arrive(bar_addr + 8 * (ns + b % ns))
        else:
            _syncwarp()
            if lane == 0:
                _mbar_arrive(bar_addr + 8 * (ns + b % ns))

    # ---- B12e: staged epilogue (EPI "stage"; B13c: ported verbatim) -------------------------
    # The warp's MMA rows 16 w .. 16 w + 15 are query rows rowA / rowB (heads 0..7), i.e. sQ rows
    # 8 rowA + h / 8 rowB + h: read by no other warp (the row permutation is a bijection) and dead
    # after the warp's last S-phase ldmatrix of the item until the next item's Q load (after the
    # hand-out barrier).  Byte address of (sQ row R, column col): sq_b + (col >> 6) * 16384 + R * 128
    # + ((((col & 63) >> 3) ^ (R & 7)) << 4) + (col & 7) * 2.  Lane l moves bytes 16 l .. 16 l + 15 of
    # a 512-B head row (columns 8 l .. 8 l + 7: atom l >> 3, 16-B chunk l & 7).
    @cute.jit
    def gate_stage(self, mGate: cute.Tensor, sq_b: cutlass.Int32, r0: cutlass.Int32, n: cutlass.Int32,
                   kvh: cutlass.Int32, rowA: cutlass.Int32, rowB: cutlass.Int32, lane: cutlass.Int32):
        """cp.async the gate of query rows r0 + rowA / r0 + rowB (heads kvh * 8 .. + 7) into the warp's
        sQ rows; rows >= n are zero-filled (src-size 0, source row 0 never read), as the seed's rG = 0."""
        g0 = cutlass.Int64(mGate.iterator.toint())
        if cutlass.const_expr(self.eloc == 1):
            g0 = _opq64(g0)
        g_lane = g0 + cutlass.Int64(lane * 16)
        s_lane = sq_b + (lane >> 3) * 16384
        for hq in cutlass.range_constexpr(2):
            q = rowA
            if cutlass.const_expr(hq == 1):
                q = rowB
            r = r0 + q
            nb = cutlass.Int32(0)
            rr = cutlass.Int32(0)
            if r < n:
                nb = cutlass.Int32(16)
                rr = r
            src = g_lane + cutlass.Int64((rr * HQ + kvh * 8) * D) * 2
            dst = s_lane + q * 1024
            for h in cutlass.range_constexpr(8):
                _cp_async_zfill(dst + h * 128 + (((lane & 7) ^ h) << 4), src + h * (D * 2), nb, 16)
        cute.arch.cp_async_commit_group()

    @cute.jit
    def out_store(self, mOut: cute.Tensor, sq_b: cutlass.Int32, r0: cutlass.Int32, n: cutlass.Int32,
                  kvh: cutlass.Int32, rowA: cutlass.Int32, rowB: cutlass.Int32, lane: cutlass.Int32):
        """Copy the staged bf16 results of query rows r0 + rowA / rowB (< n) to mOut: per head row one
        ld.shared.v4 + st.global.v4 per lane (512 contiguous bytes per warp instruction)."""
        o0 = cutlass.Int64(mOut.iterator.toint())
        if cutlass.const_expr(self.eloc == 1):
            o0 = _opq64(o0)
        o_lane = o0 + cutlass.Int64(lane * 16)
        s_lane = sq_b + (lane >> 3) * 16384
        for hq in cutlass.range_constexpr(2):
            q = rowA
            if cutlass.const_expr(hq == 1):
                q = rowB
            r = r0 + q
            if r < n:
                dst = o_lane + cutlass.Int64((r * HQ + kvh * 8) * D) * 2
                src = s_lane + q * 1024
                for h in cutlass.range_constexpr(8):
                    _lds_stg_v4(src + h * 128 + (((lane & 7) ^ h) << 4), dst + h * (D * 2))

    @cute.kernel
    def kernel(self, mQ: cute.Tensor, mKV: cute.Tensor, mGate: cute.Tensor, mOut: cute.Tensor,
               mCount: cute.Tensor, mURow: cute.Tensor, mUMask: cute.Tensor, mOrder: cute.Tensor,
               mCtr: cute.Tensor, mPerm: cute.Tensor, sQ_layout: cute.ComposedLayout,
               sKV_layout: cute.ComposedLayout,
               gmem_tiled_copy: cute.TiledCopy, tiled_mma: cute.TiledMma,
               SharedStorage: cutlass.Constexpr):
        ns = self.nslot
        kpu = (D // 16) // ns          # S k-steps (16 columns) per ring unit
        cpu = N_OCHUNK // ns           # O chunks (64 columns) per ring unit
        apu = (D // 64) // ns          # 64-column smem atoms per ring unit
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        n = mQ.shape[0]
        ngroups = (n + GROUP - 1) // GROUP
        nitems = ngroups * HKV                 # B4p: (group, KV head) work items

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sQ = storage.sQ.get_tensor(sQ_layout)
        sKV = storage.sKV.get_tensor(sKV_layout)
        sRow2 = storage.sRow.get_tensor(cute.make_layout((16, 2)))
        sMask2 = storage.sMask.get_tensor(cute.make_layout((16, 2)))
        srow_addr = sRow2.iterator.toint()
        smask_addr = sMask2.iterator.toint()
        sVt = cute.composition(sKV, cute.make_layout((D, BLOCK_N), stride=(BLOCK_N, 1)))

        # ---- gmem -> smem partitions -------------------------------------------------------
        gthr = gmem_tiled_copy.get_slice(tidx)
        tQsQ = gthr.partition_D(sQ)
        tQcQ = gthr.partition_S(cute.make_identity_tensor((MMA_M, D)))
        tKsK = gthr.partition_D(sKV)
        tKcK = gthr.partition_S(cute.make_identity_tensor((BLOCK_N, D)))


        # ---- MMA partitions ----------------------------------------------------------------
        thr_mma = tiled_mma.get_slice(tidx)
        tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
        tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKV))
        # B1: O is kept as N_OCHUNK accumulators of O_CHUNK columns each; P V streams the V
        # fragments one chunk at a time (16 live fragment registers per k-step instead of 64).
        sVt_c = []
        acc_O = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            sVt_c.append(cute.local_tile(sVt, (O_CHUNK, BLOCK_N), (c, 0)))
            a = _rmem(thr_mma.partition_shape_C((MMA_M, O_CHUNK)), cutlass.Float32)
            acc_O.append(a)
        tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt_c[0]))

        ldm = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16)
        ldm_t = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), cutlass.BFloat16)
        stc_Q = cute.make_tiled_copy_A(ldm, tiled_mma)
        stc_K = cute.make_tiled_copy_B(ldm, tiled_mma)
        stc_V = cute.make_tiled_copy_B(ldm_t, tiled_mma)
        tSsQ = stc_Q.get_slice(tidx).partition_S(sQ)
        tSrQ_v = stc_Q.get_slice(tidx).retile(tSrQ)
        tSsK = stc_K.get_slice(tidx).partition_S(sKV)
        tSrK_v = stc_K.get_slice(tidx).retile(tSrK)
        tOsVt = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            tOsVt.append(stc_V.get_slice(tidx).partition_S(sVt_c[c]))
        tOrVt_v = stc_V.get_slice(tidx).retile(tOrVt)
        # B1: folded ldmatrix addresses. sQ/sKV are 8x64 Swizzle<3,3,3> atoms: element (row, col)
        # lives at (col>>6)*rows*64 + row*64 + ((((col&63)>>3) ^ (row&7))<<3) + (col&7). Steps of
        # 16 rows (1024 elements) and of whole 64-column atoms leave the XOR term unchanged, so each
        # ldmatrix source = one of 4 per-thread class bases (16-B column class within the atom) plus
        # a compile-time constant.
        # unswizzled views in 16-B units (stride 8 keeps the 128-bit alignment ldmatrix needs)
        sQ_p = storage.sQ.get_tensor(cute.make_layout((8, cute.cosize(sQ_layout) // 8), stride=(1, 8)))
        sKV_p = storage.sKV.get_tensor(cute.make_layout((8, cute.cosize(sKV_layout) // 8), stride=(1, 8)))
        # ldmatrix x4 lane -> (row, 16-B chunk) of the copy partitions (measured from CuTe's own
        # stc_Q/stc_K/stc_V coordinate partitions): Q row 16*warp + lane%16, chunk 2*j + lane/16;
        # K token lane%8 + 8*(lane/16), chunk 2*j + (lane/8)%2; V token lane%16, chunk 2*j + lane/16.
        # lane / warp come from cute.arch (not from tidx arithmetic): with tidx-derived bases for both
        # the K and V paths, the bundled ptxas (sm_120) dropped the S2R of %tid.x and read an undefined
        # register (wrong cp.async addresses, error 700/717); the PTX itself was correct.
        # B8r: the Q bases (offQ) are set per work item from the group's row permutation, see below.
        lane = cute.arch.lane_idx()
        l7 = lane & 7
        hi = lane >> 4
        tokk = l7 + (hi << 3)
        midk = (lane >> 3) & 1
        tokv = lane & 15
        # B17s SMK "bits": this thread's token pair (2 * (lane & 1) + 0 / 1) and entry parity ((lane >> 1) & 1)
        lodd = lane & 1
        lsh = (lane >> 1) & 1
        ninf = cutlass.Float32(-math.inf)
        if cutlass.const_expr(self.smn != 0):
            ninf = _shfl_self_f(cutlass.Float32(-math.inf))      # B17s SMN
        offK = []
        offV = []
        if cutlass.const_expr(self.lda == "seed"):
            for j in cutlass.range_constexpr(4):
                offK.append(tokk * 8 + ((2 * j + midk) ^ l7))
                offV.append(tokv * 8 + ((2 * j + hi) ^ l7))
        else:
            # B15r: the same class offsets, made opaque once per CTA (see LDA)
            for j in cutlass.range_constexpr(4):
                ok = tokk * 8 + ((2 * j + midk) ^ l7)
                ov = tokv * 8 + ((2 * j + hi) ^ l7)
                offK.append(_shfl_self(ok))
                offV.append(_shfl_self(ov))
            offK = _LdA("off", offK)
            offV = _LdA("off", offV)
        lay_q = cute.make_layout(tSsQ[None, 0, 0].shape)
        lay_k = cute.make_layout(tSsK[None, 0, 0].shape)
        lay_v = cute.make_layout(tOsVt[0][None, 0, 0].shape)
        # B7c (B6z): gather / zero-fill addresses of the K/V copy partition (thread layout (32, 8): token
        # z_tok = tidx / 8 = 4 * warp + lane / 8, 16-B column chunk lane % 8), from lane / warp like the
        # ldmatrix bases.  Swizzled smem byte address of (token, chunk c) in atom 0:
        # token * 128 + ((c ^ (token & 7)) << 4); token + 32 m and whole atoms add 4096 m / 8192 a B.
        z_tok = (cute.arch.warp_idx() << 2) + (lane >> 3)
        z_dst = sKV_p.iterator.toint() + z_tok * 128 + (((lane & 7) ^ (z_tok & 7)) << 4)
        if cutlass.const_expr(self.ldz >= 1):
            z_dst = _shfl_self(z_dst)
        if cutlass.const_expr(self.ldz >= 2):
            z_tok = _shfl_self(z_tok)
        kv_src = cutlass.Int64(mKV.iterator.toint()) + cutlass.Int64((lane & 7) * 16)
        # B12g: REF_FORM "hoist" per-tile gather sources / src-sizes of rows m = 0, 1 (registers);
        # unused (dead) in the other forms.  whi = 1 for warps 4-7 (STAG: the second issue point)
        hsrc = _rmem(cute.make_layout(2), cutlass.Int64)
        hnb = _rmem(cute.make_layout(2), cutlass.Int32)
        whi = cute.arch.warp_idx() >> 2
        tk_0 = self.ptime()

        tScS_mn = _acc_mn_view(thr_mma.partition_C(cute.make_identity_tensor((MMA_M, BLOCK_N))))
        # B1: mask indexing = per-thread base + static per-value offset (thread 0's coordinates), so the
        # 16 column addresses fold into immediates instead of 16 live registers
        tScS0_mn = _acc_mn_view(tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((MMA_M, BLOCK_N))))
        col0 = tScS_mn[0, 0][1]
        e0 = col0 >> 2
        cl = col0 & 3
        acc_O_mn = []
        for c in cutlass.range_constexpr(N_OCHUNK):
            acc_O_mn.append(_acc_mn_view(acc_O[c]))
        nrows_t = cute.size(acc_O_mn[0], mode=[0])   # 2 MMA rows per thread
        row_max = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
        row_sum = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
        corr_r = _rmem(cute.make_layout(nrows_t), cutlass.Float32)     # B14m SMX: the tile's corr per row

        tSrK_p = _pair_split(tSrK, 1)            # K fragments indexed (V, (i, pair), k)
        n_pair = cute.size(tSsK, mode=[1])       # 4 16-token pairs per tile (one K ldmatrix.x4 each)
        n_qm = cute.size(tSsQ, mode=[1])         # 1 Q ldmatrix.x4 per k16 step and warp
        n_nn = cute.size(tOsVt[0], mode=[1])     # 4 V ldmatrix.x4 per (chunk, k16 slice)
        cq_all = list(range(cpu))                # the unit's O chunks (P V "kc": all per used slice)

        sItem = storage.sItem.get_tensor(cute.make_layout(16 if self.nxt >= 2 else 4))
        ctr_addr = cutlass.Int64(mCtr.iterator.toint())
        # B13c (B12e)
        sq_b = sQ_p.iterator.toint()           # sQ byte address (staging)
        if cutlass.const_expr(self.epi != "seed"):
            # trace-time check of the accumulator fragment order the staged epilogue uses:
            # value i of thread 0's O chunk = (MMA row 8 * ((i >> 1) & 1), column 8 * (i >> 2) + (i & 1))
            # (m16n8k16 C layout; thread (warp w, lane l): + (16 w + (l >> 2), 2 * (l & 3)))
            tOcO0 = tiled_mma.get_slice(0).partition_C(
                cute.local_tile(cute.make_identity_tensor((MMA_M, D)), (MMA_M, O_CHUNK), (0, 0)))
            for i_chk in cutlass.range_constexpr(cute.size(tOcO0)):
                crd_chk = tOcO0[i_chk]
                if cutlass.const_expr(isinstance(crd_chk[0], int) and isinstance(crd_chk[1], int)):
                    assert crd_chk[0] == 8 * ((i_chk >> 1) & 1) and crd_chk[1] == 8 * (i_chk >> 2) + (i_chk & 1), \
                        (i_chk, crd_chk)
        # B5m: ring mbarriers (initialised once per CTA; published by the first block barrier below)
        sBar = storage.sBar.get_tensor(cute.make_layout(8))
        bar_addr = sBar.iterator.toint()
        if tidx == 0:
            for bs in cutlass.range_constexpr(ns):
                _mbar_init(bar_addr + 8 * bs, self.full_count)
                _mbar_init(bar_addr + 8 * (ns + bs), ATTN_THREADS if self.rel_form == "all" else ATTN_THREADS // 32)
            if cutlass.const_expr(self.nxu != 0):
                _mbar_init(bar_addr + 8 * (2 * ns), 32)        # B18i NXU: META (warp 0's 32 lanes)
            _mbar_init_fence()
        if cutlass.const_expr(self.pdl):
            # B10p: everything above is per-CTA setup without a global-memory access (smem carve-up,
            # partitions, lane offsets, mbarrier init).  Every CTA waits here for the prep tail grid
            # (and, through its own waits, UnionPrep) to complete before the work counter / order /
            # perm / count / union / Q / KV / gate are touched.
            cute.arch.griddepcontrol_wait()

        # ---- B4p: persistent item loop. First work item of this CTA ----------------------
        w_i = bid
        w_round = cutlass.Int32(0)
        it_k = cutlass.Int32(0)        # B18i NXT >= 2: items started by this CTA (sItem half = it_k & 1)
        wq0 = cute.arch.warp_idx()
        nx_st = None
        nx_m64 = None
        if cutlass.const_expr(self.nxt >= 1):
            nx_st = _rmem(cute.make_layout(4), cutlass.Int32)     # B18i hand-out chain state (see nx_ticket)
            nx_m64 = _rmem(cute.make_layout(2), cutlass.Int64)
            nx_st.fill(0)
            nx_m64.fill(0)
        if cutlass.const_expr(self.sched == "static"):
            cute.arch.barrier()
        if cutlass.const_expr(self.sched != "static"):
            if cutlass.const_expr(self.nxt >= 2):
                # B18i: the first item's chain back to back (warp 0), published by the block barrier
                self.nx_ticket(nx_st, ctr_addr, tidx)
                self.nx_order(nx_st, mOrder, nitems, wq0)
                self.nx_perm(nx_st, nx_m64, mPerm, mCount, mQ, nitems, n, wq0, lane)
                if cutlass.const_expr(self.nxt >= 3):
                    self.nx_meta(nx_st, nx_m64, mURow, mUMask, nitems, wq0, lane)
                self.nx_store(nx_st, nx_m64, sItem, sRow2, sMask2, mKV, cutlass.Int32(0), nitems, bar_addr,
                              wq0, lane, True)
                cute.arch.barrier()
                w_i = sItem[0]
                if cutlass.const_expr(self.nxu != 0):
                    # B18i NXU: the first item's loads (warp w: query rows 2w, 2w + 1)
                    self.nx_issue(mQ, mURow, mUMask, sItem, sRow2, sMask2, cutlass.Int32(0), nitems, n, sq_b,
                                  wq0 * 2, wq0 * 2 + 1, lane, tidx, bar_addr, z_tok, z_dst, kv_src, hsrc, hnb,
                                  srow_addr, smask_addr)
            else:
                if tidx == 0:
                    sItem[0] = _atom_add_global(ctr_addr, 1)
                cute.arch.barrier()
                w_i = sItem[0]
        while w_i < nitems:
            tp_i = self.ptime()
            ts_i = tp_i
            self.pcount(PH_ITEMS, 1, lane)
            h8 = (it_k & 1) * 8
            if cutlass.const_expr(self.sched == "launch"):
                # the seed grid (groups, 2) in blockIdx order: x (group) fastest
                kvh = w_i // ngroups
                g = w_i - kvh * ngroups
            else:
                if cutlass.const_expr(self.nxt >= 2):
                    w_it = sItem[h8 + 1]       # B18i: loaded by warp 0 during the last epilogue
                else:
                    w_it = mOrder[w_i]
                ts_i = self.pstamp(PH_I_ORD, ts_i, w_it, "i", lane)
                g = w_it >> 1
                kvh = w_it & 1
            r0 = g * GROUP

            # ---- B8r: membership-aware row assignment.  pw nibble s = the group-local query row
            # computed in MMA rows 8s .. 8s + 7 (_RowPerm): warp w holds rows rowA = nibble(2w) (its
            # MMA rows 16w .. 16w+7) and rowB = nibble(2w + 1) (16w+8 .. 16w+15).  The Q tile in shared
            # memory keeps the seed's layout (smem row 8 * query row + head); the warp's Q ldmatrix
            # addresses select its rows, so lane l reads smem row 8 * (l & 8 ? rowB : rowA) + (l & 7)
            # (same swizzle class: row & 7 = l & 7).  The ballot and the -inf masking read the mask
            # nibbles of rowA / rowB, the epilogue writes MMA row m to query row nibble(m >> 3).
            if cutlass.const_expr(self.nxt >= 2):
                pw = ((cutlass.Int64(sItem[h8 + 2]) & cutlass.Int64(0xFFFFFFFF))
                      | (cutlass.Int64(sItem[h8 + 3]) << cutlass.Int64(32)))
            else:
                pw = mPerm[g]
            if cutlass.const_expr(self.pitem != 0):
                ts_i = self.pstamp(PH_I_PRM, ts_i, cutlass.Int32(pw & cutlass.Int64(0xFFFFFFFF)), "i", lane)
            wq = cute.arch.warp_idx()
            rowA = cutlass.Int32((pw >> cutlass.Int64(wq * 8)) & cutlass.Int64(0xF))
            rowB = cutlass.Int32((pw >> cutlass.Int64(wq * 8 + 4)) & cutlass.Int64(0xF))
            rowq = ((rowA + (rowB - rowA) * ((lane >> 3) & 1)) << 3) + l7
            offQ = []
            if cutlass.const_expr(self.ldaq == "seed"):
                for j in cutlass.range_constexpr(4):
                    offQ.append(rowq * 8 + ((2 * j + hi) ^ l7))
            else:
                # B15r LDAQ "off": the same Q class offsets through the identity shfl, once per item
                for j in cutlass.range_constexpr(4):
                    oq = rowq * 8 + ((2 * j + hi) ^ l7)
                    offQ.append(_shfl_self(oq))
                offQ = _LdA("off", offQ)
            shA = cutlass.Int64(rowA * 4)
            shB = cutlass.Int64(rowB * 4)
            qsh_l = []      # mask bit of token 0 of this thread's accumulator row r: 4 * query row
            for r in cutlass.range_constexpr(nrows_t):
                q_slot = tScS_mn[r, 0][0] >> 3
                qsh_l.append(cutlass.Int32((pw >> cutlass.Int64(q_slot * 4)) & cutlass.Int64(0xF)) * 4)
            msh = qsh_l[0]
            if cutlass.const_expr(self.smk == "bits"):
                msh = qsh_l[0] + (qsh_l[1] - qsh_l[0]) * hi      # B17s: lanes 0-15 row A, 16-31 row B
            mm = _MmaIssue(tiled_mma=tiled_mma, stc_Q=stc_Q, sQ_p=sQ_p, offQ=offQ, lay_q=lay_q, tSrQ_v=tSrQ_v,
                           tSrQ=tSrQ, n_qm=n_qm, stc_K=stc_K, sKV_p=sKV_p, offK=offK, lay_k=lay_k, tSrK_v=tSrK_v,
                           tSrK=tSrK, tSrK_p=tSrK_p, n_pair=n_pair, stc_V=stc_V, offV=offV, lay_v=lay_v,
                           tOrVt_v=tOrVt_v, tOrVt=tOrVt, n_nn=n_nn, kpu=kpu, cpu=cpu, q_res=self.q_res)

            # Q tile: MMA row m = 8 * (query row) + (head within the KV head's 8)
            # (B18i NXU: issued by nx_issue before the next-item barrier instead)
            for m in cutlass.range_constexpr(cute.size(tQsQ, mode=[1]) if self.nxu == 0 else 0):
                mrow = tQcQ[0, m, 0][0]
                r = r0 + (mrow >> 3)
                if r < n:
                    g_q = cute.tiled_divide(mQ[r, kvh * 8 + (mrow & 7), None], (8,))
                    for k in cutlass.range_constexpr(cute.size(tQsQ, mode=[2])):
                        ki = tQcQ[0, 0, k][1] >> 3
                        cute.copy(gmem_tiled_copy, g_q[None, ki], tQsQ[None, m, k])
                else:
                    if cutlass.const_expr(self.nxt >= 3):
                        # B18i: no item-start block barrier, so the zero fill of rows past n is a cp.async
                        # src-size 0 (16 zero bytes; the source, Q row 0, is never read), covered by the
                        # thread's FULL arrive of unit 0 like the Q copies.  Swizzled byte address of
                        # (sQ row R, 16-B chunk c): sq_b + (c >> 3) * 16384 + R * 128 + (((c & 7) ^ (R & 7)) << 4)
                        for k in cutlass.range_constexpr(cute.size(tQsQ, mode=[2])):
                            ck = tQcQ[0, 0, k][1] >> 3
                            _cp_async_zfill(sq_b + (ck >> 3) * 16384 + mrow * 128 + (((ck & 7) ^ (mrow & 7)) << 4),
                                            cutlass.Int64(mQ.iterator.toint()), 0, 16)
                    else:
                        tQsQ[None, m, None].fill(0)
            if cutlass.const_expr(self.nxu == 0):
                cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.gate == "l2s"):
                self.gate_l2(mGate, r0, n, kvh, rowA, rowB, lane)     # B18i: the item's gate rows to L2

            # per-item state (the seed initialised it once per CTA)
            for c in cutlass.range_constexpr(N_OCHUNK):
                acc_O[c].fill(0.0)
            row_max.fill(-math.inf)
            row_sum.fill(0.0)

            if cutlass.const_expr(self.nxt >= 2):
                count = sItem[h8 + 4]
            else:
                count = mCount[g]
            ts_i = self.pstamp(PH_I_Q, ts_i, count, "i", lane)
            ntiles = (count + 15) >> 4

            # ---- B3k prologue: tile 0 metadata (slot 0), then ring units 0 .. NSLOT-2 of tile 0 -------
            if cutlass.const_expr(self.nxt < 3):
                if tidx < 16:
                    rb = cutlass.Int32(0)
                    mk = cutlass.Int64(0)
                    if tidx < count:
                        rb = mURow[g, tidx]
                        mk = mUMask[g, tidx]
                    sRow2[tidx, 0] = rb
                    sMask2[tidx, 0] = mk
                cute.arch.barrier()    # tile-0 metadata visible to every gathering thread (1 per item)
            # B18i NXT 3: tile-0 metadata stored by warp 0 before the next-item barrier (see nx_store)
            ts_i = self.pmid(PH_I_MB, ts_i, lane)
            if cutlass.const_expr(self.nxu != 0):
                # B18i NXU: Q, unit 0 and tile 1's metadata were issued by nx_issue (this thread's
                # cp.async, earlier in program order): the FULL[0] arrive covers them
                if ntiles > 0:
                    self.full_arrive_async(bar_addr, lane)
            for v in cutlass.range_constexpr(ns - 1 if self.nxu == 0 else 0):
                if ntiles > 0:
                    # B5m: slot v's previous unit (last item) released by every warp (EMPTY)
                    _mbar_wait(bar_addr + 8 * (ns + v), 1)
                    if cutlass.const_expr(self.ref_form == "hoist"):
                        # B12g: tile 0's hoisted gather sources (the item's first refill)
                        if cutlass.const_expr(v == 0):
                            self.hoist_rows(sRow2[None, 0], sMask2[None, 0], kvh, z_tok, kv_src, hsrc, hnb)
                        self.load_unit_h(0, hsrc, hnb, v * apu, apu, z_dst, [0, 1])
                    else:
                        self.load_unit(mKV, kvh * 2, sRow2[None, 0], sMask2[None, 0], gmem_tiled_copy, tKsK, tKcK,
                                       v * apu, apu, z_dst, z_tok, kv_src)
                    if cutlass.const_expr(v == 0):
                        if ntiles > 1:
                            self.load_meta(mURow, mUMask, g, cutlass.Int32(1), count, srow_addr, smask_addr, tidx)
                    if cutlass.const_expr(self.full == "async"):
                        # the Q tile's cp.async are earlier in program order: covered too (its st.shared
                        # zero fill of rows past n precedes the tile-0 metadata block barrier above;
                        # B18i NXT 3: the zero fill is a cp.async too)
                        self.full_arrive_async(bar_addr + 8 * v, lane)
                cute.arch.cp_async_commit_group()
            ts_i = self.pmid(PH_I_PRO, ts_i, lane)

            self.pacc(PH_ITEM, tp_i, lane)
            for t in range(ntiles):
                tp_t = self.ptime()
                slot = t & 1
                sRow_t = sRow2[None, slot]
                sMask_t = sMask2[None, slot]
                sRow_n = sRow2[None, slot ^ 1]
                sMask_n = sMask2[None, slot ^ 1]

                # B6s: warp-uniform use bits of the tile's 16 entries for this warp's 2 query rows (one
                # vote.ballot; lanes l and l+16 read entry l & 15, so the ballot halves are equal and
                # `again` is a runtime-false guard).  The metadata slot of tile t is visible here: it was
                # cp.async'd with K unit 0 of tile t - 1 and covered by that unit's FULL phase, which this
                # warp has waited on (tile 0/1: the item's block barrier / tile 0's K unit 0 FULL); it is
                # overwritten (tile t + 2's metadata) only after the EMPTY phase of tile t's V unit 0,
                # i.e. after every warp's release that follows this read in program order.  Skipped
                # blocks are once-loops (while go: ...; go = again) so ptxas keeps them as branches
                # instead of predicated HMMA/LDSM.  Ring issue / FULL wait / EMPTY release stay at
                # static positions outside the once-loops: every warp issues each refill exactly once.
                pany = cutlass.Int32(0x1111)
                again = pany != 0x1111
                npair = cutlass.Int32(4)
                if cutlass.const_expr(self.s_form != "dense" or self.pv_form != "dense"):
                    m_t = sMask_t[tokv]     # B8r: this warp's rows rowA, rowB (mask nibbles)
                    mb = ((m_t >> shA) | (m_t >> shB)) & 0xF
                    wb = cute.arch.vote_ballot_sync(mb != 0)
                    wbits = wb & 0xFFFF
                    again = ((wb >> 16) & 0xFFFF) != wbits
                    pany = (wbits | (wbits >> 1) | (wbits >> 2) | (wbits >> 3)) & 0x1111   # bit 4j: pair j used
                    npair = (pany + (pany >> 4) + (pany >> 8) + (pany >> 12)) & 0xF          # used pairs
                # "cmp": pair index j_i of the i-th used pair as a 16-B-unit offset (j_i * 128); slots
                # past the used count get j = 8 (never a move target, never loaded)
                jsl = []
                joff = []
                if cutlass.const_expr(self.s_form == "cmp"):
                    rem = pany
                    for i in cutlass.range_constexpr(3):
                        low = rem & (0 - rem)
                        jv = _popc(low - 1) >> 2
                        jsl.append(jv)
                        joff.append(jv * 128)
                        rem = rem ^ low

                # S = Q K^T, one ring unit (kpu k-steps) at a time; B6s: a skipped pair's fragments stay 0
                # and are masked to -inf below, exactly as computed ones
                acc_S = _rmem(thr_mma.partition_shape_C((MMA_M, BLOCK_N)), cutlass.Float32)
                acc_S.fill(0.0)
                accS_p = _pair_split(acc_S, 2)
                if cutlass.const_expr(self.gate == "l2t"):
                    if t == ntiles - 1:                  # B18i: the item's gate rows to L2 (last tile)
                        self.gate_l2(mGate, r0, n, kvh, qsh_l[0] >> 2, qsh_l[1] >> 2, lane)
                for u in cutlass.range_constexpr(ns):
                    # B5m: issue NSLOT - 1 units ahead (EMPTY wait), then wait for this unit (FULL)
                    if cutlass.const_expr(self.ip_s == 0):
                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.w_pre > 0 and u > 0):
                        _mi_load_q(mm, u * kpu)          # B10s W_PRE: Q is resident in smem since tile 0
                    tq_f = cutlass.Int32(0)
                    if cutlass.const_expr(self.pitem != 0 and u == 0):
                        tq_f = self.ptime()
                    self.wait_full(u, lane, bar_addr)
                    if cutlass.const_expr(self.pitem != 0 and u == 0):
                        if t == 0:                       # B18i PITEM: tile 0's first FULL wait (Q + unit 0)
                            self.pacc(PH_FW0, tq_f, lane)
                    if cutlass.const_expr(self.q_res > 0 and u == 0):
                        if t == 0:                       # B10s Q_RES: Q landed (tile 0's first FULL)
                            for kr in cutlass.range_constexpr(self.q_res):
                                _mi_load_q(mm, kr, True)
                    if cutlass.const_expr(self.s_form == "dense"):
                        for kq in cutlass.range_constexpr(kpu):
                            _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                            if cutlass.const_expr(self.ip_s > 0 and kq == self.ip_s - 1):
                                self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.s_form == "pair" or self.s_form == "pairq"):
                        if cutlass.const_expr(self.s_form == "pairq"):
                            _mi_load_q_unit(mm, u)
                        for js in cutlass.range_constexpr(n_pair):
                            if cutlass.const_expr(js == self.pis):
                                self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_p = (pany & (1 << (4 * js))) != 0
                            while go_p:
                                if cutlass.const_expr(self.s_form == "pairq"):
                                    _mi_s_pair_unit_noq(mm, accS_p, u, js)
                                else:
                                    _mi_s_pair_unit(mm, accS_p, u, js)
                                go_p = again
                        if cutlass.const_expr(self.pis == n_pair):
                            self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.s_form == "two" or self.s_form == "twoq"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                # B10s: S_PRE -> step ip_s's ldmatrix were issued before the refill;
                                # W_PRE -> the unit's first Q fragment before the FULL wait
                                ld_s = not (self.s_pre == 1 and kq == self.ip_s)
                                sq_s = ((self.w_pre > 0 and u > 0 and kq == 0)
                                        or (self.s_pre == 2 and kq == self.ip_s))
                                if cutlass.const_expr(self.erel_s and kq == kpu - 1):
                                    # B13w EREL: release the slot after the unit's last ldmatrix
                                    if cutlass.const_expr(ld_s):
                                        _mi_s_dense_load(mm, u * kpu + kq, sq_s)
                                    self.release(u, lane, bar_addr)
                                    _mi_s_dense_step(mm, acc_S, u * kpu + kq, load=False)
                                else:
                                    _mi_s_dense_step(mm, acc_S, u * kpu + kq, load=ld_s, skip_q=sq_s)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    if cutlass.const_expr(self.s_pre == 1):
                                        _mi_s_dense_load(mm, u * kpu + kq + 1)
                                    if cutlass.const_expr(self.s_pre == 2):
                                        _mi_load_q(mm, u * kpu + kq + 1)
                                    if cutlass.const_expr(not self.stag and self.sp_s == 0):
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                    if cutlass.const_expr(self.sp_s > 0):
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb, 1)
                                    if cutlass.const_expr(self.stag):
                                        if whi == 0:
                                            self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                # B12g SPLIT: the m = 1 half; STAG: warps 4-7's issue point
                                if cutlass.const_expr(self.sp_s > 0 and kq == self.sp_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb, 2)
                                if cutlass.const_expr(self.stag and kq == self.ip_s2 - 1):
                                    if whi != 0:
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_f = again
                        go_h = npair < self.dthr
                        go_p = again
                        while go_h:
                            if cutlass.const_expr(self.s_form == "twoq"):
                                _mi_load_q_unit(mm, u)
                            for js in cutlass.range_constexpr(n_pair):
                                if cutlass.const_expr(js == self.pis):
                                    if cutlass.const_expr(not self.stag):
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                    if cutlass.const_expr(self.stag):
                                        if whi == 0:
                                            self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                if cutlass.const_expr(self.stag and js == self.pis2):
                                    if whi != 0:
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                go_p = (pany & (1 << (4 * js))) != 0
                                while go_p:
                                    if cutlass.const_expr(self.s_form == "twoq"):
                                        _mi_s_pair_unit_noq(mm, accS_p, u, js)
                                    else:
                                        _mi_s_pair_unit(mm, accS_p, u, js, skip_q0=(self.w_pre == 2 and u > 0))
                                    go_p = again
                            if cutlass.const_expr(self.pis == n_pair):
                                if cutlass.const_expr(not self.stag):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                if cutlass.const_expr(self.stag):
                                    if whi == 0:
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            if cutlass.const_expr(self.stag and self.pis2 == n_pair):
                                if whi != 0:
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            if cutlass.const_expr(self.erel_s):
                                self.release(u, lane, bar_addr)          # B13w EREL: skip path, after the unit
                            go_h = again
                    if cutlass.const_expr(self.s_form == "twokp"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_f = again
                    if cutlass.const_expr(self.s_form == "kp" or self.s_form == "twokp"):
                        go_h = npair < self.dthr
                        if cutlass.const_expr(self.s_form == "kp"):
                            go_h = pany == pany
                        go_p = again
                        while go_h:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_load_q(mm, u * kpu + kq)
                                for js in cutlass.range_constexpr(n_pair):
                                    go_p = (pany & (1 << (4 * js))) != 0
                                    while go_p:
                                        _mi_load_k(mm, u * kpu + kq, js)
                                        _s_pair(mm.tiled_mma, accS_p, mm.tSrQ, mm.tSrK_p, u * kpu + kq, js)
                                        go_p = again
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_h = again
                    if cutlass.const_expr(self.s_form == "cmp"):
                        go_f = npair >= self.dthr
                        while go_f:
                            for kq in cutlass.range_constexpr(kpu):
                                _mi_s_dense_step(mm, acc_S, u * kpu + kq)
                                if cutlass.const_expr(kq == self.ip_s - 1):
                                    self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_f = again
                        for m in cutlass.range_constexpr(self.dthr):
                            go_m = npair == m
                            while go_m:
                                for kq in cutlass.range_constexpr(kpu):
                                    if cutlass.const_expr(m > 0):
                                        _mi_load_q(mm, u * kpu + kq)
                                    for i in cutlass.range_constexpr(m):
                                        _mi_load_k_slot(mm, u * kpu + kq, i, joff[i])
                                    for i in cutlass.range_constexpr(m):
                                        _s_pair(mm.tiled_mma, accS_p, mm.tSrQ, mm.tSrK_p, u * kpu + kq, i)
                                    if cutlass.const_expr(kq == self.ip_s - 1):
                                        self.issue_unit(u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                        sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                go_m = again
                    if cutlass.const_expr(not self.erel_s):
                        self.release(u, lane, bar_addr)

                self.pacc(PH_S, tp_t, lane)
                tp_m = self.ptime()
                if cutlass.const_expr(self.s_form == "cmp"):
                    go_c = npair < self.dthr
                    while go_c:
                        for jj in cutlass.range_constexpr(3):
                            jt = 3 - jj
                            for i in cutlass.range_constexpr(min(jt, self.dthr - 1)):
                                if jsl[i] == jt:
                                    accS_p[None, None, (None, jt)].store(accS_p[None, None, (None, i)].load())
                        go_c = again

                # membership mask: -inf for tokens this query row does not use
                acc_S_mn = _acc_mn_view(acc_S)
                nr_t = cute.size(acc_S_mn, mode=[0])
                tq = tp_m
                if cutlass.const_expr(self.psub != 0):
                    tq = self.pmark(PH_DR, tq, acc_S_mn[nr_t - 1, cute.size(acc_S_mn, mode=[1]) - 1], "f", lane)
                if cutlass.const_expr(self.smk == "seed"):
                    for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                        qsh = qsh_l[r]          # B8r: 4 * (query row of accumulator row r)
                        for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                            off = tScS0_mn[0, c][1]          # column of value c relative to col0
                            lo = cl + (off & 3)
                            ent = e0 + (off >> 2) + (lo >> 2)
                            if ((sMask_t[ent] >> cutlass.Int64(qsh + (lo & 3))) & 1) == 0:
                                acc_S_mn[r, c] = -math.inf
                elif cutlass.const_expr(self.smk == "bits"):
                    # B17s "bits": lane l takes entry l & 15's nibble of row A (l < 16) / row B (l >= 16);
                    # ballot k = bit 16 r + e: row r uses token k of entry e.  This thread's value (r, c)
                    # is entry 2 * (c >> 1) + lsh (col0 = 2 * (lane & 3), off = 8 * (c >> 1) + (c & 1)),
                    # token 2 * lodd + (c & 1): bit 16 r + (off >> 2) of xw[off & 3] (ballot 2 lodd + (off & 3)
                    # shifted right by lsh).  Bit 31 (sign fill of the Int32 shift) is never tested.
                    m_s = sMask_t[tokv]
                    nib = cutlass.Int32((m_s >> cutlass.Int64(msh)) & cutlass.Int64(0xF))
                    bal = []
                    for k in cutlass.range_constexpr(4):
                        bal.append(cutlass.Int32(cute.arch.vote_ballot_sync((nib & (1 << k)) != 0)))
                    xw = []
                    for b in cutlass.range_constexpr(2):
                        xb = bal[b]
                        if lodd != 0:
                            xb = bal[2 + b]
                        xw.append(xb >> lsh)
                    aw = bal[0] & bal[1] & bal[2] & bal[3]
                    for r in cutlass.range_constexpr(nr_t):
                        if cutlass.const_expr(self.smo != 0):
                            pass                    # B17s SMO: issued per row in the row loop below
                        elif cutlass.const_expr(self.smd == 0):
                            for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                                off = tScS0_mn[0, c][1]
                                assert isinstance(off, int) and (off & 3) in (0, 1) and (off >> 2) < 15, off
                                if (xw[off & 3] & (1 << (16 * r + (off >> 2)))) == 0:
                                    if cutlass.const_expr(self.smn != 0):
                                        acc_S_mn[r, c] = ninf
                                    else:
                                        acc_S_mn[r, c] = -math.inf
                        else:
                            # row r with all 16 entries x 4 tokens used: every select keeps s (exact skip)
                            go_k = ((aw >> (16 * r)) & 0xFFFF) != 0xFFFF
                            while go_k:
                                for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                                    off = tScS0_mn[0, c][1]
                                    assert isinstance(off, int) and (off & 3) in (0, 1) and (off >> 2) < 15, off
                                    if (xw[off & 3] & (1 << (16 * r + (off >> 2)))) == 0:
                                        acc_S_mn[r, c] = -math.inf
                                go_k = again
                if cutlass.const_expr(self.psub != 0):
                    tq = self.pmark(PH_MK, tq, acc_S_mn[nr_t - 1, cute.size(acc_S_mn, mode=[1]) - 1], "f", lane)

                if cutlass.const_expr(self.smp != 0):
                    rP = _rmem_like(acc_S, cutlass.BFloat16)
                    rP_mn = _acc_mn_view(rP)
                # online softmax (fp32); fully masked rows stay at max = -inf, sum = 0, no NaN
                if cutlass.const_expr(self.smi == 0):
                    for r in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[0])):
                        if cutlass.const_expr(self.smo != 0):
                            for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                                off = tScS0_mn[0, c][1]
                                assert isinstance(off, int) and (off & 3) in (0, 1) and (off >> 2) < 15, off
                                if (xw[off & 3] & (1 << (16 * r + (off >> 2)))) == 0:
                                    if cutlass.const_expr(self.smn != 0):
                                        acc_S_mn[r, c] = ninf
                                    else:
                                        acc_S_mn[r, c] = -math.inf
                        s_row = acc_S_mn[r, None].load()
                        if cutlass.const_expr(self.sm3 != 0):
                            # B17s SM3: max(m_prev, 16 values) per lane, then the quad butterfly
                            m_prev = row_max[r]
                            mvals = [m_prev]
                            for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                                mvals.append(acc_S_mn[r, c])
                            m_new = _max3_tree(mvals)
                            o1 = cute.arch.shuffle_sync_bfly(m_new, offset=2, mask=-1, mask_and_clamp=31)
                            if cutlass.const_expr(self.sm3 == 1):
                                m_new = _fmax32(m_new, o1)
                            else:
                                if o1 > m_new:
                                    m_new = o1
                            o2 = cute.arch.shuffle_sync_bfly(m_new, offset=1, mask=-1, mask_and_clamp=31)
                            if cutlass.const_expr(self.sm3 == 1):
                                m_new = _fmax32(m_new, o2)
                            else:
                                if o2 > m_new:
                                    m_new = o2
                        else:
                            m_cur = s_row.reduce(cute.ReductionOp.MAX, -math.inf, 0)
                            o1 = cute.arch.shuffle_sync_bfly(m_cur, offset=2, mask=-1, mask_and_clamp=31)
                            if cutlass.const_expr(self.smf != 0):
                                m_cur = _fmax32(m_cur, o1)
                            else:
                                if o1 > m_cur:
                                    m_cur = o1
                            o2 = cute.arch.shuffle_sync_bfly(m_cur, offset=1, mask=-1, mask_and_clamp=31)
                            if cutlass.const_expr(self.smf != 0):
                                m_cur = _fmax32(m_cur, o2)
                            else:
                                if o2 > m_cur:
                                    m_cur = o2
                            m_prev = row_max[r]
                            if cutlass.const_expr(self.smf != 0):
                                m_new = _fmax32(m_prev, m_cur)
                            else:
                                m_new = m_prev
                                if m_cur > m_prev:
                                    m_new = m_cur
                        m_safe = m_new
                        if m_new == -math.inf:
                            m_safe = cutlass.Float32(0.0)
                        ms = m_safe * SCALE_LOG2
                        if cutlass.const_expr(self.psub != 0):
                            tq = self.pmark(PH_MX, tq, ms, "f", lane)
                        p_row = cute.math.exp2(s_row * SCALE_LOG2 - ms, fastmath=True)
                        corr = cute.math.exp2(m_prev * SCALE_LOG2 - ms, fastmath=True)
                        if cutlass.const_expr(self.sms != 0):
                            # B17s SMS: the reduce's sequential order without its leading 0.0 + p0
                            acc_S_mn[r, None].store(p_row)
                            psum = acc_S_mn[r, 0]
                            for c in cutlass.range_constexpr(cute.size(acc_S_mn, mode=[1])):
                                if cutlass.const_expr(c > 0):
                                    psum = psum + acc_S_mn[r, c]
                            row_sum[r] = row_sum[r] * corr + psum
                        else:
                            row_sum[r] = row_sum[r] * corr + p_row.reduce(cute.ReductionOp.ADD, 0.0, 0)
                        row_max[r] = m_new
                        acc_S_mn[r, None].store(p_row)
                        if cutlass.const_expr(self.smp != 0):
                            rP_mn[r, None].store(p_row.to(cutlass.BFloat16))
                        if cutlass.const_expr(self.smx == 0):
                            for c in cutlass.range_constexpr(N_OCHUNK):
                                acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * corr)
                        else:
                            corr_r[r] = corr         # B14m: applied per chunk inside the P V units
                        if cutlass.const_expr(self.psub != 0):
                            tq = self.pmark(PH_EX, tq, row_sum[r], "f", lane)
                else:
                    # B17s SMI: the same per-row operations, both rows' maxima first (the two rows'
                    # shuffles of each butterfly step issued together), then both rows' exp2 / sums
                    s_rows = []
                    m_cur_l = []
                    for r in cutlass.range_constexpr(nr_t):
                        s_row = acc_S_mn[r, None].load()
                        s_rows.append(s_row)
                        m_cur_l.append(s_row.reduce(cute.ReductionOp.MAX, -math.inf, 0))
                    for kk in cutlass.range_constexpr(2):
                        o_l = []
                        for r in cutlass.range_constexpr(nr_t):
                            o_l.append(cute.arch.shuffle_sync_bfly(m_cur_l[r], offset=2 >> kk, mask=-1,
                                                                   mask_and_clamp=31))
                        for r in cutlass.range_constexpr(nr_t):
                            m_cur_l[r] = _fmax32(m_cur_l[r], o_l[r])
                    ms_l = []
                    m_prev_l = []
                    for r in cutlass.range_constexpr(nr_t):
                        m_prev = row_max[r]
                        m_new = _fmax32(m_prev, m_cur_l[r])
                        m_safe = m_new
                        if m_new == -math.inf:
                            m_safe = cutlass.Float32(0.0)
                        ms_l.append(m_safe * SCALE_LOG2)
                        m_prev_l.append(m_prev)
                        row_max[r] = m_new
                    if cutlass.const_expr(self.psub != 0):
                        tq = self.pmark(PH_MX, tq, ms_l[nr_t - 1], "f", lane)
                    for r in cutlass.range_constexpr(nr_t):
                        ms = ms_l[r]
                        p_row = cute.math.exp2(s_rows[r] * SCALE_LOG2 - ms, fastmath=True)
                        corr = cute.math.exp2(m_prev_l[r] * SCALE_LOG2 - ms, fastmath=True)
                        row_sum[r] = row_sum[r] * corr + p_row.reduce(cute.ReductionOp.ADD, 0.0, 0)
                        acc_S_mn[r, None].store(p_row)
                        if cutlass.const_expr(self.smp != 0):
                            rP_mn[r, None].store(p_row.to(cutlass.BFloat16))
                        if cutlass.const_expr(self.smx == 0):
                            for c in cutlass.range_constexpr(N_OCHUNK):
                                acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * corr)
                        else:
                            corr_r[r] = corr
                    if cutlass.const_expr(self.psub != 0):
                        tq = self.pmark(PH_EX, tq, row_sum[nr_t - 1], "f", lane)

                # P (bf16) in the A-operand layout
                if cutlass.const_expr(self.smp == 0):
                    rP = _rmem_like(acc_S, cutlass.BFloat16)
                    rP.store(acc_S.load().to(cutlass.BFloat16))
                if cutlass.const_expr(self.psub != 0):
                    tq = self.pmark(PH_PK, tq, _words(rP)[cute.size(rP) // 2 - 1], "i", lane)
                rP_div = cute.logical_divide(rP.layout, (None, None, 2))
                rP_view = cute.make_layout(
                    ((rP_div.shape[0], rP_div.shape[2][0]), rP_div.shape[1], rP_div.shape[2][1]),
                    stride=((rP_div.stride[0], rP_div.stride[2][0]), rP_div.stride[1], rP_div.stride[2][1]))
                tOrS = cute.make_tensor(rP.iterator, rP_view)

                # O += P V, one O_CHUNK-column accumulator at a time (same k order per element); one ring
                # unit (cpu chunks) at a time.  B6s: used k16 slices only (slice k = entries 4k..4k+3 =
                # pair k); a skipped slice has P == 0 in every element of this warp's rows, so omitting it
                # adds nothing; per accumulator element the k order is unchanged
                n_pv = cute.size(tOrS, mode=[2])
                self.pacc(PH_SM, tp_m, lane)
                tp_p = self.ptime()
                for u in cutlass.range_constexpr(ns):
                    if cutlass.const_expr(self.ip_p == 0):
                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                        sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.smx == 2):
                        _rescale_chunks(acc_O_mn, corr_r, [u * cpu + cq for cq in range(cpu)])
                    if cutlass.const_expr(self.gate == "pv1" and u == 1):
                        if t == ntiles - 1:
                            # B18i GATE pv1: the epilogue's gate copy, issued here (the warp's sQ rows are
                            # dead since its last S-phase ldmatrix; no later FULL arrive in this item)
                            self.gate_stage(mGate, sq_b, r0, n, kvh, qsh_l[0] >> 2, qsh_l[1] >> 2, lane)
                    self.wait_full(ns + u, lane, bar_addr)
                    if cutlass.const_expr(self.pv_form == "dense"):
                        for cq in cutlass.range_constexpr(cpu):
                            for k in cutlass.range_constexpr(n_pv):
                                _mi_pv(mm, acc_O, tOrS, u, [cq], k)
                                if cutlass.const_expr(self.ip_p > 0 and cq * n_pv + k == self.ip_p - 1):
                                    self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                    sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.pv_form == "kc"):
                        for k in cutlass.range_constexpr(n_pv):
                            if cutlass.const_expr(k == self.kis):
                                self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                                sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_v = (pany & (1 << (4 * k))) != 0
                            while go_v:
                                _mi_pv(mm, acc_O, tOrS, u, cq_all, k)
                                go_v = again
                        if cutlass.const_expr(self.kis == n_pv):
                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t,
                                            sMask_t, sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                    if cutlass.const_expr(self.pv_form == "two"):
                        go_fv = npair >= self.vthr
                        while go_fv:
                            if cutlass.const_expr(self.smx == 1):
                                _rescale_chunks(acc_O_mn, corr_r, [u * cpu + cq for cq in range(cpu)])
                            for cq in cutlass.range_constexpr(cpu):
                                if cutlass.const_expr(self.smx == 3):
                                    _rescale_chunks(acc_O_mn, corr_r, [u * cpu + cq])
                                for k in cutlass.range_constexpr(n_pv):
                                    # B10s PV_PRE: step ip_p's V ldmatrix were issued before the refill
                                    ld_v = not (self.pv_pre == 1 and cq * n_pv + k == self.ip_p)
                                    if cutlass.const_expr(self.erel_p and cq == cpu - 1 and k == n_pv - 1):
                                        # B13w EREL: release the slot after the unit's last ldmatrix
                                        if cutlass.const_expr(ld_v):
                                            _mi_pv_load(mm, u, cq, k)
                                        self.release(ns + u, lane, bar_addr)
                                        _mi_pv(mm, acc_O, tOrS, u, [cq], k, load=False)
                                    else:
                                        _mi_pv(mm, acc_O, tOrS, u, [cq], k, load=ld_v)
                                    if cutlass.const_expr(cq * n_pv + k == self.ip_p - 1):
                                        if cutlass.const_expr(self.pv_pre == 1):
                                            _mi_pv_load(mm, u, self.ip_p // n_pv, self.ip_p % n_pv)
                                        if cutlass.const_expr(not self.stag and self.sp_p == 0):
                                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                        if cutlass.const_expr(self.sp_p > 0):
                                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb, 1)
                                        if cutlass.const_expr(self.stag):
                                            if whi == 0:
                                                self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                                sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                                gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                    # B12g SPLIT: the m = 1 half; STAG: warps 4-7's issue point
                                    if cutlass.const_expr(self.sp_p > 0 and cq * n_pv + k == self.sp_p - 1):
                                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb, 2)
                                    if cutlass.const_expr(self.stag and cq * n_pv + k == self.ip_p2 - 1):
                                        if whi != 0:
                                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            go_fv = again
                        go_hv = npair < self.vthr
                        go_v = again
                        while go_hv:
                            if cutlass.const_expr(self.smx == 1 or self.smx == 3):
                                _rescale_chunks(acc_O_mn, corr_r, [u * cpu + cq for cq in range(cpu)])
                            for k in cutlass.range_constexpr(n_pv):
                                if cutlass.const_expr(k == self.kis):
                                    if cutlass.const_expr(not self.stag):
                                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                    if cutlass.const_expr(self.stag):
                                        if whi == 0:
                                            self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                            sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                            gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                if cutlass.const_expr(self.stag and k == self.kis2):
                                    if whi != 0:
                                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                go_v = (pany & (1 << (4 * k))) != 0
                                while go_v:
                                    _mi_pv(mm, acc_O, tOrS, u, cq_all, k)
                                    go_v = again
                            if cutlass.const_expr(self.kis == n_pv):
                                if cutlass.const_expr(not self.stag):
                                    self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                                if cutlass.const_expr(self.stag):
                                    if whi == 0:
                                        self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                        sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                        gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            if cutlass.const_expr(self.stag and self.kis2 == n_pv):
                                if whi != 0:
                                    self.issue_unit(ns + u + ns - 1, t, ntiles, count, g, kvh, mKV, mURow, mUMask, sRow_t, sMask_t,
                                                    sRow_n, sMask_n, srow_addr, smask_addr, tidx, lane, bar_addr,
                                                    gmem_tiled_copy, tKsK, tKcK, z_dst, z_tok, kv_src, hsrc, hnb)
                            if cutlass.const_expr(self.erel_p):
                                self.release(ns + u, lane, bar_addr)     # B13w EREL: skip path, after the unit
                            go_hv = again
                    if cutlass.const_expr(not self.erel_p):
                        self.release(ns + u, lane, bar_addr)
                self.pacc(PH_PV, tp_p, lane)
                self.pcount(PH_NT, 1, lane)
            tp_e = self.ptime()
            if cutlass.const_expr(self.nxt >= 1):
                self.nx_ticket(nx_st, ctr_addr, tidx)     # B18i stage A: the next ticket, consumed later
            if cutlass.const_expr(not self.ref_commit):
                cute.arch.cp_async_commit_group()     # B12g: the refills' uncommitted copies
            cute.arch.cp_async_wait_group(0)

            # ---- epilogue: O / sum -> bf16 -> * sigmoid(gate) (fp32) -> bf16 --------------------
            # B12e: an item without tiles has no FULL wait: before the warp's sQ rows are reused (stage),
            # every thread's Q copies must be complete (ntiles is CTA-uniform)
            if cutlass.const_expr(self.epi == "stage"):
                if ntiles == 0:
                    cute.arch.barrier()
            ts_e = self.pmid(PH_E_W, tp_e, lane)
            nx_h8 = ((it_k + 1) & 1) * 8          # B18i NXT >= 2: sItem half of the next item
            if cutlass.const_expr(self.nxt >= 2 and self.nxi == "pre"):
                self.nx_order(nx_st, mOrder, nitems, wq0)
                self.nx_perm(nx_st, nx_m64, mPerm, mCount, mQ, nitems, n, wq0, lane)
                if cutlass.const_expr(self.nxt >= 3):
                    self.nx_meta(nx_st, nx_m64, mURow, mUMask, nitems, wq0, lane)
                self.nx_store(nx_st, nx_m64, sItem, sRow2, sMask2, mKV, nx_h8, nitems, bar_addr, wq0, lane, False)
            lane_e = lane          # B12e ELOC: the epilogue's lane / sQ base (see ELOC)
            sq_e = sq_b
            rA_e = rowA            # B12e EROW: the epilogue's query rows (see EROW)
            rB_e = rowB
            if cutlass.const_expr(self.epi != "seed" and self.erow == 1):
                rA_e = qsh_l[0] >> 2
                rB_e = qsh_l[1] >> 2
            if cutlass.const_expr(self.epi != "seed" and self.erow == 2):
                pwr = mPerm[g]
                wqe = cute.arch.warp_idx()
                rA_e = cutlass.Int32((pwr >> cutlass.Int64(wqe * 8)) & cutlass.Int64(0xF))
                rB_e = cutlass.Int32((pwr >> cutlass.Int64(wqe * 8 + 4)) & cutlass.Int64(0xF))
            if cutlass.const_expr(self.epi != "seed" and self.eloc == 1):
                lane_e = _laneid_v()
                sq_e = _opq32(sq_b)
            if cutlass.const_expr(self.epi == "stage" and self.gate != "pv1"):
                self.gate_stage(mGate, sq_e, r0, n, kvh, rA_e, rB_e, lane_e)
            if cutlass.const_expr(self.epi == "stage" and self.gate == "pv1"):
                if ntiles == 0:            # B18i GATE pv1: no last tile, so the copy is issued here
                    self.gate_stage(mGate, sq_e, r0, n, kvh, rA_e, rB_e, lane_e)
            inv_sum = _rmem(cute.make_layout(nrows_t), cutlass.Float32)
            for r in cutlass.range_constexpr(nrows_t):
                s = row_sum[r]
                s = s + cute.arch.shuffle_sync_bfly(s, offset=2, mask=-1, mask_and_clamp=31)
                s = s + cute.arch.shuffle_sync_bfly(s, offset=1, mask=-1, mask_and_clamp=31)
                inv = cutlass.Float32(0.0)
                if s > 0.0:
                    inv = 1.0 / s
                inv_sum[r] = inv
            ts_e = self.pstamp(PH_E_G, ts_e, inv_sum[nrows_t - 1], "f", lane)
            cO = cute.make_identity_tensor((MMA_M, D))
            if cutlass.const_expr(self.epi == "seed"):
                pwe = mPerm[g]     # B8r: MMA row m holds query row r0 + nibble(m >> 3) of the permutation
            fb = []                # stage: word k of O chunk c at fb[k & 1] + c * 16384 + xj[k >> 1]
            xj = []
            if cutlass.const_expr(self.epi != "seed"):
                gid = lane_e >> 2
                tq = lane_e & 3
                for j in cutlass.range_constexpr(8):
                    xj.append((j ^ gid) << 4)
                for hq in cutlass.range_constexpr(2):
                    q = rA_e
                    if cutlass.const_expr(hq == 1):
                        q = rB_e
                    fb.append(sq_e + ((q << 3) + gid) * 128 + tq * 4)
            if cutlass.const_expr(self.epi == "stage"):
                cute.arch.cp_async_wait_group(0)
                _syncwarp()        # every lane's gate copies visible to the warp
            ts_e = self.pmid(PH_E_GW, ts_e, lane)
            if cutlass.const_expr(self.nxt >= 2 and self.nxi == "mid"):
                self.nx_order(nx_st, mOrder, nitems, wq0)         # B18i stage B (the ticket has landed)
            rRw_last = None
            for c in cutlass.range_constexpr(N_OCHUNK):   # one O_CHUNK-column accumulator at a time
                for r in cutlass.range_constexpr(nrows_t):
                    acc_O_mn[c][r, None].store(acc_O_mn[c][r, None].load() * inv_sum[r])
                rO = _rmem_like(acc_O[c], cutlass.BFloat16)
                rO.store(acc_O[c].load().to(cutlass.BFloat16))
                if cutlass.const_expr(self.epi == "seed"):
                    tOcO = thr_mma.partition_C(cute.local_tile(cO, (MMA_M, O_CHUNK), (0, c)))
                    rG = _rmem_like(acc_O[c], cutlass.BFloat16)
                    rG.fill(0.0)
                    for i in cutlass.range_constexpr(cute.size(rG)):
                        crd = tOcO[i]
                        r = r0 + cutlass.Int32((pwe >> cutlass.Int64((crd[0] >> 3) * 4)) & cutlass.Int64(0xF))
                        if r < n:
                            rG[i] = mGate[r, kvh * 8 + (crd[0] & 7), crd[1]]
                    o_f = rO.load().to(cutlass.Float32)
                    e_g = cute.math.exp2(rG.load().to(cutlass.Float32) * NEG_LOG2E, fastmath=True)
                    rRes = _rmem_like(acc_O[c], cutlass.BFloat16)
                    rRes.store((o_f / (e_g + 1.0)).to(cutlass.BFloat16))
                    for i in cutlass.range_constexpr(cute.size(rRes)):
                        crd = tOcO[i]
                        r = r0 + cutlass.Int32((pwe >> cutlass.Int64((crd[0] >> 3) * 4)) & cutlass.Int64(0xF))
                        if r < n:
                            mOut[r, kvh * 8 + (crd[0] & 7), crd[1]] = rRes[i]
                else:
                    # B12e: the same gate values (0 for rows >= n) and the same per-element arithmetic;
                    # only how the bf16 pairs move differs (word k = values 2k, 2k + 1)
                    rG = _rmem_like(acc_O[c], cutlass.BFloat16)
                    rGw = _words(rG)
                    nw = cute.size(rG) // 2
                    for k in cutlass.range_constexpr(nw):
                        rGw[k] = _lds_b32(fb[k & 1] + c * 16384 + xj[k >> 1])
                    o_f = rO.load().to(cutlass.Float32)
                    e_g = cute.math.exp2(rG.load().to(cutlass.Float32) * NEG_LOG2E, fastmath=True)
                    rRes = _rmem_like(acc_O[c], cutlass.BFloat16)
                    if cutlass.const_expr(self.edv == 0):
                        rRes.store((o_f / (e_g + 1.0)).to(cutlass.BFloat16))
                    else:
                        # B18i EDV 1: the same IEEE quotients o / (e + 1): a checked straight-line candidate
                        # per element, the original division for the whole chunk unless all are proven
                        den = e_g + 1.0
                        rNum = _rmem_like(acc_O[c], cutlass.Float32)
                        rNum.store(o_f)
                        rDen = _rmem_like(acc_O[c], cutlass.Float32)
                        rDen.store(den)
                        rQt = _rmem_like(acc_O[c], cutlass.Float32)
                        oks = []
                        for i in cutlass.range_constexpr(cute.size(rQt)):
                            qi = _fdiv_q(rNum[i], rDen[i])
                            rQt[i] = qi
                            oks.append(_fdiv_ok(rNum[i], rDen[i], qi))
                        ok_all = _and_tree(oks)
                        if ok_all == 0:
                            _no_speculate()    # keep the branch: LLVM would otherwise speculate the divisions
                            rQt.store(o_f / den)
                        rRes.store(rQt.load().to(cutlass.BFloat16))
                    rRw = _words(rRes)
                    for k in cutlass.range_constexpr(nw):
                        _sts_b32(fb[k & 1] + c * 16384 + xj[k >> 1], rRw[k])
                    rRw_last = rRw[nw - 1]
                if cutlass.const_expr(self.nxt >= 2 and self.nxi == "mid"):
                    # B18i stages C / D / E between the O chunks (each one's loads landed during a chunk)
                    if cutlass.const_expr(c == 0):
                        self.nx_perm(nx_st, nx_m64, mPerm, mCount, mQ, nitems, n, wq0, lane)
                    if cutlass.const_expr(c == 1 and self.nxt >= 3):
                        self.nx_meta(nx_st, nx_m64, mURow, mUMask, nitems, wq0, lane)
                    if cutlass.const_expr(c == 2):
                        self.nx_store(nx_st, nx_m64, sItem, sRow2, sMask2, mKV, nx_h8, nitems, bar_addr, wq0, lane,
                                      False)
            if cutlass.const_expr(self.pitem != 0 and self.epi == "stage"):
                ts_e = self.pstamp(PH_E_C, ts_e, rRw_last, "i", lane)
            if cutlass.const_expr(self.nxu == 2):
                # B18i NXU 2: the next item's unit 0 / tile-1 metadata before the output stores
                _mbar_wait_r(bar_addr + 8 * (2 * ns), it_k & 1)
                self.nx_issue(mQ, mURow, mUMask, sItem, sRow2, sMask2, nx_h8, nitems, n, sq_e, rA_e, rB_e,
                              lane_e, tidx, bar_addr, z_tok, z_dst, kv_src, hsrc, hnb, srow_addr, smask_addr, 1)
            if cutlass.const_expr(self.epi == "stage"):
                _syncwarp()        # every lane's results staged
                self.out_store(mOut, sq_e, r0, n, kvh, rA_e, rB_e, lane_e)
            ts_e = self.pmid(PH_E_S, ts_e, lane)
            if cutlass.const_expr(self.nxu != 0):
                # B18i NXU: wait for warp 0's publication of the next item (META phase it_k), then issue
                # its first loads into this warp's (now dead) staging rows / ring slot 0 / metadata slot 1
                if cutlass.const_expr(self.nxu == 1):
                    _mbar_wait_r(bar_addr + 8 * (2 * ns), it_k & 1)
                _syncwarp()        # every lane's output-store reads of the staging rows done
                self.nx_issue(mQ, mURow, mUMask, sItem, sRow2, sMask2, nx_h8, nitems, n, sq_e, rA_e, rB_e,
                              lane_e, tidx, bar_addr, z_tok, z_dst, kv_src, hsrc, hnb, srow_addr, smask_addr,
                              0 if self.nxu == 1 else 2)
                ts_e = self.pmid(PH_NU, ts_e, lane)

            self.pacc(PH_EPI, tp_e, lane)
            tp_n = self.ptime()
            # ---- B4p: next work item ------------------------------------------------------
            if cutlass.const_expr(self.sched == "static"):
                w_round = w_round + 1
                w_b = bid
                if (w_round & 1) == 1:
                    w_b = self.num_sms - 1 - bid
                w_i = w_round * self.num_sms + w_b
            else:
                # every thread is past the item's barriers, so sItem is free; the barrier
                # publishes the new ticket
                if cutlass.const_expr(self.nxt == 0):
                    if tidx == 0:
                        sItem[0] = _atom_add_global(ctr_addr, 1)
                    cute.arch.barrier()
                    w_i = sItem[0]
                elif cutlass.const_expr(self.nxt == 1):
                    if tidx == 0:
                        sItem[0] = nx_st[0]       # B18i: the ticket taken at the epilogue start
                    cute.arch.barrier()
                    w_i = sItem[0]
                else:
                    # B18i: warp 0 stored the next item's half in its epilogue (stage E)
                    if cutlass.const_expr(self.nxb == 0):
                        cute.arch.barrier()
                    it_k = it_k + 1
                    w_i = sItem[(it_k & 1) * 8]
            self.pacc(PH_NEXT, tp_n, lane)
        self.pacc(PH_TOT, tk_0, lane)


# ----------------------------------------------------------------------------------------------
# Host wrapper (allocation, views, launch plumbing only)
# ----------------------------------------------------------------------------------------------
def _cute_tensor(t, dyn_modes, align=None):
    ct = from_dlpack(t, assumed_align=align) if align is not None else from_dlpack(t)
    for m in dyn_modes:
        ct = ct.mark_compact_shape_dynamic(mode=m, stride_order=t.dim_order(), divisibility=1)
    return ct


class Model(nn.Module):
    def __init__(self, chunk: int = 128, sched: str = "dynamic", layout: str = "head", nslot: int = NSLOT,
                 full: str = "async", issue: str = ISSUE, s_form: str = S_FORM, pv_form: str = PV_FORM,
                 pis: int = PIS, kis: int = KIS, dthr: int = DTHR, vthr: int = VTHR, zfill: str = ZFILL,
                 perm_rule: str = PERM_RULE, two_opt: int = PERM_TWO_OPT, prep: str = PREP_MODE,
                 pdl=PREP_PDL, early_out: bool = PERM_EARLY_OUT, perm_impl: str = PERM_IMPL,
                 s_pre: int = S_PRE, pv_pre: int = PV_PRE, w_pre: int = W_PRE, q_res: int = Q_RES,
                 ref_form: str = REF_FORM, ref_at: str = REF_AT, stag: str = STAG, stag_pis: int = STAG_PIS,
                 stag_kis: int = STAG_KIS, split: str = SPLIT, ref_commit: bool = REF_COMMIT,
                 epi: str = EPI, eloc: int = ELOC, erow: int = EROW, prof: int = 0, erel: int = EREL,
                 rel_form: str = REL_FORM, smx: int = SMX, lda: str = LDA, ldaq: str = LDAQ,
                 ldz: int = LDZ, smk: str = SMK, smd: int = SMD, smf: int = SMF, smp: int = SMP,
                 smi: int = SMI, sm3: int = SM3, sms: int = SMS, smn: int = SMN, smo: int = SMO,
                 psub: int = 0, nxt: int = NXT, nxi: str = NXI, nxp: int = NXP, gate: str = GATE,
                 pitem: int = 0, nxu: int = NXU, nxb: int = NXB, edv: int = EDV, kva: str = KVA) -> None:
        super().__init__()
        # B18i: per-item boundary options of the attention kernel (pitem: clock sub-brackets, prof builds)
        self._b18 = dict(nxt=nxt, nxi=nxi, nxp=nxp, gate=gate, pitem=pitem, nxu=nxu, nxb=nxb, edv=edv)
        self._b19 = dict(kva=kva)          # B19w: 64-bit KV gather-source form (see KVA)
        # B17s: softmax block forms of the attention kernel (psub: clock sub-brackets, prof builds only)
        self._b17 = dict(smk=smk, smd=smd, smf=smf, smp=smp, smi=smi, sm3=sm3, sms=sms, smn=smn, smo=smo,
                         psub=psub)
        # B15r: ldmatrix source-address forms of the attention kernel (ldz: diagnostic, see LDZ)
        self._b15 = dict(lda=lda, ldaq=ldaq, ldz=ldz)
        # B14c (B13w): K/V ring release options of the attention kernel
        self._b13 = dict(erel=erel, rel_form=rel_form)
        # B15c (B14m): MMA-unit instruction placement options of the attention kernel
        self._b14 = dict(smx=smx)
        # B12g: refill issue-cost options of the attention kernel; prof = 1 builds the clock profile
        self._b12 = dict(ref_form=ref_form, ref_at=ref_at, stag=stag, stag_pis=stag_pis, stag_kis=stag_kis,
                         split=split, ref_commit=ref_commit)
        # B13c: B12e's epilogue options of the attention kernel
        self._b12e = dict(epi=epi, eloc=eloc, erow=erow)
        self._prof = prof
        self._prof_buf = None
        # B11c: B10s's shared-memory operand traffic options of the attention kernel
        self._b10 = dict(s_pre=s_pre, pv_pre=pv_pre, w_pre=w_pre, q_res=q_res)
        assert perm_rule in PERM_RULES
        assert prep in PREP_MODES
        if prep != "seed":
            assert perm_rule == "full", "the B10p prep tail implements the 'full' permutation rule"
        if sched == "launch" and prep == "fused":
            prep = "split"                 # no work list to build
        self._prep_mode = prep
        if isinstance(pdl, bool):
            pdl = "chain" if pdl else "off"
        assert pdl in PDL_MODES
        if prep != "fused":
            pdl = "off"
        self._pdl_mode = pdl
        self._pdl = pdl in ("chain", "prep")   # UnionPrep trigger + OrderPerm wait at CTA start
        self._pdl_attn = pdl in ("chain", "attn")   # attention launched with PDL, waits after prologue
        assert zfill in ZFILL_MODES
        self._zfill = zfill
        assert sched in SCHEDS
        assert s_form in S_FORMS and pv_form in PV_FORMS
        self._s_form = s_form
        self._pv_form = pv_form
        self._pis = pis
        self._kis = kis
        self._dthr = dthr
        self._vthr = vthr
        self._sched = sched
        self._layout = layout
        self._nslot = nslot
        self._full = full
        self._issue = issue
        self._prep = _UnionPrep(pdl=self._pdl)
        self._order = _ItemOrder(layout)
        self._rowperm = _RowPerm(perm_rule, two_opt=two_opt, dthr=dthr, vthr=vthr)   # B8r
        # B10p: prep tail = ItemOrder + RowPerm in one launch ("fused") or RowPerm only ("split")
        self._operm = _OrderPerm(layout, with_order=(prep == "fused"), pdl=self._pdl, early_out=early_out,
                                 two_opt=two_opt, dthr=dthr, vthr=vthr, impl=perm_impl,
                                 trigger_end=(pdl == "attn"), trigger_start=(pdl == "chain"))
        self._compiled = {}

    def forward(self, q, kv, indices, positions, block_table, token_to_req, output_gate):
        n = q.shape[0]
        out = torch.empty((n, HQ, D), dtype=torch.bfloat16, device=q.device)
        if n == 0:
            return out
        q = q.contiguous()
        gate = output_gate.contiguous()
        if self._b12e["epi"] != "seed" and gate.data_ptr() % 16 != 0:
            gate = gate.clone()            # B12e: 16-B aligned gate rows for the staged copy (glue copy)
        idx = indices.contiguous()
        pos = positions.contiguous()
        bt = block_table.contiguous()
        req = token_to_req.contiguous()
        kv4 = kv.reshape(-1, 2 * HKV, D)  # one 1024-element row per token: [K0 | V0 | K1 | V1]
        # B19w: no buffer-size refusal; every device-side KV element / byte offset is formed in 64 bits
        # (row index widened before the multiply).  The kv row index itself (page * 1088 + token % 1088)
        # stays Int32 (urow, shared memory): physical pages < 1,973,790 (rows < 2^31, a 4.4 TB buffer).
        groups = (n + GROUP - 1) // GROUP
        count = torch.empty((groups,), dtype=torch.int32, device=q.device)
        urow = torch.empty((groups, UMAX), dtype=torch.int32, device=q.device)
        umask = torch.empty((groups, UMAX), dtype=torch.int64, device=q.device)
        order = torch.empty((groups * HKV,), dtype=torch.int32, device=q.device)  # B4p work list
        ctr = torch.empty((1,), dtype=torch.int32, device=q.device)               # B4p work counter
        perm = torch.empty((groups,), dtype=torch.int64, device=q.device)         # B8r row->warp slots

        c_q = _cute_tensor(q, (0,), 16)
        c_kv = _cute_tensor(kv4, (0,), 16)
        c_gate = _cute_tensor(gate, (0,))
        c_out = _cute_tensor(out, (0,))
        c_idx = _cute_tensor(idx, (0,))
        c_pos = _cute_tensor(pos, (0,))
        c_bt = _cute_tensor(bt, (0, 1))
        c_req = _cute_tensor(req, (0,))
        c_count = _cute_tensor(count, (0,))
        c_urow = _cute_tensor(urow, (0,))
        c_umask = _cute_tensor(umask, (0,))
        c_order = _cute_tensor(order, (0,))
        c_ctr = _cute_tensor(ctr, ())
        c_perm = _cute_tensor(perm, (0,))
        stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)

        key = (q.device.index,)
        if key not in self._compiled:
            num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            attn_op = _GroupedAttention(nslot=self._nslot, sched=self._sched, num_sms=num_sms,
                                        full=self._full, issue=self._issue, s_form=self._s_form,
                                        pv_form=self._pv_form, pis=self._pis, kis=self._kis, dthr=self._dthr,
                                        vthr=self._vthr, zfill=self._zfill, pdl=self._pdl_attn, **self._b10,
                                        **self._b12, **self._b12e, **self._b13, **self._b14,
                                        **self._b15, **self._b17, **self._b18, **self._b19,
                                        prof=self._prof_addr(q.device, num_sms))
            prep = cute.compile(self._prep, c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, c_ctr, stream)
            order_k = None
            if self._prep_mode != "fused" and self._sched != "launch":
                order_k = cute.compile(self._order, c_count, c_order, stream)
            if self._prep_mode == "seed":
                rowperm = cute.compile(self._rowperm, c_count, c_umask, c_perm, stream)
            else:
                rowperm = cute.compile(self._operm, c_count, c_umask, c_perm, c_order, stream)
            attn = cute.compile(attn_op, c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, c_order, c_ctr,
                                c_perm, stream)
            self._compiled[key] = (prep, order_k, rowperm, attn)
        prep, order_k, rowperm, attn = self._compiled[key]
        prep(c_idx, c_pos, c_bt, c_req, c_count, c_urow, c_umask, c_ctr, stream)
        if order_k is not None:
            order_k(c_count, c_order, stream)
        if self._prep_mode == "seed":
            rowperm(c_count, c_umask, c_perm, stream)
        else:
            rowperm(c_count, c_umask, c_perm, c_order, stream)
        attn(c_q, c_kv, c_gate, c_out, c_count, c_urow, c_umask, c_order, c_ctr, c_perm, stream)
        return out

    # ---- B12g: clock profile build (diagnostic; prof = 0 in every measured / evaluated build) -----
    def _prof_addr(self, device, num_sms):
        if not self._prof:
            return 0
        if self._prof_buf is None:
            self._prof_buf = torch.zeros((num_sms, ATTN_THREADS // 32, NPH), dtype=torch.int64, device=device)
        return self._prof_buf.data_ptr()

    def prof_reset(self):
        if self._prof_buf is not None:
            self._prof_buf.zero_()

    def prof_result(self):
        """Per-tile cycles of each phase per warp (sum over CTAs / tiles processed by that warp), plus
        the per-warp totals; warps 0-3 and 4-7 separately and together."""
        if self._prof_buf is None:
            return {}
        b = self._prof_buf.sum(dim=0).double().cpu()          # [8 warps, NPH]
        res = {}
        for lab, ws in (("all", range(8)), ("w0_3", range(4)), ("w4_7", range(4, 8))):
            tot = b[list(ws)].sum(dim=0)
            nt = float(tot[PH_NT])
            res[lab] = {"tiles_per_warp": nt / len(ws)}
            for ph, name in enumerate(PH_NAMES):
                if ph in (PH_NT,) or name.startswith("spare"):
                    continue
                res[lab][name] = round(float(tot[ph]) / max(nt, 1.0), 1)   # cycles per tile
        return res
