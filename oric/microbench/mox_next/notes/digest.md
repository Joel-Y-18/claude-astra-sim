# Digest of unread material (2026-12-27)

Only facts that are NOT in `routing_baselines/design.md` §5/§6/§8 or the benchmark repo's `DESIGN.md`.
Conventions: `P.cu:N` = `/home/joel/Main/Repos/claude-connectx-relay-msgrate-benchmark/mox_planner/mox_planner.cu` line N;
`guide:N` = `/home/joel/Main/Repos/my-astra-sim/algorithm-guide.tex` line N; `GE/` =
`claude-astra-sim/oric/microbench/generalized_expander/`; `RA/` = `.../round_allreduce/`.
**[inf]** marks my inference from reading code; everything else is stated in the source.
Provenance (AGENTS.md): every BATON number below is from the BATON-paper evaluation or historical
version notes (`GE/`, `paper_evaluation/`), none is a TLOS2 result.

## 1. `mox_planner/` (CUDA planner kernel)
### 1.0 What it is, and what is missing
- One file, three kernels, a set-based CPU reference for `mox`, and a timing driver. `DESIGN.md` of that repo
  does not mention it at all.
- The driver plans **one source's** T tokens per launch (defaults `--T 5120 --K 8 --epr 4 --src 0
  --reps 2000 --bs 64 --tpw 32,16,8,4,2,1`, P.cu:1302-1306). Workload = K distinct uniform experts per token
  (P.cu:1052); placement contiguous `e / epr` (P.cu:1032). **The same expert picks are reused for every
  source** under `--all-sources` (one `make_workload` call, P.cu:1367); only the hash seed differs per source.
- **No measured number is stored anywhere**: no timings, no tax/depth/busiest-link outputs in comments,
  scripts or logs. Only constants: log2 fit error 2.5e-6 (P.cu:143), "usually 1-3" tied candidates
  (P.cu:202), Makefile `ARCH=sm_80` A100 (CUDA 13, igum) / `sm_70` V100 (CUDA 12.8). The one timing in the
  knowledge base is design.md §9.6 ("user measured about 200 us per planning pass"). To get numbers the
  scripts must be re-run on a GPU (I did not; no ssh).
- Topology file: first line R, then `u v cost` per directed link (prep_topology.py:11). Costs must lie in
  **[0.25, 4]** (P.cu:960), narrower than the trainer's and RA-V5.5's clamp [0.1, 10].

| `topos/` | Source | R | d | Diameter | Pairs at 1/2/3/4 hops | Costs |
|---|---|---|---|---|---|---|
| 16d4 | `--random 16 4` ("the GPU target platform", prep_topology.py:9) | 16 | 4 | 3 | 27/54/19% | 1.0 |
| 16d8 | V5.5 K=8 table | 16 | 8 | 2 | 53/47% | 0.991-1.006 |
| 32d8 | V5.5 K=8 table | 32 | 8 | 2 | 26/74% | 0.989-1.007 |
| 64d8 | V5.5 K=8 table | 64 | 8 | 3 | 13/62/25% | 0.952-1.038 |
| 48d4 | `--random 48 4` | 48 | 4 | 4 | 9/23/43/26% | 1.0 (layer only, run_cmp.sh:7) |

### 1.a The three algorithms
**`--algo mox` (counter-free V5.5; `plan_kernel`, P.cu:212-442; one thread = one token).**
1. `e[k]` = K expert ids from global `idx` (issued first so the loads overlap the table copy, P.cu:238-242).
   Block copies tables to shared memory, `__syncthreads` (P.cu:244-254).
2. `Dm` = OR of `1 << s_er[e]`, minus s. `direct = Dm & nb[s]`: emit `(s,v)` in rank order.
   `H = {s} + direct`, `U = Dm - direct`, `N1 = OR nb[h]`, `N2 = OR m2[h]` over holders (P.cu:257-277).
3. Slots: the j-th non-direct destination (rank order) goes to slot j < KS; its `nb`, `m2` and 8 packed
   neighbour ids (`nbr8`) are cached in registers; empty slots point at s (P.cu:281-294).
4. `for it = 0; U; ++it`, `its = iter_seed(tseed, it)`:
   - **A** if `U & N1` (P.cu:304-331). Pass 1, branch-free over KS slots, no memory:
     `Delta(v) = popc(U & ~N1 & nb(v)) + popc(U & ~N2 & m2(v))`; keep a bitmask of slots tied at the max.
     Pass 2: for each tied v and each relay `r in H & nb(v)`: `key = race_key(its, id(j, port), c(r->v))`;
     smallest key wins. Emit `(r,v)`; `H |= v; U -= v; N1 |= nb(v); N2 |= m2(v)`.
   - **B** elif `U & N2` (P.cu:332-385). Pass 1, unrolled KS x D: for each slot v in `U & N2`, each port q
     with `m = nbr(v,q)` in N1: `Delta(v,m) = popc((U-v) & (nb(v)|nb(m))) + popc(U & ~N2 & (m2(v)|m2(m)))`
     (2 shared loads per pair); ties kept as bit `j*D+q` of a 64-bit mask. Pass 2: for each tied (v,m) and
     each start `u in H & nb(m)`: race with cost `c(u->m)+c(m->v)`. Emit `(u,m),(m,v)`; both join H.
   - **C** else (P.cu:386-421): `v* = argmax c3_cnt` (ties to lowest rank); one uniform draw over
     `c3_tot[v*]`, linear scan of integer weights `floor(2^16 / (c1+c2+c3))` (P.cu:171); emit 3 edges.
     Tables read from **global** memory (`__ldg`). `cb == 0` sets `ne = 255` (failure flag).
5. Output `nedge[t]` (uint8) and `edges[t*stride + i] = parent | child << 8` (uint16), attach order.
- **Differences from V5.5** (P.cu:4-14): Delta-first is kept; every projected-cost comparison becomes a
  sample with probability proportional to 1/cost. A samples the *joint* (v, r) among Delta-tied v (V5.5:
  min projected cost, then smallest v, then round-robin). B samples (v, m, u) by 1/(sum of two costs)
  (V5.5: lexicographic max, sum, ids). C keeps V5.5's v* rule, samples the path.
- **Race sampling** (P.cu:16-22, 141-164): `E = -log2(u)`, u from 24 hash bits, degree-6 polynomial with
  explicitly rounded float ops; `key = (bits(E*cost) >> 11) << 12 | id`; min key = exact sample by 1/cost.
  20 bits of score (relative resolution 2^-12) + 12-bit candidate id `j | port << 4 | uport << 8`.
- **Randomness** (P.cu:102-119): murmur3 `fmix32` chain `call_seed(seed, call, src)` (host) ->
  `token_seed(cseed, t)` -> `iter_seed(tseed, it)` -> per candidate. No state, so trees do not depend on
  thread layout or GPU; the check is GPU == `ref_tree` (P.cu:1075) edge for edge for every (tpw, bs).
- **Precomputed per source** (`Tables`, 33.9 KB, P.cu:75-90, built on host P.cu:1006): `nb[R]`, `m2[R]`
  (uint64), `c_in[R*16]` float, `nbr[R*16]` uint8, `nbr8[R]`, `erank[1024]` uint8, step-C tables
  `c3_off/cnt/tot[R]`, `c3_path[4096]`, `c3_w[4096]`, `lay[8]` BFS-layer masks from s, `noise[256]`.
  Shared memory per block: 7.7 KB (uint64 masks).

**`--algo ra` (RA-Steiner round 1; `ra_kernel`, P.cu:444-770).**
- 16 price copies, `y_c = exp(0.25 * N(0,1))` per (copy, link) by hash + Box-Muller (P.cu:475-482). **Base
  price is 1: the kernel takes no price input**, i.e. it is only round 1 ("later rounds only change the
  numbers", P.cu:460-461). Token t uses copy `t mod 16` (the Python code uses `(7919 s + t) mod 16`).
- **Prep blocks** (first `16 * ceil((R+1)/8)` blocks = 144 at R=64, P.cu:1240; `ra_prep_block` P.cu:497):
  block = (copy, row group), one warp per row. Rows 0..R-1: single-source shortest paths under
  `z = y(u->v)+y(v->u)` giving `dz[u][.]` and next hop `nh[u][.]`; row R: directed shortest-path tree from
  s under y (`par`). Bellman-Ford, double-buffered in shared memory, each lane owns targets `lane` and
  `lane+32` with its 8 neighbour ids/prices in registers; stops when `__any_sync` sees no change (cap R
  iterations). Writes `RaTables[c]` (22.6 KB per copy) to global, `__threadfence`, `atomicAdd(ready[c])`.
- **Plan blocks** (`ra_plan_block` P.cu:596): one copy per block. Thread 0 **spins** on
  `ready[c] >= epoch * groups`, then the block copies `dz` (16 KB), `nh` (4 KB), `par`, `y` to shared with
  `__ldcg`. Per token: terminals `tr[0..8]` (s + destinations); Prim on the metric closure from s (KT=9,
  fully unrolled, arrays in registers); expand MST edges in Prim order by walking `nh` from the new terminal
  to the first node already in the tree (walk twice: count, then write top-down), accumulating directed
  cost; then cost of the directed SPT cut to D (walk `par`); keep the cheaper; if SPT wins re-walk and
  overwrite. `nedge = ne | 0x80` if SPT won.
- No CPU reference: only tree validity is checked (P.cu:1377-1431), plus tax, depth, "SPT kept for x%".

**`--algo layer` ("layered" planner; `layer_kernel`, P.cu:772-917).** New algorithm, not in the guide.
- BFS layers from s (`lay[L]`). `top` = deepest layer with a destination. For L = top..2, for each node x
  of `(Dm | mid) & lay[L]` in key order (sequential, because `up`/`mid` change inside the loop):
  - free options `fr = (nb(x) & up) | (nb(x) & X & smaller_key(x))`: a tree node one layer up
    (destination or already chosen middle), or a same-layer tree node with a smaller key;
  - if none: tax hop, candidates = all neighbours one layer up; the chosen one becomes a middle
    (`mid`, `up`), and attaches itself when its layer is processed;
  - choose the candidate with the smallest price `c_in(u->x) * noise[hash(token, x, u) >> 24]`.
  Layer-1 nodes attach to s. Emission is a second pass, top-down in key order (parents first).
- Needs only link weights (no lookahead, no shortest paths, no `m2`); diameter up to 7; stride 64.
  Same block layout as RA plan blocks, no prep. Validity check only.

### 1.b Thread layout
- **mox**: one thread per token, `tpw` tokens per warp (lanes >= tpw idle), `bs` threads per block:
  `blocks = ceil(ceil(T/tpw)*32 / bs)` (P.cu:1227). Stated reason (P.cu:231-232): fewer tokens per warp
  "spreads the tokens over more warps (more schedulers busy, each warp waits for fewer tokens)", i.e. a
  warp runs in lock-step so every lane waits for the longest trip count and for both A and B branches.
  `run_cmp.sh` uses tpw 4 / bs 64 for mox and tpw 8 / bs 256 for ra and layer (presumably the best found
  **[inf]**). Every block re-copies all tables to shared memory.
- **ra**: `bs` must be 256 (P.cu:1242): a prep block is 8 warps = 8 rows. Prep blocks have the lowest block
  indices; "the whole grid fits on the GPU at once, so the wait cannot deadlock" (P.cu:493-495). Plan/layer
  blocks: `16 * ceil(ceil(T/16) / ((bs/32)*tpw))` (P.cu:1232), token `t = c + 16*(...)`.

### 1.c What is timed (P.cu:1486-1582); all for one source, T tokens, after 50 warm-up launches
| Column | Meaning |
|---|---|
| in-kernel span us | MODE-1 kernel: thread 0 of every block reads `%globaltimer` at entry and after a final `__syncthreads`; `atomicMin/Max` into `timer[0..1]`. **Last block end minus first block start**: GPU execution only, includes the table copy (and RA prep + spin-wait), excludes launch and queueing. Quantised to the timer resolution the program prints (`timer_resolution`, P.cu:926). |
| queued, events us | A `wait_flag` gate kernel holds the stream; event, planner (MODE 0), event are queued behind it; host sleeps 50 us, opens the gate. `cudaEventElapsedTime` = GPU time with the launch already paid. |
| launch+sync host us | `steady_clock` around launch + `cudaStreamSynchronize`, one kernel at a time (driver launch + wake-up). |
| b2b us | `reps` launches back to back between two events, divided by reps (throughput, launches pipelined). |
| RA: tables ready at | p50 of `timer[2] - timer[0]`: when the **last prep block finished**, relative to the first block start. Plan time is roughly span minus this **[inf]**. The comment at P.cu:1518 ("words 2,3: RA's plan kernel") is stale. |
- p10/p50/p90 over `reps`. `--prof` (mox only, MODE 2): per-token `clock64` cycles for tables / setup /
  loop and per-iteration A, B, C cycles and counts (P.cu:1564-1581). This is the tool to answer "what
  dominates" empirically.
- "blocks" column: for ra it excludes the prep blocks; for layer it prints the mox formula, not the
  launched count (P.cu:1561 vs 1259) **[inf: cosmetic bug]**.
- Quality lines: `edges/token`, `destinations/token`, `tax = edges/dests`, depth mean/max (ra, layer),
  `busiest link / mean link` over the checked sources (mean over R*d links; same picks at every source).

### 1.d Hard limits and what must change
| Limit | Where | Why | Change needed for degree 16-64, 128-1024 ranks |
|---|---|---|---|
| R <= 64 | `MAX_R` P.cu:65, 953 | every rank set is one uint64 (`nb`, `m2`, `lay`, H, U, N1, N2, slot masks in registers) | multi-word masks, W = R/64 = 2..16 words; slot masks (KS x 2 x W words) no longer fit registers |
| rank id <= 255 | `nbr`, `erank`, `c3_path`, `slots` bytes, output `parent \| child<<8` uint16, RA `nh`/`par` (255 = none, P.cu:549), layer `par[]` | uint8 ids | uint16 ids; output format 2 x uint16 |
| degree <= 8 (mox) | `nbr8` P.cu:80, 351, 1019; launch table P.cu:1273-1282 | 8 ports x 8 bits in one uint64; only (KS,D) = (8,4), (8,8), (16,4) are instantiated | read `s_nbr`; widen tie mask |
| KS x D <= 64 | `static_assert` P.cu:217 | step-B tie mask has one bit per (slot, port) | K=8, d=64 needs 512 bits, or a different tie representation |
| candidate id 12 bits | `cand_id` P.cu:169, `race_key` P.cu:163 | 4 bits each for slot, port, start port; 32-bit key | d=64 needs 6+6+3 bits: 64-bit key or less score resolution |
| degree <= 16 (tables) | `MAX_D` P.cu:66, 971 | `c_in`, `nbr` sized R x 16 | resize |
| degree <= 8 (ra, layer) | `RA_D` P.cu:465, 1348 | `y[R*8]`; prep keeps 2 x 8 neighbour ids + prices per lane in registers (P.cu:535) | d=64: 256 values per lane, not registers |
| K <= 8 (ra) | P.cu:1251 | `KT = 9` terminals, Prim arrays in registers | new instantiation |
| K <= 16 | `MAX_K` P.cu:67 | `e[16]`, 4-bit slot id | |
| R <= 64 (ra prep) | P.cu:532 | a lane owns targets `lane` and `lane+32`; one warp per row | more targets per lane or more warps per row |
| RA all-pairs tables in shared memory | P.cu:601-602 | `dz` R^2 floats + `nh` R^2 bytes: 20 KB at R=64 | 80 KB at R=128, 320 KB at 256, 5 MB at 1,024: must stay in global memory or gather only the K+1 terminal rows |
| `R*R % 16 == 0` (ra) | P.cu:1349 | 16-byte table copies | |
| RA price hash `c*4096 + u*64 + v` | P.cu:476 | assumes u, v < 64 | |
| diameter <= 3 (mox, ra) | P.cu:987, 1337 | step C only knows 3-hop paths from s | diameter-2 graphs need no step C at all |
| diameter <= 7 (layer) | `MAX_LAYERS` P.cu:70 | | |
| 3-hop paths from one source <= 4096 | `MAX_C3` P.cu:69, 1039; offsets uint16 | up to d(d-1)^2 paths: 392 (d=8), 3,600 (d=16), 30,752 (d=32) | |
| experts <= 1024 | `MAX_EXPERTS` P.cu:68, 1031 | `s_er` in shared | 4,096 at 1,024 ranks x 4 |
| edges/token | stride 3K (mox), 64 (ra, layer), P.cu:1350; `nedge` uint8, 0x80 = SPT flag, 0xff = sentinel | RA/layer trees can have R-1 edges | larger stride at R > 64 |
| cost in [0.25, 4] | P.cu:960 | | |
- **KS = 16 looks broken [inf]**: `slots` is one uint64 holding 8 bits per slot (P.cu:281, 289, 295), so
  slots 8..15 shift by >= 64. No script uses K > 8.
- **Shared-memory budget [inf]** for the mox tables (`nb`, `m2` = R*W*8 B each; `c_in` = R*d*4; `nbr`
  uint16 = R*d*2): R=128, d=32: 30 KB; R=128, d=64: 53 KB; R=256, d=16: 42 KB; R=1,024, d=64: 0.66 MB.
  The default static limit is 48 KB per block (larger opt-in limits exist on V100/A100/H100; check).
  Beyond roughly 256 ranks the tables have to be read from global memory (L1/L2 cache).
- **Step-B scan cost [inf]**: pass 1 touches KS x d (slot, port) pairs x 2 masks x W words: 128 word loads
  now, 2,048 at R=128/d=64, 16,384 at R=1,024/d=64 per B decision. It should be restructured (iterate
  frontier nodes, or spread one token over a warp).
- **Diameter 2 simplifies everything [inf]**: N2 is always the full set, so the `m2` tables, the second
  popcount of both Delta formulas and step C disappear; Delta(v) becomes `|U & ~N1 & nb(v)|`, which is
  exactly V5.2's "newly enabled one hop" score used by the HGX evaluator (§3). All 15 degree-64 graphs
  and 64d16 have diameter 2.

### 1.e Measured numbers: none in the directory (see 1.0)

### 1.f The layered planner's flags (`--lflags`, default 7; P.cu:96, 835-881; `run_flags.sh` sweeps 0,1,2,4,7)
- **1, per-token noise**: price = link weight x log-normal factor (sigma 0.25), one of 256 normal
  quantiles picked by a hash of (token, link). Without it every token with the same options takes the
  same cheapest parent (deterministic herding); it plays the role of RA's 16 perturbed copies **[inf]**.
- **2, random same-layer keys**: a same-layer parent must have a smaller key; keys are ranks rotated by a
  random offset per (token, layer), so chains have no cycles and "don't always point to low ranks"
  (P.cu:782-784). Without it low ranks relay more and their out-links load up **[inf]**.
- **4, tax-hop preference**: when x has no free parent, prefer a middle that is adjacent to a destination
  two layers up (or to s when L = 2), "whose own hop is then free" (P.cu:785-786). It avoids a second tax
  hop for the middle, so it reduces tax rather than balancing **[inf]**.
- No recorded results of the on/off runs.

### 1.g Per-token sequential depth [inf]
My estimates. Iteration counts come from a small Python emulation of the mox control flow (random ties
instead of the hash race; 5,120 uniform tokens, source 0, K=8, epr=4).
| Topology | dests | direct | edges | tax | A / B / C iterations per token | max | (v,m) pairs scored per B |
|---|---|---|---|---|---|---|---|
| 16d4 | 6.32 | 1.71 | 7.00 | 1.109 | 3.92 / 0.69 / 0 | 8 | 5.0 |
| 16d8 | 6.33 | 3.37 | 6.34 | 1.002 | 2.94 / 0.02 / 0 | 6 | 12.1 |
| 32d8 | 7.10 | 1.81 | 7.68 | 1.081 | 4.72 / 0.58 / 0 | 8 | 12.9 |
| 64d8 | 7.55 | 0.96 | 9.79 | 1.296 | 4.35 / 2.24 / 0.000 | 8 | 9.7 |
(64d8 matches V5.5's 9.78 edges/token and 1.295 tax, and the V5.4 note of 9.75 actions per step-B decision,
guide:771-772. Step C needs every remaining destination 3 hops from s: about 1 token in 10^5 on 64d8.
Race candidates per decision: A 1.6-5.0, B 4.3-26.)
- **mox**. Per iteration: A = 8 slots x 2 popcounts in registers, then 1-3 race keys (each 2 `fmix32` +
  7-term polynomial, about 30 ops, 1-2 shared loads) + 2 shared loads to update: about 100-150
  instructions, 3-6 shared loads. B = pass 1 over up to 64 (slot, port) pairs with 2 shared loads + 2
  popcounts each (skipped per inactive slot): about 400-600 instructions and 50-90 shared loads, 3-5x an A
  iteration. Per token on 64d8: about 6.6 iterations, roughly 1,500 instructions, 150-200 shared loads,
  10 global stores. **Dominant terms: (1) step-B pass 1; (2) warp divergence**: a warp runs max-over-lanes
  iterations (8) and executes A and B bodies one after the other whenever lanes disagree, which is why small
  tpw helps; **(3) the per-block table copy**: (3R + 2Rd + experts) = 1,472 global-load/shared-store pairs
  per block on 64d8, i.e. 23 per thread at bs 64. With tpw 4 / bs 64 there are 640 blocks, so about 184
  table-element copies per planned token, comparable to the planning work itself.
- **ra**. Per token: Prim = k-1 (about 7.5) sequential steps x 8 independent shared loads; path expansion
  about 2 x 10 dependent `nh` loads + 2 loads per edge for the price; SPT walk about 10 dependent `par`
  loads (x3 when it wins): about 150-200 shared loads, a dependent chain of 40-50, 600-900 instructions.
  The span is probably dominated by what precedes it: 16 x 65 Bellman-Ford rows (each iteration 16
  shared loads + `__syncwarp`, until convergence), the spin-wait, and each plan block copying 22 KB of
  tables with L1 bypass. "tables ready at" isolates the prep part.
- **layer**. Sequential over the nodes to attach (6.6 non-direct destinations + about 2 middles on 64d8),
  each with 1 mask load and 1-4 candidates x (hash + 2 shared loads); tax hops add one mask load per
  candidate: about 300-400 instructions, 40-60 shared loads, plus a second pass for emission through a
  64-byte per-thread `par[]` array. The header comment says the depth is "the number of layers"
  (P.cu:775-776), but inside a thread it is the number of attached nodes. Fixed costs (table copy incl.
  512 costs + 256 noise entries, launch) likely exceed the per-token work.

## 2. `algorithm-guide.tex` (what design.md §5/§6 does not say)
**Version and categories.** MoX = BATON; canonical = V5.5; commit `addb750` (17 Sep 2026), branch `mlsynth`
(guide:137-187). Paper label -> code category (guide:167-179): Switch = `switch`; Min-Hop =
`expander_no_opt` (`regular_generalized`); BW-Tax = `expander_bw_tax_only` (`lookahead_distance_reduction`:
same trees + lookahead, all ties by round robin, no counters, no costs); MoX =
`expander_weighted_tree_load_balancer`. BW-Tax minus MoX isolates load balancing; Min-Hop minus BW-Tax
isolates the trees (guide:804-807). Switch model: per-pair aggregated messages, 1,000 KiB packets, random
queue order, 100 GB/s ports.

**Evaluated configurations** (guide:363-410): R in {16, 32, 64}, d = 8, 4 experts/rank, K in {8, 10, 12},
T = 5,120 (training) or 64-256 (inference); expert = 6hI FLOPs, I = 2,048, roofline 800 TFLOP/s, 1.6 TB/s.
Graphs: C16(1,2,3,4) and C32(1,2,8,13) + diameter-2 swaps; 64 = random 8-regular + 50,000 swaps.

**Headline numbers** (BATON-paper evaluation; 64-rank expander rows use one seed):
- 64 ranks, K=8, T=5,120, uniform, dispatch only (historical matrix, weights trained on the same seed):
  V5.0 round robin 9.16 ms (tax 1.387, max/avg 1.19); V5.1 9.12; V5.2 lookahead 9.09 (tax 1.294, max/avg
  1.27); V5.4 counters 8.07 (1.124); **V5.5 7.41** (1.033); switch 6.02
  (`GE/versions/v5_5_*/README.md`, `GE/DECENTRALIZED_ROUTING_TRAINING_RESULTS.md:91-126`).
- Held-out file traffic, 64 ranks, dispatch, uniform-trained MC16 x 10,000 tables: K=8 MoX 8.02 ms =
  1.22x switch (6.57); degree 16 (16 x 6.25 GB/s, graph diameter 2): 6.98 ms = 1.06x; K=10: 1.16x vs
  1.03x; K=12: 1.10x vs 1.02x. Degree-16 BW-Tax without balancing is still 1.34x-1.61x
  (`paper_evaluation/RESULTS_64_DEGREE_COMPARISON.md`). The tree builder is unchanged at degree 16.
- Full MoE overhead vs switch at K=8, 16/32/64 GPUs: MoX 0.6 / 3.0 / 15.1%; BW-Tax 7.8 / 11.6 / 30.2%;
  Min-Hop 43.6 / 68.8 / 101.1% (`paper_evaluation/CANONICAL_TRAINING_FIGURES.md:120-126`).
- Tree shape at 64 ranks (guide:774-777, V5.5 notes): 9.78 edges/token and mean max depth 5.55, worst 11
  at K=8; 12.93 edges, 6.23, 13 at K=12; 18.5 edges, depth up to 16 at K=20.
- Cost tables (guide:851-895): all 12 within about +-5% of 1 (64d8 K=8: [0.952, 1.038]; 16d8 K=10 exactly
  uniform; 64d16: [0.989, 1.013]); "most of the balancing is done by the per-source counters". Training
  takes about 23 s for 64 ranks in Python; budgets of 500-10,000 tokens/rank agree within 1%.

**Design lineage** (guide:321-345, `GE/versions/README.md`, version READMEs):
| Version | Added | Outcome |
|---|---|---|
| V1-V2 | relay probabilities per candidate subset (LP), then one weight per link | what the paper's §2.2-2.3 text describes (U1) |
| V4.0-4.2 | staged piggyback: direct first, every reached destination may relay | |
| V5.0 | paths up to 3 hops, complete-path round robin | 64-node baseline |
| V5.1 | trained weights for one-hop relay choices only | tiny: only 5.0% of one-hop deliveries (1.8% of bytes) have >= 2 relays |
| V5.2 | lookahead: prefer actions that enable new one-hop deliveries (V5.4 on: total distance reduction) | removes 24% of excess bytes |
| V5.3 | expert compute + reverse-tree combine | |
| V5.4 | source-private counters on all directed links | max link -11.7% vs V5.0 at K=8 |
| **V5.5** | static trained cost x counter | canonical |
| V5.6 | direct destinations may be re-parented through a reached relay, interleaved with indirect routing | rejected: confounded (routes with >= 3 relay choices fell from 129,129 to 18,859); 16 nodes recorded traffic 5.65 ms vs V5.5 5.21 |
| V5.7 | same, but all direct destinations first | negative: 5.66 ms, max/avg 1.217 vs 1.121. Re-parented direct traffic of different sources piles on one link (edge 8->7: 1,436 direct + 1,517 re-parented): private counters cannot see each other |
| V5.8 | V5.7 + static "expected global background" per link added to the counter | 5.37 ms, 1.155: better than V5.7, still 3.1% slower than V5.5 |
| V6.0-6.2 | degree-64 supernodes (see §3) | V6.2 archived: predates the canonical uniform-trained weights |

**Stated properties** (guide:747-789): tree invariant (each rank at most once, one parent); `|T| = |D| +
tax hops <= 3K` (A adds 0, B adds 1, C adds 2); at most `|D| - direct` iterations; A scores O(|U|), B
O(|U| d); deterministic given picks and costs; depth is not bounded by the diameter.

**What the online collective needs from a planner** (guide:1246-1347, 1430-1500):
- Per token: edge array `tree[T, 3K, 2]` uint16 + `nedge` (uint8 in the header); a root record (root's
  children in tree order, local experts, `pending`); the token's contribution to the count vector
  `q = [q_in | q_out | q_acc | q_dst | q_exp]` of length 4R + N_exp (one in/out count per tree edge; one
  accumulator count per tree node with >= 2 combine contributions; one per destination; one per expert).
- The **dispatch header carries the whole tree** as (parent, child) pairs in construction order: about
  `16 + 6K + 4*nedge` bytes (about 100 B at K=8), at most `16 + 18K`. A destination bitmap is not enough
  because it cannot say which holder is the parent. A receiver's children = pairs whose parent is itself,
  in list order; `cidx` (uint8) = position among the sender's children. So a planner must output a tree
  with each rank at most once and edges ordered parent-before-child; RA/layer trees can exceed 3K edges,
  which changes the header and buffer bounds **[inf]**.
- **Count exchange** (P2): one sum all-reduce of 4R + N_exp int32 (2,048 B at R=64) after planning and
  before any injection. It sizes/validates buffers, detects completion, and is the barrier that separates
  calls (Prop. 1), so planning time is on the critical path of every call. Capacities are preallocated at
  about 1.5-2x T x mean edges.
- **Why sequential**: counters `n[R, d]` and the step-A round-robin cursors (keyed by destination and
  candidate-relay mask) are reset per call and updated per token; token t reads the state left by tokens
  0..t-1 (guide:2051-2056). Exact agreement also needs token order, sorted iteration and double precision.

**§4 bottlenecks** (guide:2032-2091; estimates): (1) message rate: about 50,000 messages per rank per
direction per call, 6.8 M msg/s to match the simulated 7.4 ms; (2) planning: 0.5 us/token "plausible but
unmeasured" = 2.6 ms, a third of dispatch; (3) depth 11-13, each hop >= 1.15 us + 0.5 us; (4) combine
joins wait for the slowest child; (5) forwarding competes with expert GEMMs; (6) the all-reduce barrier;
(7) skew: costs trained on uniform traffic, counters see one source (paper's skew study only to CV 0.36
on 16 ranks); (8) scale: diameter <= 3 is assumed; degree 8 reaches at most 457 ranks within 3 hops.

**§4 alternatives** (guide:2178-2281): planning: counter-free sampling (+8.2% / +5.1% full-MoE time on 32
ranks, §3 below), chunked counters against a snapshot (not evaluated), pipelined planning (inject as
planned; needs another barrier), GPU planning (a warp per token). Metadata: subtree-only headers, port
encodings (about 2 B/edge), recomputation at relays with a shared seed (possible only for a counter-free
planner). Routing policy: depth-aware objective, non-minimal detours when they lower the max projected
cost, periodic re-training of costs from observed loads, stale global counters. Topology: endpoint
aggregation or diameter 2 "removes step C altogether".

**Paper vs code uncertainties worth remembering** (guide:2099-2176): U5 the repo never reports how much of
MoX's gain over BW-Tax comes from the uniform-trained costs rather than counters alone; U6 saved ASTRA
results used older MC16 x 10,000 tables (max-load difference <= 0.75%); U7 64-rank expander points use
one seed, some Min-Hop and all degree-16 full-MoE values are constructed; U10 BoardFly: 256 boards, 1,024
experts, costs trained on the *measured* distribution (lr 0.2, 512 tokens, 5 iterations), analytical
only, no 4,096-expert run; U13 destinations beyond 3 hops are silently dropped.

## 3. High-degree and large topologies in `GE/`
**Graphs on disk** (15 MB in `GE/generated/`):
| Path (under `GE/generated/` unless noted) | Nodes | Degree | Diam. | Format |
|---|---|---|---|---|
| `hgx_degree64_optimized/optimized_{128,256,512,1024,2048}n_64d_seed{64001,64002,64003}.json` (+ `manifest.json`) | 128-2,048 | 64 | 2 | dict; `"adjacency"`: list of N sorted neighbour lists; metadata keys (construction, spectral gaps, pair fractions). 87 KB to 1.5 MB each |
| `optimized_64n_16d_swaps50000_seed20260626/*_graph.json`, `*_routes.json` | 64 | 16 | 2 | graph: `{"adjacency": {"0": [...]}, "metadata"}`; routes: `{"routes": {src: {dst: [{hops, path, weight}]}}}` (2.1 MB) |
| `optimized_64n_8d_swaps50000_seed20260626/` (same two files) | 64 | 8 | 3 | as above |
| `random_64n_8d/` | 64 | 8 | 3 | as above |
| `RA/results/analytic/topologies/expander_128n_8d_seed20261130.json` | 128 | 8 | 4 | `{n, degree, seed, generator, edges: [[u,v],...]}` |
| `boardfly/generated/boardfly_256b_32g_seedb04df17.json` | 256 | 12 nbrs / 16 cables | 3 | see §4 |
- Constructions (`GE/HGX_DEGREE64_SCALING.md:65-85`): 128/256/512 = rook graphs + off-axis Cayley links;
  1,024 = random regular graph repaired to diameter 2 by targeted swaps; 2,048 = GF(32) biaffine incidence
  graph + cliques + a perfect matching; then diameter-preserving swaps keeping the best sampled spectral gap.
- Direct-pair fraction = 64/(N-1): 50.4 / 25.1 / 12.5 / 6.3 / 3.1%. The random 64-regular graphs of V6.0 are
  **not saved** (regenerated by `nx.random_regular_graph(64, N, seed)`); they have diameter 2 up to 256
  nodes and 3 from 512 (three-hop pairs <0.02% / 1.4% / 12.7% at 512 / 1,024 / 2,048).
- Trained V5.5 tables exist only for 16d8, 32d8, 64d8, **64d16** (`GE/weights/v5_5_mc1_t1000/selected/`),
  and BoardFly. None for degree 32/64 or beyond 64 nodes. No graph at degree 32; none with 128-1,024
  nodes at degree 16 or 32.

**V6.0 / V6.1: how they were run** (`GE/evaluate_hgx_degree64_scaling.py`, 561 lines).
- **Not the V5.5 builder.** A separate evaluator with Python-int masks (no rank limit). Node = an 8-GPU
  HGX server with pooled degree 64 and 32 experts; one external copy per destination server.
- Policies: complete-path round robin and **V5.2 "newly-enabled-one-hop" lookahead**: score = number of
  remaining destinations that become adjacent to the holder set; ties by a per-source cyclic cursor.
  No counters, no costs, **no per-link loads**: only external byte tax (hops / switch copies).
- Workload: uniform, <= 128 sampled source servers x 64 tokens, K = 8 and 10, 3 graph seeds.

| Servers (GPUs) | Tax K=8: min-hop / RR / lookahead | Lookahead K=10 | Optimised diam-2 graphs, K=8 | Non-direct destinations needing a tax hop (K=8) | Candidates scored per token |
|---|---|---|---|---|---|
| 128 (1,024) | 1.496 / 1.005 / **1.004** | 1.001 | 1.004 | 0.9% | 12.7 |
| 256 (2,048) | 1.747 / 1.118 / **1.086** | 1.052 | 1.086 | 11.5% | 88 |
| 512 (4,096) | 1.876 / 1.381 / **1.222** | 1.172 | 1.222 | 25.4% | 157 |
| 1,024 (8,192) | 1.951 / 1.627 / **1.375** | 1.318 | 1.373 | 39.8% | 166 |
| 2,048 (16,384) | 2.097 / 1.795 / **1.554** | 1.486 | 1.583 | 60.2% | 133 |
(Tax columns 2-3: random graphs. Tax-hop share and candidates are for the lookahead policy on the optimised
diameter-2 graphs: `GE/RELAY_CHOICE_DISTRIBUTIONS.md:48-56`, `GE/results/hgx_degree64_optimized_scaling_summary.csv`.)
- "Relay richness" d^2/N (32, 16, 8, 4, 2) predicts the tax; richness about 16 needs degree 46 / 64 / 91 /
  128 / 182 at 128 / 256 / 512 / 1,024 / 2,048 nodes (`HGX_DEGREE64_SCALING.md:141-151`).
- Multiple relay choices are rare at scale: at 1,024 servers 58.6% of non-direct destinations have exactly
  one reached relay and 1.6% have two or more, "which explains why trained one-hop weights have little
  opportunity" (`RELAY_CHOICE_DISTRIBUTIONS.md:78-84`).
- Diameter 2 is not sufficient: the 2,048-node optimised graph is worse (1.583 vs 1.554) because direct
  pairs have 11.0 common neighbours and non-adjacent pairs only 1.68 (46.8% have exactly one relay).
- Stated limitations: byte ratios only, no link-load spread, uniform traffic, NVSwitch transit not modelled.

**V6.2 (archived, `GE/hgx_file_evaluation/README.md`, `run.py`).** The real generator
`compute_per_token_routing` on the optimised graphs (seed 64001), 128-1,024 nodes, with **V5.4**
(`source_local_edge_balance_lookahead`: counters, no costs), `max_hops=3`, route files containing only
the direct neighbours, file traffic (64 source profiles repeated, experts tiled and permuted,
`extrapolate_external_experts=True`), 512 tokens per node. The tree builder was not changed.
| Nodes | Byte tax | max/avg link: BW-Tax | max/avg link: V5.4 counters | "Fast host time" of the V5.4 row |
|---|---|---|---|---|
| 128 | 1.0044 | 2.35 | 1.74 | 2.9 s |
| 256 | 1.0864 | 1.80 | 3.44 | 20 s |
| 512 | 1.2217 | 1.61 | 3.86 | 78 s |
| 1,024 | 1.3720 | 1.57 | 4.27 | 224 s |
(If that time is all tree building, it is 45 / 156 / 296 / 427 us per token in Python **[inf]**.)
- **Private counters made global spread worse from 256 nodes up** at 512 tokens/node; attributed to
  correlated choices of sources sharing 64 profiles. It is strongly sample-count dependent: at 256 nodes
  max/avg 3.44 / 2.30 / 1.68 at 512 / 1,024 / 2,048 tokens; at 128 nodes 1.74 / 1.51 / 1.32 / 1.20 up to
  4,096 tokens. At 512 tokens a link carries only about 60-90 copies, so sampling noise is large **[inf]**.
- ASTRA full MoE: 128 nodes V5.4 0.307 ms vs switch 0.205 (1.50x; BW-Tax 1.93x); 256 nodes V5.4 2.81x
  (worst category).
- Only V5.5 run at this scale: 128 nodes, K=8, costs trained **on the evaluated seed** (2 updates):
  max/avg 1.74 -> 1.43, 0.307 -> 0.262 ms (1.28x switch). Proof of concept only; artifacts were deleted.

**Counterless weight sampling, 32 GPUs** (`GE/counterless_weight_sampling_32/README.md`).
Policy `stateless_weighted_sampling_lookahead`: same Delta-first objective, same frozen 32d8 K=8 table, no
counters; among Delta-tied actions sample the joint destination/relay with P proportional to 1/(sum of
static link costs on the path). 32 GPUs, 128 experts, T=5,120, K=8, 3 seeds, full MoE in ASTRA-sim.
| Traffic | Switch | MoX with counters | Sampling | Paired penalty | Tax (both) | max/avg link: counters -> sampling |
|---|---|---|---|---|---|---|
| Recorded file | 17.23 ms | 17.73 (+3.0%) | 19.19 (+11.4%) | **+8.2%** | 1.0818 / 1.0817 | 1.106 -> 1.242 |
| Uniform | 15.48 ms | 16.19 (+4.6%) | 17.01 (+9.9%) | **+5.1%** | 1.0818 / 1.0817 | 1.029 -> 1.103 |
Removing counters changes placement, not tax. This is the policy the CUDA `mox` kernel implements, so
its quality cost at 32 ranks is already known; no such ablation exists at 64 ranks or on other graphs.

## 4. BoardFly-256
- **File** `oric/microbench/boardfly/generated/boardfly_256b_32g_seedb04df17.json` (generator
  `boardfly/generate_boardfly_graph.py`, seed 0xb04df17). Keys: `boards` (id, group, local_board),
  `cables` (2,048 physical, 3.2 Tbps each, `scope`), **`edges`** (1,536 board pairs with `multiplicity`
  1 or 2, `capacity_tbps`, `cable_ids`, `scope`), `adjacency`, `metadata`.
- **Construction** (`boardfly/README.md:38-67`): 32 groups x 8 boards (a board = 4 TPUs abstracted into
  one endpoint). Inside a group: K8 plus a random 4-regular second layer, so 11 internal cables per
  board to 7 peers. Between groups: K32 plus a random 9-regular second layer, so 40 external cables per
  group, exactly 5 per board, never two from one board to the same group; a second cable between two
  groups normally lands on different boards.
- Result: 12 distinct neighbours, 16 cables per board; 1,024 single + 512 double board pairs = 3,072
  arcs; diameter 3 with **4.7 / 32.3 / 63.0%** of pairs at 1 / 2 / 3 hops (my count from the file).
  1,280 directed inter-group cables (31.25% of capacity) carry 57-60% of hop-bytes and hold the busiest
  cable in every policy and K (`boardfly/results/dispatch_5k/README.md`).
- **Multiplicity = capacity**: `analytic_eval.load_topology` (`RA/analytic_eval.py:140-157`) sets
  `cap[(u,v)] = multiplicity`; load is judged as L / m (perfect striping).
- **Weights** (`boardfly/run_dispatch_evaluation.py:145-232`): same loop as the expander trainer but
  initial `log c = -log(multiplicity)`, relative load L/m against the mean per physical cable,
  re-centring weighted by multiplicity, clamp [0.05, 20], **lr 0.2, 5 updates, 512 tokens/board, one
  seed 0x0badf00d, file traffic (256-expert matrix tiled to 1,024 experts)**, best iterate kept. So they
  are distribution-specific, unlike the uniform-trained expander tables. Saved per K in
  `boardfly/results/dispatch_5k/k{8,10,12}/weights/weighted_tree_k*.json`; K=8 costs span 0.49-2.62,
  training max/avg went 2.20 -> 2.04 after the first update.
- **Repo's own result** (K=8, T=5,120, one seed; max cable load normalised to Min-Hop): Min-Hop 1.000
  (tax 2.58), BW-Tax 0.723 (tax 1.727), MoX 0.585 (tax 1.728). Inter-group max/avg 1.34 -> 1.13; overall
  max/avg stays near 2.1 because lightly loaded intra-group cables pull the mean down.

## 5. `RA/docs/HANDOFF.md` and report sections
**BoardFly in the round-based setting** (T=256 per board, K=8, seed 0xdeadbeef, 65,536 tokens, 7.89
destinations per token; `RA/report/generated/analytic_table.tex`, `analytic_numbers.tex`):
| Quantity (max relative load / certified LB = 291) | Value |
|---|---|
| V5.5 (trained costs) | 1.707 |
| RA-V5.5 best of N = 2 / 4 / 16 all-reduces (eta 0.5; eta 1 oscillates) | 1.707 / 1.676 / 1.676 (**-1.8%**) |
| RA-Steiner fast, sampled routing after 4 / 8 / 16 / 32 | 1.662 / 1.576 / 1.449 / 1.446 (**-15.3%**) |
| RA-Steiner fast, time average after 32 | 1.353 (= best known upper bound on the LP optimum) |
| RA-Steiner first round (uniform prices) | 2.02; single-round width 5.97 (RA-V5.5 rounds: 1.75) |
| LP dual bound / in-degree floor | **1.81** (64 nodes: 1.09; 128 nodes: 1.33) |
| Extra copies (tax): V5.5 / RA-Steiner fast | **72.8% / 124.5%** (64 nodes: 29.5% / 43.9%; 128: 59.2% / 72.9%) |
**Why V5.5 converges poorly there** (`RA/report/sections/analytic.tex:108-119`, HANDOFF §6):
1. The bottleneck is an inter-group cable (also in the MoX paper's Fig. 5). 63% of pairs are 3 hops apart
   and a board has only 5 external cables, so even the optimum is 1.81x the port-level floor.
2. V5.5 minimises tax first; weights only choose among equal-tax relays, and re-weighting equal-tax
   choices cannot move load off the group cut. RA-V5.5 therefore gains 1.8% where it gains 9% at 64 nodes
   and 21% at 128.
3. RA-Steiner is allowed to pay tax (124.5% vs 72.8%) and gets 15% lower. An optimised *unicast* split
   also matches V5.5 there (1.70 vs 1.71, design.md §9.3).
4. "This mechanism is inferred and not yet tested" (HANDOFF:267-269). The exact oracle was never run
   on BoardFly (1-3 minutes per round, 0.5 ms/token on 4 threads at 256 nodes), so the LP optimum is only
   known to lie in [1, 1.353] x LB: "a large gap remains for every algorithm".
5. Practical: Python V5.5 costs 260-520 us/token on BoardFly (17-34 s per pass), and the C port `v55c` is
   limited to 128 ranks (design.md §8), so BoardFly rounds need a wider-mask port **[inf]**.
6. The report's suggested next step: RA-V5.5's online weights + a builder that may trade tax for balance.

**Planning-time model** (`RA/report/sections/planning.tex`, `extra_analysis.py`; a projection):
- V5.5 online = 1 planning pass + 1 all-reduce (the count exchange); RA-V5.5 with R rounds = R passes + R
  all-reduces (the last can carry the counts). Extra rounds pay only while the routing gain exceeds
  (R-1) x (pass + all-reduce).
- Assumed pass time: sequential C++ 0.5 us/token (range 0.2-1; Python measured 122 us/token at 32 ranks);
  parallel CPU = T x 0.5/16 + 5 us fork-join; GPU = **8 us flat** (range 5-15), independent of T.
| T | Sequential | 16 cores | GPU |
|---|---|---|---|
| 64 | 32 us | 7 us | 8 us |
| 256 | 128 us | 13 us | 8 us |
| 1,024 | 512 us | 37 us | 8 us |
| 5,120 | 2,560 us | 165 us | 8 us |
- Projected RA-V5.5 gain vs online V5.5 at the best R: free planning -0.8 to -5.3%; GPU 0 at 16 ranks with
  T <= 256, -0.6 to -1.1% at 16 ranks with T >= 1,024, -1.1 to -2.1% at 32 ranks; parallel CPU <= 0.5%
  except 32 ranks T=64 (-2.5%); sequential: never (a pass is 12-17% of the MoE block).
- **The 8 us GPU assumption is 25x below the user's later measurement (about 200 us)**; with 200 us per
  pass the GPU column becomes roughly the parallel-CPU column at T = 5,120 and worse below **[inf]**.
- Both parallel versions "need per-source counters to be dropped or split"; in RA rounds >= 2 the
  all-reduced global loads can replace them (planning.tex:15-17).

**Other facts not in design.md**
- Why RA-Steiner lags on expanders (`discussion.tex:26-47`): herding (a single round reaches 2-6x the
  bound; V5.5's counters balance inside a round), rounding noise of the sampled routing at small T, larger
  trees from the fast oracle, and a cold start (uniform prices give minimum-size trees).
- A perturbed oracle that is rho-good in perturbed prices is `rho * e^(2 sigma g)`-good in the true ones,
  g = largest noise sample (`theory.tex:180-183`); this is the available justification for per-token
  noise such as the layered planner's.
