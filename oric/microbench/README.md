# EP collectives microbench

A small, token-precise simulation of a *single* MoE EP dispatch and/or combine
on a 16-rank EP group. Defaults match one DeepSeek-V3 microbatch.

The point of this directory is to study the **collectives only**:

- No DP all-reduce, no PP send/recv, no TP, no full-model loop.
- Each variant runs in seconds, so we can sweep seeds, BW, distributions, and
  routing modes without paying the cost of a 58-layer DSv3 trace.
- Routing decisions are made **per token**, exactly (not via MLSynth's closed-
  form `f_pig`), so the resulting per-link bytes match the algorithm to the
  byte.

For current paper-result reproduction, start at the experiment-specific
[`reproducibility2/` hub](reproducibility2/README.md). The older
[`reproducibility/` hub](reproducibility/README.md) remains a broader historical
index. Saved-result rebuild modes do not launch ASTRA-Sim or retrain routing
weights.

## Layout

```
oric/microbench/
  gen_microbench.py             # token-precise trace generator (writes Chakra .et)
  run_microbench.sh             # docker wrapper that runs the variants in ASTRA-sim
  configs/
    system/1D_16npus.json
    network/1D_16npus_shared_switch{,_200gbps,_400gbps}.yml
    network/1D_16npus_fc{,_200gbps,_400gbps}.yml
  output/                       # generated traces + sim logs (one subdir per --name)
  routing_analysis/             # versioned 16/32-node routing research
  generalized_expander/         # isolated 64-node and larger routing research
    paper/                      # paper framing and related-work notes
    versions/                   # version docs and cumulative research log
  inference/                    # origin-faithful 32-rank batch sweep; 16/64 sensitivities
  boardfly/                     # 256-board hierarchical capacitated-graph routing study
  relay_overhead/               # real-GPU relay latency, warp, and SM study
  reproducibility/              # cross-project saved-result and rebuild index
  reproducibility2/             # current experiment-specific paper reproduction
  README.md                     # this file
```

The 64-node and larger work is documented separately in
[`generalized_expander/README.md`](generalized_expander/README.md). Its
[research log](generalized_expander/versions/research_log.md) records the
version history, and its [paper note](generalized_expander/paper/README.md)
records related work, claim boundaries, and the current HotNets direction.
The canonical training-paper study is driven by
[`paper_evaluation/run_training_full_forward_16_32_64_degree8.py`](paper_evaluation/run_training_full_forward_16_32_64_degree8.py).
It uses held-out file traffic, top-k 8/10/12, and full-MoE ASTRA traces for
Switch, Min-Hop, Bandwidth Tax, and BATON at 16/32/64 GPUs. BATON consumes
uniform-trained static weights; it never trains on the evaluation traffic.
The exact figure set, seed policy, normalization, degree comparison, and
known 64-GPU Min-Hop extrapolations are frozen in
[`paper_evaluation/CANONICAL_TRAINING_FIGURES.md`](paper_evaluation/CANONICAL_TRAINING_FIGURES.md).
The real-GPU software-cost methodology is in
[`relay_overhead/GPU_OVERHEAD_STUDY.md`](relay_overhead/GPU_OVERHEAD_STUDY.md).
The analytical 256-board hierarchical-topology experiment is in
[`boardfly/README.md`](boardfly/README.md). Its final dispatch-only
Training/Inference figure compares Min-Hop Routing, BW-Tax, and BATON using
maximum physical-link load normalized within each workload and top-k. The
supported rebuild and rerun workflow is in
[`reproducibility2/boardfly/`](reproducibility2/boardfly/README.md).
Inference-shaped experiments are indexed in
[`inference/README.md`](inference/README.md). The canonical 16/32/64-GPU
full-MoE paper result is
[`RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md):
64/128/256 unique tokens per GPU, top-k 8/10/12, and paired three-seed
Switch/BATON/Min-Hop ASTRA ratios.

## Variants and modes

Every run emits **two** variant trace dirs side by side:

| Variant    | Network                                                    | Always-on dispatch | Always-on combine |
|------------|------------------------------------------------------------|--------------------|-------------------|
| `switch/`  | 1D shared switch (`1D_16npus_shared_switch.yml`)           | flat `A -> C`      | flat `C -> A`     |
| `expander/`| 1D fully-connected at per-expander-edge BW (`1D_16npus_fc.yml`) | chosen by `--exp-dispatch-mode` | chosen by `--exp-combine-mode` |

The expander runs on a 1D-FC network at `100 GB/s NIC ÷ 8 expander neighbours
= 12.5 GB/s` per link; the *trace itself* encodes the expander topology by
emitting sends only on real expander edges (one aggregated `A -> D` direct
push plus per-`(A, D, C)` `D -> C` forwards). No `--ep-routes-file` /
`--ep-bandwidth` overlay is needed.

### Phase

`--phase {dispatch, combine, both}` (default `both`) controls which collectives
appear in the trace, applied to **both** variants.

- `dispatch` — only FWD dispatch (no combine, no compute).
- `combine`  — only FWD combine (no dispatch, no compute).
- `both`     — dispatch → per-rank experts FFN compute → combine, all
               serialised by data dependencies. The FFN node at each rank
               depends on **every** dispatch recv at that rank, and every
               combine send/recv depends on the FFN node. See the *Experts
               FFN compute* section below.

### Experts FFN compute (phase=both only)

`--experts-compute {sized, none}` (default `sized`):

- `sized` — per-rank FFN COMP_NODE between dispatch and combine, billed at
            `N_apps[r] * 6 * hidden_size * intermediate_size` FLOPs, where
            `N_apps[r]` is the count of `(source, token, expert-pick)`
            triples landing on a rank-`r` expert (local picks included so
            the FFN models all the work this rank performs, but the data
            dependency chain only gates on the remote dispatch recvs that
            the trace actually carries).
- `none`  — 1 MFLOP placeholder COMP_NODE so dispatch and combine are
            only separated by a barrier (collectives studied in isolation,
            no FFN time billed).

`--intermediate-size INT` (default 2048, DSv3 V3) controls the FFN
intermediate dimension. Per-app FLOPs use the SwiGLU formula
`6 * hidden * intermediate` (three matmuls × 2 FLOPs per MAC; element-wise
ops negligible). `tensor_size` of the COMP_NODE is set to `N_apps * hidden
* bytes_per_val` (activation footprint), which at DSv3 sizes lands well
above the system config's roofline crossover, so the FFN is firmly
compute-bound and `wall ≈ flops / peak_perf` (800 TFLOPS in
`configs/system/1D_16npus.json`).

### Expander dispatch mode

`--exp-dispatch-mode {regular, piggyback}` (default `piggyback`). Both
modes emit aggregated `A -> D` direct sends and per-`(A, D, C)` `D -> C`
forwards on real expander edges; what changes is the per-token mid
selection rule baked into `RoutingResult`.

- `piggyback` — for each multi-hop `(token, C)`:
  - Prefer `D ∈ F(A, C) ∩ dest_set(t)` (greedy free-ride: the `A -> D`
    push already exists for `D`'s own consumption).
  - Else pick `D ∈ F(A, C)` and bill `residual_count[A][D] += 1`,
    deduplicated per `(token, D)` so multiple multi-hop `C`s through the
    same `D` collapse into one `A -> D` push.
- `regular`   — every `(token, C)` is routed independently, no
  optimisations:
  - Pick `D` uniformly from `F(A, C)`, no `dest_set` filter.
  - **Always** bill `residual_count[A][D] += 1` for the relay's
    `A -> D` byte, even when `D` happens to also be a direct
    destination of `t` (no implicit buffer sharing with `D`'s own
    direct push), and no deduplication across multi-hop `C`s sharing `D`.

At K=1 the two modes degenerate to identical routing decisions: every
token has one destination, so `F ∩ dest_set` is always empty and deduplication
never fires. The traces are byte-for-byte and wall-for-wall the same.
For higher K, `regular` byte overhead stays at the topology ceiling
`(N − 1 − degree) / (N − 1) = 46.7 %` (every multi-hop pair pays 2×),
while `piggyback` shrinks toward 0 as `K` grows.

### Expander combine mode

`--exp-combine-mode {regular, pbfr}` (default `pbfr`). Both modes emit
leaf `C -> D` forwards followed by fused `D -> A` returns; byte volumes
inherit from `--exp-dispatch-mode`. Pair the same level on both flags
(`piggyback`+`pbfr` or `regular`+`regular`) for a well-defined
comparison; the generator emits a warning on any other combination.

Switch always uses flat dispatch + flat combine, regardless of the
`--exp-*-mode` flags.

## The four EP all-to-alls (this harness is forward-only)

A full training iteration runs **four** token all-to-all(v)s per MoE layer.
This microbench emits only the two **forward** ones (`--phase` selects forward
dispatch, forward combine, or both). All four are the same activation-sized
volume (`T · K_eff · h · bytes`) and all four admit the same piggyback saving,
so backward does **not** pay a separate or doubled byte tax:

| # | Collective | Direction | Payload | Piggyback mechanism |
|---|------------|-----------|---------|---------------------|
| 1 | FWD dispatch     | A → experts | token activation `x` | free-ride relay (shared `A→D` push) |
| 2 | FWD combine      | experts → A | `g_i·y_i`            | in-network reduce (sum at `D`, fused `D→A`) |
| 3 | BWD grad_combine | A → experts | `dy_i = g_i·dOut`    | free-ride relay (mirror of #1) |
| 4 | BWD grad_dispatch| experts → A | `dx_i`               | in-network reduce (mirror of #2) |

#4 reuses the combine `pbfr` reduction verbatim: the gate weight `g_i` is folded
in upstream at #3, so the `dx_i` are unweighted and a relay sums them into one
fused `D→A` (`D→A` fused bytes = the `A→D` dispatch push). The router gradient,
which once looked like a blocker for #4, is handled by a per-expert scalar
(`dL/dr_i = ⟨dy_i, y_i⟩/g_i`, computed at the expert) that rides along — `O(K_eff)`
scalars/token, ≈0.014% of vector bytes. A reduction relay (#2, #4) must buffer
and wait for all of a token's contributions before fusing (a per-`(token, D)`
join), unlike the forward-on-receipt dispatch relays. Full reasoning and the
MLSynth-side status are in the `moe-ep-optimizations` skill.

## Per-token algorithm

For each source `A` and each of its `T` tokens (`T = tokens_per_rank`):

1. Sample `K` experts from the per-rank distribution → unique destination GPU
   set `D(t)` (excluding `A` itself).
2. For each `C ∈ D(t)`:
   - if `C ∈ N(A)` (1-hop): `direct_count[A][C] += 1`
   - else (multi-hop): let `F = N(A) ∩ N(C)` be the candidate mids and pick
     **one** `D` using a **greedy free-ride rule**:
     - if `F ∩ D(t)` is non-empty, pick `D` from `F ∩ D(t)` — the `A->D`
       push already exists for `D`'s own consumption, so this relay costs
       no extra `A->D` wire bytes.
     - else, pick `D` from `F` and bill the residual: `residual_count[A][D]
       += 1`, **at most once per (token, D)** so multiple multi-hop `C`s
       relayed through the same `D` don't inflate the `A->D` push.

     In either branch, `forward_count[A][D][C] += 1`.
3. Combine direction reuses the same per-token decisions: the same mid `D`
   used in dispatch is the fusion point in combine, so `D->A_fused` wire
   bytes equal `A->D` direct dispatch bytes (incl. residual).

For `--exp-{dispatch,combine}-mode regular`, the same loop runs with the
greedy filter off and residuals always billed: `D` is sampled uniformly
from `F(A, C)`, and every `(token, C)` relay bills its own `A->D` byte
regardless of whether `D` is also a direct destination of `t` (no
    buffer sharing across the relay and `D`'s own push), with no deduplication.

Knobs:

- `--mid-policy {uniform, mass_weighted, least_loaded, subset_lp}` swaps
  the rule used to pick `D` *inside* the candidate set chosen by the
  greedy filter (i.e. inside `F ∩ D(t)` if non-empty, else inside `F`).
  - `uniform` (default) — any candidate with equal probability.
  - `mass_weighted` — proportional to per-rank expert mass `p_D / Σ p_F`,
    matching MLSynth's deterministic split (less variance, slightly
    different f_pig).
  - `least_loaded` — online per-`(A, C, D)` round-robin: argmin of the
    per-source pick counter (random tie-break, incremented on every
    multi-hop assignment). Local; flattens within-source choices.
  - `subset_lp` — case-decomposition load balancer, see
    `## Subset-aware LP routing` below. Round-robins residual-paying
    case-1 picks and uses precomputed LP weights for free-ride
    case-2/3 picks. Best wall at K=8 piggyback.
- `--lp-weights-file PATH` — JSON weight table consumed by
  `subset_lp`, generated by
  `oric/microbench/routing_analysis/solve_subset_aware_lp.py`. Default points
  at `subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json` — the K=8
  LP solved against the K_eff distribution after distinct expert picks are
  deduplicated by GPU, with a background-residual penalty. The same file works
  for any K because case-2/3 subsets at lower K are also enumerated by the K=8
  LP.
- `--seed <int>` controls *all* randomness (per-source distribution sampling,
  per-token expert sampling, and per-token mid choice). Vary this to measure
  run-to-run variance under fixed parallelism / distribution.

## Defaults (one DSv3 microbatch)

| Knob                   | Default                                                                          | Source       |
|------------------------|----------------------------------------------------------------------------------|--------------|
| `--ep-size`            | 16                                                                               | DSv3 EP=16   |
| `--num-experts`        | 256                                                                              | DSv3         |
| `--top-k`              | 8                                                                                | DSv3         |
| `--tokens-per-rank`    | 5120 (= seq_len 4096 × capacity 1.25)                                            | DSv3 µbatch  |
| `--hidden-size`        | 7168                                                                             | DSv3         |
| `--bytes-per-val`      | 2 (bf16)                                                                         | DSv3         |
| `--token-distribution` | `file`                                                                           |              |
| `--distribution-file`  | `extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json` | DSv3         |
| `--routes-file`        | `oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json` | shared       |
| `--phase`              | `both`                                                                           |              |
| `--exp-dispatch-mode`  | `piggyback`                                                                      | optimised    |
| `--exp-combine-mode`   | `pbfr`                                                                           | optimised    |
| `--experts-compute`    | `sized`                                                                          | DSv3-realistic |
| `--intermediate-size`  | 2048                                                                             | DSv3 V3 SwiGLU |

Per-rank dispatch byte budget at the defaults:
`5120 * 8 * 2 * 7168 ≈ 587 MB` per rank per dispatch (matches MLSynth's DSv3
`ep_comm_size` formula).

## Quick start

```bash
# Sim 1: dispatch only (switch baseline vs expander/piggyback, the defaults).
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
    --phase dispatch
./oric/microbench/run_microbench.sh \
    oric/microbench/output/epmb_dispatch_disppb_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef

# Sim 2: combine only (switch baseline vs expander/pbfr).
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
    --phase combine
./oric/microbench/run_microbench.sh \
    oric/microbench/output/epmb_combine_combpbfr_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef

# Both phases serialised (default), with non-optimised expander modes (ablation).
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
    --exp-dispatch-mode regular --exp-combine-mode regular

# Sweep seeds (auto-name already encodes the seed in hex, so each run lands
# in its own output dir):
for s in 0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5; do
  out=$(extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
          --phase dispatch --seed "$s" \
        | grep 'wrote meta' | awk '{print $NF}' | xargs dirname)
  ./oric/microbench/run_microbench.sh "$out"
done

# Switch BW point (200 / 400 GB/s configs):
./oric/microbench/run_microbench.sh oric/microbench/output/<name> 200
./oric/microbench/run_microbench.sh oric/microbench/output/<name> 400
```

## meta.json

Each run drops a `meta.json` next to the variant dirs. Key fields:

- `phase`, `expander_modes` — what was emitted.
- `bytes` — per-(variant, collective) `{"mode": str, "total": int,
  "matrix": [[int]*ep_size]*ep_size}`. `matrix[i][j]` is bytes rank `i` puts
  on the wire toward rank `j` during that collective; diagonal is 0;
  `total = matrix.sum()`. Only collectives the chosen `--phase` actually
  emits are present.
- `f_pig_aggregate_per_source` — empirical f_pig per source A:
  `(forwarded_total - residual_total) / multi_total`, i.e. fraction of A's
  multi-hop relays whose chosen mid was already in the token's destination
  set and rode "for free" without a residual `A->D` push. With the greedy
  free-ride mid rule this is typically ~0.85–0.90 for DSv3-default; lower
  values usually mean the expander adjacency is sparser than `dest_set` can
  cover.
- `pair_stats` — per multi-hop `(A, C)` pair, `{multi_hop_tokens,
  forwarded_tokens}` for diagnostic visibility.
- `experts` — `{mode, intermediate_size, flops_per_app, expert_apps_per_rank,
  flops_per_rank}`. `expert_apps_per_rank[r]` = total expert-pick
  applications landing on rank `r`'s experts (across all sources, including
  local). `flops_per_rank[r]` = `expert_apps_per_rank[r] * flops_per_app`
  (= FLOPs billed on rank `r`'s experts COMP_NODE in `phase=both` /
  `--experts-compute sized` runs); `null` when mode = `none`. Recorded
  regardless of `--phase` (so dispatch- or combine-only runs can still use
  this to size an external compute model).

## Per-edge imbalance and the link-level straggler

Expander wall is set by the busiest 1-hop edge (`max_link / 12.5 GB/s`), so
even when total bytes overhead is +47 % over switch, the wall can be worse
because some `A → D` edges run hotter than the rank's mean. Decomposing the
busiest edge into `direct + residual + forward` (see
`tools/edge_breakdown.py`) shows direct hops are well-balanced while the
multi-hop residual + forward components are not:

```
Per-component imbalance (max-link / mean-link), uniform mid policy:
mode/K       edge   direct  residual  forward
piggyback K=1  1.38   1.24    1.63     1.71
piggyback K=8  1.30   1.12    2.35     1.62
regular   K=8  1.34   1.12    1.61     1.64
```

The imbalance is **structural**, not sampling noise: some `D`s sit in many
`F(A, C)` sets and inevitably accumulate relay load. For source `A=3`, K=1:

```
C   tokens  F(A, C)
 4    324   {0, 9, 12}
 5    345   {0, 12, 15}
 6    314   {0, 2, 8, 9, 11}
 7    311   {0, 1, 9, 12}
10    300   {1, 8, 9, 11, 12, 15}
13    321   {0, 8, 9}
14    328   {1, 2, 8, 15}
```

D=0 shows up in 5 F-sets (1615 reachable tokens); D=11 in only 2 (614).
Even with *perfectly even* per-`(C, D)` spreading, the structural per-D
expected loads span 113 — 471 (mean 280, max/mean ≈ 1.68). Local source-A
LB picks within `F(A, C)` cannot break this floor.

## Subset-aware LP routing (`--mid-policy subset_lp`)

The structural floor above only constrains case-1 multi-hop relays
(`F ∩ D(t) = ∅`, every `D` bills the same `A→D` residual + `D→C`
forward). Case 2/3 (`F ∩ D(t) ≠ ∅`, free-ride available) is a
different problem: the `A→D` push already exists for `D`'s own
consumption, so the only knob is the `D→C` forward placement, and a
*global* assignment can balance physical link load far better than any
local rule.

`solve_subset_aware_lp.py` (in `oric/microbench/routing_analysis/`) solves an LP:

```
variable: x[source, dest, candidate_subset, relay]   # routing prob
constraint: ∀ (source, dest, candidate_subset),  Σ_relay x = 1
constraint: ∀ physical link (relay, dest),
            Σ subset_prob × x  ≤  L
objective: minimise L
```

The candidate subset is exactly `tuple(sorted(F ∩ D(t)))` for case 2/3
and `tuple(sorted(F))` for case 1, indexed identically to the runtime
mid-selection. The LP achieves the theoretical normalised optimum
`0.875` for the 16-node degree-8 expander (≈ `466.67`
tokens/link at K=8, 1000 tokens/source).

`subset_lp` mid policy uses these weights with a case split:

- **Case 1 (no free-ride)** — the LP's case-1 weights concentrate
  forward on a single `D` to balance against case-2/3 free-ride
  slack. That works for forward but blows up the `A→D` residual on
  the chosen `D`. We therefore round-robin instead, using the same
  per-`(A, C, D)` counter as `least_loaded`.
- **Case 2/3 (free-ride available)** — weighted least-loaded against
  the LP table: score `D` as `count[D] / lp_prob[D]`, skip relays
  with `prob == 0`, argmin (random tie-break), increment `count[D]`.
  This converges to the LP's fractional schedule and minimises the
  expected forward load on every physical link.

`--mid-policy subset_lp_nosplit` is provided for the negative-result
sanity check — it consults the LP table for **case 1 too**. The
intuition was:

- Case-split round-robin in case 1 only balances forward *locally*
  inside `F(A, C)`. Globally (across all sources `A` sharing the same
  physical link `D→C`) the second-hop forward can still be uneven.
  That gap matters more when case 1 is a larger share of all
  multi-hops, e.g. with `K_eff ≈ 6` (NE=256) where case-1 ≈ 12 % of
  multi-hops vs ≈ 4 % at `K_eff = 8` (NE=16).
- Letting the LP route case 1 too should fix that, since the LP
  minimises max physical-link forward globally.

The trade-off it actually has:

| | edge max/avg | forward | residual | ASTRA-sim wall vs case-split |
|---|---:|---:|---:|---:|
| `subset_lp` (case-split, default) | **1.10 – 1.19** | 1.21 – 1.35 | 2.4 – 2.9 | baseline |
| `subset_lp_nosplit` | 1.14 – 1.30 | **1.09 – 1.13** (LP floor) | 3.5 – 4.8 | **+0.0 — +0.5 ms (worse)** |

`subset_lp_nosplit` does drive forward right down to the LP floor
(≈ 1.08), confirming the LP weights are doing what they're designed
to do. But because every `D ∈ F` in case 1 bills the *same* `A→D`
residual + `D→C` forward pair, picking via LP weights concentrates the
A→D residual onto the LP-preferred relays — residual blows up from
~2.4 → ~3.7 at NE=256 and from ~2.9 → ~4.5 at NE=16, and that
dominates the bottleneck edge. Case-split round-robin remains
provably optimal in case 1 because the bills are symmetric over `F`.

The K_eff dependency makes this visible in two places: at NE=256
(K_eff ≈ 6) the larger case-1 fraction means more decisions go through
the bad branch and the gap reaches +0.48 ms at K=8; at NE=16 (K_eff
= 8) the same configuration costs only +0.0 — +0.4 ms because case 1
is rare. Both directions confirm round-robin in case 1.

Walking the K-sweep on uniform K_eff distribution (NE=256, alpha=1000):

| K | uniform mid: max-link MB / edge max÷avg | subset_lp: max-link MB / edge max÷avg | forward |
|---|----------------------------------------:|--------------------------------------:|--------:|
| 1 | 17.7 / 1.40                              | 17.4 / 1.38                            | 1.66 → 1.66 |
| 2 | 31.0 / 1.40                              | 30.9 / 1.40                            | 1.63 → 1.67 |
| 4 | 50.0 / 1.36                              | 48.6 / 1.32                            | 1.59 → 1.49 |
| 8 | **78.6 / 1.33**                          | **66.1 / 1.12**                        | **1.65 → 1.17** |

K=1, 2 are case-1-dominated (no free-ride to spread), so `subset_lp`
matches the `uniform` mid policy on edge max÷avg. At K=8 the new LP
cuts forward imbalance from 1.65 → 1.17 (right at the LP min-max
floor 1.08) **without** inflating residual — case-1 round-robin
keeps residual at ~2.4 and the LP table now lowers forward in the
case-2/3 branch via the background-residual-aware objective. Net
result: edge max÷avg 1.33 → 1.12, max-link bytes -16 %.

### LP weight tables explained

The LP solver in `oric/microbench/routing_analysis/solve_subset_aware_lp.py`
emits multiple weight tables that differ in two axes:

| File suffix | K_eff assumption | Objective |
|---|---|---|
| `topk{K}.json` | K *distinct* destination GPUs / token | minimise max forward (`D→C`) load only |
| `expert_deduplicated_topk8.json` | realistic K_eff ≈ 6.7 for 4 experts/GPU (after expert-to-GPU deduplication) | minimise max forward only |
| `topk8_residual_bg.json` | K=8 distinct | minimise max forward **and** balance the case-1 multi-hop residual |
| `expert_deduplicated_topk8_residual_bg.json` (**default**) | K_eff ≈ 6.7 for 4 experts/GPU | minimise max forward **and** balance the case-1 multi-hop residual |

The "K_eff" correction matters because sampling 8 *distinct* experts
without replacement, then mapping each to a GPU bucket, yields fewer than
8 distinct destination GPUs per token when multiple picks land on the same GPU.
The checked-in `expert_deduplicated` tables use 4 experts/GPU, giving K_eff ≈ 6.7. The
"+ residual" correction matters because
case-1 round-robin still produces a non-uniform residual footprint
on the chosen relays — the LP can be told about this footprint and
balance the forward placement *given* it.

### Canonical 16/32-node file-distribution results

The completed small-scale study uses 16 GPUs with 64 experts and 32 GPUs with
128 experts. Both configurations have four experts per GPU. These results are
separate from the pending 64-GPU, three-seed paper matrix described above.

| GPUs and experts | Top-k | Shared switch dispatch | Trained-weight dispatch | Shared switch complete forward | Trained-weight complete forward |
|---|---:|---:|---:|---:|---:|
| 16 GPUs, 64 experts | 8 | 5.090 ms | **5.078 ms (-0.22%)** | 15.141 ms | **15.151 ms (+0.07%)** |
| 16 GPUs, 64 experts | 10 | 6.062 ms | **6.069 ms (+0.12%)** | 18.280 ms | **18.258 ms (-0.12%)** |
| 16 GPUs, 64 experts | 12 | 6.820 ms | **6.912 ms (+1.34%)** | 21.067 ms | **21.166 ms (+0.47%)** |
| 32 GPUs, 128 experts | 8 | 5.928 ms | **6.518 ms (+9.96%)** | 16.970 ms | **18.183 ms (+7.14%)** |
| 32 GPUs, 128 experts | 10 | 7.215 ms | **7.632 ms (+5.79%)** | 20.778 ms | **21.675 ms (+4.32%)** |
| 32 GPUs, 128 experts | 12 | 8.345 ms | **8.689 ms (+4.13%)** | 24.347 ms | **25.046 ms (+2.87%)** |

Full routing-method tables, bandwidth data, provenance, and validation are in
[`routing_analysis/versions/v4_6_canonical_file_distribution/`](routing_analysis/versions/v4_6_canonical_file_distribution/).
All supporting expert-count and uniform results remain documented in V4.4
and V4.5.

### Historical 16-node seed315 results (10,000 KiB packets)

| Distribution | Topology / mode / relay policy | Wall (ms) | Δ vs same-distribution switch |
|---|---|---:|---:|
| Uniform α=1000 | **Switch** | **5.32** | — |
| Uniform | Expander / Regular | 9.08 | +70.7 % |
| Uniform | Expander / Piggyback / random relay | 6.29 | +18.2 % |
| Uniform | Expander / Piggyback / LP – fwd[K=8] | 5.65 | +6.2 % |
| Uniform | Expander / Piggyback / LP – fwd[K_eff=6.5] | 5.67 | +6.6 % |
| Uniform | Expander / Piggyback / LP – fwd+resid[K=8] | 5.46 | +2.6 % |
| Uniform | Expander / Piggyback / **LP – fwd+resid[K_eff=6.5]** (default) | **5.29** | **-0.6 %** |
| File (DSv3) | **Switch** | **5.61** | — |
| File | Expander / Regular | 8.95 | +59.5 % |
| File | Expander / Piggyback / random relay | 6.18 | +10.2 % |
| File | Expander / Piggyback / LP – fwd[K=8] | 5.66 | +0.9 % |
| File | Expander / Piggyback / LP – fwd[K_eff=6.5] | 5.75 | +2.5 % |
| File | Expander / Piggyback / LP – fwd+resid[K=8] | 5.57 | -0.7 % |
| File | Expander / Piggyback / **LP – fwd+resid[K_eff=6.5]** (default) | **5.54** | **-1.2 %** |

### Max-link / edge imbalance for the same K=8 grid (analytical)

| Distribution | Mode / relay policy | Edge max÷avg | Forward max÷avg | Residual max÷avg | Max-link MB | Total GB |
|---|---|---:|---:|---:|---:|---:|
| Uniform | Regular | 1.373 | 1.650 | 1.643 | 113.03 | 10.54 |
| Uniform | Piggyback / random relay | 1.330 | 1.647 | 2.344 | 78.59 | 7.56 |
| Uniform | Piggyback / LP – fwd[K=8] | 1.194 | 1.342 | 2.487 | 70.59 | 7.56 |
| Uniform | Piggyback / LP – fwd[K_eff=6.5] | 1.200 | 1.351 | 2.426 | 70.88 | 7.56 |
| Uniform | Piggyback / LP – fwd+resid[K=8] | 1.154 | 1.251 | 2.411 | 68.18 | 7.56 |
| Uniform | Piggyback / **LP – fwd+resid[K_eff=6.5]** (default) | **1.119** | **1.169** | 2.436 | **66.10** | 7.56 |
| File | Regular | 1.359 | 1.596 | 1.648 | 111.88 | 10.53 |
| File | Piggyback / random relay | 1.307 | 1.637 | 2.297 | 77.21 | 7.56 |
| File | Piggyback / LP – fwd[K=8] | 1.196 | 1.356 | 2.432 | 70.68 | 7.56 |
| File | Piggyback / LP – fwd[K_eff=6.5] | 1.217 | 1.395 | 2.381 | 71.87 | 7.56 |
| File | Piggyback / LP – fwd+resid[K=8] | 1.178 | 1.264 | 2.408 | 69.62 | 7.56 |
| File | Piggyback / **LP – fwd+resid[K_eff=6.5]** (default) | **1.172** | **1.255** | 2.392 | **69.24** | 7.56 |

LP min-max floor on this expander is **1.08** edge max÷avg; switch
is **1.0** by definition (one outgoing link per NPU). Both `_resid_bg`
LP tables push edge max÷avg into the 1.10 — 1.18 band, close to the
floor without inflating residual the way `subset_lp_nosplit` would.

### Headlines

- **Regular mode pays a 60 — 70 % expander tax** on either distribution.
- **Piggyback / random relay** alone closes most of the gap (+10 — +18 %).
- **Adding LP relay selection** drops uniform from +18 % to +2.5 % (forward-only LP) and to **-0.6 %** (forward + residual LP, default).
- **The default LP makes the expander match-or-beat the switch** on both distributions (-0.6 % uniform, -1.2 % file) — the entire +6 % baseline expander tax has been erased on K=8 dispatch.
- **The two LP refinements compose** — going from `LP – fwd[K=8]` (the original) to `LP – fwd+resid[K_eff=6.5]` (default) cuts edge max÷avg from 1.194 → 1.119 on uniform and 1.196 → 1.172 on file.
- **The `uniform_alpha=1000` distribution is statistically flat** — per-(src, dst) hit max÷mean = 1.041 (within 0.5 % of the literal flat distribution). The original "uniform expander wall > file expander wall" oddity was a routing-vs-topology alignment coincidence under random relay, ~3 % in wall, not a distribution-variance issue.

The LP table family is regenerated with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
    oric/microbench/routing_analysis/solve_subset_aware_lp.py --topk 8
```

Pass a different `--routes-file` to `gen_microbench.py` to use a
different expander; if so, regenerate the LP for that adjacency
(the solver's `NEIGHBORS` table reflects the default seed-315 graph).

## When to use this microbench vs the full run-workload skill

- Use this microbench to study **collective behaviour** (piggyback variance,
  mid-selection policy, packet-spray vs decomposition, BW scaling) without
  the cost of regenerating a full-model trace.
- Use `.cursor/skills/run-workload/SKILL.md` for end-to-end wall-time per
  workload (full layers, all parallelism dimensions, reconfiguration).
