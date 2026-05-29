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
  README.md                     # this file
```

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
    deduped per `(token, D)` so multiple multi-hop `C`s through the
    same `D` collapse into one `A -> D` push.
- `regular`   — every `(token, C)` is routed independently, no
  optimisations:
  - Pick `D` uniformly from `F(A, C)`, no `dest_set` filter.
  - **Always** bill `residual_count[A][D] += 1` for the relay's
    `A -> D` byte, even when `D` happens to also be a direct
    destination of `t` (no implicit buffer sharing with `D`'s own
    direct push), and no dedup across multi-hop `C`s sharing `D`.

At K=1 the two modes degenerate to identical routing decisions: every
token has one destination, so `F ∩ dest_set` is always empty and dedup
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
buffer sharing across the relay and `D`'s own push), with no dedup.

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
  at `subset_aware_lp_weights_replacement_dedup_topk8_residual_bg.json` —
  the K=8 LP solved against the K_eff distribution after replacement-dedup
  with a background-residual penalty, which Pareto-dominates the prior
  table. The same file works for any K because case-2/3 subsets at lower K
  are also enumerated by the K=8 LP.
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

Walking the same K-sweep with this policy:

| K | uniform max-link MB / max÷avg | subset_lp max-link MB / max÷avg | forward imbalance |
|---|------------------------------:|---------------------------------:|------------------:|
| 1 | 17.5 / 1.38                   | 17.3 / 1.37                      | 1.71 → 1.59       |
| 2 | 29.5 / 1.33                   | 29.5 / 1.33                      | 1.64 → 1.63       |
| 4 | 48.8 / 1.33                   | 48.6 / 1.32                      | 1.58 → 1.63       |
| 8 | **76.4 / 1.30**               | **71.2 / 1.22**                  | **1.62 → 1.40**   |

K=1, 2 are case-1-dominated, so `subset_lp` matches `least_loaded`.
At K=8 the LP cuts forward imbalance from 1.62 → 1.40 (close to the
LP optimum 1.31) without inflating residual (case-1 round robin keeps
it at 2.31, vs 3.08 if we used the LP's case-1 weights too), giving a
~6.8 % drop in max-link bytes.

ASTRA-sim wall (DSv3 default, 100 GB/s, seed `0xdeadbeef`):

```
K=8 dispatch  switch  5.34 ms
              piggyback uniform     6.11 ms (+14.4 % vs switch)
              piggyback subset_lp   5.70 ms ( +6.7 % vs switch)

K=1 dispatch  switch  1.06 ms
              piggyback uniform     1.40 ms (+32.1 % vs switch)
              piggyback subset_lp   1.39 ms (+31.1 % vs switch)
```

`subset_lp` more than halves the K=8 expander overhead vs the switch
baseline (+14.4 % → +6.7 %) and is a no-op (within run-to-run noise)
at K=1 — exactly the expected case-1-vs-case-2/3 split. Use
`subset_lp` whenever K ≥ 4 on this expander; `uniform` /
`least_loaded` are fine at low K and avoid the small bookkeeping
overhead.

The LP table is regenerated with:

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
