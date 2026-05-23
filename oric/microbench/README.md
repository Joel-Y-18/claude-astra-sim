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
= 12.5 GB/s` per link; the *trace itself* encodes the expander topology, with
multi-hop pairs decomposed into explicit 2-hop sends through a chosen
forwarder. No `--ep-routes-file` / `--ep-bandwidth` overlay is needed.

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

`--exp-dispatch-mode {regular, piggyback}` (default `piggyback`):

- `regular`   — multi-hop on real expander edges, **no piggyback aggregation**.
                Per `(A, C)`: 1-hop `A -> C` if `C ∈ N(A)`, else 2-hop
                `A -> D -> C` through a per-pair uniform random forwarder
                `D ∈ F(A, C) = N(A) ∩ N(C)`. Every relay bills its full
                `bytes_per_pair` on **both** legs (no free-ride sharing
                across pairs that happen to pick the same `D`). Forward
                sends depend on the matching `A -> D` recv at `D`. This
                models what MLSynth would produce by handing a flat
                A->C trace to ASTRA-Sim with `--ep-routes-file` enabling
                multi-hop spray, but in our trace we encode the 2-hop path
                explicitly so no overlay is needed.
- `piggyback` — aggregated `A -> D` direct (incl. residual) + `D -> C`
                forwards, all on direct expander edges, with greedy
                free-ride saving residuals when `D ∈ dest_set(t)`.

### Expander combine mode

`--exp-combine-mode {regular, pbfr}` (default `pbfr`):

- `regular` — multi-hop `C -> D -> A` mirror of dispatch `regular`. Same
              per-pair uniform random forwarder `D ∈ F(A, C)`, no fusion
              across pairs sharing `D`. The "no pbfr" baseline.
- `pbfr`    — leaf `C -> D` + fused `D -> A` in-network reduce. Each fused
              `D -> A` send depends on all leaf recvs at `D` for that root.

The cross product of the two flags gives:

| dispatch / combine | description                                          |
|--------------------|------------------------------------------------------|
| regular / regular  | unoptimised expander (multi-hop both ways, no fusion) |
| piggyback / regular| piggyback dispatch only                              |
| regular / pbfr     | pbfr combine only                                    |
| piggyback / pbfr   | both optimisations on (default)                      |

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
   used in dispatch is the same fusion point in `pbfr` combine, so
   `D->A_fused` wire bytes equal `A->D` direct dispatch bytes (incl. residual).

For `--exp-{dispatch,combine}-mode regular`, multi-hop pairs use a separate
per-pair forwarder picked uniformly from `F(A, C)` (one `D` per `(A, C)`
across the whole layer, sampled once with the same `--seed` rng). The
greedy free-ride rule is intentionally bypassed: every relay bills its
full `bytes_per_pair` on both legs.

Knobs:

- `--mid-policy {uniform, mass_weighted}` swaps the rule used to pick `D`
  *inside* the candidate set chosen by the greedy filter (i.e. inside
  `F ∩ D(t)` if non-empty, else inside `F`). `uniform` picks any candidate
  with equal probability; `mass_weighted` picks proportional to per-rank
  expert mass `p_D / Σ p_F`, matching MLSynth's deterministic split (less
  variance, slightly different f_pig).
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

## When to use this microbench vs the full run-workload skill

- Use this microbench to study **collective behaviour** (piggyback variance,
  mid-selection policy, packet-spray vs decomposition, BW scaling) without
  the cost of regenerating a full-model trace.
- Use `.cursor/skills/run-workload/SKILL.md` for end-to-end wall-time per
  workload (full layers, all parallelism dimensions, reconfiguration).
