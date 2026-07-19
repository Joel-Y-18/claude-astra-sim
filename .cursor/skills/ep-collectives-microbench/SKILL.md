---
name: ep-collectives-microbench
description: End-to-end recipe for running the token-precise EP dispatch + combine microbenchmark in oric/microbench/. Compares the shared-switch baseline against the expander with greedy free-ride piggyback (dispatch) and pbfr in-network reduce (combine), with optional sized experts FFN compute between dispatch and combine for phase=both runs. Use when the user asks to study EP collectives in isolation, sweep seeds / K / bandwidth on the microbench, run dispatch- or combine-only sims, compare switch-vs-expander overhead for a single MoE layer without paying for a full-model MLSynth trace, or wants a fast harness to iterate on routing-algorithm changes.
---

# EP Collectives Microbench

A small, token-precise simulation of a *single* MoE EP dispatch and/or combine
on a 16-rank EP group, defaulting to one DeepSeek-V3 microbatch. Lives in
`oric/microbench/`.

## When to use this vs `run-workload`

| You want to… | Tool |
|---|---|
| Compare topologies on a full DSv3 / Qwen / Mixtral training step | [`run-workload`](../run-workload/SKILL.md) |
| Iterate on the EP routing algorithm without 30-60s MLSynth regen | this skill |
| Sweep seed / K / bandwidth / mid-policy on collectives only | this skill |
| Verify a piggyback / pbfr code change with byte-accurate reporting | this skill |
| Measure dispatch-only or combine-only walls (no other comm) | this skill |

The microbench bypasses MLSynth entirely. It generates Chakra `.et` traces
directly from a per-token routing simulation written in
`oric/microbench/gen_microbench.py`.

## Canonical BATON Policy And Weight Training

For generalized-expander BATON experiments, the canonical runtime policy is
V5.5:

```text
--staged-path-policy source_local_weighted_edge_balance_lookahead
--link-costs-file <topology/top-k-specific artifact>
```

Train one static table per `(topology, top-k)` from synthetic uniform traffic
that is independent of every runtime/evaluation traffic file. The required
production budget is MC1 x 1,000 unique source tokens/GPU, seed `0x0badf00d`,
learning rate 0.05, and iterations 0--3 (`--iterations 3`). Run at most one
continuation, only when iteration 3 is the best point in the preceding stage.
The k=8 convergence evidence is in
`oric/microbench/generalized_expander/versions/`
`v5_5_weighted_source_local_balanced_lookahead/`
`TRAINING_SAMPLE_CONVERGENCE.md`.

Do not train on a known traffic matrix or reuse a table across top-k values.
Older MC16 x 10,000 files remain valid only as provenance for saved figures
that consumed them. V5.6--V5.8 are stale or negative ablations, not later
canonical BATON policies. The `subset_lp` policy documented below belongs to
the legacy 16-rank `gen_microbench.py` workflow and must not be substituted for
V5.5 in generalized-expander paper evaluations.

For finalized training-paper figures, keep `reproducibility2` as a thin gate
layer: order canonical drivers and plotters, validate supplied weight metadata
and result matrices, and keep generated output ignored. Do not copy scientific
routing implementations or weight tables into a reproduction directory. The
canonical gates are `reproducibility2/training/`, `degree_comparison/`, and
`routing_isolation/`.

All normal generalized-expander evaluation drivers must default to
`oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/`.
Before generating routing, traces, or result stores, require exactly one table
whose embedded topology and top-k match the requested case. A missing k=16,
k=20, or new-topology table is a hard preflight failure; never reuse the
nearest available table and never train inside the evaluation driver.

## Layout

```
oric/microbench/
  gen_microbench.py      # token-precise trace generator (writes Chakra .et)
  run_microbench.sh      # docker wrapper, runs variants, prints wall + bytes
  configs/
    system/1D_16npus.json
    network/1D_16npus_shared_switch{,_200gbps,_400gbps}.yml   # switch
    network/1D_16npus_fc{,_200gbps,_400gbps}.yml              # expander (per-edge BW)
  output/                # generated traces + sim logs (one subdir per --name)
  README.md              # standalone reference (longer than this skill)
```

Two variants are emitted side by side per run:

| Variant      | Network                                              | Always-on dispatch | Always-on combine |
|--------------|------------------------------------------------------|--------------------|-------------------|
| `switch/`    | 1D shared switch                                      | flat `A -> C`      | flat `C -> A`     |
| `expander/`  | 1D fully-connected at per-expander-edge BW (100/8 GB/s) | `--exp-dispatch-mode` | `--exp-combine-mode` |

The expander runs on a 1D-FC network where the *trace itself* encodes the
expander topology (sends only on real expander edges after piggyback
decomposition). No `--ep-routes-file` / `--ep-bandwidth` overlay needed.

## Quick start

```bash
# Default: phase=both, expander piggyback+pbfr, sized FFN, DSv3-default sizes.
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py
./oric/microbench/run_microbench.sh \
    oric/microbench/output/epmb_both_disppb_combpbfr_expsized_i2048_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef
```

End of the wrapper prints two things — wall time per variant and the
analytical bytes-on-the-wire breakdown read from `meta.json`:

```
================ Microbench wall-time summary @ 100 GB/s, phase=both ================
  switch     15.13 ms (max wall across 16 ranks)
  expander   17.46 ms (max wall across 16 ranks)

Analytical bytes on the wire (from meta.json):
  switch    / dispatch     7.11 GB
  switch    / combine      7.11 GB
  expander  / dispatch     7.49 GB  (mode=piggyback)
  expander  / combine      7.49 GB  (mode=pbfr)
```

## Flags reference

All defaults track DeepSeek-V3 V3 (`hidden=7168, intermediate=2048, K=8,
T=5120, EP=16, num_experts=256, bytes_per_val=2`).

### Phase

`--phase {dispatch, combine, both}` (default `both`) controls which
collectives appear in the trace, applied to **both** variants.

- `dispatch` — only FWD dispatch (no combine, no compute).
- `combine`  — only FWD combine (no dispatch, no compute).
- `both`     — dispatch → per-rank experts FFN compute → combine, all
               serialised by data dependencies (see "Experts compute" below).

### Expander dispatch mode

`--exp-dispatch-mode {regular, piggyback}` (default `piggyback`):

Both modes emit the same trace structure — aggregated `A -> D` direct
sends followed by per-`(A, D, C)` `D -> C` forwards — what changes is
the per-token mid-selection rule, which controls the `A -> D` byte split
between direct and residual.

- `piggyback` — for each multi-hop `(token, C)`:
  - Prefer `D ∈ F(A, C) ∩ dest_set(t)` ("greedy free-ride": the `A -> D`
    push exists already for `D`'s own consumption, so the relay rides
    for free without billing residual).
  - If `F ∩ dest_set` is empty, fall back to `D ∈ F(A, C)` and bill
    `residual_count[A][D] += 1`, **at most once per (token, D)** (dedup)
    so multiple multi-hop `C`s relayed through the same `D` collapse
    into one `A -> D` push.
- `regular`   — every `(token, C)` is routed independently, no
  optimisations:
  - Pick `D` uniformly from `F(A, C)`, no `dest_set` filter.
  - **Always** bill `residual_count[A][D] += 1` for the relay's
    `A -> D` byte, even when `D` happens to also be a direct
    destination of `t`. There is no implicit buffer sharing with `D`'s
    own `A -> D` push: the relay sends its own copy.
  - No dedup across multi-hop `C`s relayed through the same `D`.

At K=1 the two modes are byte-for-byte and wall-for-wall identical:
every token has one destination, so `F ∩ dest_set` is always empty,
which makes the greedy filter inert; the dedup never fires either
because each token has at most one multi-hop relay.

### Expander combine mode

`--exp-combine-mode {regular, pbfr}` (default `pbfr`). Both modes emit
leaf `C -> D` forwards followed by fused `D -> A` returns; the byte
volumes inherit from `--exp-dispatch-mode`. Pair the same level on both
flags (`piggyback`+`pbfr` or `regular`+`regular`) for a well-defined
comparison; mixing emits a warning.

### Experts FFN compute (phase=both only)

`--experts-compute {sized, none}` (default `sized`):

- `sized` — between dispatch and combine, every rank runs a sized COMP_NODE
            billed at `N_apps[r] * 6 * hidden_size * intermediate_size`
            FLOPs. `N_apps[r]` = total `(source, token, expert-pick)`
            triples landing on rank `r`'s experts (local picks included so
            the FFN models all the work this rank performs; the data
            dependency chain only gates on the remote dispatch recvs that
            the trace actually carries). The compute starts only after every
            dispatch recv at this rank arrives, and every combine send/recv
            at this rank depends on the compute finishing.
- `none`  — 1 MFLOP placeholder COMP_NODE so dispatch and combine are
            only separated by a barrier (collectives studied in isolation,
            no FFN time billed).

`--intermediate-size INT` (default 2048, DSv3 V3) is the FFN intermediate
dimension. Per-app FLOPs use the SwiGLU formula `6 * hidden * intermediate`
(three matmuls × 2 FLOPs per MAC). At DSv3 sizes the FFN is firmly
compute-bound under the system config's roofline (peak 800 TFLOPS / mem-bw
1600 GB/s = 500 FLOPs/byte crossover; the FFN's OI is ~6144), so
`wall ≈ flops / 800 TFLOPS`.

### Topology / sampling

| Flag | Default | Notes |
|---|---|---|
| `--ep-size`            | 16   | Number of EP ranks. |
| `--num-experts`        | 256  | Total MoE experts. |
| `--top-k`              | 8    | Experts per token. |
| `--tokens-per-rank`    | 5120 | = seq_len 4096 × capacity_factor 1.25. |
| `--hidden-size`        | 7168 | Hidden dim in elements. |
| `--bytes-per-val`      | 2    | bf16. |
| `--token-distribution` | `file` | Or `uniform` (high-alpha Dirichlet). |
| `--distribution-file`  | DSv3 256-expert traffic matrix | Used when `--token-distribution=file`. |
| `--routes-file`        | `expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json` | Defines expander adjacency for variant=`expander`. |
| `--mid-policy {uniform, mass_weighted, least_loaded, subset_lp, subset_lp_nosplit}` | `uniform` | Inside the greedy free-ride candidate set (see "Mid policy" below). |
| `--lp-weights-file PATH` | `oric/microbench/routing_analysis/subset_aware_lp_weights_replacement_dedup_topk8_residual_bg.json` | Required by `--mid-policy=subset_lp{,_nosplit}`. The default targets K_eff under replacement-dedup with a background-residual penalty. |
| `--seed <int>`         | `0xdeadbeef` | Decimal or `0x...` hex; controls *all* randomness. |

## Per-token algorithm

For each source `A` and each of its `T` tokens:

1. Sample `K` experts → unique destination GPU set `D(t)` (excludes `A`).
2. For each `C ∈ D(t)`:
   - if `C ∈ N(A)` (1-hop): bump `direct_count[A][C]`.
   - else (multi-hop): let `F = N(A) ∩ N(C)`. Pick mid `D`:
     - `piggyback`: prefer `D ∈ F ∩ D(t)`; fall back to `D ∈ F`. Bill
       `residual_count[A][D]` only if `D ∉ D(t)`, and dedup per
       `(token, D)` so multiple multi-hop `C`s through the same `D`
       collapse into a single `A -> D` push.
     - `regular`: pick `D` uniformly from `F` (no greedy filter). Always
       bill `residual_count[A][D]` for the relay, even when `D ∈ D(t)`
       (no implicit sharing with `D`'s own `A -> D` push), and no dedup.
3. `forward_count[A][D][C] += 1` in either case.

Combine reuses the same routing decisions in reverse: the same mid `D` is
the fusion point in the `pbfr` (or `regular`) emit, so `D -> A_fused`
wire bytes equal `A -> D` direct dispatch bytes for that mode.

## Mid policy

`--mid-policy` controls how `D` is chosen *inside* whichever candidate
set `--exp-dispatch-mode` selected (`F ∩ D(t)` if non-empty for
piggyback, else `F`; always `F` for regular):

| Policy          | Behaviour |
|-----------------|-----------|
| `uniform`       | Random pick with equal probability. Default. |
| `mass_weighted` | Weighted by per-rank expert mass `p_D / Σ p_F`; matches MLSynth's deterministic split. |
| `least_loaded`  | Online round-robin: per-`(A, C, D)` pick counter, argmin (random tie-break), increment after every multi-hop assignment. Local — flattens within-source choices. |
| `subset_lp`     | Case split: case 1 (`F ∩ D(t)` empty, every `D` bills `A→D` residual) round-robins via the `least_loaded` counter; case 2/3 (free-ride available) uses weighted least-loaded against precomputed LP weights (default `oric/microbench/routing_analysis/subset_aware_lp_weights_replacement_dedup_topk8_residual_bg.json`, score = `count[D] / lp_prob[D]`, prob-0 relays skipped). |
| `subset_lp_nosplit` | LP weights for *every* multi-hop pick (case 1 too). Drops forward to the LP floor but inflates case-1 residual (3.5 — 4.8); slower than `subset_lp` in every NE × LP combination tested. Use only as a sanity reference. |

Within the legacy 16-rank `gen_microbench.py` workflow, `subset_lp` is the
recommended policy at K≥4 piggyback; it achieves the
LP-optimal forward placement in case 2/3 (the case that dominates at
high K) without inflating residual on the chosen relays.

K=8 piggyback dispatch wall, NE=256, 100 GB/s, seed `0xdeadbeef`,
default LP `_replacement_dedup_topk8_residual_bg`:

| Distribution | Mid policy / mode | Expander wall | Δ vs switch |
|---|---|--------------:|-------------:|
| Uniform α=1000 (switch 5.32 ms) | regular (no piggyback) | 9.08 ms | +70.7 % |
| Uniform α=1000 | `uniform` mid | 6.29 ms | +18.2 % |
| Uniform α=1000 | `subset_lp` (default LP) | **5.29 ms** | **-0.6 %** |
| File DSv3 (switch 5.61 ms) | regular | 8.95 ms | +59.5 % |
| File DSv3 | `uniform` mid | 6.18 ms | +10.2 % |
| File DSv3 | `subset_lp` (default LP) | **5.54 ms** | **-1.2 %** |

The default `_residual_bg` LP table erases the entire +6 — +18 %
expander tax on K=8 dispatch — the expander matches-or-beats the
switch on both uniform and file distributions. K=1 / K=2 are
case-1-dominated, so `subset_lp` collapses to `least_loaded` and the
wall is within run-to-run noise of `uniform`. See `README.md` for
the full LP-table comparison (`LP – fwd[K=8]`, `LP – fwd[K_eff=6.5]`,
`LP – fwd+resid[K=8]`, `LP – fwd+resid[K_eff=6.5]`).

## Outputs

Each run writes:

```
oric/microbench/output/<name>/
  switch/    *.et per rank, comm_groups.json
  expander/  *.et per rank, comm_groups.json
  meta.json
  log/       run_{switch,expander}_{100,200,400}gbps.log
```

`meta.json` key fields (the runner reads these for the wall summary):

- `phase`, `expander_modes`, `seed`, all CLI inputs.
- `bytes` — per-(variant, collective) `{"mode": str, "total": int, "matrix":
  [[int]*ep_size]*ep_size}`. `matrix[i][j]` is bytes rank `i` puts on the
  wire toward rank `j` for that collective (diagonal = 0). Only collectives
  the chosen `--phase` actually emits are present.
- `f_pig_aggregate_per_source` — per source `A`, fraction of multi-hop
  relays whose chosen mid was already in the token's destination set
  (rode for free, no residual `A->D` push). Typically **~0.85–0.90** at
  DSv3-default; lower values mean the expander adjacency is sparser than
  `dest_set` covers.
- `experts` — `{mode, intermediate_size, flops_per_app,
  expert_apps_per_rank, flops_per_rank}`. Always recorded;
  `flops_per_rank` is `null` when mode = `none`.

## Common sweeps

### Seeds

The auto-name encodes the seed in hex, so each run lands in its own dir.

```bash
for s in 0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5; do
  out=$(extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
          --phase dispatch --seed "$s" \
        | grep 'wrote meta' | awk '{print $NF}' | xargs dirname)
  ./oric/microbench/run_microbench.sh "$out"
done
```

Typical per-phase byte stdev across 5 seeds is **0.04% of mean** (routing is
deterministic at the population level), wall stdev is 2-4% (per-link
saturation jitter).

### Top-K

```bash
for K in 1 2 4 8; do
  out=$(extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
          --phase both --top-k "$K" \
        | grep 'wrote meta' | awk '{print $NF}' | xargs dirname)
  ./oric/microbench/run_microbench.sh "$out"
done
```

`bytes Δ%` (expander vs switch) shrinks sharply with `K` because higher
`K` makes `F ∩ D(t)` non-empty more often, so fewer multi-hop relays
pay the residual cost. See "Indicative numbers" below for the curve.

### Bandwidth (100 / 200 / 400 GB/s)

```bash
./oric/microbench/run_microbench.sh oric/microbench/output/<name> 100
./oric/microbench/run_microbench.sh oric/microbench/output/<name> 200
./oric/microbench/run_microbench.sh oric/microbench/output/<name> 400
```

The runner picks the matching `_<bw>gbps.yml` config for each variant.

### Modes (ablation)

```bash
# Both phases, no expander optimisations (multi-hop A->D->C with no
# piggyback aggregation; mirror for combine).
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
    --exp-dispatch-mode regular --exp-combine-mode regular

# Same, with sized FFN disabled (collectives in isolation):
extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
    --experts-compute none
```

## Indicative numbers

DSv3-default, 16-node degree-8 expander, 100 GB/s/edge, sized FFN at
`i=2048`. Per cell: median wall across 5 seeds, mean bytes; deltas are vs
the switch baseline. `piggyback` = `--exp-dispatch-mode piggyback
--exp-combine-mode pbfr`; `regular` = `--exp-dispatch-mode regular
--exp-combine-mode regular`.

| K | phase    | switch ms | piggyback ms (Δ% / bytes Δ%) | regular ms (Δ% / bytes Δ%) |
|---|----------|----------:|------------------------------:|---------------------------:|
| 1 | dispatch |  0.96 ms  | 1.42 (+47.9% / +46.7%)        | 1.42 (+47.9% / +46.7%)     |
| 1 | combine  |  0.91 ms  | 1.45 (+59.3% / +46.7%)        | 1.45 (+59.3% / +46.7%)     |
| 1 | both     |  2.40 ms  | 3.43 (+42.9% / +46.7%)        | 3.43 (+42.9% / +46.7%)     |
| 2 | dispatch |  1.82 ms  | 2.47 (+35.7% / +32.9%)        | 2.74 (+50.5% / +46.8%)     |
| 2 | combine  |  1.79 ms  | 2.47 (+38.0% / +32.9%)        | 2.74 (+53.1% / +46.8%)     |
| 2 | both     |  4.63 ms  | 6.08 (+31.3% / +32.9%)        | 6.62 (+43.0% / +46.8%)     |
| 4 | dispatch |  3.17 ms  | 3.96 (+24.9% / +17.2%)        | 5.10 (+60.9% / +46.6%)     |
| 4 | combine  |  3.21 ms  | 3.99 (+24.3% / +17.2%)        | 5.10 (+58.9% / +46.6%)     |
| 4 | both     |  8.27 ms  | 10.31 (+24.7% / +17.2%)       | 12.49 (+51.0% / +46.6%)    |
| 8 | dispatch |  5.33 ms  | 6.15 (+15.4% / +5.5%)         | 8.99 (+68.7% / +46.7%)     |
| 8 | combine  |  5.31 ms  | 6.25 (+17.7% / +5.5%)         | 8.99 (+69.3% / +46.7%)     |
| 8 | both     | 15.13 ms  | 17.32 (+14.5% / +5.5%)        | 22.49 (+48.6% / +46.7%)    |

Variance across the 5 seeds is small: byte stdev ≤ 0.3 % of the mean,
wall stdev 2–9 % depending on phase (worst at K=1 phase=combine).

Observations:

- **K=1 piggyback ≡ regular** to the byte and the millisecond. Every
  token has a single destination, so the greedy free-ride filter has
  nothing to pick (`F ∩ dest_set` is always empty) and the per-token
  residual dedup never fires. The two modes' routing decisions are
  identical, so the trace and bytes are identical.
- **`regular` byte overhead is constant at the topology ceiling
  +46.7 %** = `(N − 1 − degree) / (N − 1) = 7/15`. Every multi-hop
  `(token, C)` pays one extra `A -> D` byte for the relay (separate
  from `D`'s own direct push), so each multi-hop pair bills 2× the
  switch's 1× regardless of K.
- **`piggyback` byte overhead drops sharply with K** (+46.7 % at K=1 →
  +5.5 % at K=8): higher K makes `D(t)` cover more of `N(A)`, so most
  multi-hop relays land on a `D` already in `dest_set` and ride for
  free without billing residual.
- **`regular` wall overhead grows with K** (+47–69 %) because more
  multi-hop traffic stacks on the same `A -> D` links — the trace
  structure is identical to piggyback, but per-link byte volumes grow
  faster. Piggyback's wall stays roughly flat (+15–48 %) because the
  free-ride savings keep `A -> D` from saturating.
- **`both` ≈ dispatch + max-rank FFN + combine** to within ~0.1 ms — the
  dispatch → FFN → combine dependency chain serialises exactly.
- **`f_pig_aggregate_per_source`** averages 0.88 at K=8 / DSv3-default
  and drops with K.

### FFN sizing reference

K=8, DSv3-default, total `(token, expert)` applications across all 16
ranks = `T · EP · K = 655,360`. Per-app FLOPs = `6 · 7168 · 2048 = 88.08
MFLOPS`. Total = 57.72 TFLOPs. At peak-perf 800 TFLOPS, max-rank
load 43k–46k apps gives **max-rank FFN time ≈ 4.7–5.0 ms**, which is the
extra wall `phase=both, --experts-compute=sized` adds over
`--experts-compute=none`.

## Paper-evaluation maintenance contract

When a routing policy becomes the new best paper candidate, updating its
version directory is not sufficient. In the same change:

1. Update the canonical harness in `oric/microbench/paper_evaluation/`, its
   category name, exact generator policy, required weight arguments, README,
   and version link. Do not leave the paper category pointing at a superseded
   policy.
2. Keep one shared implementation for scale presets where possible. A new
   scale needs a named wrapper, fixed topology, expert count, token count,
   distribution provenance, top-k set, ASTRA configs, and output directory.
3. Treat trained artifacts as part of the experiment configuration. Validate
   topology, EP size, expert count, top-k, tokens/rank, distribution, training
   seeds, iteration count, and learning rate before reuse. Missing or stale
   artifacts must fail or be regenerated; never silently fall back to an
   unweighted policy.
4. Paper evaluation seeds must be disjoint from offline weight-training seeds.
   Same-seed tuning is allowed only for an explicitly labeled exploratory
   result, never as the canonical paper number.
   Do not use "more seeds" as a synonym for more Monte Carlo samples. A seed
   identifies one reproducible random stream; an explicit sample count draws
   independent deterministic substreams from it. Record the base seed, sample
   count, derived substreams, and optimizer update count as separate fields.
   Unless the deployment is explicitly assumed to know its traffic
   distribution in advance, train static routing weights on uniform traffic.
   Traffic-matrix files, measured expert popularity, and evaluation seeds are
   held-out evaluation inputs, not optimizer inputs. Label a traffic-aware
   table exploratory and distribution-specific; never present it as a
   distribution-agnostic paper result.
   Train one static table per `(topology, routing policy, top-k)` and record the
   training token count used to reduce Monte Carlo noise. Reuse that exact
   table across evaluation token counts; do not retrain it on each evaluated
   batch or traffic realization.
5. Run every category on the same sampled workload and packet size. Record
   both fast physical-byte/link-spread metrics and ASTRA maximum-rank wall
   time, normalized to the matching switch seed and top-k.
6. Checkpoint each `(backend, seed, top-k, category)`. Generated Chakra traces
   and bulk logs stay ignored; scripts, compact trained weights, configuration,
   aggregate CSV/JSON results, and explanatory documentation are tracked when
   they support a paper claim.
7. Before handoff, run Python syntax checks with a writable
   `PYTHONPYCACHEPREFIX`, a small fast smoke test, an ASTRA dry run, and verify
   that old result stores cannot be mistaken for the new policy configuration.
8. Give every canonical paper experiment a dedicated
   `oric/microbench/reproducibility2/<experiment>/` directory. It must name
   the frozen inputs, provide a saved-result rebuild that never launches
   ASTRA or retrains weights, provide an explicit full scientific rerun, and
   verify the generated tables/figures against both source artifacts and a
   frozen reference. Keep checkpointed full-rerun output separate from the
   canonical saved artifacts.
9. Documentation must identify the exact canonical figure, plotted categories,
   normalization order, phase, token definition, topology, traffic provenance,
   evaluation seeds, and weight-training provenance. Before deleting stale
   scripts or artifacts, inventory them against the canonical reproduction
   dependency closure; delete only after the latest saved rebuild passes and
   the intended commit path list has been reviewed explicitly.

For the current canonical training figures, start from
`paper_evaluation/CANONICAL_TRAINING_FIGURES.md`, use
`paper_evaluation/run_training_full_forward_16_32_64_degree8.py` for the main
full-MoE matrix, and use `paper_evaluation/run_64_degree_comparison.py` for the
measured degree dispatch inputs. Treat uniform-trained weights as supplied,
validated inputs; the figure-reproduction workflow must never retrain them.
The older `run_32_case.sh` and `run_64_case.sh` presets remain supporting
dispatch-only harnesses, not the final training-figure entrypoints.

When producing a new supplied weight table outside the figure-only workflow,
use `oric/microbench/reproducibility2/weights/reproduce.sh` and the V5.5 MC1 x
1,000 uniform-training requirement above. Never infer a new training budget
from the legacy MC16 x 10,000 metadata embedded in frozen figure inputs.

## Pitfalls

- **Run via the MLSynth venv**, not system Python: the script imports
  Chakra protobuf bindings.
  ```bash
  extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py ...
  ```
- **Auto-name encodes the seed in hex**, so `--seed 1` and `--seed 2`
  produce different output dirs. To override the name explicitly use
  `--name <my-name>`. Seed sweeps don't need a custom name.
- **`phase=combine` does not gate on dispatch traffic**. There is no FFN
  compute and no dispatch in the trace, so combine sends/recvs depend only
  on the lightweight starter compute. The combine-only wall is therefore a
  lower bound on the combine cost in a real layer (no contention with
  finishing dispatch traffic). Use `phase=both` for the realistic case.
- **Switch wall < strict sum of dispatch + FFN + combine** — the per-rank
  "max wall" reported is the slowest rank, but the slowest rank for
  dispatch, FFN, and combine may be different ranks. So the switch wall
  on `phase=both` is typically slightly under `dispatch_wall + max_rank_FFN
  + combine_wall`. The expander tends to stack closer to additive because
  the same ranks bottleneck both collectives (egress fan-out from the
  busiest source).
- **`mid-policy mass_weighted` operates inside the greedy candidate set**.
  It picks proportional to per-rank expert mass `p_D / Σ p_F` *within*
  `F ∩ D(t)` (or `F` if that is empty). So the policy mostly affects how
  ties are broken among free-ride forwarders; the residual-vs-free-ride
  split is determined by the greedy filter, not by the policy.
- **`mid-policy subset_lp` needs the LP table to match the routes file**.
  The default LP weights at
  `oric/microbench/routing_analysis/subset_aware_lp_weights_replacement_dedup_topk8_residual_bg.json`
  bake in the seed-315 16-node degree-8 expander adjacency. If you point
  `--routes-file` at a different graph, regenerate the LP first with
  `extern/MLSynth/mlsynth_venv/bin/python oric/microbench/routing_analysis/solve_subset_aware_lp.py`
  (edit `NEIGHBORS` in the script to match) and pass the new file via
  `--lp-weights-file`. The same K=8 file works for any K because case-2/3
  subsets at lower K are also enumerated.
- **Don't mix `--experts-compute=sized` and `--experts-compute=none`
  numbers in the same comparison** — they bill very different `phase=both`
  walls (the FFN dominates at K=8) and land in different output dirs
  (`expsized_i2048` vs `expnone` in the auto-name). The K-sweep table
  above is `sized`.
- **Docker daemon (`colima`) must be running** before invoking
  `run_microbench.sh`. If it isn't, the wrapper writes `Cannot connect to
  the Docker daemon` to the per-variant log and prints `NA ms` for the
  wall (it doesn't hang). Start with `colima start`.

## Related

- Generator + runner: `oric/microbench/gen_microbench.py`,
  `oric/microbench/run_microbench.sh`
- Standalone reference (longer): `oric/microbench/README.md`
- Full-workload runs: [`run-workload`](../run-workload/SKILL.md)
- MoE EP optimisation context: [`moe-ep-optimizations`](../moe-ep-optimizations/SKILL.md)
