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
- `regular`   — same loop, with both optimisations turned off:
  - Pick `D` uniformly from `F(A, C)`, no `dest_set` filter.
  - Bill `residual_count[A][D]` for **every** `(token, C, D)` relay
    where `D ∉ dest_set(t)` — no dedup. Random uniform picks still
    occasionally land on `D ∈ dest_set` (so the `A -> D` push exists
    anyway and the relay costs no extra byte); that is a fact about
    the wire, not an optimisation, so it always reduces the residual
    whether or not greedy is on.

At K=1 the two modes degenerate to the same routing decisions: every
token has only one destination, so `F ∩ dest_set` is always empty and
the per-token dedup never fires. Their traces are byte-for-byte and
wall-for-wall identical at K=1.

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
| `--mid-policy {uniform, mass_weighted}` | `uniform` | Inside the greedy free-ride candidate set (see below). |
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
     - `regular`: pick `D` uniformly from `F` (no greedy filter). Bill
       `residual_count[A][D]` for every `(token, C, D)` with
       `D ∉ D(t)`, no dedup.
3. `forward_count[A][D][C] += 1` in either case.

Combine reuses the same routing decisions in reverse: the same mid `D` is
the fusion point in the `pbfr` (or `regular`) emit, so `D -> A_fused`
wire bytes equal `A -> D` direct dispatch bytes for that mode.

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
| 2 | dispatch |  1.82 ms  | 2.47 (+35.7% / +32.9%)        | 2.66 (+46.2% / +43.7%)     |
| 2 | combine  |  1.79 ms  | 2.47 (+38.0% / +32.9%)        | 2.66 (+48.6% / +43.7%)     |
| 2 | both     |  4.63 ms  | 6.08 (+31.3% / +32.9%)        | 6.46 (+39.5% / +43.7%)     |
| 4 | dispatch |  3.17 ms  | 3.96 (+24.9% / +17.2%)        | 4.77 (+50.5% / +38.2%)     |
| 4 | combine  |  3.21 ms  | 3.99 (+24.3% / +17.2%)        | 4.77 (+48.6% / +38.2%)     |
| 4 | both     |  8.27 ms  | 10.31 (+24.7% / +17.2%)       | 11.85 (+43.3% / +38.2%)    |
| 8 | dispatch |  5.33 ms  | 6.15 (+15.4% / +5.5%)         | 7.86 (+47.5% / +29.3%)     |
| 8 | combine  |  5.31 ms  | 6.25 (+17.7% / +5.5%)         | 7.86 (+48.0% / +29.3%)     |
| 8 | both     | 15.13 ms  | 17.32 (+14.5% / +5.5%)        | 18.37 (+33.8% / +29.3%)    |

Variance across the 5 seeds is small: byte stdev ≤ 0.3 % of the mean,
wall stdev 2–9 % depending on phase (worst at K=1 phase=combine).

Observations:

- **K=1 piggyback ≡ regular** to the byte and the millisecond. Every
  token has a single destination, so the greedy free-ride filter has
  nothing to pick (`F ∩ dest_set` is always empty) and the per-token
  residual dedup never fires. The two modes' routing decisions are
  identical, so the trace and bytes are identical.
- **`piggyback` byte overhead drops sharply with K** (+46.7 % at K=1 →
  +5.5 % at K=8): higher K makes `D(t)` cover more of `N(A)`, so most
  multi-hop relays land on a `D` already in `dest_set` and ride for
  free without billing residual.
- **`regular` byte overhead also drops with K** (+46.7 % → +29.3 %), but
  more slowly: random uniform picks accidentally land in `dest_set`
  with probability `|F ∩ dest_set| / |F|`, which grows with K but more
  weakly than greedy's directed pick.
- **Wall overhead for `regular` is roughly flat across K** (+43–50 %)
  because the trace structure is the same as piggyback (same node count
  per rank, same dependencies); wall is dominated by link saturation on
  the busiest A→D link, which scales with bytes more than with K.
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
