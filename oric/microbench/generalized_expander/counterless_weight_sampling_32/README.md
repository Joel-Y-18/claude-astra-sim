# 32-GPU Counter Ablation: Statistical Sampling vs Counters

This is the canonical 32-GPU ablation of BATON's source-local runtime
counters. It asks whether the same frozen, offline-trained directed-link cost
table can be used without counters by sampling routing choices statistically.
The experiment never retrains or adapts the cost table.

The scientific comparison is:

1. **BATON With Counters** — distance-reduction lookahead plus source-private
   directed-edge counters and the frozen link costs.
2. **Statistical Sampling** — the same lookahead objective, topology, traffic,
   and frozen link costs, but no source-local counter table.

Switch is also evaluated on every identical sampled workload to retain the
usual paper baseline and validate the full result table. It is deliberately
omitted from the counter-ablation figure because it is not the ablated
variable.

## Canonical Figure

The canonical figure basename is `counter_ablation_full_moe_mean`:

- [`counter_ablation_full_moe_mean.svg`](results/figures/counter_ablation_full_moe_mean.svg)
- [`counter_ablation_full_moe_mean.pdf`](results/figures/counter_ablation_full_moe_mean.pdf)

It is one absolute-time line graph with traffic distribution on the x-axis and
`Collective Wall Time [ms]` on the y-axis. The two plotted lines are `BATON
With Counters` and `Statistical Sampling`, using the first two colors of
Seaborn's colorblind palette. There is no normalization and no Switch line.

Each plotted point is the arithmetic mean of the three ASTRA-Sim maximum-rank
full-MoE wall times for that policy and traffic distribution. The percentage
beside each vertical policy gap is computed in paired order: divide
Statistical Sampling by BATON With Counters for each evaluation seed, average
the three ratios, subtract one, and multiply by 100. Thus the percentages are
not ratios of already-rounded point labels.

| Traffic | BATON With Counters | Statistical Sampling | Paired Penalty |
|---|---:|---:|---:|
| Recorded File | 17.734930 ms | 19.191549 ms | +8.21% |
| Uniform | 16.187859 ms | 17.009588 ms | +5.08% |

## Frozen Evaluation Configuration

| Field | Canonical Value |
|---|---|
| EP topology | 32 GPUs, degree 8 |
| Experts | 128 total, four/GPU |
| Tokens | 5,120 unique source tokens/GPU before top-k multiplication |
| Top-k | 8 distinct experts/token; multiple experts may map to one destination GPU |
| Evaluation seeds | `0xdeadbeef`, `0xcafebabe`, `0x12345678` |
| Traffic | Recorded-file and uniform, evaluated separately |
| Phase | Full MoE: dispatch, sized expert FFN compute, exact reverse-tree combine |
| Activation | Hidden size 7,168, BF16 (two bytes/value) |
| Expert compute | SwiGLU `6 * 7168 * 2048` FLOPs per expert application |
| ASTRA packet | 1,000 KiB; this is the training/non-inference packet setting |
| Residual route search | At most three physical hops per staged extension; the complete token tree can be deeper |
| ASTRA wall metric | Maximum completion time across all 32 ranks |
| Fast metrics | Dispatch physical bytes and directed-link matrix spread |

The fixed expander is:

```text
oric/expander_switch_graph/
  expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/
  routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json
```

All categories use the same per-seed expert picks. Recorded-file traffic comes
from:

```text
extern/MLSynth/distribution_files/
  traffic_matrix_32ranks_128experts_per_iteration.json
```

Uniform evaluation uses the generator's seeded uniform mode with Dirichlet
alpha `1e6`; it does not read the recorded traffic matrix.

The ASTRA-Sim system and network presets are:

- System: `oric/microbench/configs/system/1D_32npus.json` — 800 TFLOP/s peak
  and 1,600 GB/s local memory bandwidth.
- Switch: `oric/microbench/configs/network/1D_32npus_shared_switch.yml` —
  100 GB/s, 500 ns, with the switch topology split and randomized link queue.
- Expander: `oric/microbench/configs/network/1D_32npus_fc.yml` — only the
  degree-8 edges emitted by the trace are used; each is 12.5 GB/s, for 100
  GB/s aggregate port bandwidth/GPU, with 500 ns latency.
- Remote memory: `examples/remote_memory/analytical/no_memory_expansion.json`.

## Runtime Policy Semantics

Both expander policies use `piggyback_generalized` dispatch,
`lookahead_distance_reduction`-equivalent staged tree construction, and
`pbfr` exact reverse-tree combine. They first maximize the same topology-only
distance-reduction lookahead score. The difference is how equally useful
actions are selected.

### BATON With Counters

Generator policy:
`source_local_weighted_edge_balance_lookahead`.

For a tree rooted at source GPU `A`, only `A` owns and updates the counter
table. It cannot observe counters belonging to other source GPUs. The
projected score of a directed edge is:

```text
(source_local_edge_counter + 1) * saved_link_cost
```

A larger saved cost makes an edge less desirable. For a multi-edge candidate
path, BATON lexicographically minimizes the maximum projected edge score and
then the sum of projected edge scores. Its source-local counters are updated
as the tree emits physical edges.

### Statistical Sampling

Generator policy: `stateless_weighted_sampling_lookahead`.

This policy allocates and updates no source-local decision counter table.
Among actions tied on the same distance-reduction objective, it samples joint
destination/relay choices with probability proportional to the inverse of the
saved static path cost:

```text
P(action) proportional to 1 / path_cost
path_cost = sum(saved_link_cost for every directed edge in the path)
```

For a one-edge action this reduces to inverse directed-link cost. Analytical
emitted-link totals are still accumulated after decisions so the trace and
fast metrics can be constructed; those totals are not consulted by the
statistical-sampling policy.

## Frozen Link-Cost Training Provenance

Both policies reuse exactly this artifact:

```text
oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/
  baton_v5_5_32d8_K8_uniform_mc1_T1000_seed0badf00d.json
```

Its frozen provenance is:

| Field | Value |
|---|---|
| Artifact format | `source_local_weighted_lookahead_link_costs_v1` |
| Training topology | Same 32-GPU degree-8 routes file used for evaluation |
| Training experts/top-k | 128 experts, top-k 8 |
| Training traffic | Uniform; no distribution file |
| Training tokens | 1,000 unique tokens/GPU |
| Monte Carlo base seed | `0x0badf00d` |
| Monte Carlo samples | One deterministic workload |
| Refinement updates | Three, learning rate 0.05 |
| Selected checkpoint | Best iteration 3 |

The single Monte Carlo workload seed is:

```text
0x0badf00d
```

This is the optimizer Monte Carlo sample, not an evaluation seed. The three
evaluation seeds are disjoint from the training workload. One table is
trained for the fixed `(topology, policy, top-k)` and reused unchanged across
both held-out evaluation traffic distributions.

## Complete Saved Results

The runner produces both the fast analytical rows and ASTRA-Sim rows for
Switch and the two expander policies. The compact canonical sources are:

- [`configuration.json`](results/configuration.json) — frozen experiment
  configuration.
- [`raw_results.csv`](results/raw_results.csv) — 36 rows: two traffic
  distributions, three categories, three seeds, and two backends.
- [`summary.csv`](results/summary.csv) — three-seed aggregates.

Three-seed full-MoE ASTRA means, including the unplotted Switch context:

| Traffic | Switch | BATON With Counters | Statistical Sampling |
|---|---:|---:|---:|
| Recorded File | 17.226402 ms | 17.734930 ms (+2.96%) | 19.191549 ms (+11.41%) |
| Uniform | 15.483992 ms | 16.187859 ms (+4.55%) | 17.009588 ms (+9.85%) |

The parenthesized values are paired per-seed overheads relative to the
matching Switch workload, averaged after division.

Fast dispatch metrics show that removing counters changes load placement, not
the tree's total byte tax:

| Traffic | Policy | Bandwidth Tax vs Switch | Maximum / Average Positive Directed-Link Entry |
|---|---|---:|---:|
| Recorded File | BATON With Counters | 1.081796 | 1.106269 |
| Recorded File | Statistical Sampling | 1.081724 | 1.242150 |
| Uniform | BATON With Counters | 1.081802 | 1.029291 |
| Uniform | Statistical Sampling | 1.081737 | 1.103044 |

The near-identical byte tax and higher maximum/average link entry isolate the
counter benefit: counters adapt the frozen static costs to earlier choices in
the same source's collective, preventing independent statistical choices from
accumulating on a few physical links.

## Current Entrypoints

Full scientific rerun, including fast and ASTRA-Sim rows:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/counterless_weight_sampling_32/run.py
```

The recorded-file and uniform sweeps run concurrently by default. Large
resumable traces and logs are written under ignored `output/` directories;
compact results are written under `results/`.

Regenerate the canonical figure from the compact saved rows without launching
ASTRA-Sim or retraining weights:

```bash
python3 \
  oric/microbench/generalized_expander/counterless_weight_sampling_32/plot_results.py
```

The plotting interpreter must provide ReportLab. These experiment-local
commands are the authoritative low-level entrypoints; the reproducibility
wrapper may call them but must not duplicate their scientific configuration.

The stable saved rebuild, full checkpointed rerun, and frozen-reference
verification workflow is documented in
[`reproducibility2/sampling_vs_counters`](../../reproducibility2/sampling_vs_counters/README.md).
