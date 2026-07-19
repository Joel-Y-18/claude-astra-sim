# Paper Evaluation: Reproducible 16-, 32-, And 64-GPU Cases

This directory is the canonical paper reproduction harness. It runs four
routing categories on identical sampled tokens through both the fast
physical-byte model and exact ASTRA-sim Analytical Congestion Aware traces.
The final category is the V5.5 weighted source-local balanced-lookahead policy.
The completed 32-GPU table is in [`RESULTS_32.md`](RESULTS_32.md).
The corrected distribution-agnostic 16-/32-GPU weighted-tree study is in
[`RESULTS_16_32_UNIFORM_WEIGHTS.md`](RESULTS_16_32_UNIFORM_WEIGHTS.md). Its
uniform-trained tables supersede the traffic-file-trained weighted-tree claim
when the runtime is not assumed to know expert popularity in advance.
The completed 64-node degree-16, three-seed ASTRA-sim study is in
[`RESULTS_64_DEGREE16_UNIFORM_WEIGHTS.md`](RESULTS_64_DEGREE16_UNIFORM_WEIGHTS.md).
The controlled degree-8 versus degree-16 file-traffic comparison is in
[`RESULTS_64_DEGREE_COMPARISON.md`](RESULTS_64_DEGREE_COMPARISON.md).
The final four-category paper frontier is in
[`FRONTIER_16_32.md`](FRONTIER_16_32.md), with reproducible assembly and rerun
commands in `run_16_32_frontier.py`.
The top-k/seed regression is analyzed in
[`DIAGNOSIS_32_TOPK.md`](DIAGNOSIS_32_TOPK.md).
The accompanying 16-/32-node MixNet comparison is documented in
[`MIXNET_EVALUATION.md`](MIXNET_EVALUATION.md).
The citation-aligned 16-GPU FAST bounded-Zipf topology/BATON experiment is
documented in
[`FAST_ZIPF_TOPOLOGY_EVALUATION.md`](FAST_ZIPF_TOPOLOGY_EVALUATION.md) as a
historical ablation; its obsolete runner and checkpoints were removed.
The dense 3--14 MB smooth Zipf--Mandelbrot sweep is documented separately in
[`SMOOTH_ZIPF_TOPOLOGY_EVALUATION.md`](SMOOTH_ZIPF_TOPOLOGY_EVALUATION.md) as a
historical ablation; its obsolete runner and checkpoints were removed.
The current paper skew figure, which replaces the independent smooth-Zipf
presentation with a correlated/head-smoothed Zipf construction and full-MoE
ASTRA runs, is documented in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
Its frozen reproduction entrypoint is
`reproducibility2/mixnet/reproduce.sh`.
The recorded Qwen3 layer-0 EP128 five-policy experiment is documented in
[`QWEN3_EP128_TOPOLOGY_EVALUATION.md`](QWEN3_EP128_TOPOLOGY_EVALUATION.md) as
a historical dispatch-only diagnostic. Its obsolete runner and checkpoints
were removed after the reduced EP16 anchor superseded it.
The final 16-/32-/64-GPU full-MoE inference result is documented in
[`inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md).
It reuses the canonical V5.5 uniform-trained MC1 x 1,000 weights unchanged at
64, 128, and 256 evaluation tokens/GPU. The two resumable simulation drivers are
`inference/run_inference_weighted_tree_16_32.py` and
`inference/run_inference_full_moe_64.py`;
`inference/plot_inference_full_moe_16_32_64.py` joins their three-seed ASTRA summaries.
The final graph contains Switch, BATON, and Min-Hop at top-k 8/10/12 and
normalizes every policy to its matching Switch seed before averaging. The
16/32 bandwidth-tax-only rows remain supporting ablation data but are not
plotted in the final inference figure.
The current training full-forward study is documented in
[`RESULTS_TRAINING_FULL_FORWARD_16_32_64_DEGREE8.md`](RESULTS_TRAINING_FULL_FORWARD_16_32_64_DEGREE8.md).
It preserves the dispatch-only frontier and adds separate `phase=both` results
for 16/32/64-GPU degree-8 expanders. The memory-limited 64-GPU no-optimization
k=10 and k=12 cells are filled from isolated 2,000-token/GPU ASTRA runs using
the documented 2.5 extrapolation factor.
The exact specification for the three canonical training figures—the main
27-bar result, the degree-8/degree-16 comparison, and the top-k-8 routing/
bandwidth-tax isolation—is in
[`CANONICAL_TRAINING_FIGURES.md`](CANONICAL_TRAINING_FIGURES.md). Figure ratios
are always recomputed from the wall-time values and the matching Switch value;
stale pre-aggregated ratio columns are not used.
The dispatch and full-MoE analytical-model validation against these saved
ASTRA results is documented in
[`ASTRA_ANALYTICAL_CORRELATION.md`](ASTRA_ANALYTICAL_CORRELATION.md).

## Fixed presets

| Parameter | 32-GPU case | 64-GPU case |
|---|---:|---:|
| Expander | optimized degree 8, diameter 2 | optimized degree 8, diameter 3 |
| Experts | 128 (4/GPU) | 256 (4/GPU) |
| Unique tokens/GPU | 5,120 | 5,120 |
| Top-k | 8, 10, 12 | 8, 10, 12, 16, 20 |
| Traffic file | `traffic_matrix_32ranks_128experts_per_iteration.json` | `traffic_matrix_256experts_per_iteration.json` |

Both cases use hidden size 7,168, bf16, dispatch only, 1,000 KiB EP packets,
100 GB/s aggregate injection per GPU, and three evaluation seeds:
`0xdeadbeef`, `0xcafebabe`, and `0x12345678`.

Those fixed presets describe the historical dispatch-only harness. The final
training figures instead use the full-MoE configuration frozen in
`CANONICAL_TRAINING_FIGURES.md`: `phase=both`, sized compute, exact combine,
and top-k 8/10/12. At 64 GPUs the Switch has three seeds and expander modes
have the recorded `0xdeadbeef` seed.

The 32×128 traffic file groups every four source rows of the extrapolated
128×128 source file. This preserves the established 32-node experiment and is
explicitly labeled extrapolated. The harness refuses a missing file instead of
falling back to uniform traffic.

## Compared categories

| Category | Exact definition |
|---|---|
| `switch` | Flat source-to-destination dispatch on the shared switch. |
| `expander_no_opt` | Each destination independently follows a shortest path; no token-tree reuse. |
| `expander_bw_tax_only` | Aggressive token-tree reuse with remaining-distance-reduction lookahead and no physical-edge load score. |
| `expander_weighted_tree_load_balancer` | The same lookahead, source-private projected edge-load counters, and an offline-trained static directed-edge congestion cost. |

The final runtime policy remains decentralized: a GPU reads a fixed cost table
and only counters for trees that it originates. It never reads another GPU's
live traffic state.

## Weight training and evaluation isolation

Static weights intended to generalize to unknown runtime traffic must be
trained on synthetic uniform traffic. Traffic-matrix files and evaluation
seeds remain held out. The canonical V5.5 production requirement is one table
per `(topology, top-k)`, one Monte Carlo workload with 1,000 unique source
tokens/GPU, seed `0x0badf00d`, learning rate 0.05, and iterations 0--3. At
most one continuation is run, only when iteration 3 is the best preceding
candidate. There is no silent unweighted fallback. The k=8 convergence sweep,
selection rule, and isolated training times are documented in
[`../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md`](../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md).

Saved MC16 x 10,000 and other larger-budget tables remain the immutable inputs
for figures already produced from them. That is historical artifact
provenance, not the required budget for newly produced weights.

Every new experiment driver defaults to the shared selected root:

`oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/`

The latest full-MoE and degree-dispatch BATON measurements made with those
tables are committed under
[`artifacts/v5_5_mc1_t1000_selected_weight_results/`](artifacts/v5_5_mc1_t1000_selected_weight_results/README.md).
They are the result source of truth for new selected-weight measurements; the
older multi-category artifacts remain the source for unchanged baseline rows
and frozen figures.

This applies to training, inference, degree comparison, analytical
correlation, and routing-isolation reruns. A requested topology/top-k without
exactly one metadata-matching table fails before evaluation. Normal experiment
drivers never train or silently substitute a table.

The dedicated new-weight entrypoint is:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh train --jobs 4
```

It writes only under its ignored local output directory and never replaces
the frozen tables consumed by the figure workflows.

Older saved `run_32_case.sh`/`run_64_case.sh` artifacts that embedded
distribution-specific training remain historical comparisons only. The
current Python case drivers use the shared uniform MC1 x 1,000 tables.

## Commands

```bash
# 32 GPUs
./oric/microbench/paper_evaluation/run_32_case.sh --mode fast
./oric/microbench/paper_evaluation/run_32_case.sh --mode astra
./oric/microbench/paper_evaluation/run_32_case.sh --mode all

# 64 GPUs
./oric/microbench/paper_evaluation/run_64_case.sh --mode fast
./oric/microbench/paper_evaluation/run_64_case.sh --mode astra
./oric/microbench/paper_evaluation/run_64_case.sh --mode all

# 64 nodes, controlled degree-8 versus degree-16 file-traffic comparison.
# Runs the shared switch once, not once per expander degree.
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/run_64_degree_comparison.py --mode all

# Inference: 16/32 GPUs, T=64/128/256, k=8/10/12, existing weights only.
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/inference/run_inference_weighted_tree_16_32.py \
  --stage all --jobs 4

# Matching 64-GPU full-MoE rows, again without weight training.
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/inference/run_inference_full_moe_64.py --jobs 3

# Rebuild and verify the final 16/32/64 graph from saved results.
./oric/microbench/reproducibility2/inference/reproduce.sh saved

# Rebuild and verify the current correlated-Zipf full-MoE figure.
./oric/microbench/reproducibility2/mixnet/reproduce.sh saved

# Training full-forward matrix; existing dispatch outputs are untouched.
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/run_training_full_forward_16_32_64_degree8.py \
  --jobs 2
```

For the frozen degree-comparison artifact, static weights were trained on
uniform MC16 workloads at 10,000 tokens/node; that statement describes saved
provenance only. The current degree driver and reproducibility gate use the
shared MC1 x 1,000 tables. Both degree-8 and degree-16 runtime evaluations use
`traffic_matrix_256experts_per_iteration.json`.

An ASTRA command audit without generating traces or running Docker:

```bash
./oric/microbench/paper_evaluation/run_32_case.sh --mode astra --dry-run
```

A small smoke test:

```bash
./oric/microbench/paper_evaluation/run_32_case.sh \
  --mode fast --top-k 8 --seeds 0xdeadbeef \
  --tokens-per-rank 8 \
  --output-dir /tmp/paper32-smoke
```

## Checkpointing and outputs

Results are checkpointed after every `(backend, seed, top-k, category)`.
Re-running skips completed rows. `--force` replaces the selected result store.
Generated Chakra payloads are deleted after successful ASTRA runs unless
`--keep-traces` is passed; compact metadata and logs remain.

Default ignored output directories are:

```text
oric/microbench/paper_evaluation/output/32gpu_file_training/
oric/microbench/paper_evaluation/output/64gpu_file_training/
```

Each contains `results.json`, raw `results.csv`, across-seed `summary.csv`,
trained weights, and ASTRA trace metadata/logs. Fast rows report physical
bytes, bandwidth tax, maximum-link load/spread, sender spread, and tree depth.
ASTRA rows report maximum-rank wall time and slowdown against the matching
switch seed/top-k.

Compact, tracked artifacts for completed paper claims live under
`artifacts/<preset>/`: exact trained weights plus raw and aggregate result
tables. The 32-GPU preset reuses and validates these tracked weights by
default; custom parameters train a separate table in their output directory.

## Runtime and version

The fast backend enumerates all token trees, and held-out weight training is
the most expensive fast step. ASTRA cases run sequentially with verbose
schedule/network diagnostics suppressed; this changes logging only, not the
simulation.

Policy details and limitations are documented in
[`V5.5 Weighted Source-Local Balanced Lookahead`](../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/README.md).
