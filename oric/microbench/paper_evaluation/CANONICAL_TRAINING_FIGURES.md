# Canonical Training Figures

This document freezes the three training figures that the
`reproducibility2` workflows must reproduce. It describes the final plotted
data, not older dispatch-only or distribution-aware exploratory results.
Offline BATON weights are treated as immutable inputs: these workflows must
validate and consume them, never train or silently replace them.

## Common Workload And Routing Configuration

- ASTRA-Sim, 5,120 unique source tokens/GPU before top-k multiplication.
- Top-k 8, 10, and 12; four experts/GPU.
- Held-out file traffic at runtime:
  - 16 GPUs: `traffic_matrix_16ranks_64experts_per_iteration.json`.
  - 32 GPUs: `traffic_matrix_32ranks_128experts_per_iteration.json`.
  - 64 GPUs: `traffic_matrix_256experts_per_iteration.json`.
- Degree-8 topology unless the degree figure explicitly says degree 16.
- Equal aggregate injection bandwidth: 100 GB/s/GPU. Degree-8 links are
  12.5 GB/s; degree-16 links are 6.25 GB/s.
- Full MoE (`phase=both`): dispatch, sized expert compute, and exact reverse
  combine. Hidden size is 7,168, intermediate size is 2,048, values are BF16,
  and the ASTRA EP packet setting is 1,000 KiB.
- Evaluation seeds are `0xdeadbeef`, `0xcafebabe`, and `0x12345678` for all
  16-/32-GPU rows and for the 64-GPU Switch. The 64-GPU expander rows use
  `0xdeadbeef`, as recorded in the source artifacts.
- Every plotted ratio is recomputed as the plotted wall-time aggregate divided
  by the matching Switch wall-time aggregate for the same size and top-k. A
  stored `time_ratio_vs_switch_mean` is not authoritative if it disagrees with
  the wall times in the same source table.

The four source categories are:

| Internal category | Paper label | Definition |
|---|---|---|
| `switch` | Switch | Flat source-to-destination traffic on the ideal shared switch. |
| `expander_no_opt` | Min-Hop | Independent shortest paths, without token-tree reuse. |
| `expander_bw_tax_only` | Bandwidth Tax | Distance-reduction token trees, without physical-link load scoring. |
| `expander_weighted_tree_load_balancer` | BATON | The same token-tree lookahead plus source-private projected-edge counters and static directed-edge costs. |

## Weight Provenance

There is one static table per `(topology, top-k)`, trained on synthetic uniform
traffic and never on an evaluation traffic file. Newly produced canonical
V5.5 weights use MC1 x 1,000 unique source tokens/GPU, seed `0x0badf00d`,
learning rate 0.05, and iterations 0--3. At most one continuation is run, only
when iteration 3 is the best preceding candidate. The convergence evidence is
documented in
[`../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md`](../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md).

Every new training, inference, degree, analytical, or isolation run must use
the metadata-matched tables under the single canonical root:

`generalized_expander/weights/v5_5_mc1_t1000/selected/`

The frozen tables consumed by the currently saved figures were produced
earlier with uniform MC16 x 10,000 training. Their embedded configuration is
authoritative for those already-produced artifacts and must remain unchanged.
They are legacy provenance only and must never be selected for a new run.
The old roots under `artifacts/16_32_uniform_weight_study/weights/` and
`artifacts/64_degree_comparison/weights/` exist solely to explain those saved
results.

Weight production is separate from the figure-reproduction workflows. Use the
dedicated V5.5 workflow in
[`../reproducibility2/weights/`](../reproducibility2/weights/README.md) to
produce new MC1 x 1,000 tables. A missing or metadata-incompatible table must
make a figure rerun fail before simulation; it must never trigger implicit
training or replacement.

## 1. Main Training Result

Canonical figure:
`full_moe_switch_normalized_breakdown_without_bar_values.{svg,pdf}`.
The historical filename is retained, but the final figure labels only BATON
bars with fractional overhead values.

The figure contains 27 stacked bars: three GPU sizes, three top-k values, and
three systems (Switch, BATON, Min-Hop). Color identifies the system; hatch
identifies dispatch, compute, and combine. Each total is normalized to the
matching Switch. The Bandwidth-Tax-only category is deliberately excluded
from this figure and retained for the isolation figure.

Canonical source:
`artifacts/training_full_forward_16_32_64_degree8/{configuration.json,raw_results.csv,summary.csv}`.
The 64-GPU Min-Hop k=10 and k=12 totals are the documented 2.5x extrapolations
from isolated 2,000-token/GPU ASTRA measurements; every other total is an
exact 5,120-token/GPU measurement.

## 2. Degree-8 Versus Degree-16

Canonical figure:
`full_moe_size_64_degree_impact_combined_spread_bw_aspect.{svg,pdf}`.

The figure contains Switch, BATON degree 8, and BATON degree 16 for top-k
8/10/12. Switch and degree-8 totals are measured full-MoE ASTRA results. The
degree-16 total is constructed from measured degree-16 dispatch, an exact
reverse-tree combine of equal duration, and the matching measured compute
component from the degree-8 full-MoE result:

```text
compute(k) = degree8_full_moe(k) - 2 * degree8_dispatch(k)
degree16_full_moe(k) = 2 * degree16_dispatch(k) + compute(k)
```

This is not a separately measured degree-16 `phase=both` ASTRA run. The
construction holds topology-independent expert work fixed and isolates the
network-degree effect. Its sources are the main training artifact above and
`artifacts/64_degree_comparison/comparison.csv`.

## 3. Routing And Bandwidth-Tax Isolation

Canonical figure:
`full_moe_k8_policy_overhead_vs_switch.{svg,pdf}`.

At top-k 8, the figure plots full-MoE overhead versus GPU count for BATON,
Min-Hop, and Bandwidth Tax. The zero line is the matching Switch. This isolates
the benefit of token-tree byte reuse (Min-Hop to Bandwidth Tax) from the
additional benefit of link-load placement (Bandwidth Tax to BATON).

The plotted overheads are:

| GPUs | BATON | Min-Hop | Bandwidth Tax |
|---:|---:|---:|---:|
| 16 | 0.6% | 43.6% | 7.8% |
| 32 | 3.0% | 68.8% | 11.6% |
| 64 | 15.1% | 101.1% | 30.2% |

This figure uses the same source artifact, seeds, wall times, and
normalization rule as the main training figure.

## Current Builders

- Scientific full-MoE driver:
  `run_training_full_forward_16_32_64_degree8.py`.
- Degree dispatch driver: `run_64_degree_comparison.py`.
- Figure builder:
  `../generalized_expander/paper/figures/plot_acm_baton_comparisons.py`.
- Figure outputs:
  `../generalized_expander/paper/figures/requested_16_32_64/`.

Independent saved rebuild, full rerun, and verification entrypoints are under:

- `reproducibility2/training/`
- `reproducibility2/degree_comparison/`
- `reproducibility2/routing_isolation/`

These are thin gates around the canonical drivers and plotter. Every `full`
rerun consumes the shared V5.5 MC1 x 1,000 tables and never trains or copies
weights. `saved` rebuilds retain their embedded legacy provenance without
making those tables eligible for a new experiment.
