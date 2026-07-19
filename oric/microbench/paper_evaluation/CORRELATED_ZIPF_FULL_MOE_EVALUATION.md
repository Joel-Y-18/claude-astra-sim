# Correlated Zipf Full-MoE Topology Evaluation

This is the canonical description of the current 16-GPU skew figure. The
paper figure compares five routing/topology policies over six reproducible
synthetic workloads and two recorded-workload anchors. It supersedes the
independent smooth-Zipf figure as the current skew result; the older smooth
Zipf, ordinary Zipf, FAST, link-bell, and hybrid-switch studies remain
historical ablations and are not inputs to this figure.

## How The Workload Model Evolved

This figure is the end of a sequence of workload-model experiments. The
discarded approaches were useful diagnostics, but they did not simultaneously
reproduce the two structures visible in recorded MoE traffic:

1. **global expert popularity:** some experts remain hot after aggregating
   traffic from every source; and
2. **source-local preference:** each source has its own hot and cold experts,
   so skew is not only a set of uniformly popular destinations.

The earlier experiments were:

| Workload model | What it tested | Why it was not used for the paper curve |
|---|---|---|
| Power-transform of the recorded rows | Increased the probability of already-popular experts. | It mostly amplified a few destination columns. Increasing the parameter looked like making selected experts globally dominant, rather than creating a controlled family of sparse hot source/destination relationships. |
| Random sparse link hotspots and Gaussian `link_bell` fields | Created hot endpoint pairs directly and preserved more of the recorded destination marginal. | Sparse hotspots looked discontinuous and synthetic; the bell field was visually smoother but had no standard workload definition that another paper could reproduce without our implementation. |
| Ordinary per-source Zipf | Provided a standard, reproducible skew parameter. | Its head was too narrow: moderate endpoint CV was obtained by concentrating too much probability on one expert, and independent source rankings did not preserve globally hot experts. |
| FAST bounded Zipf pair weights | Followed the bounded inverse-CDF construction from FAST over support 1--10,000. | Its useful parameter range began at much larger endpoint skew than our recorded anchors. Independent pair samples also model pair-size variability, not persistent global expert popularity. |
| Shifted/smoothed Zipf--Mandelbrot, `p(r) proportional to (r+16)^(-alpha)` | Spread probability over a wider head and produced the desired low-to-moderate CV range. | It fixed the single-expert spike, but independently permuted ranks per source. Consequently it represented source-local hot experts without also retaining a stable global set of hot experts/destinations. |

The final correlated/head-smoothed Zipf--Mandelbrot construction explicitly
contains both components. The shared term `g(e)` keeps the same experts hot
globally, while `l_s(e)` gives every source a reproducible local ranking. The
four-expert plateau prevents one expert from absorbing nearly all excess
traffic, and placement-stratified global ranks prevent the synthetic head from
collapsing accidentally onto a single GPU. This makes the synthetic matrices
closer in structure to both recorded anchors while retaining a standard,
fully specified parameterization and a smooth endpoint-CV sweep.

## Historical Topology-Optimized And Hybrid Study

Before choosing the current five-policy figure, we also evaluated the
MixNet-inspired topology mechanisms directly. “Fully direct-connect” meant a
traffic-optimized degree-8 simple graph, not an all-pairs fabric. Its
non-neighbor traffic used independent shortest paths. The hybrid assigned six
12.5 GB/s graph ports to the heaviest endpoint pairs and sent every remaining
pair through a parallel 25 GB/s switch port.

On the recorded dispatch workload, the final same-seed diagnostic was:

| GPUs | Switch | Uniform-trained BATON | Topology-optimized, naive | Six-port graph + switch |
|---:|---:|---:|---:|---:|
| 16 | 5.089588 ms | 5.106555 ms | 8.005935 ms | 13.701921 ms |
| 32 | 6.027945 ms | 6.221613 ms | 11.003871 ms | 19.071031 ms |

These values are historical diagnostics, not inputs to the current graph. We
learned four things from them:

- The first weighted-expander comparison was invalid because its weights were
  trained on the evaluated distribution. All later BATON tables, including
  every table in the current figure, are trained only on held-out uniform
  traffic.
- Optimizing a graph for direct demand alone was insufficient. The final
  topology search instead evaluates the exact naïve routed physical-link load
  after shortest-path routing and optimizes its maximum directed-link load.
- The heavy-pair hybrid did connect the largest endpoint demands directly,
  but it did not improve smoothly as the artificial skew increased. Much of
  the apparent skew in the early sweeps came from globally hot destination
  columns rather than a growing set of reusable hot links.
- Our simple-graph ASTRA model could not represent MixNet's optional multiple
  parallel circuits between the same pair. Combined with the separate switch
  bottleneck, the six-port hybrid was substantially slower and was removed
  from the paper comparison.

The obsolete MixNet traces, figures, and wrappers have been deleted. This
section preserves the method and the conclusions without treating that study
as a current reproducible result.

The superseded ordinary-, smooth-, and FAST-Zipf runners and their generated
stores have likewise been removed. The table above preserves why each model
was rejected. The small recorded DSv3 and Qwen3 inputs still needed by the
analytical comparison were migrated into
`artifacts/correlated_zipf_topology/16n/recorded_analytical_inputs` so the
current runner has no dependency on a stale experiment tree.

## Synthetic Workload

The synthetic distribution combines a persistent global expert ranking with
an independent source-local ranking:

```text
p_s(e) = rho * g(e) + (1 - rho) * l_s(e)
g(e), l_s(e) proportional to (max(rank(e), h) + q)^(-alpha)
```

The frozen parameters are `rho=0.85`, `q=16`, and `h=4`. The four-expert head
plateau avoids concentrating nearly all excess demand on one expert. Global
ranks use seed `0xc011ab1e`; source-local ranks use seed `0x0010ca1`. The
global order is stratified so each block of 16 ranks places one expert on each
destination GPU. Expert placement uses the independent seed `0x00c0ffee`.

For each source, 5,120 top-8 expert sets are sampled without replacement with
the Gumbel top-k construction. Expert selections are then placed and
coalesced into the realized 16-by-16 source/destination matrix. Its diagonal
is removed before calculating the endpoint-pair coefficient of variation,
`CV = sigma / mu`.

The six alpha values were calibrated by deterministic bisection. Each x
coordinate is the mean realized endpoint-pair CV over seeds `0xdeadbeef`,
`0xcafebabe`, and `0x12345678`:

| Point | Alpha | Endpoint-pair CV | Destination CV | Hottest destination / mean |
|---|---:|---:|---:|---:|
| A | 0.970115661621 | 0.059025 | 0.051340 | 1.0897 |
| B | 1.482925415039 | 0.096834 | 0.087714 | 1.1495 |
| C | 2.214202880859 | 0.161333 | 0.150140 | 1.2410 |
| D | 3.041839599609 | 0.242379 | 0.229252 | 1.3500 |
| E | 3.533111572266 | 0.290765 | 0.276415 | 1.4146 |
| F | 4.216003417969 | 0.355204 | 0.339167 | 1.4972 |

The calibration and distribution matrices are produced by
`run_correlated_zipf_distribution_study.py`. The x-axis is computed from the
realized runtime input before topology routing; ASTRA physical-link loads do
not affect it.

## Recorded Anchors

The DSv3 marker uses the recorded EP16 traffic construction. Its plotted
single-seed endpoint CV is 0.059693. The Qwen3 marker starts from the recorded
128-by-128 layer-0 matrix with SHA-256
`f0f9e0ac1710bf2f78aec3cd6cc6d63336cb3440e074027576c6fb8a7c8406ec`.
Seeded 2-to-1 source/expert pairing reduces it to 64 experts, and a balanced
placement maps four experts to each of 16 GPUs. Every GPU contributes 1,280
tokens from each resident source-expert row, for 5,120 tokens/GPU. The Qwen3
single-seed endpoint mean is 2,142.025 tokens/pair, its standard deviation is
574.501 tokens, and its CV is 0.268204.

DSv3 uses a diamond marker and Qwen3 a square. They are isolated recorded
points and are not connected to the synthetic curve.

## Compared Policies

| Result key | Figure label | Exact definition |
|---|---|---|
| `shared_switch` | Switch | One 100 GB/s shared-switch port per GPU. |
| `expander_weighted_tree_uniform_train` | BATON | Fixed degree-8 expander with the original `source_local_weighted_edge_balance_lookahead` policy. |
| `expander_naive_routing` | Min-Hop | Fixed degree-8 expander with independent shortest-path routing and no token-tree reuse. |
| `optimized_graph_8_naive` | Topology Optimized | Traffic-specific degree-8 graph with independent shortest-path routing. |
| `topology_optimized_weighted_routing` | Topology Optimized, BATON | The same traffic-specific graph with the original BATON policy. |

For each synthetic workload, topology construction starts from six
direct-pair-seeded trials, with three restarts and 6,000 direct-seed iterations
per trial. Candidate degree-preserving swaps are then evaluated for up to
20,000 iterations using the exact naive routed-load objective: minimize the
maximum directed physical-link load, then total wire bytes, then squared link
load. The graph is optimized for the realized workload and is reused unchanged
by both topology-optimized policies.

BATON does not train on evaluated traffic. The fixed expander uses one uniform
table for all six synthetic points. Every optimized graph receives its own
uniform-trained table. All tables use the repository-wide V5.5 policy: seed
`0x0badf00d`, one Monte Carlo workload of 1,000 tokens/GPU per optimizer
update, three updates at learning rate 0.05, and at most one three-update
refinement. The fixed-expander table is the canonical saved table
`baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json`; it is reused for
synthetic, DSv3, and Qwen3 without retraining. Runtime policy and
weight-training policy are both
`source_local_weighted_edge_balance_lookahead`.

## Full-MoE Simulation

All new simulations use ASTRA-sim Analytical Congestion Aware with
`phase=both`: dispatch, sized expert FFN compute, and exact combine. The base
shape is 16 GPUs, 64 experts, four experts/GPU, top-k 8, 5,120 tokens/GPU,
BF16, hidden size 7,168, intermediate size 2,048, 100 GB/s aggregate
injection/GPU, and 1,000 KiB EP packets.

For synthetic points, one global multiplier preserves the recorded anchor's
total remote token-copy payload after coalescing. The implementation realizes
that multiplier by changing the effective hidden size. Consequently the sized
FFN compute also uses the effective hidden size; this is not a fixed-7,168
compute sweep. The effective hidden sizes for A--F are 7,128, 7,074, 6,972,
6,843, 6,773, and 6,691. Pair ratios and destination sets are unchanged.

The six synthetic points and Qwen3 use evaluation seed `0xdeadbeef` only.
DSv3 Topology Optimized and Topology Optimized, BATON also use that one seed.
To preserve the exact values already used by the full-MoE paper figure, the
DSv3 Switch, BATON, and Min-Hop entries are three-seed means imported from
`generalized_expander/paper/figures/requested_16_32_64/acm_baton_comparisons/full_moe_baton_normalized_breakdown.csv`.
The aggregate CSV labels those three rows with `aggregation=three_seed_mean`;
the other rows are single-seed measurements. Error bars are therefore not
claimed by this figure.

## Results

Wall times below are the values plotted by the current absolute and
switch-relative full-MoE figures.

| Workload | CV | Switch | BATON | Min-Hop | Topology Optimized | Topology Optimized, BATON |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.059025 | 15.146106 | 15.280739 | 21.516539 | 20.752739 | 15.519296 |
| B | 0.096834 | 15.957373 | 16.082115 | 22.432811 | 20.985131 | 16.499821 |
| C | 0.161333 | 17.173831 | 17.375643 | 23.789123 | 22.125241 | 17.979056 |
| D | 0.242379 | 18.620684 | 18.931048 | 25.379084 | 23.018232 | 19.370740 |
| E | 0.290765 | 19.452224 | 19.811896 | 26.346718 | 24.330172 | 20.264433 |
| F | 0.355204 | 20.525947 | 20.831664 | 27.596204 | 25.385584 | 20.887304 |
| DSv3 | 0.059693 | 15.124661 | 15.215974 | 21.724490 | 20.744239 | 15.566611 |
| Qwen3 | 0.268204 | 20.636256 | 20.794646 | 27.398544 | 24.689400 | 20.958024 |

The switch-relative figure plots `wall_time / matching_switch - 1` and omits
the zero-overhead Switch line. The absolute figure starts at 14.9 ms. The PDF
files intentionally have no global title.

## Version Provenance

`full_moe_mc1_t1000` supersedes the earlier `full_moe` result store for this
figure. The realized workloads, optimized topologies, runtime routing policy,
ASTRA configuration, and all weight-independent rows are unchanged. Only
BATON rows whose saved table did not already satisfy V5.5 were retrained and
rerun. The established three-seed DSv3 BATON result already uses the canonical
V5.5 table and remains unchanged. Across the rerun rows, the largest BATON
wall-time increase is 0.090%, and the largest Topology Optimized, BATON change
is a 0.323% decrease.

## Canonical Files

- Workload calibration: `run_correlated_zipf_distribution_study.py`
- Dispatch/analytical evaluation and shared plotting helpers:
  `run_correlated_zipf_topology_evaluation.py`
- Full-MoE ASTRA driver: `run_correlated_zipf_full_moe_evaluation.py`
- Full-MoE plotter: `plot_correlated_zipf_full_moe.py`
- Qwen3 reduction and evaluation:
  `run_qwen3_reduced_ep16_topology_evaluation.py`
- Recorded inputs used by the analytical comparison:
  `artifacts/correlated_zipf_topology/16n/recorded_analytical_inputs`
- Saved results:
  `artifacts/correlated_zipf_topology/16n/full_moe_mc1_t1000/results.csv`
- Absolute figure:
  `artifacts/correlated_zipf_topology/16n/full_moe_mc1_t1000/figures/correlated_zipf_astra_full_moe_wall_time_vs_cv.{svg,pdf}`
- Relative figure:
  `artifacts/correlated_zipf_topology/16n/full_moe_mc1_t1000/figures/correlated_zipf_astra_full_moe_relative_to_switch_vs_cv.{svg,pdf}`

The frozen reproduction entrypoint is
`reproducibility2/mixnet/reproduce.sh`. Its saved mode rebuilds and validates
the graph without running ASTRA. Full mode writes to a separate local output
tree and requires the original Qwen3 matrix with the SHA-256 above.
