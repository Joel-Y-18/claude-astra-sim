# ASTRA-Sim–Analytical Correlation

This study validates a fast physical-bottleneck model against saved ASTRA-Sim
results for the current degree-8 Min-Hop Routing and BATON policies. It covers
16, 32, and 64 GPUs at top-k 8, 10, and 12 with 5,120 unique source tokens/GPU.
No ASTRA-Sim simulation was launched specifically for the correlation study;
the ASTRA series comes from the canonical dispatch and full-MoE paper results.

## Plotted Comparisons

Two combined graphs contain the same 18 ASTRA/analytical pairs: two routing
policies × three top-k values × three GPU sizes. Switch is the independently
computed zero-overhead reference and is not drawn as a line.

- Dispatch-only correlation:
  `dispatch_overhead_astra_vs_analytical_all_configurations.{svg,pdf}`
- Full-MoE correlation (dispatch + sized expert compute + combine):
  `full_moe_overhead_astra_vs_analytical_all_configurations.{svg,pdf}`

The paper labels map to implementation categories as follows:

| Paper label | Implementation category | Meaning |
|---|---|---|
| Switch | `switch` | Flat dispatch through the shared-switch baseline. |
| Min-Hop Routing | `expander_no_opt` | Every destination independently follows a shortest path; no token-tree reuse or load balancing. |
| BATON | `expander_weighted_tree_load_balancer` | Token-tree reuse with distance-reduction lookahead, source-private counters, and uniform-trained static directed-edge costs. |

## Frozen Configuration

| Parameter | 16 GPUs | 32 GPUs | 64 GPUs |
|---|---:|---:|---:|
| Expander degree | 8 | 8 | 8 |
| Experts | 64 | 128 | 256 |
| Experts/GPU | 4 | 4 | 4 |
| Unique tokens/GPU | 5,120 | 5,120 | 5,120 |
| Top-k | 8, 10, 12 | 8, 10, 12 | 8, 10, 12 |

Common settings are hidden size 7,168, intermediate size 2,048, BF16
activations, file-distribution evaluation traffic, 1,000-KiB ASTRA packets,
100 GB/s shared-switch ports, and 100-Gb/s (12.5-GB/s) expander links. BATON
uses one uniform-trained MC1 cost table per `(size, top-k)`, trained with 1,000
unique source tokens/GPU and seed `0x0badf00d`, which is disjoint from
evaluation. MC1 means one Monte Carlo traffic realization. Runtime file
traffic is not used to train the weights.

Exact topology, traffic, and weight inputs are:

| Size | Routes | Evaluation traffic | BATON weights |
|---:|---|---|---|
| 16 | [`routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json`](../../expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json) | [`traffic_matrix_16ranks_64experts_per_iteration.json`](../../../extern/MLSynth/distribution_files/traffic_matrix_16ranks_64experts_per_iteration.json) | [`v5_5_mc1_t1000/selected`](../generalized_expander/weights/v5_5_mc1_t1000/selected) |
| 32 | [`routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json`](../../expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json) | [`traffic_matrix_32ranks_128experts_per_iteration.json`](../../../extern/MLSynth/distribution_files/traffic_matrix_32ranks_128experts_per_iteration.json) | [`v5_5_mc1_t1000/selected`](../generalized_expander/weights/v5_5_mc1_t1000/selected) |
| 64 | [`optimized_64n_8d_swaps50000_seed20260626_routes.json`](../generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/optimized_64n_8d_swaps50000_seed20260626_routes.json) | [`traffic_matrix_256experts_per_iteration.json`](../../../extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json) | [`v5_5_mc1_t1000/selected`](../generalized_expander/weights/v5_5_mc1_t1000/selected) |

## Seed Provenance

The analytical aggregation intentionally matches the number and identity of
the saved ASTRA samples for each plotted point.

| Graph | Size | Switch | Min-Hop Routing | BATON |
|---|---:|---:|---:|---:|
| Dispatch | 16 | 1 | 1 | 5 |
| Dispatch | 32 | 3 | 3 | 5 |
| Dispatch | 64 | 3 | 1 | 1 |
| Full MoE | 16 | 3 | 3 | 3 |
| Full MoE | 32 | 3 | 3 | 3 |
| Full MoE | 64 | 3 | 1 | 1 |

The ordered evaluation seeds are `0xdeadbeef`, `0xcafebabe`, `0x12345678`,
`0xa5a5a5a5`, and `0xfeedface`; a row using fewer seeds takes the corresponding
prefix. Extra analytical seeds are retained for robustness but are not mixed
into an ASTRA point with fewer saved samples.

## Dispatch Analytical Model

Let `M[u,v]` be the total dispatch bytes placed on directed physical link
`u -> v` after routing all sampled tokens.

For an expander, the predicted bottleneck serialization time is

```text
T_exp = max_(u,v) M[u,v] / 12.5 GB/s.
```

The shared switch aggregates all flows using the same ingress or egress port,
so its physical bottleneck is

```text
L_sw = max(max_u sum_v M[u,v], max_v sum_u M[u,v])
T_sw = L_sw / 100 GB/s.
```

Each model is normalized to its own Switch value:

```text
overhead[%] = 100 * (T_policy / T_switch - 1).
```

The graph's right-axis phrase “Maximum Link Load Overhead” is shorthand for
this bandwidth-normalized bottleneck time. It is not the ratio of raw bytes on
an expander cable to raw bytes on a switch port, because those links have
different bandwidths.

## Full-MoE Analytical Model

Combine reverses the exact dispatch routes and therefore has the same physical
maximum-link load as dispatch. The critical-GPU expert compute estimate is

```text
C = max_r(N_apps[r] * 6 * hidden * intermediate) / 800 TFLOP/s,
```

where `N_apps[r]` includes local and remote expert applications on GPU `r`.
The full-MoE estimate is

```text
T_full = T_dispatch + C + T_combine = 2 * T_dispatch + C.
```

This matches the trace's sized SwiGLU work model. ASTRA-Sim additionally
enforces the real dependencies: compute on each GPU waits for all of that
GPU's dispatch receives, and its combine operations wait for compute. The
analytical model deliberately omits packet scheduling, queueing, dependency
skew, and link latency; the correlation measures the error from those omitted
effects.

## Saved ASTRA Sources

- 16/32 dispatch:
  [`artifacts/16_32_frontier/frontier.csv`](artifacts/16_32_frontier/frontier.csv)
- 64 degree-8 dispatch:
  [`artifacts/64_degree_comparison/comparison.csv`](artifacts/64_degree_comparison/comparison.csv)
- Full MoE:
  [`artifacts/training_full_forward_16_32_64_degree8/summary.csv`](artifacts/training_full_forward_16_32_64_degree8/summary.csv)

The 64-GPU Min-Hop Routing full-MoE points at top-k 10 and 12 are the existing
memory-limited ASTRA measurements at 2,000 tokens/GPU multiplied by 2.5. They
are not exact 5,120-token simulations. All other plotted full-MoE points use
the saved 5,120-token results.

The saved BATON ASTRA aggregates were generated before the MC1 x T1000 weight
migration and encode the former MC16 x T10000 routing decisions. The
analytical series uses the new canonical tables. On the same 39 held-out
BATON rows, the new tables change maximum-link load by at most +0.288% in the
worse direction and -0.752% in the better direction. Thus the existing ASTRA
data remains a strong correlation check, but it must not be described as an
exact ASTRA rerun of the new tables.

## Validation Summary

Pearson correlation is calculated across the 18 aggregate policy/configuration
pairs in each graph.

| Graph | Pearson `r` | Mean absolute error | Maximum absolute error |
|---|---:|---:|---:|
| Dispatch only | 0.999961 | 1.196 percentage points | 2.485 percentage points |
| Full MoE | 0.999027 | 1.759 percentage points | 9.467 percentage points |

For BATON alone, the mean absolute errors are 0.786 percentage points for
dispatch and 0.463 percentage points for full MoE. The maximum full-MoE error
is the extrapolated 64-GPU Min-Hop Routing top-k-10 point; the maximum BATON
full-MoE error is 0.899 percentage points.

Correlation across mixed policy scales is a validation summary, not a claim
that the analytical model reproduces every ASTRA scheduling detail.

## Builders And Outputs

- Analytical case driver:
  [`run_moe_ep_routing_policy_evaluation.py`](run_moe_ep_routing_policy_evaluation.py)
  (`run_16_case.py` and `run_32_case.py`
  select the corresponding presets).
- Figure/data builder:
  [`plot_dispatch_analytical_validation.py`](../generalized_expander/paper/figures/plot_dispatch_analytical_validation.py).
- Generated CSV/SVG/PDF directory:
  [`analytical_validation`](../generalized_expander/paper/figures/requested_16_32_64/analytical_validation).
- Isolated reproduction entry:
  [`reproducibility2/astra_analytical_correlation`](../reproducibility2/astra_analytical_correlation/README.md).
