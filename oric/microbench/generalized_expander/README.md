# Generalized Expander Microbench

This directory contains the generalized token-tree policies used by the
canonical 32-, 64-, and larger-node expander experiments.

## Version History

- [Decentralized source-local routing: exact 64-GPU training results](DECENTRALIZED_ROUTING_TRAINING_RESULTS.md)
- [V5.0 complete-path interleaved round-robin](versions/v5_0_complete_path_round_robin/README.md)
- [V5.1 one-hop-only trained relay weights](versions/v5_1_one_hop_relay_weights/README.md)
- [V5.2 runtime newly-enabled-one-hop look-ahead](versions/v5_2_runtime_lookahead/README.md)
- [V5.3 generalized fused tree combine](versions/v5_3_generalized_tree_combine/README.md)
- [V5.4 source-local balanced lookahead](versions/v5_4_source_local_balanced_lookahead/README.md)
- [V5.5 weighted source-local balanced lookahead](versions/v5_5_weighted_source_local_balanced_lookahead/README.md)
- [V5.5 weight-training sample convergence](versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md)
- [V6.0 degree-64 HGX supernode scaling](versions/v6_0_hgx_supernode_scaling/README.md)
- [V6.1 degree-64 diameter-two topology optimization](versions/v6_1_degree64_diameter2_topologies/README.md)
- [V6.2 archived HGX file-distribution evaluation](versions/v6_2_hgx_file_distribution/README.md)
- [Cumulative generalized-routing research log](versions/research_log.md)
- [Relay-choice distributions and evaluation semantics](RELAY_CHOICE_DISTRIBUTIONS.md)
- [Shared-switch expert-parallel packet-size sweep](switch_packet_size_sweep/README.md)
- [Shared-switch file-distribution packet-size sweep](switch_file_distribution_packet_sweep/README.md)
- [File-distribution optimized-expander matrix](file_distribution_expander_matrix/README.md)
- [Canonical 32-/64-GPU paper evaluation harness](../paper_evaluation/README.md)
- [Archived HGX degree-64 file-distribution evaluation](hgx_file_evaluation/README.md)
- [16-node MixNet traffic-specialized graph comparison](../mixnet/README.md)
- [Paper direction and related work](paper/README.md)
- [Version index and common evaluation configuration](versions/README.md)

## Canonical Training Matrix

The paper harness compares Switch, independent Min-Hop paths, Bandwidth-Tax
lookahead, and BATON using the same sampled file-distribution traffic. The
final training result covers 16/32/64 GPUs, four experts/GPU, 5,120 tokens/GPU,
top-k 8/10/12, full MoE, and 1,000-KiB EP packets:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/run_training_full_forward_16_32_64_degree8.py \
  --jobs 2
```

See [`../paper_evaluation/README.md`](../paper_evaluation/README.md) for the
exact categories, disjoint weight-training/evaluation seeds, checkpointing
behavior, completed results, and output schema. The three exact training
figures and the controlled degree-8/degree-16 construction are frozen in
[`../paper_evaluation/CANONICAL_TRAINING_FIGURES.md`](../paper_evaluation/CANONICAL_TRAINING_FIGURES.md).
Older V5.4 and dispatch-only tables are retained only as clearly labeled
historical or supporting references.

The canonical BATON technique is V5.5
`source_local_weighted_edge_balance_lookahead`. Newly reproduced weights are
trained once per `(topology, top-k)` using synthetic uniform traffic, MC1 x
1,000 unique source tokens/GPU, seed `0x0badf00d`, learning rate 0.05, and
iterations 0--3 with at most one conditional continuation. Runtime/evaluation
traffic is held out. V5.6--V5.8 are stale or negative ablations, not later
canonical techniques. Historical artifacts keep their original larger-budget
provenance.

## Analytical BW Comparison

No ASTRA-sim run is needed. This compares switch bytes, unoptimized expander
shortest-path bytes, and generalized staged policies:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/analyze_generalized_bw.py \
  --routes-file oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json \
  --ep-size 32 \
  --num-experts 256 \
  --top-k 8 \
  --tokens-per-rank 5120 \
  --hidden-size 7168 \
  --token-distribution uniform \
  --lp-weights-file oric/microbench/output_dep_eval_tmp/weights_mid/staged_mid_link_weight_policy_32n_topk8_256w_s500.json
```

The output reports:

- total bytes and byte tax versus switch
- total bytes versus unoptimized expander shortest-path routing
- maximum matrix-entry spread, where the switch entry is a logical
  source-destination pair and the expander entry is a directed physical edge
- maximum per-source total traffic and per-source spread
- scenario distribution: direct delivery, one-hop delivery through an already
  reached relay, two-hop delivery through an already reached relay, unreached
  two-hop destination, unreached three-hop destination
- option-quality histograms: number of candidate relays/paths and relay
  distance to destination

## Policies

- `staged_interleaved_rr`: grow reached set; for residual paths, round-robin
  full shortest paths with first-hop interleaving.
- `interleaved_rr_onehop_weighted`: use the same full-path round-robin for
  every path of two or more hops, and use trained weights only when multiple
  already reached relays can deliver a destination in one hop.
- `firsthop_rr_weighted`: historical policy retained for reproducing the
  earlier suffix-weight experiments.
- `expander_noopt`: every destination independently uses a shortest physical
  path; no reached-set reuse.

## Optimizer Direction

For 64+ we should not use exact subset LP. The scalable direction should match
the 32-node work:

1. Generate or load the candidate 64+ expander route file.
2. Run Monte Carlo samples of the generalized staged router.
3. Optimize compact per-directed-link weights for one-hop relay choices.
4. Re-run `analyze_generalized_bw.py` with the produced `link_weights` file.

The current analyzer can already consume artifacts with a top-level
`link_weights` map of `"src->dst": weight`.

## Train Link Weights

The first trainer is:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/train_generalized_link_weights.py \
  --routes-file oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json \
  --ep-size 32 \
  --num-experts 256 \
  --top-k 8 \
  --tokens-per-rank 5120 \
  --hidden-size 7168 \
  --token-distribution uniform \
  --maxiter 100
```

This writes:

```text
oric/microbench/generalized_expander/weights/generalized_onehop_relay_link_weights_32n_topk8_T5120_seeddeadbeef.json
```

For the 32-node seed315 proxy, those trained weights produced:

```text
routing method                                      bytes / switch  max/avg
unoptimized expander shortest-path routing                  1.790    1.427
generalized staged routing, interleaved round-robin          1.119    1.236
generalized staged routing, trained final-hop weights        1.118    1.226
```

## Historical 64-Node Random And Optimized Comparison

Generate one random 64-node degree-8 diameter-3 expander and one edge-swap
optimized graph:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/generate_64_expanders.py \
  --swap-iterations 50000
```

Generated topology metrics:

```text
topology                         diameter  algebraic connectivity
random 64-node degree-8                 3                 3.218238
optimized 64-node degree-8              3                 4.291449
```

Weights were trained separately for each topology before evaluation.

Random 64-node topology, `top-k=8`, `5120` tokens/rank:

```text
routing method                                      total bytes (GB)  bytes divided by switch  bytes divided by unoptimized expander
single-switch baseline                                        35.495                    1.000                                 0.458
unoptimized expander shortest-path routing                    77.576                    2.186                                 1.000
generalized staged routing, interleaved round-robin           49.907                    1.406                                 0.643
generalized staged routing, trained final-hop weights         49.833                    1.404                                 0.642
```

```text
routing method                                      maximum entry (MB)  entry maximum divided by average  maximum source total (MB)  source total maximum divided by average
single-switch baseline                                         9.906                              1.125                    556.280                                    1.003
unoptimized expander shortest-path routing                   241.390                              1.593                   1338.696                                    1.104
generalized staged routing, interleaved round-robin          117.111                              1.201                    848.634                                    1.088
generalized staged routing, trained final-hop weights        122.860                              1.262                    889.692                                    1.143
```

Optimized 64-node topology, `top-k=8`, `5120` tokens/rank:

```text
routing method                                      total bytes (GB)  bytes divided by switch  bytes divided by unoptimized expander
single-switch baseline                                        35.495                    1.000                                 0.471
unoptimized expander shortest-path routing                    75.390                    2.124                                 1.000
generalized staged routing, interleaved round-robin           49.244                    1.387                                 0.653
generalized staged routing, trained final-hop weights         49.204                    1.386                                 0.653
```

```text
routing method                                      maximum entry (MB)  entry maximum divided by average  maximum source total (MB)  source total maximum divided by average
single-switch baseline                                         9.906                              1.125                    556.280                                    1.003
unoptimized expander shortest-path routing                   195.471                              1.328                   1247.805                                    1.059
generalized staged routing, interleaved round-robin          114.272                              1.188                    861.321                                    1.119
generalized staged routing, trained final-hop weights        120.451                              1.253                    893.491                                    1.162
```

In this historical suffix-weight experiment, trained final-hop weights reduce
total bytes very slightly but worsen maximum-entry divided by average-entry
spread. The optimized topology lowers the unoptimized expander spread and also
improves staged interleaved round-robin from `1.201` to `1.188`. The current
one-hop-only policy and results are below.

## Optimized 64-Node One-Hop-Only Weights

The current policy uses complete-path interleaved round-robin for every route
of two or more hops. Weights are used only for one-hop delivery when at least
two already reached relays can deliver the destination. The weights below were
trained specifically for this policy, the optimized topology, and `top-k=8`.

```text
one-hop relay deliveries                                      1,203,433
one-hop deliveries with exactly one relay choice              1,142,761
one-hop deliveries with exactly two relay choices                60,597
one-hop deliveries with exactly three relay choices                  75
deliveries eligible for weights                                   60,672
eligible share of one-hop relay deliveries                         5.04%
eligible share of all destination-routing scenarios                 2.45%
eligible share of all physical bytes                                1.77%
```

```text
routing method                                      total bytes (GB)  maximum divided by average  maximum physical-link load (MB)
interleaved full-path round-robin                             49.244                       1.191                          114.516
same round-robin with one-hop relay weights                   49.244                       1.185                          114.000
```

Direct delivery accounts for `313,418` destination-routing scenarios
(`12.66%`), `4.493 GB` of physical traffic (`9.12%`), and only about `0.3%`
of physical-link load variance. These percentages have different denominators
and should not be compared as if they were the same measurement.

## Optimized 64-Node Runtime Look-Ahead

The aggressive byte-tax policy represents adjacency and two-hop reachability
as node bit masks. When no one-hop delivery is available, it scores every
two-hop `(intermediate, destination)` choice from either the source or an
already reached relay. The simple score counts how many remaining destinations
would become newly reachable in one hop. Equal-score intermediates and starting
holders use round-robin.

For `top-k=8` and `5120` tokens per rank:

```text
routing method                                      total bytes (GB)  bytes divided by switch  maximum physical-link load (MB)  maximum divided by average
complete-path interleaved round-robin                        49.244                    1.387                          114.516                       1.191
maximize newly enabled one-hop deliveries                    45.940                    1.294                          113.584                       1.266
maximize total remaining-hop reduction                       45.948                    1.294                          113.828                       1.268
```

The simpler newly-enabled-one-hop score removes `3.304 GB`, or `24.0%`, of
the excess bytes above the switch baseline. It moves `230,455` destination
deliveries from two hops to one hop. Runtime scoring averages `7.9` one-hop
destination candidates and `21.7` two-hop route candidates per token, with no
runtime graph search.

The corresponding dispatch-only ASTRA-sim evaluation is recorded in
[`ASTRA_SIM_RESULTS.md`](ASTRA_SIM_RESULTS.md). On the optimized 64-node
expander, complete-path round-robin takes `9.162049 ms`, one-hop-only weights
take `9.121906 ms`, and newly-enabled-one-hop look-ahead takes `9.087320 ms`.
At top-k 10 the corresponding times are `10.390882 ms`, `10.319121 ms`, and
`10.246735 ms`; the top-k 10 switch baseline is `8.094714 ms`.

The same results file now also records full dispatch, sized expert compute,
and generalized fused tree combine. At top-k 8, round-robin is fastest at
`23.973324 ms` versus a `17.307942 ms` switch. At top-k 10, look-ahead is
fastest at `27.376375 ms` versus a `21.370653 ms` switch.
