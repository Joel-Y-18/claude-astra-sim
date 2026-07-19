# Generalized Expander Routing Versions

These versions continue the routing-analysis history after V4.2. V5.0--V5.5
primarily cover 64-node and larger expanders with paths capped at three hops;
V5.6--V5.8 record the later stale 16-node direct-parent ablations.

| Version | Policy | Main purpose | Status |
|---|---|---|---|
| [V5.0](v5_0_complete_path_round_robin/README.md) | Complete-path interleaved round-robin | Establish diameter-3 staged routing and the optimized 64-node baseline | Reproducible baseline |
| [V5.1](v5_1_one_hop_relay_weights/README.md) | One-hop-only trained relay weights | Balance the only relay choice that does not change multi-hop paths | Valid, small benefit |
| [V5.2](v5_2_runtime_lookahead/README.md) | Runtime newly-enabled-one-hop look-ahead | Choose two-hop intermediates that reduce later byte tax | Previous byte-tax baseline |
| [V5.3](v5_3_generalized_tree_combine/README.md) | Generalized fused tree combine | Reverse arbitrary staged dispatch trees with sized expert compute | Full-phase evaluation |
| [V5.4](v5_4_source_local_balanced_lookahead/README.md) | Source-local balanced lookahead | Preserve lookahead byte savings while balancing source-private physical-edge use | Previous best 64-node dispatch policy |
| [V5.5](v5_5_weighted_source_local_balanced_lookahead/README.md) | Weighted source-local balanced lookahead | Combine trained static congestion costs with source-private projected edge load | Current best 64-node dispatch policy |
| [V5.6](v5_6_direct_aware_weighted_lookahead/README.md) | Direct-aware weighted source-local lookahead | Score a direct hop and eligible reached-relay alternatives in the same weighted decision | **Stale / rejected experiment**; do not use as a BATON baseline |
| [V5.7](v5_7_direct_first_weighted_lookahead/README.md) | Direct-first weighted source-local lookahead | Preserve the complete direct-relay set before adding weighted direct-parent alternatives | **Stale negative ablation**; do not use as BATON |
| [V5.8](v5_8_direct_first_fixed_background/README.md) | Direct-first weighted lookahead with fixed background | Add uniform expected global physical-edge background to every local weighted decision | **Stale negative ablation**; do not use as BATON |
| [V6.0](v6_0_hgx_supernode_scaling/README.md) | Degree-64 HGX supernode scaling | Pool eight GPU port budgets and evaluate 1K-16K GPUs | Architecture scaling study |
| [V6.1](v6_1_degree64_diameter2_topologies/README.md) | Degree-64 diameter-two topology optimization | Keep every server pair within two hops while retaining expansion | Topology scaling study |
| [V6.2](v6_2_hgx_file_distribution/README.md) | HGX file-distribution evaluation | Compare four policies with repeated measured traffic and gate ASTRA one scale at a time | Fast 128–1,024 complete; ASTRA 128 complete |

## Common Evaluation Configuration

- Optimized 64-node, degree-8, diameter-3 expander
- 256 experts
- 5120 tokens per rank
- Hidden size 7168, two bytes per value
- Uniform token distribution, seed `0xdeadbeef`
- Maximum path length of three hops
- Dispatch-only ASTRA-sim evaluation
- Shared-switch bandwidth: 100 GB/s per node
- Expander bandwidth: eight explicit edges per node at 12.5 GB/s each
- Link latency: 500 ns
- ASTRA-sim Analytical Congestion Aware backend

The route file is:

```text
generated/optimized_64n_8d_swaps50000_seed20260626/
optimized_64n_8d_swaps50000_seed20260626_routes.json
```

Consolidated simulation numbers are in
[`../ASTRA_SIM_RESULTS.md`](../ASTRA_SIM_RESULTS.md).

The canonical three-seed file-distribution paper harness is in
[`../../paper_evaluation/`](../../paper_evaluation/).

## Canonical Weight Training

BATON means the V5.5 `source_local_weighted_edge_balance_lookahead` policy.
Train one static cost table per `(topology, top-k)` from synthetic uniform
traffic independent of evaluation: MC1 x 1,000 unique source tokens/GPU,
seed `0x0badf00d`, learning rate 0.05, iterations 0--3, and at most one
continuation when iteration 3 is best. The k=8 convergence evidence and exact
selection rule are in
[`v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md`](v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md).

V5.6--V5.8 are retained for research provenance only and are not later BATON
versions.

## Research And Paper Notes

- [`research_log.md`](research_log.md) is the cumulative record of decisions,
  results, rejected directions, and open questions across V5 and V6.
- [`../RELAY_CHOICE_DISTRIBUTIONS.md`](../RELAY_CHOICE_DISTRIBUTIONS.md)
  defines the sequential token-routing evaluation and records relay-choice
  distributions for the diameter-two degree-64 graphs.
- [`../paper/README.md`](../paper/README.md) records related-work positioning,
  supportable scaling claims, and the current paper outline.
