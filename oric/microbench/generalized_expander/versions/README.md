# Generalized Expander Routing Versions

These versions continue the routing-analysis history after V4.2. They apply to
64-node and larger expanders with paths capped at three hops. The existing
16-node and 32-node implementations are unchanged.

| Version | Policy | Main purpose | Status |
|---|---|---|---|
| [V5.0](v5_0_complete_path_round_robin/README.md) | Complete-path interleaved round-robin | Establish diameter-3 staged routing and the optimized 64-node baseline | Reproducible baseline |
| [V5.1](v5_1_one_hop_relay_weights/README.md) | One-hop-only trained relay weights | Balance the only relay choice that does not change multi-hop paths | Valid, small benefit |
| [V5.2](v5_2_runtime_lookahead/README.md) | Runtime newly-enabled-one-hop look-ahead | Choose two-hop intermediates that reduce later byte tax | Previous byte-tax baseline |
| [V5.3](v5_3_generalized_tree_combine/README.md) | Generalized fused tree combine | Reverse arbitrary staged dispatch trees with sized expert compute | Full-phase evaluation |
| [V5.4](v5_4_source_local_balanced_lookahead/README.md) | Source-local balanced lookahead | Preserve lookahead byte savings while balancing source-private physical-edge use | Current best 64-node dispatch policy |
| [V6.0](v6_0_hgx_supernode_scaling/README.md) | Degree-64 HGX supernode scaling | Pool eight GPU port budgets and evaluate 1K-16K GPUs | Architecture scaling study |
| [V6.1](v6_1_degree64_diameter2_topologies/README.md) | Degree-64 diameter-two topology optimization | Keep every server pair within two hops while retaining expansion | Topology scaling study |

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

## Research And Paper Notes

- [`research_log.md`](research_log.md) is the cumulative record of decisions,
  results, rejected directions, and open questions across V5 and V6.
- [`../RELAY_CHOICE_DISTRIBUTIONS.md`](../RELAY_CHOICE_DISTRIBUTIONS.md)
  defines the sequential token-routing evaluation and records relay-choice
  distributions for the diameter-two degree-64 graphs.
- [`../paper/README.md`](../paper/README.md) records related-work positioning,
  supportable scaling claims, and the current paper outline.
