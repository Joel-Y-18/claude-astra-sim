# Decentralized Multicast Routing: Training Results

Canonical policy/version documentation:
[`V5.4 Source-Local Balanced Lookahead`](versions/v5_4_source_local_balanced_lookahead/README.md).

This document records the 64-GPU training experiments for the decentralized
source-local multicast policy. These are not inference experiments.

## Runtime Constraint

Every source GPU makes its routing decisions without reading live state from
another GPU or from a centralized controller.

The source GPU uses only:

- the static expander topology;
- the current token's destination-GPU mask;
- the set of GPUs already reached by that token; and
- counters for directed physical links used by trees originating at that
  source GPU.

For the 64-node degree-8 graph, there are 512 directed physical-edge counters
per source. A source can track a remote physical edge because it selected the
tree that uses that edge; no runtime state is fetched from the GPU attached to
that edge. Relays execute the source-selected tree carried in token metadata.

This is decentralized across token sources. It does not model a stricter
protocol in which each relay must improvise its next hop without receiving a
route or tree header.

## Compared Policies

### Previous approach: aggressive interleaved round-robin

Policy name: `interleaved_rr`.

The router grows a dissemination tree from the set of nodes that already hold
the token. Every newly reached node can immediately relay the token. When
multiple equal-length relay paths are available, the policy interleaves them
with round-robin selection. It does not use physical-edge load when making the
choice.

### New approach: source-local balance plus token lookahead

Policy name: `source_local_edge_balance_lookahead`.

The policy retains aggressive relaying and adds two local decisions:

1. Token-local lookahead prefers the next action that most reduces the total
   remaining hop distance to the token's unreached destinations.
2. Among equivalent relay/path choices, the source selects the choice with the
   smallest projected source-local physical-edge counter. Maximum projected
   edge count is minimized first; summed projected counts break ties.

After selecting a tree edge, the source increments only its own counter for
that physical edge. No counters are shared between sources.

The implementation is in
[`gen_microbench_generalized.py`](gen_microbench_generalized.py), and the
standalone analytical evaluator is
[`evaluate_decentralized_routing.py`](evaluate_decentralized_routing.py).

## Common Training Configuration

- Optimized 64-node, degree-8, diameter-3 expander
- 256 experts
- 5,120 unique tokens per GPU
- 327,680 unique tokens over the 64-GPU EP group
- Top-k: 8, 10, 12, 16, or 20
- Hidden size: 7,168 bf16 values
- Bytes per token transmission: 14,336
- Uniform expert distribution
- Seed: `0xdeadbeef`
- Dispatch only; no expert compute or combine
- Exact per-token dissemination-tree dependencies
- ASTRA-sim Analytical Congestion Aware backend
- Switch: 100 GB/s per node
- Expander: eight explicit 12.5 GB/s edges per node
- EP packet size: 1,000 KiB for both switch and expander
- Reported ASTRA time: maximum simulated wall time across 64 ranks

ASTRA's hot-path stdout was suppressed with `--suppress-schedule-log`,
`--suppress-reconfig-log`, `--suppress-issue-queue-log`, and
`--suppress-ep-network-log`. These flags disable diagnostic printing only and
do not change scheduling, dependencies, link contention, or simulated time.

## Analytical Physical-Traffic Results

The old and new columns use identical token samples and topology.

| Top-k | Previous bytes | New bytes | Previous bandwidth tax | New bandwidth tax | Previous max/average link | New max/average link | Previous max link | New max link |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8  | 49.243802 GB | 45.962736 GB | 1.387360 | 1.294921 | 1.188117 | 1.124414 | 114.272256 MB | 100.939776 MB |
| 10 | 56.984998 GB | 53.579567 GB | 1.299707 | 1.222036 | 1.165183 | 1.102658 | 129.683456 MB | 115.390464 MB |
| 12 | 63.891653 GB | 60.743352 GB | 1.228944 | 1.168387 | 1.179728 | 1.088740 | 147.216384 MB | 129.167360 MB |
| 16 | 76.421288 GB | 74.224353 GB | 1.128765 | 1.096316 | 1.227960 | 1.056341 | 183.285760 MB | 153.137152 MB |
| 20 | 88.412735 GB | 87.135871 GB | 1.069979 | 1.054526 | 1.304411 | 1.039901 | 225.247232 MB | 176.977920 MB |

| Top-k | Total-byte reduction | Fraction of excess bandwidth tax removed | Maximum-link reduction |
|---:|---:|---:|---:|
| 8  | 6.66% | 23.86% | 11.67% |
| 10 | 5.98% | 25.92% | 11.02% |
| 12 | 4.93% | 26.45% | 12.26% |
| 16 | 2.87% | 25.20% | 16.45% |
| 20 | 1.44% | 22.08% | 21.43% |

At lower top-k, lookahead primarily removes unnecessary physical
transmissions. As top-k increases, a token reaches more possible relays and
the source-local balancing choice becomes more valuable. Consequently, the
total-byte reduction shrinks with top-k while the maximum-link reduction
grows.

## Exact ASTRA-sim Dispatch Results

The previous approach was regenerated for every top-k with the current exact
dependency generator. This avoids mixing the new traces with older k=8 and
k=10 traces that predated the exact-token-tree metadata. Both switch and
expander use 1,000 KiB packets in this table.

| Top-k | Switch | Previous aggressive RR | Previous slowdown vs switch | New source-local policy | New slowdown vs switch | New vs previous |
|---:|---:|---:|---:|---:|---:|---:|
| 8  | 6.022311 ms | 9.157019 ms  | +52.05% | 8.070111 ms  | +34.00% | 11.87% faster |
| 10 | 7.250591 ms | 10.384385 ms | +43.22% | 9.225279 ms  | +27.23% | 11.16% faster |
| 12 | 8.582627 ms | 11.782505 ms | +37.28% | 10.327085 ms | +20.33% | 12.35% faster |
| 16 | 11.078391 ms | 14.679093 ms | +32.50% | 12.242697 ms | +10.51% | 16.60% faster |
| 20 | 13.434793 ms | 18.008723 ms | +34.05% | 14.148495 ms | +5.31%  | 21.44% faster |

The previously trained-weight k=20 policy took 17.718785 ms. The new policy
takes 14.148495 ms, a 20.15% improvement. The round-robin baseline is used in
the complete table because it is available under one identical current trace
and packet configuration for every top-k.

ASTRA simulated completion time is distinct from host execution time. Exact
expander traces took minutes to simulate because they contain millions of
communication/dependency events, even though their reported simulated times
are measured in milliseconds.

## Result Artifacts

- Complete exact ASTRA comparison:
  [`results/aggressive_rr_vs_source_local_tree_64n_T5120_astra.json`](results/aggressive_rr_vs_source_local_tree_64n_T5120_astra.json)
- New-policy top-k analytical and ASTRA sweep:
  [`results/decentralized_64n_topk_sweep_T5120_astra.json`](results/decentralized_64n_topk_sweep_T5120_astra.json)
- Full k=20 analytical evaluation:
  [`results/decentralized_64n_k20_T5120_seeddeadbeef.json`](results/decentralized_64n_k20_T5120_seeddeadbeef.json)
- Full k=20 ASTRA record:
  [`results/decentralized_64n_k20_T5120_astra.json`](results/decentralized_64n_k20_T5120_astra.json)

Exact previous-policy trace roots follow:

```text
astra_sim_traces/optimized_64_topk{K}_aggressive_rr_exact_training_dispatch
```

Exact new-policy trace roots follow:

```text
astra_sim_traces/optimized_64_topk{K}_source_local_balance_lookahead_dispatch
```

where `{K}` is `8`, `10`, `12`, `16`, or `20`.

## Reproduction

Generate an exact previous-policy trace by setting:

```text
--tokens-per-rank 5120
--token-distribution uniform
--exp-dispatch-mode piggyback_generalized
--staged-path-policy interleaved_rr
--phase dispatch
```

Generate a new-policy trace by replacing the staged policy with:

```text
--staged-path-policy source_local_edge_balance_lookahead
```

Run either trace with:

```bash
EP_PACKET_SIZE_KIB=1000 \
  ./oric/microbench/generalized_expander/run_astra_sim_64.sh \
  <trace-root> <switch-or-expander>
```
