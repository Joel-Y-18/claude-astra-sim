# V5.4 Source-Local Balanced Lookahead

## Problem

V5.2 reduces physical byte tax by choosing two-hop actions that make later
destinations easier to reach, but it does not explicitly balance physical
links. V5.1's trained one-hop weights affect too little traffic: at top-k 8,
only about 1.8% of physical bytes are eligible for that choice.

At 64 nodes, fixed degree 8 leaves enough path diversity to make a better
choice, but a deployable GPU cannot read a centralized live link-load table.
The policy therefore needs to improve global spread using only state available
at the source of each token.

## Policy

The implementation policy name is:

```text
--staged-path-policy source_local_edge_balance_lookahead
```

For each token, its source GPU incrementally constructs one dissemination
tree. Decisions use this priority order:

1. Prefer an action requiring fewer immediate physical transmissions.
2. Among equal-cost actions, maximize the reduction in total remaining hop
   distance to the token's unreached destinations.
3. Among equally useful relay/path choices, minimize the maximum projected
   source-local physical-edge counter; use the projected sum as a tie-break.

After choosing an edge, the source increments only its own counter for that
physical edge. A newly reached destination can relay later copies for the same
token, as in earlier aggressive-relaying versions.

The bandwidth-tax-only ablation uses the same distance-reduction lookahead but
does not consult physical-edge counters:

```text
--staged-path-policy lookahead_distance_reduction
```

This pairing isolates the incremental value of source-local link balancing.

## Decentralized Runtime Model

Each source GPU knows:

- the static expander topology;
- the current token's destination and reached-node masks;
- the tree choices it made for its own earlier tokens; and
- 512 source-private counters for the directed edges of the 64-node degree-8
  graph.

No live state is exchanged between sources. A source can update a counter for
a remote edge because it selected the tree containing that edge. Relays follow
the source-selected forwarding tree carried by token metadata.

This is decentralized per source. It does not model a stricter design in
which every relay independently improvises its next hop without a tree header.

## Runtime Work

Adjacency and two-hop reachability are precomputed as 64-bit masks. The router
does not enumerate multiple complete Steiner trees, run an exact Steiner
solver, or consult exponential congestion prices.

For the completed uniform, seed-`0xdeadbeef` training evaluation:

| Top-k | One-hop destinations scored per one-hop decision | Two-hop actions scored per two-hop decision | Mean tree depth | Maximum tree depth |
|---:|---:|---:|---:|---:|
| 8  | 1.81 | 9.75  | 5.54 | 11 |
| 10 | 2.19 | 12.17 | 5.87 | 12 |
| 12 | 2.63 | 14.14 | 6.13 | 14 |
| 16 | 3.76 | 15.96 | 6.46 | 14 |
| 20 | 5.23 | 15.00 | 6.52 | 15 |

These Python timings are research-harness costs, not a hardware routing
latency model. ASTRA does not charge tree-computation time or forwarding-header
bytes.

## Completed Uniform-Traffic Results

Configuration: optimized 64-node degree-8 graph, 256 experts, 5,120 tokens per
GPU, seed `0xdeadbeef`, dispatch only, and 1,000 KiB packets for switch and
expander.

### Analytical physical traffic

| Top-k | Previous aggressive-RR tax | V5.4 tax | Previous max/average link | V5.4 max/average link | Previous max link | V5.4 max link |
|---:|---:|---:|---:|---:|---:|---:|
| 8  | 1.387360 | 1.294921 | 1.188117 | 1.124414 | 114.272 MB | 100.940 MB |
| 10 | 1.299707 | 1.222036 | 1.165183 | 1.102658 | 129.683 MB | 115.390 MB |
| 12 | 1.228944 | 1.168387 | 1.179728 | 1.088740 | 147.216 MB | 129.167 MB |
| 16 | 1.128765 | 1.096316 | 1.227960 | 1.056341 | 183.286 MB | 153.137 MB |
| 20 | 1.069979 | 1.054526 | 1.304411 | 1.039901 | 225.247 MB | 176.978 MB |

### Exact ASTRA-sim dispatch

Both policies were generated with the current exact-token-tree dependency
model before comparison.

| Top-k | Switch | Previous aggressive RR | Previous slowdown | V5.4 | V5.4 slowdown | V5.4 vs previous |
|---:|---:|---:|---:|---:|---:|---:|
| 8  | 6.022311 ms | 9.157019 ms  | +52.05% | 8.070111 ms  | +34.00% | 11.87% faster |
| 10 | 7.250591 ms | 10.384385 ms | +43.22% | 9.225279 ms  | +27.23% | 11.16% faster |
| 12 | 8.582627 ms | 11.782505 ms | +37.28% | 10.327085 ms | +20.33% | 12.35% faster |
| 16 | 11.078391 ms | 14.679093 ms | +32.50% | 12.242697 ms | +10.51% | 16.60% faster |
| 20 | 13.434793 ms | 18.008723 ms | +34.05% | 14.148495 ms | +5.31%  | 21.44% faster |

The previous trained-weight k=20 policy took 17.718785 ms. V5.4 is 20.15%
faster than that result.

## Canonical Paper Evaluation

The paper evaluation changes traffic from uniform to the 256-expert file
distribution and uses three seeds:

```text
0xdeadbeef  0xcafebabe  0x12345678
```

It compares switch, independent shortest paths, bandwidth-tax-only lookahead,
and the V5.4 tree load balancer at top-k 8, 10, 12, 16, and 20.

For this 64-rank case, ranks 0-63 use rows 0-63 of the canonical 256-row
traffic file. The expert-column permutation is seeded and identical across
all four categories. Both the fast analytical and exact ASTRA backends are
driven by:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh --mode all
```

The file-distribution three-seed matrix is a reproducibility target; it has not
yet been executed in this version snapshot. Do not copy the uniform table
above into the paper as if it were the file-distribution result.

## Files

- `../../gen_microbench_generalized.py`: V5.4 policy and exact trace generator.
- `../../evaluate_decentralized_routing.py`: focused analytical research tool.
- `../../../paper_evaluation/run_moe_ep_routing_policy_evaluation.py`: shared
  16/32/64-GPU MoE EP routing-policy evaluator for fast and ASTRA runs.
- `../../../paper_evaluation/README.md`: configuration and reproduction guide.
- `../../results/aggressive_rr_vs_source_local_tree_64n_T5120_astra.json`:
  exact uniform ASTRA comparison.
- `../../results/decentralized_64n_topk_sweep_T5120_astra.json`: uniform V5.4
  top-k result record.
- `../../DECENTRALIZED_ROUTING_TRAINING_RESULTS.md`: consolidated detailed
  uniform-training record retained for compatibility with the original result
  commit.

## Limitations

- Tree construction time and forwarding-header bytes are not billed in ASTRA.
- Private counters cannot see traffic originated by other GPUs; correlated
  sources may still choose the same global hotspot.
- The source plans the complete token tree; fully autonomous relay-local
  routing is not evaluated.
- Completed results above are uniform traffic and one seed. The canonical
  three-seed file-distribution evaluation must be run before paper claims are
  finalized.
- Dispatch only is evaluated here. Reverse-tree combine and full-forward
  conclusions remain the separate V5.3 study.

## Outcome

V5.4 established the source-local balanced-lookahead baseline. It preserves
the byte-tax gain of token-local lookahead while substantially lowering the
bottleneck physical-link load. Its benefit increases with top-k because higher
fanout creates more equivalent relay choices for source-local balancing. V5.5
supersedes it by adding trained static congestion costs to those local choices.
