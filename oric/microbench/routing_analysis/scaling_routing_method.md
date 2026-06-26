# Scaling the Routing Optimization

## Why the exact subset LP does not scale

The original subset-aware LP optimizes a separate decision for each runtime candidate relay subset. That works for the 16-node expander, but the number of subset cases grows very quickly. For example, on a 64-node degree-8 expander, even one destination can expose `64 choose 8` style candidate combinations, which is too large for the full formulation.

## First attempt: reduce subset parameters

We first tried to keep the exact subset formulation but reduce the number of optimized rows:

- Keep only high-probability subset rows.
- Randomly prune subset rows.
- Tie some dimensions, for example remove source dependence.

This broke performance fairly quickly. On the 16-node baseline, pruning down to small budgets degraded the verifier max/avg traffic spread noticeably:

| kept subset weights | verifier max/avg |
|---:|---:|
| 512 | 1.402 |
| 1000 | 1.327 |
| 2000 | 1.266 |
| 3000 | 1.250 |
| 5000 | 1.147 |
| full | 1.131 |

So simple parameter pruning is not the right scaling direction.

## Current direction: per-link weights

We moved to a memory-scaled policy with one trainable weight per directed physical relay link `D -> C`.

At runtime, for a candidate relay subset `S`, the probability for relay `D` is:

```text
w[D -> C] / sum_{R in S} w[R -> C]
```

This reduces the trainable state from one independent weight per `(source, destination, candidate subset, relay)` to one weight per directed link. For a 16-node degree-8 expander, this is only `16 * 8 = 128` trainable weights.

The remaining issue is training scale. If we compute the exact objective by enumerating all candidate cases, that can still grow with the candidate-case space. To address that, we tried Monte Carlo training: sample runtime candidate cases, optimize link weights on the samples, and evaluate on independent samples or token-level verifier runs.

For the 16-node seed315 graph, Monte Carlo training approached the exact result as samples increased:

| samples per pair | verifier max/avg |
|---:|---:|
| 100 | 1.182 |
| 250 | 1.162 |
| 500 | 1.146 |
| 2000 | 1.137 |

The exact baseline was around `1.13`, so Monte Carlo looked viable for scaling the optimizer.

## Generating a 32-node diameter-2 graph

Before evaluating 32 nodes, we needed a valid 32-node degree-8 graph with max diameter 2. Existing random seed graphs had diameter 3, so we added a graph-generation method:

1. Start from a known diameter-2 circulant graph.
2. Apply degree-preserving edge swaps.
3. Keep only swaps that preserve diameter <= 2.
4. Search for better spectral gap.

For 32 nodes, this produced:

- 32 nodes, degree 8
- diameter 2
- spectral gap `5.431875`
- no missing or invalid routes

## 16-node validation of the generated-graph method

We then applied the same generation method to 16 nodes to check whether it creates a useful topology, not just a graph that satisfies diameter 2.

Generated 16-node graph:

- 16 nodes, degree 8
- diameter 2
- spectral gap `6.585786`
- non-direct common relays: min `4`, avg `5.43`, max `6`

Verifier-style traffic spread over 5 seeds:

| graph / policy | max/avg mean |
|---|---:|
| generated 16, uniform | 1.143 |
| generated 16, least-loaded | 1.132 |
| generated 16, per-link optimized | 1.042 |
| seed315 reference, per-link optimized | 1.108 |

ASTRA dispatch-only for the same setup:

| graph / policy | traffic max/avg | ASTRA wall |
|---|---:|---:|
| generated 16, uniform | 1.138 | 5.40 ms |
| generated 16, least-loaded | 1.129 | 5.36 ms |
| generated 16, per-link optimized | 1.037 | 4.93 ms |
| seed315 reference, per-link optimized | 1.105 | 5.38 ms |

This suggests the graph-generation method is not only valid, but can produce a better 16-node expander for this routing workload than the seed315 reference. The next step is to continue the 32-node evaluation using the generated 32-node diameter-2 graph and the scalable per-link-weight optimization.
