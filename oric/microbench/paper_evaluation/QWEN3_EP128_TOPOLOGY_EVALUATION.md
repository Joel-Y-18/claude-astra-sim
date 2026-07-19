# Qwen3 EP128 Recorded-Traffic Evaluation

This experiment applies the five dispatch-only topology policies to the
recorded Qwen3 layer-0 EP128 matrix supplied as
`traffic_matrix_ep128_8k_layer00.txt` (SHA-256
`f0f9e0ac1710bf2f78aec3cd6cc6d63336cb3440e074027576c6fb8a7c8406ec`).
The original driver and generated store were removed after this EP128
dispatch-only diagnostic was superseded by the reduced EP16 recorded anchor in
the current correlated-Zipf experiment. This document preserves the exact
construction and result values.

## Fixed Configuration

- 128 EP ranks and 128 experts: one expert per rank.
- 8,000 logical tokens/rank, top-k 8, hidden size 4,096 BF16 values.
- Dispatch only, 1,000 KiB ASTRA packets, 500 ns link latency.
- Degree-8 graph links at 12.5 GB/s each; shared switch links at 100 GB/s.
- Evaluation seed `0xdeadbeef`; recorded-pick reconstruction seed
  `0x0517a0c3`.
- Traffic-independent baseline: degree 8, diameter 3. The construction begins
  with a seeded random regular graph and performs degree-preserving swaps until
  every pair is within BATON's three-hop model.
- Traffic-aware topology: two direct-pair-seeded trials, three direct-seed
  restarts/trial, 6,000 direct-seed iterations, and 300 exact naive
  routed-load swaps per start. Every accepted graph remains diameter 3.

The input stores aggregate off-rank bytes, not the original per-token top-8
sets. Every entry is a multiple of 8,192 bytes, consistent with one 4,096-BF16
activation. Local expert counts are inferred so each source has exactly
`8000 * 8` expert assignments. The experiment uses the supported ASTRA
coalescing mode: 1,000 routing samples represent eight logical tokens each.
Largest-remainder quantization changes total remote bytes from 66.587025408 GB
to 66.586738688 GB (0.00043%); maximum per-cell error is 40 KiB and matrix-wide
absolute error is 0.378%. Deterministic randomized top-8 sets reproduce the
quantized source/expert marginals exactly. They do not claim to recover the
unrecorded original token-level expert co-occurrence.

## BATON Training Isolation

Each graph receives its own cost table for the original
`source_local_weighted_edge_balance_lookahead` policy. Training is uniform and
does not read the Qwen3 matrix or evaluation seed:

- seed `0x0badf00d`, disjoint from evaluation/reconstruction seeds;
- four deterministic Monte Carlo samples;
- 5,000 uncoalesced training tokens/rank/sample;
- three optimizer updates at learning rate 0.05;
- at most one three-update refinement if the best point is the final update.

The baseline table selected base iteration 2. The optimized-graph base table
selected its final iteration, so one refinement ran and improved uniform
maximum edge load from 8,448.25 to 8,422.25 token units.

## Results

| Policy | ASTRA wall (ms) | vs. switch | Bandwidth tax | Link spread max/avg |
|---|---:|---:|---:|---:|
| Switch | 25.119 | 1.000x | 1.000x | 6.335 |
| Naive Routing | 36.239 | 1.443x | 2.489x | 2.799 |
| BATON | 28.088 | 1.118x | 1.556x | 3.470 |
| Topology Optimized | 34.677 | 1.380x | 2.490x | 2.677 |
| Topology Optimized, BATON | 28.617 | 1.139x | 1.558x | 3.532 |

The topology-aware naive graph is 4.31% faster than the fixed expander under
naive routing. For BATON, however, the same graph is 1.88% slower than the
fixed expander. This is not a training-data leak: both tables use identical
uniform Monte Carlo streams. It shows that a graph optimized for independent
naive shortest paths does not necessarily improve BATON's coalesced token-tree
load balance.

All five logs contain 128 wall times, all four graph traces report zero
unresolved routes, and rank payloads are deleted after successful ASTRA runs.

## Archival Status

This experiment is documentation-only. The current reduced Qwen3 anchor and
its frozen input hash are documented and reproduced through
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](CORRELATED_ZIPF_FULL_MOE_EVALUATION.md)
and [`reproducibility2/mixnet`](../reproducibility2/mixnet/README.md).
