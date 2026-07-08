# V6.1 Degree-64 Diameter-Two Server Topologies

## Goal

Optimize the degree-64 eight-GPU server graphs while preserving a strict
maximum path length of two, following the degree-preserving swap method used
for the earlier 32-node expander.

## Construction And Optimization

- 128, 256, and 512 servers begin from augmented rook graphs with guaranteed
  diameter two.
- 1,024 servers begin from random regular graphs. Targeted swaps remove every
  three-hop pair while retaining the random graph's expansion.
- 2,048 servers begin from a finite-field biaffine graph over the 32-element
  field. Incidence links, same-coordinate links, and perfect-matching links
  give exactly degree 64 and diameter two.
- Every later swap preserves degree. Any swap that creates even one pair
  beyond two hops is rejected.
- The retained candidate has the best sampled spectral gap. Traffic is not
  used to select the graph.
- Three independent seeds are saved and evaluated at every scale.

All 15 generated graphs are connected, degree 64, and diameter 2.

## Newly-Enabled-One-Hop Look-Ahead Results

| Servers | GPUs | Top-k 8 random graph | Top-k 8 diameter two | Top-k 10 random graph | Top-k 10 diameter two |
|---:|---:|---:|---:|---:|---:|
| 128 | 1,024 | 1.0045 | **1.0043** | 1.0010 | **1.0010** |
| 256 | 2,048 | **1.0862** | 1.0864 | 1.0519 | **1.0511** |
| 512 | 4,096 | 1.2220 | **1.2217** | **1.1719** | 1.1721 |
| 1,024 | 8,192 | 1.3748 | **1.3730** | 1.3181 | **1.3163** |
| 2,048 | 16,384 | **1.5537** | 1.5831 | **1.4858** | 1.5122 |

The 1,024-server result is the strongest topology result: all three-hop pairs
are removed while byte tax also improves slightly. The 2,048-server graph
proves that degree 64 and diameter two are attainable at this scale, but it is
not better for staged piggybacking. It concentrates common-neighbor paths on
already-direct pairs and leaves fewer relay choices for nonadjacent pairs.

## Interpretation

Diameter is necessary but not sufficient for this workload. A topology can
have no three-hop pairs and still expose less useful relay diversity to a
token's selected destination set. Future graph optimization should include a
traffic-independent relay-diversity objective, and eventually physical-link
spread, in addition to the diameter constraint and spectral gap.

## Files

- `../../optimize_hgx_degree64_graphs.py`: topology construction and optimizer.
- `../../evaluate_hgx_degree64_scaling.py`: random or saved-topology evaluator.
- `../../generated/hgx_degree64_optimized/manifest.json`: topology metrics and
  paths for every saved graph.
- `../../results/hgx_degree64_optimized_scaling_summary.csv`: three-seed means.
- `../../results/hgx_degree64_optimized_scaling_detailed.csv`: per-seed results.
- `../../HGX_DEGREE64_SCALING.md`: full model, baseline, comparison, and
  reproduction commands.
- `../../RELAY_CHOICE_DISTRIBUTIONS.md`: exact per-token evaluation order and
  runtime relay-choice distributions for both routing policies.

## Scope

This remains an external-byte Monte Carlo evaluation. It does not yet include
physical-link load spread, finite local-fabric bandwidth, or execution-time
simulation.
