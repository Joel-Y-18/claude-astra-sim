# Historical 16-/32-Node MixNet Evaluation

This document preserves the MixNet-inspired experiment that preceded the
current correlated-Zipf topology study. It is historical: its generated traces,
result stores, paper figures, and plotting wrapper were removed after the
conclusions below were folded into the current methodology. The current paper
experiment is specified in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](CORRELATED_ZIPF_FULL_MOE_EVALUATION.md)
and reproduced by `reproducibility2/mixnet/reproduce.sh`.

## What We Evaluated

The experiment used token-precise dispatch traces and ASTRA maximum-rank wall
time at 16 and 32 GPUs. Both compared approaches consumed the same realized
runtime matrix. BATON used a fixed table trained only on independent uniform
traffic; earlier traffic-file-trained results were rejected as evaluation-data
leakage.

The two traffic-specialized mechanisms were:

- **Topology-optimized direct graph:** a degree-8 simple graph optimized for
  the exact physical-link matrix produced by independent shortest-path routing.
  The objective minimized maximum directed-link load, then total wire bytes.
- **Six-port graph plus switch:** each GPU devoted six 12.5 GB/s ports to a
  graph and one logical 25 GB/s port to a parallel switch. Physical pairs were
  considered in descending order of their larger directed demand; a pair was
  connected while both endpoints had a free graph port. Direct neighbors used
  the graph and every other pair used the switch.

The hybrid graph and switch were modeled as independent resources, so dispatch
completion was the larger of their ASTRA wall times. This simple-graph model
could not represent MixNet's optional multiple parallel circuits between one
GPU pair.

## Recorded-Workload Diagnostic

The final same-seed diagnostic used 64 experts at 16 GPUs and 128 experts at
32 GPUs, four experts/GPU, top-k 8, 5,120 tokens/GPU, hidden size 7,168 BF16,
and 1,000 KiB EP packets.

| GPUs | Switch | Uniform-Trained BATON | Topology-Optimized, Naive | Six-Port Graph + Switch |
|---:|---:|---:|---:|---:|
| 16 | 5.089588 ms | 5.106555 ms | 8.005935 ms | 13.701921 ms |
| 32 | 6.027945 ms | 6.221613 ms | 11.003871 ms | 19.071031 ms |

These values are retained as methodological history, not current paper
results.

## What We Learned

- Direct-demand graph construction was insufficient. Optimizing the load after
  actual naive routing was necessary and became the topology objective used by
  the later study.
- The hybrid did select the largest endpoint demands for direct connection,
  but did not improve smoothly as artificial skew increased. Early skew
  generators mainly created globally hot destination columns, not a richer set
  of reusable hot source/destination links.
- The separate switch remained the hybrid bottleneck, while the simple-graph
  ASTRA abstraction could not exploit repeated parallel circuits. The hybrid
  was therefore removed from the paper comparison.
- Link-bell traffic preserved more of the recorded destination marginal than
  sparse random hotspots, but it was an implementation-specific construction
  without a compact standard definition suitable for a paper workload.
- These failures motivated the final correlated/head-smoothed
  Zipf--Mandelbrot distribution, which represents both persistent global hot
  experts and reproducible source-local hot-expert rankings.

The implementation primitives used by the current topology optimizer remain in
`oric/microbench/mixnet/`; only obsolete generated material and the old paper
wrapper were removed.
