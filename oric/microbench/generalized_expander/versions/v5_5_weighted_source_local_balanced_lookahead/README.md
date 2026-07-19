# V5.5 Weighted Source-Local Balanced Lookahead

> **Canonical BATON routing policy.** V5.6--V5.8 are retained as stale or
> negative ablations and do not replace this version.

## Problem

V5.4 combines distance-reduction lookahead with counters maintained privately
by each token source. It preserves multicast byte savings and is deployable
without shared live load, but independent sources can still choose the same
global hotspot because all physical edges initially look equivalent.

V5.5 adds an offline-learned static congestion cost to every directed edge.
The source-private counters remain the only changing load state at runtime.

## Policy

The implementation policy is:

```text
--staged-path-policy source_local_weighted_edge_balance_lookahead
--link-costs-file <topology/top-k-specific artifact>
```

Distance-reduction lookahead remains the primary decision. Only equally useful
destinations, relays, or paths are compared with the weighted score:

```text
(projected source-private edge count) * (static trained edge cost)
```

A larger trained cost makes a globally congested edge less desirable. This is
different from older relay-probability weights, where a larger weight means
that a relay should be selected more frequently.

The complete decision priority is:

1. Use a one-hop continuation when one is available; otherwise use a two-hop
   lookahead action before source fallback.
2. Maximize total remaining-hop reduction, exactly as in V5.4.
3. Among equal-lookahead choices, minimize the maximum weighted projected
   source-local edge load.
4. Use the weighted projected sum and deterministic path order as tie-breaks.

## Offline Training And Runtime State

Canonical training uses synthetic uniform traffic that is independent of all
runtime and evaluation traffic files. It routes the sampled workload,
measures aggregate directed-link load, raises the log-cost of above-average
edges, normalizes the cost table, and repeats. Every iteration starts the
runtime counters from zero; the saved artifact is the candidate with the
lowest realized maximum directed-link load, then maximum/average load.

Train one table per `(topology, top-k)` with one Monte Carlo workload of 1,000
unique source tokens/GPU, seed `0x0badf00d`, learning rate `0.05`, and
iterations 0--3 (`--iterations 3`). Run at most one continuation stage, and
only when iteration 3 is the best point in the preceding stage. The evaluated
workload is never passed to the trainer. The convergence evidence and exact
meaning of `MC1 x 1,000` are recorded in
[`TRAINING_SAMPLE_CONVERGENCE.md`](TRAINING_SAMPLE_CONVERGENCE.md).

At runtime each source knows only:

- the static topology and 512 static directed-edge costs;
- the current token's destination and reached-node masks; and
- its own 512 directed-edge counters.

No source reads another source's counters and no centralized live load is
exchanged. Offline training can observe aggregate load; runtime cannot.

## Historical Discovery-Matrix Configuration

The following tables preserve the original V5.5 policy-development matrix.
They used workload-specific exploratory weights and must not be interpreted as
the distribution-independent paper-validation procedure described above.

This exactly mirrors the completed V5.4 matrix:

- optimized 64-node, degree-8, diameter-3 topology;
- 256 experts and 5,120 unique tokens per GPU;
- uniform traffic, seed `0xdeadbeef`;
- hidden size 7,168 and BF16 token payloads;
- top-k 8, 10, 12, 16, and 20;
- dispatch only with exact token-tree dependencies;
- switch injection bandwidth 100 GB/s;
- eight expander links per node at 12.5 GB/s each;
- 500 ns link latency;
- 1,000 KiB EP packets for switch and expander.

## Analytical Physical Traffic

V5.5 changes tie placement, not the lookahead objective, so byte tax remains
the same as V5.4 to within sampling-level tie effects. Link and sender spread
improve substantially.

| Top-k | Byte tax | V5.4 spread | V5.5 spread | V5.5 max link | V5.5 sender spread |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.294951x | 1.124414 | **1.033045** | 92.740 MB | 1.013762 |
| 10 | 1.222038x | 1.102658 | **1.019501** | 106.689 MB | 1.008285 |
| 12 | 1.168371x | 1.088740 | **1.008638** | 119.663 MB | 1.004636 |
| 16 | 1.096290x | 1.056341 | **1.003063** | 145.410 MB | 1.001221 |
| 20 | 1.054526x | 1.039901 | **1.002079** | 170.541 MB | 1.000626 |

At top-k 16 and 20, the realized directed-link load is within 0.31% and 0.21%
of perfectly uniform. The improvement is not caused by additional bandwidth
tax: V5.5 and V5.4 build trees with effectively identical mean edge counts.

## Exact ASTRA Dispatch

Every run reports all 64 rank wall times. The table compares against the same
switch and V5.4 traces used by the previous version.

| Top-k | Switch | V5.4 tree | V5.5 weighted tree | V5.5 slowdown | Improvement vs V5.4 |
|---:|---:|---:|---:|---:|---:|
| 8 | 6.022311 ms | 8.070111 ms | **7.414599 ms** | +23.12% | 8.12% |
| 10 | 7.250591 ms | 9.225279 ms | **8.529657 ms** | +17.64% | 7.54% |
| 12 | 8.582627 ms | 10.327085 ms | **9.566787 ms** | +11.47% | 7.36% |
| 16 | 11.078391 ms | 12.242697 ms | **11.625003 ms** | +4.93% | 5.05% |
| 20 | 13.434793 ms | 14.148495 ms | **13.634941 ms** | +1.49% | 3.63% |

V5.5 is faster than V5.4 at every evaluated top-k. At top-k 20, the optimized
degree-8 expander is within 1.5% of the shared switch in exact ASTRA dispatch.

## Tree Structure

Weighted tie-breaking slightly changes which equally useful actions are
chosen, so tree depth is reported explicitly rather than assumed identical.

| Top-k | Mean edges/token | Mean maximum depth | Maximum depth |
|---:|---:|---:|---:|
| 8 | 9.7845 | 5.5534 | 11 |
| 10 | 11.4057 | 5.9105 | 12 |
| 12 | 12.9305 | 6.2302 | 13 |
| 16 | 15.8000 | 6.7412 | 15 |
| 20 | 18.5489 | 7.0270 | 16 |

Despite slightly deeper mean trees than V5.4, the lower physical-link
straggler load dominates and ASTRA wall time improves at every point.

## Reproduction Files

- [`results.json`](results.json): exact analytical and ASTRA values.
- [`TRAINING_SAMPLE_CONVERGENCE.md`](TRAINING_SAMPLE_CONVERGENCE.md): adopted
  MC1 x 1,000 requirement, held-out convergence evidence, and training times.
- [`../../../reproducibility2/weights/`](../../../reproducibility2/weights/README.md):
  canonical MC1 x 1,000 weight production and validation.
- `../../gen_microbench_generalized.py`: runtime policy and exact trace
  generator.
- `../../weights/v5_5_mc1_t1000/selected/`: current metadata-matched tables
  consumed by experiments. Historical same-seed discovery tables and traces
  are intentionally not part of the current reproduction closure.

## Limitations

- The original 64-node table above trained and evaluated on the same uniform
  traffic seed. It is a historical policy-development result, not the
  distribution-agnostic paper validation.
- The original matrix is historical same-workload policy-development evidence;
  the later convergence sweep used held-out evaluation but covered k=8 only.
- Training is offline; runtime uses only the frozen table and source-private
  counters.
- Tree-construction time and forwarding metadata are not charged in ASTRA.
- This version mirrors V5.4's dispatch-only matrix. Full forward
  dispatch/compute/combine behavior remains a separate evaluation.

## Later Distribution-Agnostic Validation

The current paper workflow corrects the first limitation: static V5.5 costs
are trained only on uniform traffic with seed `0x0badf00d`, while runtime uses
held-out synthetic or recorded traffic. Newly produced canonical tables use
MC1 x 1,000, learning rate 0.05, iterations 0--3, and the conditional single
continuation described above. A separate table is trained for every topology
and top-k. The evaluated workload is never passed to the cost trainer.

That later experiment is defined in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](../../../paper_evaluation/CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
Older saved figures and result documents retain their documented MC16 x
10,000, MC4 x 5,000, or MC1 x 2,000 artifact provenance. Those budgets remain
truthful descriptions of the files used for those results; they are not the
required budget for newly reproduced weights and do not introduce a different
runtime policy.

## Outcome

V5.5 replaces V5.4 as the best completed 64-node dispatch policy. Static
global congestion costs complement source-private dynamic counters: lookahead
preserves multicast efficiency, while weighted ties remove the global hotspots
that V5.4 could not observe at runtime.
