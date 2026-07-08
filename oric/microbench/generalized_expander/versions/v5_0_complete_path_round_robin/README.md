# V5.0 Complete-Path Interleaved Round-Robin

## Problem

The earlier staged router assumed every non-direct destination was two hops
from the source. A 64-node degree-8 expander has diameter three, so routing must
support reached relays that are two hops from a destination and residual source
paths of up to three hops.

## Decision Order

For each token:

1. Deliver direct source neighbors and add them to the reached set.
2. Deliver destinations one hop from any reached relay.
3. Deliver destinations two hops from any reached relay.
4. If no reached relay can help, use a shortest source path of at most three
   hops.

For a set of equal-length paths, complete paths are round-robined with
first-hop interleaving. For a three-hop source path `A -> B -> D -> C`, paths
are ordered by alternating `B` before cycling additional `D` choices under the
same `B`.

The implementation policy name is:

```text
--staged-path-policy interleaved_rr
```

## Rejected Ordering Experiment

Trying source-started two-hop routes before two-hop continuations from reached
relays increased byte tax. At top-k 8 on the optimized topology, source-started
two-hop deliveries rose from `4.49%` to `29.92%`, while one-hop and reusable
reached-relay opportunities fell. That fixed ordering is retained only as an
experimental flag and is not part of V5.0.

## Results

| Top-k | Physical bytes | Bytes divided by switch | Maximum physical-link load | Maximum divided by average | ASTRA-sim dispatch |
|---:|---:|---:|---:|---:|---:|
| 8 | 49.244 GB | 1.387 | 114.516 MB | 1.191 | 9.162049 ms |
| 10 | 56.985 GB | 1.300 | 129.884 MB | 1.167 | 10.390882 ms |

ASTRA-sim switch baselines are `6.943507 ms` at top-k 8 and `8.094714 ms` at
top-k 10.

## Files

- `../../gen_microbench_generalized.py`: policy and trace generation.
- `../../analyze_generalized_bw.py`: switch, unoptimized, and staged byte analysis.
- `../../analyze_spread_sources.py`: physical-hop spread attribution.
- `../../run_astra_sim_64.sh`: dispatch-only ASTRA-sim runner.

## Outcome

V5.0 is the stable no-training baseline for generalized diameter-3 routing.
It remains the reference policy for measuring byte-tax and load-balancing
changes in later versions.
