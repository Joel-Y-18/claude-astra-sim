# V5.2 Runtime Newly-Enabled-One-Hop Look-Ahead

## Problem

V5.1 cannot reduce byte tax because it only chooses among relays for an
already one-hop destination. V5.2 instead chooses two-hop intermediates that
make later destinations of the same token reachable in one hop.

The reached set is per token. This policy helps later destinations of that
token; it does not reuse activations across different tokens.

## Policy

Adjacency and two-hop reachability are precomputed as node bit masks. At
runtime:

1. Deliver currently available one-hop destinations. When several are
   available, prefer the destination that enables the most new one-hop
   deliveries; round-robin equal scores.
2. When no one-hop destination exists, consider every two-hop
   `(intermediate, destination)` pair reachable from either the source or an
   already reached relay.
3. Select the pair maximizing the number of remaining destinations newly
   enabled in one hop.
4. Choose the starting holder with round-robin among holders adjacent to the
   selected intermediate.
5. Retain V5.0 complete-path round-robin as the three-hop fallback.

Source-started and reached-relay-started two-hop routes compete together
because both cost two physical transmissions. There is no runtime graph
search, optimizer, or weight-table lookup.

The implementation policy name is:

```text
--staged-path-policy lookahead_new_onehop
```

## Runtime Work

| Top-k | One-hop candidates scored per token | Two-hop candidates scored per token | Total candidate scores per token |
|---:|---:|---:|---:|
| 8 | 7.9 | 21.7 | 29.6 |
| 10 | 13.3 | 25.2 | 38.5 |

Each score uses integer bit operations and population counts. Python integers
support more than 64 nodes; a lower-level implementation can use one or more
64-bit words.

## Routing Distribution

| Top-k | Policy | One-hop reached-relay deliveries | All two-hop deliveries |
|---:|---|---:|---:|
| 8 | V5.0 round-robin | 1,203,433, 48.61% | 959,047, 38.74% |
| 8 | V5.2 look-ahead | 1,433,888, 57.91% | 728,592, 29.42% |
| 10 | V5.0 round-robin | 1,754,286, 57.36% | 916,607, 29.97% |
| 10 | V5.2 look-ahead | 1,993,031, 65.17% | 677,862, 22.16% |

## Results

| Top-k | Physical bytes | Bytes removed from V5.0 | Excess-byte reduction versus switch | Maximum physical-link load | ASTRA-sim dispatch | Improvement from V5.0 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 45.940 GB | 6.71% | 24.03% | 113.584 MB | 9.087320 ms | 0.82% |
| 10 | 53.562 GB | 6.01% | 26.05% | 128.078 MB | 10.246735 ms | 1.39% |

The maximum-divided-by-average values are `1.266` at top-k 8 and `1.224` at
top-k 10. They increase relative to V5.0 because average traffic falls more
than the maximum. Absolute maximum-link load and ASTRA-sim time both improve.

## Alternative Score

`lookahead_distance_reduction` scores changes from three hops to two or one as
well as changes from two hops to one. At top-k 8 it produced `45.948 GB`, a
`113.828 MB` maximum link, and a `1.268` maximum-divided-by-average value. It
was slightly worse than the simpler newly-enabled-one-hop score and is retained
only as an experiment.

## Files

- `../../gen_microbench_generalized.py`: runtime look-ahead implementation.
- `../../compare_lookahead_routing.py`: analytical three-policy comparison.
- `../../run_astra_sim_64.sh`: ASTRA-sim runner.
- `../../ASTRA_SIM_RESULTS.md`: consolidated top-k 8 and top-k 10 results.

## Outcome

V5.2 established the byte-tax lookahead baseline. Its main limitation is that
most removed bytes come from non-bottleneck links. V5.4 retains lookahead and
adds source-local physical-edge balancing; it is the current best 64-node
dispatch policy.
