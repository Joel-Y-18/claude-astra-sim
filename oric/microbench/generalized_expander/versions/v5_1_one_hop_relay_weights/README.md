# V5.1 One-Hop-Only Trained Relay Weights

## Problem

The first generalized weight experiment changed both the final-hop choice and
the supposedly fixed two-hop path ordering. Its worse spread was dominated by
the first link of two-hop reached-relay traffic, so it was not an isolated test
of weights.

## Policy

V5.1 keeps every route of two or more hops identical to V5.0 complete-path
round-robin. Weights are consulted only when:

1. The destination is one hop from the reached set.
2. At least two reached relays can send that one physical hop.

One-relay cases are fixed. Two-hop and three-hop paths always use complete-path
round-robin. Every weight artifact is trained for its exact topology, top-k,
token count, seed, and fixed traffic schedule.

The implementation policy name is:

```text
--staged-path-policy interleaved_rr_onehop_weighted
```

## Eligible Traffic

| Top-k | One-hop relay deliveries | Deliveries with multiple relays | Eligible share of one-hop deliveries | Eligible physical bytes |
|---:|---:|---:|---:|---:|
| 8 | 1,203,433 | 60,672 | 5.04% | 0.870 GB, 1.77% of all bytes |
| 10 | 1,754,286 | 126,507 | 7.21% | 1.814 GB, 3.18% of all bytes |

The optimized expander has average clustering `0.045`, so most reached
frontiers expose only one relay even when one-hop relay delivery is common.

## Results

| Top-k | Physical bytes | Maximum physical-link load | Maximum divided by average | ASTRA-sim dispatch | Improvement from V5.0 |
|---:|---:|---:|---:|---:|---:|
| 8 | 49.244 GB | 114.000 MB | 1.185 | 9.121906 ms | 0.44% |
| 10 | 56.985 GB | 128.981 MB | 1.159 | 10.319121 ms | 0.69% |

The benefit closely follows the maximum-link reduction because weights cannot
change total bytes and apply to only a small traffic subset.

## Exact Weight Artifacts

```text
../../weights/generalized_onehop_relay_link_weights_
optimized_64n_8d_swaps50000_seed20260626_64n_topk8_T5120_seeddeadbeef.json

../../weights/generalized_onehop_relay_link_weights_
optimized_64n_8d_swaps50000_seed20260626_64n_topk10_T5120_seeddeadbeef.json
```

## Files

- `../../train_generalized_link_weights.py`: exact-policy sampled trainer.
- `../../gen_microbench_generalized.py`: weighted runtime selection.
- `../../analyze_spread_sources.py`: fixed versus weight-controlled attribution.

## Deprecated Precursor

`firsthop_rr_weighted` and weight files beginning with
`generalized_firsthop_rr_link_weights_` belong to the historical suffix-weight
experiment. They are retained for reproducibility but are not V5.1.

## Outcome

V5.1 is a valid isolated optimization, but its decision surface is too small to
materially reduce either byte tax or ASTRA-sim time.
