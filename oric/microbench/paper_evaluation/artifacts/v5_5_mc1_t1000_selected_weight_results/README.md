# Latest V5.5 MC1 x 1,000 Selected-Weight Results

This directory is the committed source of truth for the latest BATON-only
remeasurements made after adopting the shared selected weight tables under
`generalized_expander/weights/v5_5_mc1_t1000/selected/`. These are experiment
results, not weight-validation samples: every row uses held-out file traffic,
5,120 unique tokens/GPU, top-k 8/10/12, 1,000-KiB EP packets, and the V5.5
`source_local_weighted_edge_balance_lookahead` runtime policy.

The unchanged Switch, Min-Hop, and Bandwidth-Tax baselines remain in the
existing canonical multi-category artifacts. This directory retains the new
BATON measurements whose selected-weight values differ slightly from the
older frozen figure inputs.

## Full-MoE BATON Results

| GPUs / degree | Top-k 8 | Top-k 10 | Top-k 12 | Seeds |
|---|---:|---:|---:|---:|
| 16 / 8 | 15.210626 ms | 18.338448 ms | 21.172654 ms | 3 |
| 32 / 8 | 17.734930 ms | 21.301277 ms | 24.917259 ms | 3 |
| 64 / 8 | 21.250113 ms | 25.282952 ms | 29.139395 ms | 1 |

The 64-GPU full-MoE run was checkpointed in two stores: `primary` contains
k=8/10 and `recovery` contains k=10/12. The duplicate k=10 value is identical;
k=12 is authoritative in the recovery store.

## Dispatch-Only BATON Results

| GPUs / degree | Top-k 8 | Top-k 10 | Top-k 12 | Seeds |
|---|---:|---:|---:|---:|
| 64 / 8 | 7.968117 ms | 9.361653 ms | 10.558577 ms | 1 |
| 64 / 16 | 6.978724 ms | 8.299492 ms | 9.771598 ms | 1 |

Each subdirectory contains the runner's exact `results.json`, per-row
`results.csv`, and aggregate `summary.csv`. The JSON configuration records the
routes, traffic file, packet size, evaluation seeds, phase, and supplied
selected-weight root. No weight training occurred during these runs.

