# Microbenchmark Reproducibility 2

The canonical BATON technique is V5.5
`source_local_weighted_edge_balance_lookahead`. New static cost tables must be
trained independently for each `(topology, top-k)` from synthetic uniform
traffic using MC1 x 1,000 unique source tokens/GPU, seed `0x0badf00d`, learning
rate 0.05, and iterations 0--3 with at most one conditional continuation.
Evaluation traffic is held out. Every saved-result workflow must identify and
verify the exact supplied weight table used by its frozen result.

- [`sampling_vs_counters`](sampling_vs_counters/README.md) - saved rebuild, full ASTRA rerun, and verification for the MC1 x 1,000 32-GPU counter-ablation figure
- [`weights`](weights/README.md) - canonical V5.5 MC1 x 1,000 weight training, selection, timing, and validation
- [`boardfly`](boardfly/README.md) - executable rebuild, rerun, and verification workflow for the training/inference dispatch figure
