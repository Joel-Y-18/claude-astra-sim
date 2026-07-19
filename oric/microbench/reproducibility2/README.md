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
- [`training`](training/README.md) - thin gate for the 16/32/64-GPU full-MoE main result and 27-bar figure
- [`degree_comparison`](degree_comparison/README.md) - thin gate for the 64-GPU degree-8/degree-16 dispatch inputs and derived full-MoE figure
- [`routing_isolation`](routing_isolation/README.md) - thin gate for the k=8 Min-Hop, Bandwidth-Tax, and BATON isolation view

The three training-paper gates contain orchestration, artifact assembly, and
verification only. They call the canonical implementation under
`paper_evaluation/` and the canonical figure builder under
`generalized_expander/paper/figures/`; they do not copy routing code or weight
tables. Generated traces and plots stay in each gate's ignored `output/` tree.
Latest selected-weight BATON measurements are promoted out of that temporary
tree and committed under
`paper_evaluation/artifacts/v5_5_mc1_t1000_selected_weight_results/`.

For generalized-expander 16/32/64-GPU experiments, every full rerun uses
`generalized_expander/weights/v5_5_mc1_t1000/selected/` and fails on a missing
topology/top-k match. Topology families outside that set, such as Boardfly,
cannot reuse these tables; their dedicated reproduction directory verifies its
own topology-specific frozen weights and labels any distribution dependence.
