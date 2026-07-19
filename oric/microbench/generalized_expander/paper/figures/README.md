# 16/32/64 expander figures

Run:

```bash
python3 oric/microbench/generalized_expander/paper/figures/plot_expander_results.py
```

The plots are generated directly from the checked-in ASTRA result CSV/JSON files.
All plotted runtime experiments use held-out file traffic and are dispatch-only.
The 16-, 32-, and 64-GPU results use degree-8 expanders. Weighted-tree costs
are trained on uniform Monte Carlo workloads, independently of the evaluation
traffic file.

- `optimized_dispatch_16_32_64`: best available dispatch curve by scale.
- `dispatch_methods_16_32`: switch, no optimization, relaying only, and the
  fully optimized tree with distribution-agnostic uniform-trained weights.
  Its 16/32 data comes from
  `paper_evaluation/artifacts/16_32_frontier/frontier.csv`.
- `full_forward_optimized_16_32`: dispatch + expert compute + combine. There is
  also a newer canonical 16/32/64-GPU full-MoE sweep under the requested
  comparison suite described below.

## Requested comparison suite

[`requested_16_32_64/`](requested_16_32_64/) contains the complete SVG/PDF suite
with the requested axes and category breakdowns: summaries over expander size,
per-size plots over top-k, per-top-k plots over expander size, layered wall-time
percentage columns, and a 64-node degree-8/degree-16 wall-time comparison over
top-k. Its `plot_data.csv` and figure-specific CSVs are the exact data snapshots
behind the graphs, each emitted as SVG and PDF.

The three canonical training-paper figures are the Switch-normalized full-MoE
breakdown, the top-k-8 routing/bandwidth-tax isolation, and the 64-GPU
degree-8/degree-16 full-MoE comparison. Their exact sources, normalization,
seed policy, phase, and weight provenance are frozen in
`paper_evaluation/CANONICAL_TRAINING_FIGURES.md`.

The 16/32 rows are rebuilt from the canonical frontier CSV. The 64-node rows
and the degree comparison are rebuilt from
`paper_evaluation/artifacts/64_degree_comparison/comparison.csv` and its compact
raw result files, so regeneration cannot restore the superseded uniform-runtime
or traffic-file-trained curves.
