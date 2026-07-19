# Requested 16/32/64 SVG/PDF comparisons

Run:

```bash
python3 oric/microbench/generalized_expander/paper/figures/plot_requested_16_32_64.py
```

Outputs:

Every graph is emitted in both SVG and PDF format.

- `overview/`: three best-policy plots versus expander size, with one line per
  top-k value.
- `by_size/`: wall time, directed-load spread, and byte tax versus top-k for
  each expander size; every plot contains switch, best, bandwidth-only, and
  no-optimization lines.
- `by_topk/`: the same metrics with the axes transposed: one set per top-k and
  expander size on the x-axis. It also contains a combined top-k 8 graph with
  load spread and bandwidth tax on separate y-axes.
- `columns/`: layered wall-time percentage columns grouped by expander size,
  with one column per top-k.
- `degree_comparison/`: 64-node weighted-tree ASTRA wall time for degree 8 and
  degree 16 versus top-k, with the shared switch baseline, in both absolute
  milliseconds and normalized percentage-of-switch versions. It also contains
  the full-MoE degree comparison. In that full-MoE figure, Switch and degree 8
  are measured `phase=both`; degree 16 is measured dispatch plus exact reverse
  combine plus the matching measured compute component. Degree plots use
  Seaborn's colorblind blue and orange with a neutral-gray Switch baseline.
- `acm_baton_comparisons/`: the preserved-but-redesigned 27-bar dispatch and
  full-MoE comparisons, plus the top-k 8 full-MoE policy-overhead isolation.
  The canonical main training figure is Switch-normalized and labels only the
  BATON bars. These use ACM-ready typography, white Switch bars, and phase
  hatching in the full-MoE figure.
- `plot_data.csv`: the exact normalized data behind every plot.

The legacy overview/by-size/by-top-k plots use ASTRA dispatch results. The
canonical training figures use full-MoE results and are normalized to the
matching aggregate Switch wall time. The 16/32 `best` rows are the fully optimized
uniform-trained weighted tree from
`paper_evaluation/artifacts/16_32_frontier/frontier.csv`; they no longer use
the superseded traffic-file-trained weights. Spread is maximum divided by
average nonzero directed load.
For expanders this is a physical-link metric; switch spread is shown as a
logical source/destination-pair reference and is labeled accordingly.

All plotted runtime workloads now use file traffic. The 16-, 32-, and 64-GPU
rows use degree-8 expanders.
Static weighted-tree costs are trained on uniform Monte Carlo workloads, but
the optimizer never receives the evaluation traffic file. The separate
degree-comparison plot uses the controlled 64-node degree-8/degree-16 data in
`paper_evaluation/artifacts/64_degree_comparison/comparison.csv`.

The three current paper figures, their exact phase, sources, seed policy,
normalization, weight provenance, and the degree-16 construction are frozen in
`paper_evaluation/CANONICAL_TRAINING_FIGURES.md`.
