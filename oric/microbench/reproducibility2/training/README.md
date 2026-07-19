# Main Training Figure Reproduction

This directory is a thin gate around the canonical paper drivers. It contains
no routing implementation and no copied weight tables.

- `saved` rebuilds and verifies the finalized 27-bar main-training figure from
  `paper_evaluation/artifacts/training_full_forward_16_32_64_degree8`.
- `full [jobs]` runs the canonical full-forward driver with the shared V5.5
  uniform MC1 x 1,000 tables, then rebuilds and verifies the figure in this
  directory's ignored `output/` tree.
- `check` verifies all nine required degree-8 weight tables and dependencies.

```bash
./oric/microbench/reproducibility2/training/reproduce.sh saved
./oric/microbench/reproducibility2/training/reproduce.sh full 2
```

The phase-breakdown hatching uses the frozen canonical dispatch-component
artifact consumed by the paper plotter; the full-MoE totals are taken from the
selected saved or newly rerun summary. Weight production is deliberately
separate under `reproducibility2/weights/`.
