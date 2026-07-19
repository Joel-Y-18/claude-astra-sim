# Routing And Bandwidth-Tax Isolation Reproduction

This thin gate rebuilds the k=8 BATON, Min-Hop, and Bandwidth-Tax comparison
from the same full-MoE result matrix as the main training figure.

- `saved` rebuilds from the frozen paper artifact.
- `full [training-jobs]` orders the main-training full rerun with the shared
  V5.5 MC1 x 1,000 tables, then rebuilds this isolation view.
- Ratios are recomputed from the matching Switch wall time; stored stale ratio
  columns are not trusted.

```bash
./oric/microbench/reproducibility2/routing_isolation/reproduce.sh saved
./oric/microbench/reproducibility2/routing_isolation/reproduce.sh full 2
```

No simulations unique to this figure are required, and generated files remain
under ignored `output/`.
