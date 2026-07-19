# Degree-8 Versus Degree-16 Reproduction

This is a thin ordering and verification gate. It consumes the shared V5.5
MC1 x 1,000 weight tables and calls the canonical paper runner and plotter.

- `saved` rebuilds the finalized degree figure from the frozen full-MoE and
  degree-dispatch artifacts.
- `full [training-jobs]` obtains the main full-MoE results, runs only BATON
  dispatch for degree 8 and degree 16 at k=8/10/12, constructs the degree-16
  full-MoE totals using the documented exact-reverse-combine formula, and
  rebuilds the figure.
- Switch is taken once from the main training result; it is not rerun for each
  expander degree.

```bash
./oric/microbench/reproducibility2/degree_comparison/reproduce.sh saved
./oric/microbench/reproducibility2/degree_comparison/reproduce.sh full 2
```

Generated traces, results, and figures live only under ignored `output/`.
