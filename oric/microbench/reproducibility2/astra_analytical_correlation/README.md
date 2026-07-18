# ASTRA–Analytical Correlation Reproducibility

This directory reproduces the dispatch-only and full-MoE correlation figures
for Switch, Min-Hop Routing, and BATON at 16, 32, and 64 GPUs. The analytical
side now uses the canonical V5.5 BATON weights trained with uniform traffic at
**MC1 x 1,000 unique source tokens/GPU**. MC1 means one Monte Carlo traffic
realization; it does not mean one token.

## Commands

From the repository root, rebuild and verify both figures from frozen
analytical rows and saved ASTRA aggregates:

```bash
./oric/microbench/reproducibility2/astra_analytical_correlation/reproduce.sh saved
```

Recompute all analytical rows, then rebuild and verify both figures:

```bash
./oric/microbench/reproducibility2/astra_analytical_correlation/reproduce.sh full
```

The three sizes run concurrently and checkpoint after every seed, top-k, and
policy. A completed run takes about 1 minute for 16 GPUs, 4 minutes for 32
GPUs, and 7.5 minutes for 64 GPUs on the machine used for the frozen run. Use
`full --force` only to intentionally discard those checkpoints.

Other supported modes are:

```bash
./oric/microbench/reproducibility2/astra_analytical_correlation/reproduce.sh check
./oric/microbench/reproducibility2/astra_analytical_correlation/reproduce.sh plot
./oric/microbench/reproducibility2/astra_analytical_correlation/reproduce.sh verify-saved
```

`check` validates the interpreters, required ASTRA aggregate tables, and all
canonical MC1 x T1000 weight tables without running the experiment. `plot`
reuses checkpointed `output/mc1_t1000` rows. Generated files remain under this
directory's ignored `output/` tree, so paper figures are not overwritten.

## Frozen Inputs And Outputs

- Frozen analytical rows: `artifacts/mc1_t1000/{16,32,64}/`.
- Shared selected weights:
  [`v5_5_mc1_t1000/selected`](../../generalized_expander/weights/v5_5_mc1_t1000/selected).
- Weight reproduction and metadata validation:
  [`../weights`](../weights/README.md).
- Saved dispatch ASTRA aggregates:
  [`16_32_frontier/frontier.csv`](../../paper_evaluation/artifacts/16_32_frontier/frontier.csv)
  and [`64_degree_comparison/comparison.csv`](../../paper_evaluation/artifacts/64_degree_comparison/comparison.csv).
- Saved full-MoE ASTRA aggregates:
  [`training_full_forward_16_32_64_degree8/summary.csv`](../../paper_evaluation/artifacts/training_full_forward_16_32_64_degree8/summary.csv).
- Figure builder:
  [`plot_dispatch_analytical_validation.py`](../../generalized_expander/paper/figures/plot_dispatch_analytical_validation.py).
- Output verifier: [`verify.py`](verify.py).

The exact policy mapping, bottleneck equations, compute formula, traffic and
topology files, seed aggregation, and simulator caveats are documented in
[`ASTRA_ANALYTICAL_CORRELATION.md`](../../paper_evaluation/ASTRA_ANALYTICAL_CORRELATION.md).

## Fixed Analytical Evaluation

| Parameter | Value |
|---|---|
| GPUs | 16, 32, 64 |
| Degree | 8 |
| Experts | 4/GPU |
| Top-k | 8, 10, 12 |
| Evaluation tokens | 5,120 unique tokens/GPU |
| Evaluation traffic | Saved file distribution |
| Packet size | 1,000 KiB |
| Analytical phase | Dispatch; full-MoE is derived as dispatch + sized compute + exact reverse combine |
| Policies | Switch, Min-Hop Routing, BATON |
| 16/32 evaluation seeds | `deadbeef`, `cafebabe`, `12345678`, `a5a5a5a5`, `feedface` |
| 64 evaluation seeds | `deadbeef`, `cafebabe`, `12345678` |
| Weight-training distribution | Uniform, independent of evaluation traffic |
| Weight-training MC samples | 1 |
| Weight-training tokens | 1,000 unique tokens/GPU |
| Weight-training seed | `0x0badf00d` |

The verifier checks the complete 45-row matrices for 16 and 32 GPUs, the
27-row matrix for 64 GPUs, the exact topology selected for every weight table,
the MC1 x T1000 metadata, and the required CSV/SVG/PDF outputs.

## New-Weight Validation

The MC1 x T1000 analytical rows were compared on identical held-out traffic
against the former MC16 x T10000 tables. Switch and Min-Hop rows were exactly
unchanged. BATON's mean analytical overhead moved by at most 0.790 percentage
points across the nine size/top-k groups. Across all 39 held-out BATON rows,
the largest maximum-link-load degradation was 0.288%, while the largest
improvement was 0.752%.

Using the saved ASTRA aggregates, the resulting correlations are:

| Figure | Pearson r | MAE | Maximum error |
|---|---:|---:|---:|
| Dispatch | 0.999961 | 1.196 pp | 2.485 pp |
| Full MoE | 0.999027 | 1.759 pp | 9.467 pp |

The saved ASTRA aggregates predate the MC1 x T1000 migration and therefore
encode the former BATON weight decisions. They are retained as frozen simulator
evidence; the comparison above demonstrates that the new analytical routing
loads are effectively unchanged. Exact simulator provenance for the new
weights would require rerunning the BATON ASTRA cases rather than relabeling the
old aggregates.
