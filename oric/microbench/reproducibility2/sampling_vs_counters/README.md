# Sampling vs Counters Reproducibility

This directory reproduces the canonical MC1 x 1,000 32-GPU full-MoE counter
ablation. The figure compares BATON's source-local counter controller with
counter-free inverse-cost statistical sampling under recorded-file and
uniform traffic. It reuses the selected, uniform-trained V5.5 table without
retraining or adapting it to either evaluation distribution.

The canonical figure is one absolute-time line graph. Its x-axis is traffic
distribution, its y-axis is `Collective Wall Time [ms]`, and its two lines are
`BATON With Counters` and `Statistical Sampling`. Switch is evaluated and
verified but is not plotted. The points are three-seed arithmetic mean ASTRA
maximum-rank wall times. The displayed `+8.21%` and `+5.08%` labels average
the per-seed Statistical-Sampling/BATON ratios before subtracting one; the
plotted wall times themselves are not normalized.

## Rebuild and Verify Saved Results

```bash
./oric/microbench/reproducibility2/sampling_vs_counters/reproduce.sh saved
```

This reads the tracked compact result artifacts, rebuilds the SVG/PDF under:

```text
oric/microbench/reproducibility2/sampling_vs_counters/output/saved/figures/
```

It then verifies all 18 `(traffic, category, seed)` result tuples against the
frozen [`reference.csv`](reference.csv), recomputes the six summary rows, and
checks that the figure contains the exact absolute values, percentage labels,
categories, and axes. Saved mode never launches ASTRA-Sim, generates Chakra
traces, or trains routing costs.

## Full Scientific Rerun

Start the Docker service used by ASTRA-Sim and ensure the `astra-sim:latest`
image is available, then run:

```bash
./oric/microbench/reproducibility2/sampling_vs_counters/reproduce.sh full
```

This runs the fast backend and 18 ASTRA simulations: two traffic
distributions, three categories, and three evaluation seeds. Recorded-file
and uniform sweeps run concurrently by default. The command reuses the frozen
cost table and has no training stage. Results and resumable checkpoints are
kept separate from canonical artifacts under:

```text
oric/microbench/reproducibility2/sampling_vs_counters/output/full/
```

Repeating full mode resumes completed `(backend, traffic, category, seed)`
rows. On the machine used for the canonical run, the entire two-traffic sweep
took about 32 minutes; runtime is system-dependent.

After an interrupted or completed rerun, rebuild and verify only its local
figure with:

```bash
./oric/microbench/reproducibility2/sampling_vs_counters/reproduce.sh plot
```

## Checks Without Simulation

Verify the tracked canonical result and figure directly:

```bash
./oric/microbench/reproducibility2/sampling_vs_counters/reproduce.sh verify-saved
```

Check interpreters, frozen inputs, provenance, and the exact ASTRA dry-run
commands without launching simulations:

```bash
./oric/microbench/reproducibility2/sampling_vs_counters/reproduce.sh check
```

`RUN_PYTHON` may override the MLSynth-compatible scientific interpreter, and
`REPORT_PYTHON` may override the plotting interpreter with ReportLab.

## Frozen Configuration

- 32 GPUs, degree 8, 128 experts, four experts/GPU.
- 5,120 unique source tokens/GPU before top-k; top-k 8.
- Recorded-file and seeded uniform traffic, evaluated separately.
- Evaluation seeds: `0xdeadbeef`, `0xcafebabe`, `0x12345678`.
- Full MoE: dispatch, sized expert FFN compute, exact reverse-tree combine.
- Hidden size 7,168; intermediate size 2,048; BF16 values.
- 1,000-KiB ASTRA packets.
- Identical sampled workloads across Switch, BATON With Counters, and
  Statistical Sampling for each traffic/seed pair.
- One uniform-trained MC1 cost table at 1,000 training tokens/GPU, base seed
  `0x0badf00d`, three refinement updates at learning rate 0.05. It is reused
  unchanged for both held-out evaluation traffic distributions.

The exact topology, traffic, ASTRA presets, policy semantics, Monte Carlo
substreams, aggregation order, and result tables are frozen in the canonical
[`counterless_weight_sampling_32` documentation](../../generalized_expander/counterless_weight_sampling_32/README.md).

## Canonical Inputs and Outputs

- Raw rows: [`raw_results.csv`](../../generalized_expander/counterless_weight_sampling_32/results/raw_results.csv)
- Summary: [`summary.csv`](../../generalized_expander/counterless_weight_sampling_32/results/summary.csv)
- Configuration: [`configuration.json`](../../generalized_expander/counterless_weight_sampling_32/results/configuration.json)
- Figure builder: [`plot_results.py`](../../generalized_expander/counterless_weight_sampling_32/plot_results.py)
- Scientific driver: [`run.py`](../../generalized_expander/counterless_weight_sampling_32/run.py)
- Canonical SVG: [`counter_ablation_full_moe_mean.svg`](../../generalized_expander/counterless_weight_sampling_32/results/figures/counter_ablation_full_moe_mean.svg)
- Canonical PDF: [`counter_ablation_full_moe_mean.pdf`](../../generalized_expander/counterless_weight_sampling_32/results/figures/counter_ablation_full_moe_mean.pdf)
- Frozen per-seed reference: [`reference.csv`](reference.csv)
