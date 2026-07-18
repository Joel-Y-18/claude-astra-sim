# Boardfly Dispatch Reproducibility

This directory reproduces the Boardfly dispatch figure with separate Training
and Inference panels. Each panel compares **Min-Hop Routing**, **BW-Tax**, and
**BATON** for top-k 8, 10, and 12. The plotted metric is maximum physical-link
load, normalized to Min-Hop Routing at the same workload and top-k.
It is a dispatch-only token-load metric on directed physical cables; compute,
combine, fixed latency, and packet scheduling are not part of the graph.

## Fast Rebuild From Saved Results

Run:

```bash
./oric/microbench/reproducibility2/boardfly/reproduce.sh saved
```

This does not run ASTRA-Sim, generate traffic, or train weights. It reads the
saved 5,120-token training dispatch results and 256-token inference dispatch
results, regenerates the exact plotted CSV plus SVG/PDF figures, and verifies
all 18 plotted rows against both their source result files and the frozen
reference figure table.

Outputs are written to:

```text
oric/microbench/reproducibility2/boardfly/output/saved/figures/
  training_inference_dispatch_side_by_side.csv
  training_inference_dispatch_side_by_side.svg
  training_inference_dispatch_side_by_side.pdf
```

## Rerun Dispatch With Frozen Weights

To recompute the results needed by the graph:

```bash
./oric/microbench/reproducibility2/boardfly/reproduce.sh full
```

This runs the analytical router for both workloads with evaluation seed
`0xdeadbeef`, reusing the saved weights trained with the disjoint seed
`0x0badf00d`. It deliberately does not retrain weights. Results and figures are
kept under `reproducibility2/boardfly/output/full/`, so the canonical saved
artifacts are not modified.

The wrapper auto-detects the MLSynth Python environment for routing and a
ReportLab-capable Python environment for plotting. Override them with
`ROUTE_PYTHON` and `REPORT_PYTHON` if necessary.

Check both Python environments and all frozen topology, traffic, and weight
inputs without starting the large rerun:

```bash
./oric/microbench/reproducibility2/boardfly/reproduce.sh check
```

After an interrupted or completed rerun, rebuild and verify only the figure:

```bash
./oric/microbench/reproducibility2/boardfly/reproduce.sh plot
```

## Frozen Configuration

- Topology: 256 board nodes, 32 groups of eight boards.
- Experts: 1,024, four per board.
- Workloads: 5,120 tokens/board for Training and 256 tokens/board for Inference.
- Top-k: 8, 10, and 12.
- Evaluation seed: `0xdeadbeef`.
- Frozen BATON cost training: seed `0x0badf00d`, 512 tokens/board, five update
  iterations, learning rate 0.2, separately for each top-k.
- Cost training and evaluation draw distinct samples from the same measured
  traffic-distribution family. These are distribution-specific static costs,
  not a distribution-shift evaluation.
- Parallel physical cables use perfect striping.
- Metric: maximum physical directed-cable load, normalized independently to
  Min-Hop Routing for each workload and top-k.
- Backend: token-precise Python analytical routing; ASTRA-Sim is not used.

## Canonical Inputs

- Methodology and topology specification:
  [`boardfly/README.md`](../../boardfly/README.md)
- Fixed topology:
  [`boardfly_256b_32g_seedb04df17.json`](../../boardfly/generated/boardfly_256b_32g_seedb04df17.json)
- Traffic distribution:
  [`traffic_matrix_256experts_per_iteration.json`](../../../../extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json)
- Frozen training results and per-k BATON weights:
  [`dispatch_5k`](../../boardfly/results/dispatch_5k)
- Frozen inference results:
  [`inference_256`](../../boardfly/results/inference_256)
- Figure plotter:
  [`plot_dispatch_training_inference_panels.py`](../../boardfly/plot_dispatch_training_inference_panels.py)
- Analytical dispatch driver used by `full` mode:
  [`run_inference_dispatch_evaluation.py`](../../boardfly/run_inference_dispatch_evaluation.py)

`verify.py` checks the experiment dimensions and seed, the three routing
categories for each workload/top-k pair, every normalized graph value, the
frozen reference values, current presentation labels, and the presence of
non-empty SVG and PDF outputs.

The canonical figure is
[`training_inference_dispatch_side_by_side.svg`](../../boardfly/results/dispatch_training_inference/figures/training_inference_dispatch_side_by_side.svg)
with its matching title-free PDF and 18-row CSV in the same directory. Other
Boardfly figure variants are not reproducibility targets for this workflow.
