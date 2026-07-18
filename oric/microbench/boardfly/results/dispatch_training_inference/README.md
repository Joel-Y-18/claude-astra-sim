# Boardfly Dispatch: Training vs. Inference

This directory contains the final Boardfly figure. It compares dispatch-only
routing effectiveness at two traffic volumes:

- Training: 5,120 source tokens per board.
- Inference: 256 source tokens per board.
- Both: 256 boards, 1,024 experts, four experts per board, top-k 8/10/12,
  evaluation seed `0xdeadbeef`, and the same frozen top-k-specific BATON costs.
- Inference is an independent analytical rerun, not a linear rescaling of the
  Training result.

The metric is maximum load on any directed physical cable, normalized to
Min-Hop Routing for the same workload and top-k. Because all modeled cables
have the same 3.2 Tbps capacity, this maximum is the bandwidth-limited
collective-tail proxy. It is a dispatch token-load metric, not measured time;
compute and combine are not included.

| Routing | Top-k | Training | Inference |
|---|---:|---:|---:|
| Min-Hop Routing | 8 | 1.000 | 1.000 |
| Min-Hop Routing | 10 | 1.000 | 1.000 |
| Min-Hop Routing | 12 | 1.000 | 1.000 |
| BW-Tax | 8 | 0.723 | 0.682 |
| BW-Tax | 10 | 0.690 | 0.675 |
| BW-Tax | 12 | 0.666 | 0.671 |
| BATON | 8 | 0.585 | 0.645 |
| BATON | 10 | 0.545 | 0.607 |
| BATON | 12 | 0.527 | 0.583 |

BW-Tax preserves most of its relative bottleneck reduction at the smaller
workload. BATON remains beneficial, but its improvement over BW-Tax is smaller
with 256 tokens: the finite sample provides fewer routing decisions over which
the static costs can balance load.

## Final artifacts

- SVG with title:
  [`figures/training_inference_dispatch_side_by_side.svg`](figures/training_inference_dispatch_side_by_side.svg)
- PDF without a visible title:
  [`figures/training_inference_dispatch_side_by_side.pdf`](figures/training_inference_dispatch_side_by_side.pdf)
- Exact plotted data (18 rows):
  [`figures/training_inference_dispatch_side_by_side.csv`](figures/training_inference_dispatch_side_by_side.csv)

The figure uses Seaborn's colorblind palette: top-k 8 is `#0173B2`, top-k 10
is `#DE8F05`, and top-k 12 is `#029E73`.

![Boardfly dispatch training versus inference](figures/training_inference_dispatch_side_by_side.svg)

## Reproduction

Use the supported wrapper in
[`../../../reproducibility2/boardfly/README.md`](../../../reproducibility2/boardfly/README.md).
Its fast mode rebuilds the exact CSV, SVG, and PDF from saved result rows and
verifies them against the frozen values; its full mode reruns both analytical
dispatch workloads with the saved costs.

The BATON costs were trained with disjoint seed `0x0badf00d`, 512 tokens per
board, five updates, and learning rate 0.2. Training and evaluation use
different samples from the same tiled measured traffic-distribution family,
so this result is distribution-specific rather than a distribution-shift test.
