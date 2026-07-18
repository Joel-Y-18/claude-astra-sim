# Boardfly Inference Full-Forward Estimate (Supplementary)

This case reduces the workload from 5,120 to 256 tokens per board while
retaining 256 four-TPU boards, 1,024 experts, top-k 8/10/12, and evaluation seed
`0xdeadbeef`. It reuses the BATON costs trained with the disjoint
`0x0badf00d` seed; no weights were retrained on the inference workload.

This table is a supplementary dispatch + compute + combine estimate. The final
Boardfly figure uses only the dispatch maximum-link-load rows from this result
directory; it does not include the compute or combine values below.

The full-forward assumptions are unchanged: 14,336 BF16 bytes per activation,
3.2 Tbps per physical cable, 88,080,384 FLOPs per expert application, and an
inferred 2.525 BF16 PFLOP/s per TPU. Combine reverses and reduces along the
selected dispatch path/tree.

| Top-k | Routing | Dispatch | Compute | Combine | Full forward | Normalized |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Min-Hop Routing | 0.0297 ms | 0.0267 ms | 0.0297 ms | 0.0861 ms | 1.000 |
| 8 | BW-Tax | 0.0203 ms | 0.0267 ms | 0.0203 ms | 0.0672 ms | 0.780 |
| 8 | BATON | 0.0192 ms | 0.0267 ms | 0.0192 ms | 0.0650 ms | 0.755 |
| 10 | Min-Hop Routing | 0.0351 ms | 0.0323 ms | 0.0351 ms | 0.1024 ms | 1.000 |
| 10 | BW-Tax | 0.0237 ms | 0.0323 ms | 0.0237 ms | 0.0796 ms | 0.777 |
| 10 | BATON | 0.0213 ms | 0.0323 ms | 0.0213 ms | 0.0749 ms | 0.731 |
| 12 | Min-Hop Routing | 0.0424 ms | 0.0406 ms | 0.0424 ms | 0.1254 ms | 1.000 |
| 12 | BW-Tax | 0.0285 ms | 0.0406 ms | 0.0285 ms | 0.0976 ms | 0.778 |
| 12 | BATON | 0.0247 ms | 0.0406 ms | 0.0247 ms | 0.0900 ms | 0.718 |

BW-Tax improves the full-forward estimate over Min-Hop Routing by 21.98%,
22.25%, and 22.23% at top-k 8, 10, and 12. BATON improves it by 24.47%,
26.87%, and 28.23%. At this smaller sample, BATON improves over BW-Tax by
3.20%, 5.94%, and 7.72%; its relative
benefit is smaller than in the 5,120-token case because discrete traffic noise
is larger.

The inference graph is available as [`figures/inference.svg`](figures/inference.svg)
and [`figures/inference.pdf`](figures/inference.pdf). The SVG is titled
"Boardfly Inference"; the PDF intentionally has no visible title. Exact plotted
values are in [`figures/inference.csv`](figures/inference.csv).

A separate dispatch-only comparison against the 5,120-token workload is in
[`../dispatch_training_inference/README.md`](../dispatch_training_inference/README.md).

![Boardfly inference](figures/inference.svg)

These times remain barriered analytical lower-bound estimates, not predicted
TPU 8i wall time. They exclude fixed/per-hop latency, packet scheduling,
execution overlap, CAE cost, board-internal traffic, and kernel inefficiency.
