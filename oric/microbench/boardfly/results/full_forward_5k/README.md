# Boardfly Dispatch + Compute + Combine Estimate (Supplementary)

This analytical extension reuses the completed dispatch routes and trained
weights. It does not retrain weights or rerun routing. Combine reverses every
dispatch path/tree and performs the corresponding tree reduction, so symmetric
cable capacities make its bottleneck load equal to dispatch.

This estimate is not used in the final Boardfly figure, which reports
dispatch-only maximum physical-link load.

The workload remains 256 four-TPU boards, 1,024 experts, 5,120 tokens per
board, top-k 8/10/12, and evaluation seed `0xdeadbeef`. Each expert occupies one
TPU. BF16 expert work is `6 * 7168 * 2048 = 88,080,384` FLOPs per token-expert
application. Google discloses 10.1 peak FP4 PFLOP/s for TPU 8i but no BF16
peak, so the model assumes a 4x FP4/BF16 throughput ratio: 2.525 BF16 PFLOP/s
per TPU and 10.1 BF16 PFLOP/s aggregate per board.

Communication uses 14,336 bytes per activation (`7168 * 2` BF16 bytes) and
3.2 Tbps per physical cable. Each board has all 16 modeled board-facing cables:
11 intra-group and five inter-group, totaling 51.2 Tbps. Parallel cables are
still striped by their physical multiplicity.

## Results

| Top-k | Routing | Dispatch | Compute | Combine | Full forward | Normalized |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Min-Hop Routing | 0.554 ms | 0.507 ms | 0.554 ms | 1.615 ms | 1.000 |
| 8 | BW-Tax | 0.401 ms | 0.507 ms | 0.401 ms | 1.309 ms | 0.810 |
| 8 | BATON | 0.324 ms | 0.507 ms | 0.324 ms | 1.155 ms | 0.715 |
| 10 | Min-Hop Routing | 0.691 ms | 0.630 ms | 0.691 ms | 2.012 ms | 1.000 |
| 10 | BW-Tax | 0.477 ms | 0.630 ms | 0.477 ms | 1.584 ms | 0.787 |
| 10 | BATON | 0.377 ms | 0.630 ms | 0.377 ms | 1.383 ms | 0.687 |
| 12 | Min-Hop Routing | 0.827 ms | 0.758 ms | 0.827 ms | 2.413 ms | 1.000 |
| 12 | BW-Tax | 0.551 ms | 0.758 ms | 0.551 ms | 1.860 ms | 0.771 |
| 12 | BATON | 0.436 ms | 0.758 ms | 0.436 ms | 1.630 ms | 0.676 |

Including compute, BW-Tax improves full-forward time over Min-Hop Routing by
18.97%, 21.28%, and 22.91% at top-k 8, 10, and 12. BATON improves it by
28.46%, 31.27%, and 32.43%. BATON adds an 11.71%, 12.69%, and 12.35%
full-forward improvement over BW-Tax.

Compute is invariant across the routing categories because they route the same
token-expert assignments. The hottest TPU receives 1.41x the average expert
applications at each top-k. Consequently, compute becomes 43.9%, 45.5%, and
46.5% of the weighted full-forward estimate at top-k 8, 10, and 12. This fixed
compute phase dilutes the communication-only improvements but does not change
their ordering.

The grouped-column figure is available as
[`figures/normalized_full_forward_time.svg`](figures/normalized_full_forward_time.svg)
and [`figures/normalized_full_forward_time.pdf`](figures/normalized_full_forward_time.pdf).
Exact plotted values are in
[`figures/normalized_full_forward_time.csv`](figures/normalized_full_forward_time.csv).

![Normalized full-forward time](figures/normalized_full_forward_time.svg)

## Interpretation limits

This is a barriered analytical phase model:

`dispatch bottleneck / cable bandwidth + hottest-TPU FLOPs / BF16 peak + combine bottleneck / cable bandwidth`.

It assumes line-rate links, peak compute, perfect striping, and no overlap.
Fixed/per-hop latency, packet scheduling, credits, CAE execution cost,
board-internal traffic, and kernel efficiency are not modeled. The reported
times should therefore be read as internally consistent lower-bound estimates,
not predicted TPU 8i wall time.
