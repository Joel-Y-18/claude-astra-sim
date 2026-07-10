# Boardfly Dispatch Results

One held-out evaluation seed (`0xdeadbeef`) was run with 256 boards, 1,024
experts (four per board), and 5,120 tokens per board. Traffic uses the measured
256-expert file distribution tiled and permuted to 1,024 experts. Static costs
were trained separately with 512 tokens per board and seed `0x0badf00d`.

Parallel cables are assumed to stripe perfectly. The primary performance proxy
is maximum physical-cable load, because all cables have equal bandwidth and the
maximum determines the bandwidth-limited collective tail. Max/average spread
is retained as a diagnostic.

| Top-k | Routing | Bandwidth tax | Maximum cable load | Normalized maximum | Overall max/avg |
|---:|---|---:|---:|---:|---:|
| 8 | No optimization | 2.583110 | 15,461 | 1.000 | 2.371513 |
| 8 | BW-tax relaying | 1.727326 | 11,186 | 0.723 | 2.565850 |
| 8 | Relay + load balancing | 1.727527 | 9,048 | 0.585 | 2.075194 |
| 10 | No optimization | 2.582874 | 19,290 | 1.000 | 2.374212 |
| 10 | BW-tax relaying | 1.653327 | 13,317 | 0.690 | 2.560579 |
| 10 | Relay + load balancing | 1.653764 | 10,513 | 0.545 | 2.020894 |
| 12 | No optimization | 2.583219 | 23,088 | 1.000 | 2.374776 |
| 12 | BW-tax relaying | 1.587312 | 15,376 | 0.666 | 2.573822 |
| 12 | Relay + load balancing | 1.587892 | 12,170 | 0.527 | 2.036419 |

Piggyback reduces physical bytes versus no optimization by 33.13%, 35.99%,
and 38.55% at top-k 8, 10, and 12. The weighted tree changes byte tax by less
than 0.04% absolute and reduces spread versus piggyback-only by 19.12%, 21.08%,
and 20.88%, respectively.

The maximum-load result is stronger than the global spread suggests:

- BW-tax relaying reduces the bottleneck versus no optimization by 27.65%,
  30.96%, and 33.40% at top-k 8, 10, and 12.
- Relay + load balancing reduces it by 41.48%, 45.50%, and 47.29%.
- Load balancing improves over BW-tax relaying by 19.11%, 21.06%, and 20.85%.

The requested grouped-column figure is available as
[`figures/normalized_max_link_load.svg`](figures/normalized_max_link_load.svg)
and [`figures/normalized_max_link_load.pdf`](figures/normalized_max_link_load.pdf).
The exact plotted values are in
[`figures/normalized_max_link_load.csv`](figures/normalized_max_link_load.csv).
Full machine-readable rows and trained costs are in `k8`, `k10`, and `k12`.

![Normalized maximum physical-link load](figures/normalized_max_link_load.svg)

## Why overall spread remains near 2

The top-k 8 bottleneck diagnosis shows why pooling all cable classes into one
average makes the remaining imbalance look worse than it is:

| Policy | Overall max/avg | Inter-group max/inter-group avg |
|---|---:|---:|
| Piggyback only | 2.5659 | 1.3390 |
| Weighted tree | 2.0752 | 1.1261 |

There are only 1,280 directed inter-group cables but 2,816 directed
intra-group cables. Most traffic crosses groups, so the lightly loaded internal
cables pull down the global average even though their capacity cannot replace
an overloaded group cut.

Class-level top-k 8 results are:

| Policy | Inter-group max/avg | Intra-group max/avg | Maximum inter-group load | Maximum intra-group load |
|---|---:|---:|---:|---:|
| No optimization | 1.3042 | 2.0512 | 15,461 | 8,398 |
| Piggyback only | 1.3390 | 2.2415 | 11,186 | 5,702 |
| Weighted tree | 1.1261 | 1.7407 | 9,048 | 4,682 |

Although piggyback-only has worse within-class spread than no optimization,
it reduces the absolute inter-group bottleneck by 27.6%. The weighted tree
reduces it by 41.5%. Max/average spread alone therefore cannot compare policies
with different physical-byte totals; absolute maximum load normalized to the
no-optimization maximum is also required.

Parallel board-pair cables use perfect striping: aggregate directed load `L`
on an edge with multiplicity `m` contributes `m` physical cables, each with
load `L/m`. Training also optimizes `L/m`, not raw aggregate edge load. The
top-k 8 weighted bottleneck is a single inter-group cable; double internal
cables have maximum load only 0.625x the overall cable average. Detailed data
is in [`k8/bottleneck_diagnosis.json`](k8/bottleneck_diagnosis.json).

## Class-specific spread and significance

Inter-group cables are 31.25% of physical cable capacity but carry 57--60% of
routed hop-bytes. They contain the maximum-loaded cable in every policy and at
every top-k. Intra-group links are less uniform relative to their own mean, but
their absolute maxima remain well below the inter-group bottleneck.

| Top-k | Policy | Inter-group max/avg | Intra-group max/avg | Inter-group traffic share |
|---:|---|---:|---:|---:|
| 8 | No optimization | 1.304 | 2.051 | 56.8% |
| 8 | BW-tax relaying | 1.339 | 2.242 | 59.9% |
| 8 | Relay + load balancing | 1.126 | 1.741 | 57.6% |
| 10 | No optimization | 1.306 | 2.070 | 56.8% |
| 10 | BW-tax relaying | 1.337 | 2.262 | 59.8% |
| 10 | Relay + load balancing | 1.102 | 1.719 | 57.3% |
| 12 | No optimization | 1.306 | 2.052 | 56.8% |
| 12 | BW-tax relaying | 1.346 | 2.250 | 59.7% |
| 12 | Relay + load balancing | 1.112 | 1.707 | 57.2% |

Relative to BW-tax relaying, load balancing improves inter-group class spread
by 15.9%, 17.6%, and 17.4% at top-k 8, 10, and 12. It improves intra-group
class spread by 22.3%, 24.0%, and 24.1%. Detailed diagnostics are stored under
each `k*` result directory.

The diagnostic JSON also records a flat direct-demand group-ingress reference.
It is not a strict multicast lower bound: one relayed copy entering a group can
serve several destination boards in that group.
