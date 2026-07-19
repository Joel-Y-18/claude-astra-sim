# V5.6 Direct-Aware Weighted Source-Local Lookahead (Stale)

> **Status: stale / rejected experiment.** Do not use V5.6 as the BATON
> baseline or as a paper result. The original V5.5 weighted source-local
> balanced-lookahead policy remains the canonical BATON version. This document
> is retained only to make the later direct-aware evaluation reproducible and
> to record why it was not adopted.

> **Historical implementation note.** V5.6 left direct destinations pending
> and interleaved them with indirect routing.  It therefore changed downstream
> relay availability in addition to direct-parent selection.  V5.7 isolates
> the intended direct-parent experiment by completing a direct-only phase
> first; see
> [`../v5_7_direct_first_weighted_lookahead/README.md`](../v5_7_direct_first_weighted_lookahead/README.md).

## Problem

V5.5 immediately sent a destination that was a direct neighbour of the
source over that direct edge.  That shortcut bypassed the trained static
costs and the source-private projected edge counters.  On a traffic-specialized
degree-8 topology, this can concentrate direct traffic on a small set of
physical links even when a reached relay can deliver the same destination in
one additional dissemination-tree edge.

## Policy Change

The implementation policy is:

```text
--staged-path-policy source_local_weighted_edge_balance_direct_aware
--link-costs-file <uniform-trained artifact for this topology>
```

For a direct-neighbour destination `C` from source `A`, the router compares
the direct parent `A` with every already-reached eligible relay adjacent to
`C`.  Every candidate is scored with the same V5.5 projected weighted final
edge cost:

```text
(source-private count[parent,C] + 1) * static_cost[parent,C]
```

It selects the minimum score, with the existing deterministic tie order.  A
directly selected edge increments the same source-private counter, so direct
and relay choices remain in one consistent local load-balance state.  The
router still does not read another source's live counters.

The change is deliberately limited to BATON's routing policy.  The degree-8
traffic-specialized topology graph is unchanged and the already-recorded
topology graphs are reused rather than optimized again.

## Training And Evaluation Isolation

The new decision rule changes how a cost table is consumed, so V5.5 cost
artifacts are not reused.  Each table is trained afresh on uniform traffic
with the V5.6 policy; the recorded and Zipf--Mandelbrot distributions are
runtime-only held-out inputs.  The fixed original expander needs one uniform
table.  Each traffic-specialized graph needs its own uniform table because the
edge set differs, but never trains on its runtime distribution.

The **weight-training optimizer is unchanged** from the current iterative
version: the same 16 uniform Monte Carlo samples, congestion objective,
log-cost update rule, learning rate, three update iterations, and one optional
refinement are used.  In particular, V5.6 does not reintroduce or modify the
earlier SciPy optimizer.  The only training-side difference is that each
uniform sample is routed with the direct-aware policy above, which naturally
produces a different learned cost table.

## Historical 16-Node Dispatch Results

With the original 16-node `alpha=1` topology graph held fixed and static costs
retrained on uniform traffic, V5.6 changed the cost-training routing rule and
the runtime parent selection:

| Case | Wall time | Bandwidth tax | Link spread |
|---|---:|---:|---:|
| Previous topology-optimized + BATON policy | 6.512051 ms | 1.001950x | 1.406751x |
| V5.6 direct-aware policy | **5.805615 ms** | 1.001950x | **1.254215x** |

The byte tax is unchanged because this adjustment changes tree parent choice,
not the set of delivered destinations.  The reduced maximum physical-link
load is what lowers the ASTRA dispatch wall time.

The completed 16-node, K=8, 5,120-token/GPU dispatch-only rerun used the
fixed static expert-to-GPU placement seed `0xc0ffee`.  `alpha=0` is the
recorded file distribution; larger values are the held-out seeded
Zipf--Mandelbrot distributions.  Every BATON row uses the one fixed-expander
uniform table, while every topology-optimized row uses a fresh uniform table
for its saved degree-8 graph.

| Distribution | Pair-traffic std. | BATON expander | Topology-optimized + BATON | Topology / BATON |
|---|---:|---:|---:|---:|
| Recorded (`alpha=0`) | 1.848 MB | 5.652051 ms | **5.418767 ms** | 0.959x |
| `alpha=0.351713` | 3.000 MB | 5.666949 ms | **5.615379 ms** | 0.991x |
| `alpha=0.664994` | 5.000 MB | **5.569539 ms** | 5.755191 ms | 1.033x |
| `alpha=1` | 7.426 MB | **5.636007 ms** | 5.805615 ms | 1.030x |
| `alpha=1.211476` | 9.000 MB | 5.867499 ms | **5.795301 ms** | 0.988x |
| `alpha=1.5` | 11.090 MB | **6.015833 ms** | 6.118473 ms | 1.017x |
| `alpha=2` | 14.331 MB | 6.466857 ms | **5.892711 ms** | 0.911x |

The individual ASTRA rows retain bandwidth tax and physical-link spread in
their `results.csv` files.  These values should not be read as a new topology
optimization result: all seven graphs use the existing naive-routing topology
optimizer, and V5.6 changes only BATON's uniform cost training and runtime parent
selection.

The obsolete seven-point plotter and generated result store were removed after
the experiment was classified as a negative ablation. The table above is the
archival result; it is not the canonical BATON paper figure.

## Archival Reproduction: 16-Node Four-Distribution Rerun

This rerun used saved direct graphs from the prior naive-routing topology
study, dispatch only, a static shuffled four-experts-per-GPU placement, and no
switch baseline. Its obsolete runner and generated checkpoints were removed;
the configuration and result values remain documented here.

## Calibrated Zipf--Mandelbrot Points

For the 16-node configuration above (seed `0xdeadbeef`, independent static
expert placement seed `0xc0ffee`, 5,120 tokens/GPU), the standard deviation
is measured across the **240 off-diagonal endpoint-pair traffic entries** in
the sampled 16x16 byte matrix.  The diagonal is excluded because local traffic
does not use a network pair.  The following alpha values provide reproducible
intermediate skew points:

| Target pair-traffic standard deviation | Zipf--Mandelbrot alpha | Measured standard deviation |
|---:|---:|---:|
| 3 MB | 0.351713 | 3.000 MB |
| 5 MB | 0.664994 | 5.000 MB |
| 9 MB | 1.211476 | 9.000 MB |

To include them in a later ASTRA sweep, append them to the existing alpha list:

```text
--skew-exponents 0,0.351713,0.664994,1,1.211476,1.5,2
```

The generated matrices were removed with the obsolete experiment store after
the measured calibration values above were recorded.

## Limitations

- A relay parent is considered only when that relay is already reached and is
  adjacent to the destination; V5.6 does not introduce arbitrary extra hops.
- The static costs remain topology-specific offline artifacts.
- This document covers the 16-node dispatch-only comparison.  It does not
  revise the completed 64-node V5.5 results.
