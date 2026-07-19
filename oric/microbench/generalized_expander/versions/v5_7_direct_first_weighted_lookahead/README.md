# V5.7 Direct-First Weighted Source-Local Lookahead

> **Status: stale negative ablation.** Retained for research provenance; do
> not use V5.7 as BATON. The canonical policy remains V5.5.

## Purpose

V5.6 allowed a source-neighbor destination to choose between the source and an
eligible reached relay with the normal weighted source-local score.  Its
implementation also left every direct destination pending and interleaved
direct and indirect tree construction.  On the recorded 16-node workload this
reduced the number of indirect one-hop routes with at least three relay choices
from 129,129 to 18,859.

V5.7 isolates the requested direct-parent change.  It uses the distinct policy
identifier:

```text
source_local_weighted_edge_balance_direct_first
```

## Routing Semantics

For each token, the router now completes two ordered phases:

1. Route every source-neighbor destination.  The source and eligible already
   reached depth-one direct holders are scored with
   `(source-private edge count + 1) * static directed-edge cost`.
2. Only after every direct destination is reached, run the unchanged V5.5
   indirect distance-reduction lookahead.

The selected direct or relay edge increments the same source-private physical
edge counter.  Direct destinations relayed at depth two are still available to
the later indirect phase.  The focused regression test in
`../../test_direct_aware_routing.py` constructs a four-node case in which a
relayed direct destination must subsequently win an indirect weighted-parent
decision.

V5.6 remains available under its old policy identifier.  V5.7 has a new name
so its weight tables and traces cannot be confused with V5.6 artifacts.  The
MixNet experiment runners also validate cached trace policy and cost-artifact
provenance before reuse.

## Weight Training

This archival V5.7 artifact uses the same uniform-only MC16 training,
10,000 tokens/GPU, seed `0x0badf00d`, three updates, learning rate 0.05, and one
three-update refinement.  The recorded distribution, evaluation seed
`0xdeadbeef`, and static expert-placement seed `0xc0ffee` are held out until
runtime.

The selected uniform artifact reached a 1.093533x maximum/average physical-link
load over its 16 training samples.  Its policy metadata is
`source_local_weighted_edge_balance_direct_first` and it contains all 128
directed edges of the fixed 16-node degree-8 expander.

## Recorded 16-Node Result

All rows are dispatch-only, K=8, 5,120 tokens/GPU, and use the same recorded
traffic realization and static expert placement.

| Policy | Wall time | Bandwidth tax | Link spread | Maximum link |
|---|---:|---:|---:|---:|
| V5.5 weighted BATON | **5.211987 ms** | 1.001945x | **1.120671x** | **65.186 MB** |
| V5.6 interleaved direct-aware | 5.652051 ms | 1.001945x | 1.215313x | 70.691 MB |
| V5.7 direct-first | 5.657781 ms | 1.001945x | 1.216545x | 70.762 MB |

V5.7 restores the indirect relay-choice distribution: routes with one candidate
fall from 142,505 in V5.6 to 31,425, while routes with at least three candidates
rise from 18,859 to 129,175.  This matches the V5.5 candidate availability, so
the V5.6 scheduling confound is removed.

However, V5.7 is not a performance improvement.  On its maximum edge `8->7`,
1,436 token transmissions are source-direct traffic and another 1,517 are
reparented direct traffic.  These contributions belong to different token
origins, whose source-private counters cannot observe one another.  The added
direct-parent freedom therefore exposes a cross-source coordination limitation
of the current greedy rule; uniform static costs do not guarantee a lower held-
out global maximum.

V5.7 is retained as a corrected negative ablation and does not replace V5.5 as
the fixed-expander BATON result.

V5.8 tests the missing static global-background term while keeping the runtime
counter source-private; see
[`../v5_8_direct_first_fixed_background/README.md`](../v5_8_direct_first_fixed_background/README.md).

## Reproduction

The obsolete Zipf runner and its generated checkpoints were removed after
V5.7 was classified as a negative ablation. The experiment trained on uniform
traffic and evaluated only the recorded distribution; its configuration and
outcome remain preserved in this document.
