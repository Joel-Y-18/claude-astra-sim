# Paper Direction: Token-Aware Multicast On Direct-Connect Fabrics

> **Standalone BATON-paper evaluation — not TLOS1 or TLOS2.** The cross-project
> provenance map is `tlos+baton/RESULTS_INDEX.md`.

## Status

This is the working paper note for the generalized expander research. It
separates demonstrated results from architectural hypotheses. The current
target is a HotNets-style paper: one clear systems idea, early evidence, a
scaling argument, and explicit open implementation questions.

## Reproducibility Status

The canonical training result is in
[`../../paper_evaluation/`](../../paper_evaluation/). It fixes the workload to
held-out file traffic, 5,120 tokens per GPU, top-k 8/10/12, full MoE
(dispatch, sized compute, exact combine), and 1,000-KiB packets. It evaluates
16-, 32-, and 64-GPU degree-8 expanders using Switch, Min-Hop, Bandwidth Tax,
and BATON. BATON uses static link costs trained only on uniform Monte Carlo
workloads; file traffic remains held out. The exact configuration, seed
policy, normalization, and the three final training figures are frozen in
[`../../paper_evaluation/CANONICAL_TRAINING_FIGURES.md`](../../paper_evaluation/CANONICAL_TRAINING_FIGURES.md).

The supporting dispatch-only harness retains top-k 16/20 at 64 GPUs, but the
canonical full-MoE figures stop at top-k 12. The 32-GPU workload uses 128
experts and the 64-GPU workload uses 256 experts, always four experts/GPU.
The exact BATON policy is in
[`../versions/v5_5_weighted_source_local_balanced_lookahead/README.md`](../versions/v5_5_weighted_source_local_balanced_lookahead/README.md).

Reproducible plots of the 16-, 32-, and 64-GPU results are in
[`figures/`](figures/). The canonical full-MoE plots distinguish measured
results from the controlled degree-16 construction; older dispatch-only plots
remain supporting data.

## Central Thesis

Mixture-of-experts traffic is unpredictable as an aggregate traffic matrix,
but each token's sparse destination set is known when dispatch begins. A
static direct-connect graph can exploit that information through bounded-hop,
token-aware replication. It can therefore recover much of a switched fabric's
byte efficiency without reconfiguring the physical topology for every layer or
iteration.

The expander is the substrate. The contribution is the token-aware multicast
and its topology/routing co-design.

## Positioning Against Related Work

| Work | Main idea | Difference from this work |
|---|---|---|
| [TopoOpt](https://www.usenix.org/conference/nsdi23/presentation/wang-weiyang) | Offline co-optimization of parallelization, topology, and routing for stable training traffic | TopoOpt explicitly lists dynamic mixture-of-experts traffic as a limitation. We keep the topology static and react to each token's known destinations. |
| [MixNet](https://arxiv.org/abs/2501.03905) | Regionally reconfigurable optical-electrical fabric for dynamic mixture-of-experts traffic | MixNet changes circuits during training. We investigate whether token-aware forwarding can avoid physical reconfiguration. |
| [Efficient Direct-Connect Topologies](https://arxiv.org/abs/2202.03356) | Joint synthesis of direct-connect topologies and schedules for collectives | Its collectives are predetermined. Our multicast tree depends on each token's selected experts. |
| [Efficient All-to-All Schedules](https://arxiv.org/abs/2309.13541) | Bandwidth-efficient all-to-all schedules on arbitrary direct-connect networks | We exploit sparse per-token multicast and reuse reached destinations as relays instead of treating dispatch as dense all-to-all. |
| [Jellyfish](https://research.google/pubs/jellyfish-networking-data-centers-randomly/) and [Expander Datacenters](https://arxiv.org/abs/1811.00212) | Random/expander datacenter fabrics with conventional routing | They establish the topology substrate. They do not exploit token destination sets to suppress duplicate first-hop bytes. |

## What To Learn From TopoOpt's Presentation

TopoOpt follows a strong systems-paper sequence:

1. Establish a workload observation with production measurements.
2. Turn the observation into an architecture.
3. Co-design topology, routing, and software.
4. Build a forwarding prototype.
5. Compare against equal-cost, not only equal-bandwidth, baselines.
6. Separate degree, bandwidth, path length, routing imbalance, and scale in
   sensitivity studies.
7. State the workload assumptions and failure cases directly.

Our corresponding opening observation should be that mixture-of-experts
dispatch is globally dynamic but locally revealed at token dispatch time.

## Scaling Levers And Claim Strength

### Larger Per-Token Expert Fanout

Demonstrated locally: increasing top-k creates more reached destinations and
more relay opportunities, reducing byte tax in our experiments.

Externally supportable: the official
[Qwen3.5-397B configuration](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/blob/main/config.json)
uses 512 routed experts and activates 10 per token. Work on
[fine-grained mixture-of-experts scaling](https://openreview.net/pdf?id=yoqdlynCRs)
studies increasing active expert count while holding active parameters fixed.

Claim boundary: these are evidence that larger fanout is plausible and already
used, not proof that all future models will increase top-k.

### Higher Graph Degree

Higher degree directly increases direct destinations and common-relay choices.
The useful first-order scaling quantity is relay richness:

```text
degree squared / routing endpoint count
```

Maintaining this quantity requires effective degree to grow approximately with
the square root of the routing endpoint count. This is the strongest scaling
lever because it changes byte tax and hop count, not only execution time.

### Endpoint Aggregation

A high-bandwidth local domain can be treated as one routing endpoint and pool
external links. This simultaneously reduces endpoint count and raises effective
degree. The degree-64 eight-GPU-server evaluation is the first study of this
option, but local-fabric transit and contention are not yet modeled.

### Scale-Up-Class Input/Output For Scale-Out

TopoOpt already proposes breakout cables and future co-packaged optical NVLink
as ways to increase direct-connect degree. Current NVIDIA specifications list
[18 NVLinks per Hopper/Blackwell GPU and 36 for Rubin](https://www.nvidia.com/en-gb/data-center/nvlink/).

Supportable proposal: pool or repurpose some scale-up-class link budget for a
high-radix direct-connect domain.

Claim boundary: these links are not free network ports. The design trades
scale-up bandwidth, reach, packaging, switching, protocol, and reliability for
scale-out degree. Do not claim a count of available SerDes lanes without an
architecture-specific source.

### Higher Link Bandwidth

Higher bandwidth reduces communication time but does not reduce byte tax. It
helps only when the remaining extra bytes fit under compute or when the
direct-connect design obtains more aggregate bandwidth at the same cost.

Current hardware provides useful sensitivity points: NVIDIA documents
[800 Gb/s networking and up to 1.6 Tb/s per GPU](https://www.nvidia.com/en-us/networking/products/infiniband/quantum-x800/).
These values justify bandwidth sweeps; they do not justify assuming future
bandwidth will erase a topology problem.

### Hybrid Escape Path

A static direct-connect high-bandwidth domain can retain a smaller switched or
reconfigurable path for failures, pathological traffic, or communication that
does not benefit from token multicast. This is a future architecture option,
not yet evaluated.

## Analytical Frame

For endpoint count `N`, degree `D`, and per-token destination count `K`:

- direct-pair probability is approximately `D / (N - 1)`;
- common-relay richness is approximately `D^2 / N`;
- larger `K` grows the reached set and increases the probability that a later
  destination is adjacent to an already reached node;
- endpoint aggregation improves both `N` and `D` simultaneously.

The paper should seek an empirical phase diagram over `(N, D, K)`, with byte
tax and maximum-link load as outputs, rather than claim one fixed degree scales
indefinitely.

## Current Evidence

- V5.0 generalizes staged routing to three hops.
- V5.1 shows trained weights have little opportunity because multiple one-hop
  relay choices are rare.
- V5.2 uses simple runtime look-ahead to choose two-hop intermediates that make
  later destinations reachable in one hop.
- V5.3 extends evaluation through sized expert compute and fused tree combine.
  It shows that dispatch-only byte savings do not always shorten the complete
  forward phase: reverse-tree dependency shape is also a topology objective.
- The optimized 64-node degree-8 topology remains substantially behind a
  switch, exposing the fixed-degree scaling limit.
- Degree-64 endpoint aggregation moves the scaling knee.
- All four per-layer EP all-to-alls admit the same piggyback saving: forward
  dispatch (free-ride) and forward combine (in-network reduce), and their
  backward mirrors — grad_combine (free-ride) and grad_dispatch (in-network
  reduce). The router gradient is handled by a per-expert scalar computed at the
  expert, so the backward pass duplicates no vector traffic and is as
  byte-efficient as the forward pass. This is established analytically; the
  microbench currently emits forward only and the MLSynth trace does not yet
  fuse backward grad_dispatch (an implementation gap, not a fundamental limit).
- Exact diameter two is attainable for all evaluated degree-64 sizes through
  2,048 endpoints, but the 2,048-endpoint result shows diameter alone is not a
  sufficient topology objective. Useful common-relay diversity also matters.

## Transport Position

The intended data plane is message-pinned and bounded-hop: a token carries or
references a small forwarding plan, and a relay replicates only after receiving
the token. This may avoid per-source/destination connection state and global
runtime traffic engineering.

This remains a hypothesis. A credible paper must account for:

- forwarding and replication overhead;
- credits, deadlock avoidance, and congestion control;
- duplicate suppression, replay, and failures;
- ordering and completion semantics;
- local-fabric traffic at intermediate server endpoints;
- reduction relays (combine and backward grad_dispatch) must buffer and wait
  for all of a token's contributions before they can sum and forward — a
  per-(token, relay) join with a straggler dependency, plus add FLOPs and
  accumulator memory at the relay — unlike forward-on-receipt multicast relays.

TopoOpt's RDMA-forwarding prototype is the right standard of comparison: a
thin transport claim needs at least a concrete header/state design and a small
prototype or measured forwarding path.

## GPU Software Overhead Evaluation

The analytical simulator currently treats online relay planning, metadata
handling, and forwarding kernels as free. The real-GPU study in
[`../../relay_overhead/GPU_OVERHEAD_STUDY.md`](../../relay_overhead/GPU_OVERHEAD_STUDY.md)
closes that gap with a three-GPU latency decomposition and a full-dispatch
follow-up.

The evaluation must not report only `optimized relay - direct send`. It splits
the result into:

1. extra-hop serialization (`plain two-hop - direct`);
2. coalesced first-hop bytes (`coalesced relay - plain two-hop`);
3. metadata gather/pack (`metadata relay - coalesced relay`);
4. online GPU planning and dynamic device dispatch (`GPU-planned - metadata`).

GPU cost is reported as relay/planner kernel time, active warps, achieved
occupancy, HBM traffic, and slowdown of an overlapped expert GEMM. FLOPs alone
are not representative because dispatch relay work is primarily integer,
memory, and transport work. "SMs consumed" is likewise not a fixed reservation:
the paper should report launch coverage and measured occupancy, then use GEMM
slowdown as the capacity-impact result.

The current three-GPU NVSHMEM prototype reaches the metadata-gather stage with
a fixed, host-known destination. A complete production-path claim additionally
requires the source GPU to generate relay metadata and the intermediate GPU to
read the destination from that metadata and invoke a device-side RMA operation.

## Proposed Paper Structure

1. Motivation: switched fabrics provision uniform any-to-any bandwidth, while
   each token requests a sparse multicast.
2. Key insight: token destinations are revealed at send time and become useful
   relays after receiving the token.
3. Design: static direct graph, bounded-hop dissemination, and simple runtime
   look-ahead.
4. Scaling model: endpoint count, degree, top-k, and aggregation.
5. Evaluation: byte tax, maximum-link load, and execution time versus switch,
   unoptimized expander, complete-path round-robin, and look-ahead.
6. Architecture options: higher degree, endpoint aggregation, scale-up I/O,
   bandwidth, and hybrid fallback.
7. Transport feasibility, failures, and limitations.

## Required Evaluation Before Submission

1. Sweep endpoint count, degree, and top-k to produce the phase diagram.
2. Use real or published mixture-of-experts traffic traces in addition to
   uniform routing.
3. Compare equal-cost and equal-pin-bandwidth configurations, not only equal
   aggregate bandwidth.
4. Measure physical-link maximum/average spread and local relay-fabric bytes.
5. Run execution-time simulations at multiple link bandwidths while keeping
   byte tax separate.
6. Quantify forwarding state and operations per token.
7. Include failures and a hybrid fallback sensitivity.

## Claim To Avoid

Do not write "future bandwidth will solve scaling" or "future models will use
larger top-k." The supportable conclusion is:

> Token-aware multicast exposes a topology/routing design space whose useful
> region is determined by endpoint count, effective degree, and token fanout.
> Endpoint aggregation and scale-up-class I/O can expand that region, while
> higher bandwidth reduces the time cost of any remaining byte tax.
