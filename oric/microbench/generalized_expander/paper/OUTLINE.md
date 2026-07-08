# HotNets Outline: Route the Token, Not the Matrix

## Title

*Route the Token, Not the Matrix: Rethinking MoE All-to-All on Direct-Connect
Fabrics*

## One-sentence thesis

Alltoallv is the wrong network-facing abstraction for top-k MoE: exposing
token semantics changes both how traffic should be routed and what properties
an effective direct-connect topology should provide.

Supporting frame: topology sets the boundary (the degree-8 wall at 64 nodes;
relay richness D²/N) and routing decides how close you get to it. The
co-design half rests on a specific result: at degree 64, exact diameter-2
graphs exist up to 2,048 endpoints, yet dispatch still degrades where
source–destination pairs share too few common relays — semantic routing
expands the topology objective beyond diameter and spectral gap to include
useful relay diversity. The resulting co-design problem has three objectives:
transmission count, bottleneck-link load, and dependency depth. Topology
generation itself appears only as one research-agenda sentence in §5.

## Positioning one-liners (use verbatim somewhere)

- Topology work decides where capacity goes; we shrink and balance the demand
  that needs it.
- Topology sets the boundary; routing decides how close you get to it.
- MoE traffic is unpredictable as a matrix but fully revealed per token.
- Modern EP runtimes such as DeepEP already exploit payload sharing within a
  server; we extend the principle across a sparse multi-hop domain, where
  choosing relays becomes a topology-dependent load-balancing problem.

---

## Abstract (~150 words)

Direct-connect and circuit-switched fabrics are becoming central to AI
infrastructure, but sparse connectivity makes dynamic MoE Alltoallv
particularly expensive. We argue that this cost is not solely a topology
problem: Alltoallv hides that each token dispatches an identical activation
to a small, known destination set and that combine performs the reverse
reduction. We propose routing tokens rather than a flattened demand matrix.
Token dissemination trees reuse reached destinations as relays, while
topology-aware placement balances the remaining transmissions. In 16-node
dispatch simulations under equal per-endpoint injection bandwidth, this
approach eliminates a 60–70% independent-unicast penalty and matches a
switched baseline. Larger-scale experiments reveal a boundary governed by
degree, endpoint count, relay diversity, and token fanout. These results
motivate semantic collective interfaces as a missing co-design layer between
specialized AI fabrics and communication runtimes.

---

## 1. Introduction (~1.1 pages)

Six paragraphs, one message each (topic sentence first):

- **P1 — Networks are specializing by traffic class.** Two concrete examples
  only, one static and one reconfigurable: TPU 8i introduces Boardfly for
  all-to-all-intensive workloads; Photonic Rails reconfigures connectivity
  across parallelism phases. The uniform any-to-any fabric is no longer the
  default endpoint of network design. TPU 8t, MixNet, InfiniteHBD, and
  rail-optimized designs appear in §2 and related work.
- **P2 — All-to-all is where low-cost fabrics sacrifice the most.** MoE
  dispatch and combine dominate EP time; a full-bisection switch is the
  expensive answer; direct-connect fabrics pay multi-hop byte tax exactly on
  this traffic. Fabric and topology systems generally treat the resulting
  Alltoallv demand as fixed; modern EP runtimes exploit payload sharing
  within a server but do not construct load-aware token trees across a
  sparse multi-hop domain — and expert choice shifts per token and per
  layer.
- **P3 — Prior work optimizes the wrong object.** Topology synthesis
  (TopoOpt, direct-connect topologies) and schedulers (bandwidth-optimal a2a
  schedules, FAST) both take the Alltoallv demand matrix as given. Key
  observation: the matrix is the wrong abstraction — each token's top-k
  destination set is known when dispatch begins, the payload to every
  destination is identical, and combine is the reverse reduction. Modern EP
  runtimes already exploit this within a server: DeepEP's hierarchical
  high-throughput path aggregates inter-node communication through RDMA and
  distributes tokens within an NVLink domain.
- **P4 — Our position: token multicast/reduce as the routing half of a
  topology–routing co-design, on sparse multi-hop graphs.** Two pieces:
  (a) token-aware dissemination trees that reuse already-reached destinations
  as free relays, shrinking the demand; (b) load-aware relay placement
  (subset LP as oracle, trained per-link weights at scale) that balances the
  shrunk demand on graphs that are irregular by construction (hierarchies,
  active subsets) or by faults. On sparse multi-hop graphs, relay choice is a
  min-max load problem that does not exist in DeepEP's two-level case; this
  is where the two contributions fuse into one design.
- **P5 — Early evidence.** In dispatch-only simulations at equal
  per-endpoint injection bandwidth, independent-unicast routing pays a
  60–70% tax on a 16-node degree-8 expander; token trees close it to
  +10–18%; adding LP placement erases it (−0.6% uniform / −1.2% DeepSeek-V3
  trace vs switch). Fixed degree hits a wall at 64 nodes (~31% dispatch
  tax); treating an eight-GPU server as one degree-64 routing endpoint moves
  the knee to thousands of GPUs. The governing quantities include endpoint
  count, effective degree, relay diversity, and token fanout — not diameter
  alone.
- **P6 — Roadmap + scope.** Two deployment models (§2); no third cluster
  fabric is proposed — DP/PP stay on the existing scale-out network, and TP,
  when present, stays inside the server endpoint. Discussion (§5) states the
  transport and end-to-end questions this position raises.

Framing sentence for the challenge paragraphs: the Alltoallv interface
prevents the routing layer from observing which transfers carry identical
token payloads and which returns are reducible; we widen the interface.

## 2. Alltoallv Hides MoE Semantics (~0.65 pages)

- **P1 — Traffic classes and where they live.** TP inside the server's
  NVLink domain; DP/PP on scale-out; EP's four per-layer all-to-alls (fwd
  dispatch, fwd combine, bwd grad-combine, bwd grad-dispatch — same volume,
  same structure; table) cross the high-bandwidth domain.
- **P2 — Deployment model A: reconfigurable inter-domain fabric.** Photonic
  Rails/Opus/MixNet hand the EP phase a topology; our routing runs *inside*
  whatever topology was granted. We are the consumer of their output, not a
  competitor.
- **P3 — Deployment model B: the sparse HBD beside scale-out.** The system
  keeps the standard two networks — scale-out for DP/PP plus one
  high-bandwidth domain (the tier Boardfly's ICI or NVL72's inter-tray
  fabric occupies). We propose the MoE collective and routing layer that
  runs inside this HBD; its physical topology may be static, hierarchical,
  fault-degraded, or supplied by a reconfigurable fabric. The routing
  endpoint is the server's internal NVLink domain — the same endpoint
  aggregation we need anyway to raise degree — so TP, which high-EP models
  keep small or at one (DeepSeek-V3 trains with EP=64, PP=16, and no TP),
  lives inside the endpoint and never crosses the sparse graph. Two–three
  plain sentences here account for every traffic class.
- **P4 — Requirements.** Dynamic per-token destinations; skew; bounded
  latency budget vs expert GEMM overlap; asymmetry by construction and by
  faults, motivated by Boardfly's published 1,152-connected/1,024-active
  organization.

## 3. Token-Aware Routing (~1.35 pages)

- **3.1 What Alltoallv erases.** Token → K experts → K_eff distinct GPUs
  after dedup; payload identity across the destination set; combine as
  reverse reduce with gate weights folded upstream; router gradient rides as
  an O(K_eff)-scalar sidecar. One paragraph on why all four collectives admit
  the same saving.
- **3.2 Token-tree construction.** One system: per token, build a shallow
  dissemination tree; minimize physical transmissions subject to bounded
  depth; among near-byte-equal choices, minimize maximum expected link load.
  Depth is both a constraint and a latency term — in simulations with sized
  expert compute and fused tree combine, byte-minimal dispatch trees
  sometimes lengthened the full forward phase because deeper trees delay the
  reverse reduction — so bytes, bottleneck load, and depth are three
  objectives, and semantic routing changes not only how much traffic is sent
  but the dependency graph it creates. Mechanics, named once each: direct
  destinations; free-ride
  relays (F(A,C) ∩ dest_set — the A→D push already exists); deduplicated
  residual relays; reverse tree for combine with the per-(token, relay) join
  and its buffering/straggler cost stated.
- **3.3 Placement and design boundaries.** Structural imbalance floor: some
  relays sit in many candidate sets (16-node data: expected per-relay load
  spans 113–471 under perfect local spreading). The exact subset LP reaches
  the analytical expected-load lower bound and serves as the small-scale
  oracle. The case-split insight, stated conceptually: residual choices bill
  two paid links and should be spread; free-ride choices affect only the
  added forward link and provide the balancing freedom. The paper presents
  one relay policy with two cooperating mechanisms, one per objective:
  staged look-ahead builds the tree (bytes — prefer intermediates from which
  the token's remaining destinations are one hop away), and trained
  per-directed-link weights select among candidate relays (load — one weight
  per directed link, 128 at 16 nodes, approaching the exact solution in
  token-level experiments). The weights' leverage itself scales with relay
  diversity: with many candidate relays (16 nodes, degree 8, diameter 2),
  exact placement approaches switch balance and compact weights recover much
  of that opportunity; where diversity is thin (64 nodes, degree 8), few
  choices remain to optimize. D²/N is a first-order predictor of both
  byte-reuse opportunity and balancing headroom — which is what makes this
  one policy rather than two — while the distribution of common relays
  across source–destination pairs explains topology-specific deviations.
  Close with the boundaries: direct-pair probability D/(N−1) sets the
  direct-delivery fraction, and the diameter-2 Moore bound (N ≤ D² + 1)
  makes D²/N the natural scaling coordinate for the design-space figure;
  irregular or degraded graphs reuse the identical formulation on a
  different adjacency input (retraining time in §4); failure detection,
  staleness, in-flight traffic, and reduction-tree correctness under change
  are §5 open questions.

## 4. Evidence and Boundaries (~1.75 pages)

All simulation results labeled as such (token-precise trace generation +
ASTRA-sim); GPU numbers labeled as microbenchmark prototype. Three figures
total (see figure plan) — each E-item below names its figure.

- **E1 — Opportunity (exists; top rung regenerated by the combined policy,
  work-order item 1; fig 2 main panel).** The ladder on the
  16-node degree-8 expander, K=8 dispatch only, equal per-endpoint injection
  bandwidth: switch baseline 5.32 ms (uniform traffic) / 5.61 ms
  (DeepSeek-V3 expert trace); independent shortest-path unicast is 60–70%
  slower; token trees with random relay choice cut that to 10–18%; adding
  LP-guided relay placement lands at −0.6% / −1.2% — the expander matches
  the switch.
- **E2 — Byte tax vs K (exists; fig 2 inset).** Unicast routing pays the
  topology's fixed byte ceiling at every K (46.7% extra — the fraction of
  node pairs that are not adjacent and pay a second hop); token trees drive
  extra bytes toward zero as K grows, because more of a token's own
  destinations become free relays.
- **E3 — The scaling boundary (mostly exists; add max-link on the degree-64
  trajectory; fig 3a).** At 64 nodes and degree 8, the best routing still
  leaves dispatch ~31% behind the switch: too few destinations are direct or
  one hop from an already-reached relay. At degree 64, exact diameter-2
  graphs exist up to 2,048 endpoints, yet performance still degrades where
  pairs share few common relays. Fig 3a is a model-backed design-space plot:
  analytical contours of relay richness D²/N, overlaid with the two measured
  scaling trajectories — fixed degree 8 from 16 to 64 endpoints, and
  endpoint aggregation at degree 64 from 128 to 2,048 — K=8 and K=10 marked
  separately, showing switch-relative byte tax and, where available,
  maximum-link and timing results. Framing: we evaluate two scaling
  trajectories, fixed degree as endpoint count grows and endpoint
  aggregation that raises effective degree from 8 to 64; together they show
  routing effectiveness tracks relay richness D²/N, while topology-specific
  common-relay diversity explains deviations from that first-order model.
  Takeaway: fixed degree eventually fails; endpoint aggregation moves — but
  does not eliminate — the scaling knee. Optionally one intermediate degree
  (16 or 32) serves as a validation point for the D²/N model. The co-design
  punchline: semantic routing expands the topology objective beyond diameter
  and spectral gap to include useful relay diversity.
- **E4 — Endpoint aggregation + DeepEP-inspired hierarchy-only baseline
  (mostly exists; add baseline; fig 3a/3b).** Treating an eight-GPU server
  as one degree-64 routing endpoint: 5–9% external byte tax at 2,048 GPUs.
  Define the baseline carefully: per-server deduplication is already the
  optimization in DeepEP's high-throughput path, and our aggregated model
  includes it. The isolating comparison is *DeepEP-inspired hierarchy-only
  forwarding* — one external copy per destination server, local replication
  inside, each destination server routed independently across the sparse
  graph — versus ours: the same deduplication plus already-reached
  destination servers serving as inter-server relays. Framing sentence for
  the paper: DeepEP's hierarchical high-throughput path removes duplicate
  inter-node copies caused by multiple destination GPUs within the same
  NVLink domain; we ask whether destination servers can also relay for
  other destination servers when the inter-server domain itself is sparse.
  State that server-internal transit traffic and contention are unmodeled.
- **E5 — Faults and active subsets (to run; the one new experiment;
  fig 3c).** Named "active-subset direct-connect", with Boardfly's published
  1,152-connected/1,024-active organization as the motivation. Grid:
  optimized 32- and 64-node expanders; 0/2/5/10% link removals; 1–4 node
  failures; random active subsets of an overprovisioned graph; 20–50
  failure/subset seeds. Compare: recomputed conventional shortest paths;
  semantic trees + uniform relay choice; semantic trees + retrained weights.
  Report byte tax, max-link load, tree depth, unreachable/infeasible cases,
  and weight-generation time (the number that anchors the §5 adaptation
  discussion). This backs "asymmetric by construction and by faults."
- **E6 — GPU feasibility (one paragraph, no figure; conditional).** A
  three-GPU NVSHMEM prototype measures the relay path in stages — direct
  send, plain two-hop relay, coalesced first hop, metadata-driven gather —
  with the relay destination known to the host in advance. The final stage,
  where the source GPU plans the relay online and the intermediate GPU
  decodes the destination from metadata and issues a device-side RMA, is
  future work. The implemented stages currently report average latency only;
  this paragraph enters §4 once percentile measurements are collected.
  Otherwise GPU feasibility appears in §5 as an open question.

## 5. Research Agenda (~0.65 pages — a feature at HotNets, not a weakness)

- Transport: message-pinned bounded-hop forwarding; credits, deadlock,
  duplicate suppression; reduction joins (buffering, stragglers, add FLOPs).
- Online vs offline: how fast must weights adapt to gating drift and
  failures? (retraining-time data from E5 anchors this.)
- End-to-end: four-collective implementation, overlap with expert GEMM,
  full-iteration evaluation on a hybrid scale-up/scale-out configuration.
- Equal-cost comparisons vs switch and vs reconfigurable fabrics.
- Local-fabric contention inside aggregated endpoints.
- Skewed/real gating traces beyond the DeepSeek-V3 expert-traffic matrix;
  capacity-factor interaction.
- Topology synthesis for relay diversity: our results imply the objective;
  left to future work.
- Hybrid escape path for pathological traffic.

## 6. Related Work (~0.35 pages)

Four buckets compressed into two dense paragraphs (1+2+3 as "given-demand
approaches"; 4 on its own — the DeepEP/SwiftEP differentiation must keep its
own topic sentence, it's the closest work). Differentiators stay in topic
position:

1. **Topology for collectives** (TopoOpt, Efficient Direct-Connect
   Topologies, Jellyfish/expander DCs) — choose the graph; demand is given.
2. **Reconfigurable fabrics** (MixNet, Photonic Rails/Opus) — move capacity
   at region/phase granularity; we run inside their output.
3. **All-to-all scheduling** (bandwidth-optimal schedules, FAST, TACCL) —
   schedule a fixed Alltoallv matrix; we change the matrix.
4. **Semantic EP systems** (DeepEP, SwiftEP, rail-only forwarding) — exploit
   payload identity at one fixed hierarchy level or within one NVLink domain;
   we generalize to sparse multi-hop graphs and make placement the
   optimization object.

## Figure plan (3 figures + 1 table)

1. **Teaser (fig 1):** same 8-node graph, same token, three panels — unicast
   Alltoallv (duplicate first-hop bytes highlighted), DeepEP-inspired
   hierarchy-only forwarding, our tree (free-ride relay highlighted). Byte
   counts under each.
2. **Opportunity and boundary (fig 2):** tax-erasure ladder bar chart with a
   small byte-tax-vs-K inset (E1 + E2).
3. **Design space (fig 3, one numbered figure, three panels):** (a)
   analytical D²/N contours with the measured degree-8 (16→64) and degree-64
   (128→2,048) trajectories overlaid, K=8/10 marked; (b) maximum-link load
   at representative points; (c) fault/active-subset degradation CDF
   (E3 + E4 + E5).
4. **Table:** the four EP collectives and their shared multicast/reduce
   structure.

## Page budget (6 pp total)

| Section | Pages |
|---|---|
| Abstract + 1 Intro | 1.25 |
| 2 Alltoallv Hides MoE Semantics (domain + observation) | 0.65 |
| 3 Token-Aware Routing | 1.35 |
| 4 Evidence and Boundaries | 1.75 |
| 5 Research Agenda | 0.65 |
| 6 Related work | 0.35 |

## Pre-deadline work order

1. Evaluate the single combined relay policy — staged look-ahead tree
   construction with weight-guided relay selection — on the degree-8 points
   (16, 32, 64 nodes) and the degree-64 aggregation points (128–2,048
   endpoints), so every reported number comes from the policy the paper
   describes. Update §3.3's balance wording ("recover much of that
   opportunity") with the measured result.
2. E5 faults and active subsets — the load-bearing new evidence.
3. Fig 3a: draw the analytical D²/N contours and overlay the two measured
   trajectories; add max-link measurements to the degree-64 trajectory;
   optionally one intermediate degree (16 or 32) as a validation point for
   the D²/N model.
4. Define and run the DeepEP-inspired hierarchy-only baseline in E4.
5. GPU percentile measurements only if the environment is ready and results
   can be trusted; otherwise GPU feasibility moves to §5.
6. No full-iteration work for this submission.

## Claim–evidence map

| Claim | Evidence | Status |
|---|---|---|
| Token trees + LP placement erase the expander tax at 16 nodes | 16-node degree-8 K=8 dispatch simulations: −0.6% (uniform) / −1.2% (DeepSeek-V3 trace) vs switch | supported |
| Free-ride trees alone close most of the gap | same simulations: +70% → +18% (uniform), +59% → +10% (trace) | supported |
| Fixed degree 8 stops scaling at 64 nodes | 64-node simulations: ~31% dispatch tax remains after staged look-ahead routing | supported |
| Routing effectiveness tracks relay richness D²/N across two scaling trajectories | degree-8 results at 16–64 nodes; degree-64 byte tax at 128–2,048 endpoints | partial — max-link on the degree-64 trajectory pending; optional intermediate-degree validation point |
| One combined relay policy delivers both byte and load results | weights and look-ahead evaluated together only for one-hop choices at 32 nodes so far | to run — work-order item 1 |
| Aggregation moves the knee (5–9% tax at 2,048 GPUs) | eight-GPU-server endpoints at degree 64, external bytes only | supported; caveat stated in text: server-local fabric unmodeled |
| Diameter 2 is not a sufficient objective | degree-64 diameter-2 graphs at 2,048 endpoints still degrade where common-relay diversity is thin | supported |
| All four EP collectives admit the same saving | analytical argument: backward mirrors forward; router gradient rides as O(K_eff) scalars per token | analytical only; labeled as such in text |
| Robust to asymmetry by construction and by faults | — | **needs E5 experiment** |
| Beats/complements DeepEP-inspired hierarchy-only forwarding | — | **needs E4 baseline** |
| Relay/planning cost is affordable on GPUs | three-GPU NVSHMEM prototype through the metadata-gather stage, average latency only | partial — percentile collection pending; device-planned forwarding unimplemented, stated in text |
