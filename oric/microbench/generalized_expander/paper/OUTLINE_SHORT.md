# Route the Token, Not the Matrix: Rethinking MoE All-to-All on Direct-Connect Fabrics

Short-form outline; the full section-by-section plan is in [OUTLINE.md](OUTLINE.md).

**I.** Alltoallv is the wrong network-facing abstraction for top-k MoE:
exposing token semantics changes both how traffic should be routed and what
properties an effective direct-connect topology should provide.

**II.** Alltoallv hides MoE semantics.
   - a. Networks are specializing by traffic class (Boardfly, Photonic Rails)
   - b. All-to-all is where low-cost fabrics sacrifice the most
     - i. Multi-hop byte tax lands exactly on this traffic
   - c. What the interface erases
     - i. Each token's top-k destination set is known at dispatch time
     - ii. Identical payload to every destination; combine is the reverse
       reduction
     - iii. All four per-layer EP collectives share this structure
   - d. Two deployment models, no third network
     - i. Reconfigurable fabric grants an EP topology; we route inside it
     - ii. Sparse HBD beside scale-out; TP stays inside the server endpoint

**III.** Token-aware routing: one relay policy, three objectives.
   - a. Token dissemination trees (bandwidth tax)
     - i. Direct destinations, free-ride relays, deduplicated residuals
     - ii. Reversed tree for combine, with the reduction join
   - b. Load-aware placement (balance)
     - i. Exact subset LP as small-scale oracle
     - ii. Staged look-ahead + trained per-link weights as the scalable policy
   - c. Objectives: transmission count, bottleneck-link load, dependency depth
   - d. Boundaries: relay richness D²/N (Moore bound); irregular graphs are
     just a different adjacency input

**IV.** Evidence and boundaries.
   - a. 16-node dispatch: 60–70% unicast penalty erased, matching a switch
   - b. Byte tax vs K: trees drive extra bytes toward zero as fanout grows
   - c. Scaling: fixed degree fails at 64 nodes; degree-64 endpoint
     aggregation moves — but does not eliminate — the knee
   - d. DeepEP-inspired hierarchy-only forwarding as the isolating baseline
   - e. Faults and active subsets: frozen vs recomputed vs retrained routing
   - f. GPU feasibility: staged relay-overhead measurements (conditional)

**V.** Research agenda: transport (credits, deadlock, reduction joins),
weight adaptation speed, end-to-end integration, local-fabric contention,
real gating traces, topology synthesis for relay diversity.

**VI.** Conclusion: semantic collective interfaces are the missing co-design
layer between specialized AI fabrics and communication runtimes.
