# Generalized Expander Routing Research Log

This log tracks the 64-node and larger work. Earlier 16-node and 32-node work
remains in [`../../routing_analysis/versions/research_log.md`](../../routing_analysis/versions/research_log.md).

## V5.0: Complete-Path Interleaved Round-Robin

Directory: [`v5_0_complete_path_round_robin/`](v5_0_complete_path_round_robin/)

Idea: generalize staged token routing to graphs with paths up to three hops.
Route direct destinations first, then one-hop continuations, then two-hop
continuations, and finally source fallback. Full shortest paths are
round-robined with first-hop interleaving.

Outcome: established the reproducible generalized baseline and exact physical
hop accounting.

## V5.1: One-Hop Relay Weights

Directory: [`v5_1_one_hop_relay_weights/`](v5_1_one_hop_relay_weights/)

Idea: preserve round-robin for every multi-hop route and train weights only
when several reached relays can deliver a destination in one hop.

Outcome: small spread improvement but little overall value. On the optimized
64-node degree-8 graph, only about 5% of one-hop relay deliveries at top-k 8
had multiple relay choices.

Decision: weights must always be trained for the exact topology, policy, and
workload. No weights are used for two-hop routing.

## V5.2: Runtime Newly-Enabled-One-Hop Look-Ahead

Directory: [`v5_2_runtime_lookahead/`](v5_2_runtime_lookahead/)

Idea: when a two-hop action is necessary, choose the intermediate and
destination that make the largest number of remaining token destinations newly
reachable in one hop. Use precomputed adjacency masks; do not run a graph
search at runtime.

Outcome: current best generalized policy. At 64 nodes and top-k 8 it removes
about 24% of the excess bytes above the switch baseline, though execution time
improves less because the maximum-loaded physical link remains the bottleneck.

## V5.3: Generalized Fused Tree Combine

Directory: [`v5_3_generalized_tree_combine/`](v5_3_generalized_tree_combine/)

Idea: extend the generalized staged router from dispatch-only evaluation to a
full forward mixture-of-experts phase. After dispatch and sized expert compute,
reverse every token dissemination-tree edge and fuse child outputs from deepest
stage to source.

Outcome: all top-k 8 and top-k 10 switch and expander runs completed with 64
rank wall times and no errors. Dispatch-only conclusions do not fully predict
the full phase: at top-k 8, complete-path round-robin is fastest because the
other policies create a less favorable reverse-tree critical path. At top-k
10, newly-enabled-one-hop look-ahead is fastest and reduces full-phase time by
4.08% relative to round-robin.

Caveat: combine uses bulk tree fusion. An upstream aggregate waits for all
next-depth child aggregates; streaming packet-level reduction is not modeled.

## V5.4: Source-Local Balanced Lookahead

Directory:
[`v5_4_source_local_balanced_lookahead/`](v5_4_source_local_balanced_lookahead/)

Idea: retain token-local distance-reduction lookahead, then choose among
equivalent relay/path options using physical-edge counters owned only by the
token's source GPU. No source reads centralized or peer live load.

Outcome: current best 64-node dispatch policy. Across top-k 8, 10, 12, 16,
and 20, exact uniform ASTRA runs improve over regenerated aggressive
round-robin baselines by 11.2-21.4%. At top-k 20, slowdown versus switch drops
from 34.05% to 5.31%.

Paper requirement: completed numbers are uniform traffic at one seed. The
canonical paper harness under `../../paper_evaluation/` uses file traffic,
three seeds, and both fast analytical and exact ASTRA backends. That matrix
must be run before finalizing paper claims.

## V5.5: Weighted Source-Local Balanced Lookahead

Directory:
[`v5_5_weighted_source_local_balanced_lookahead/`](v5_5_weighted_source_local_balanced_lookahead/)

Idea: retain V5.4's distance-reduction lookahead and source-private dynamic
edge counters, but multiply projected local load by an offline-trained static
cost for each directed edge. Lookahead benefit remains primary; costs affect
only otherwise equivalent destinations, relays, and paths.

Outcome: current best completed 64-node dispatch policy. The exact V5.4 matrix
was repeated at top-k 8/10/12/16/20. Directed-link spread improves from
1.124/1.103/1.089/1.056/1.040 to
1.033/1.020/1.009/1.003/1.002. ASTRA dispatch improves by
8.12%/7.54%/7.36%/5.05%/3.63% relative to V5.4. At top-k 20 the weighted tree
is 1.49% slower than switch, versus 5.31% for V5.4.

Runtime remains decentralized: sources share no live load. The learned costs
are static. The original discovery artifacts were
topology/workload/top-k-specific, and same-seed training/evaluation was their
main limitation.

The later paper workflow removes that training/evaluation leak by training on
uniform seed `0x0badf00d` and evaluating held-out synthetic or recorded
traffic. See
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](../../paper_evaluation/CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
The final production rule is one table per `(topology, top-k)` with MC1 x
1,000 unique source tokens/GPU, learning rate 0.05, iterations 0--3, and at
most one conditional continuation. The k=8 convergence evidence is in
[`v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md`](v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md).

## V6.0: Degree-64 Eight-GPU Endpoint Scaling

Directory: [`v6_0_hgx_supernode_scaling/`](v6_0_hgx_supernode_scaling/)

Idea: aggregate eight GPUs into one routing-visible endpoint and pool eight
external links per GPU into effective degree 64. Deduplicate multiple selected
experts on the same destination server before external transmission.

Outcome: endpoint aggregation moves the scaling knee. Look-ahead remains close
to switch byte volume at small scales but fixed degree 64 degrades as endpoint
count grows.

Caveat: this is external-byte modeling. Local relay-fabric traffic and
contention are not yet simulated.

## V6.1: Degree-64 Diameter-Two Topologies

Directory: [`v6_1_degree64_diameter2_topologies/`](v6_1_degree64_diameter2_topologies/)

Idea: follow the 32-node topology workflow. Begin from or repair to a
diameter-two graph, apply degree-preserving swaps, reject every swap that
violates diameter two, and retain the best sampled spectral gap.

Outcome: generated three connected, degree-64, diameter-two graphs at each of
128, 256, 512, 1,024, and 2,048 routing endpoints.

Important negative result: diameter two is not sufficient. At 2,048 endpoints,
the finite-field topology removes all three-hop pairs but has fewer useful
common-relay choices for nonadjacent pairs, so staged look-ahead byte tax is
worse than on the random diameter-three graph.

Evaluation details: [`../RELAY_CHOICE_DISTRIBUTIONS.md`](../RELAY_CHOICE_DISTRIBUTIONS.md).

## File-Distribution Optimized-Expander Matrix

Directory: [`../file_distribution_expander_matrix/`](../file_distribution_expander_matrix/)

Idea: reevaluate the optimized 16- and 32-node degree-8 diameter-two
expanders using only the DeepSeek-V3 file distribution and a consistent
1,000 KiB expert-parallel packet size. Compare independent two-hop routing,
staged relay reuse with round-robin, and staged relay reuse with exact-case
trained weights at top-k 8, 10, and 12.

Validation: 24 dispatch-only ASTRA-sim runs completed. Six distinct weight
artifacts were trained for the exact GPU count, topology, top-k, traffic file,
token count, and seed. Training accounts for direct, source-to-relay residual,
and relay-to-destination static load.

Outcome: trained weights reach switch parity on 16 GPUs. On 32 GPUs, their
slowdown decreases from 11.40% at top-k 8 to 7.09% at top-k 12. Full tables
and bandwidth tax are recorded in the directory README.

## Paper Direction

Working note: [`../paper/README.md`](../paper/README.md).

Central thesis: aggregate mixture-of-experts traffic is dynamic, but each
token's destinations are known when dispatch starts. A static direct-connect
graph can exploit this information through bounded-hop token multicast without
physical topology reconfiguration.

Supported scaling levers:

- larger top-k increases relay opportunities;
- higher degree changes hop count and byte tax;
- endpoint aggregation raises effective degree and lowers endpoint count;
- scale-up-class I/O may supply a larger port budget;
- higher bandwidth reduces execution time but not byte tax;
- a switched or reconfigurable fallback can handle exceptions.

## Backward Collectives Piggyback Symmetrically

All four per-layer EP all-to-alls can use the same piggyback saving, so the
backward pass carries no extra or doubled byte tax relative to forward:

- FWD dispatch (#1) and BWD grad_combine (#3) — free-ride relays (scatter).
- FWD combine (#2) and BWD grad_dispatch (#4) — in-network reduce (fan-in fuse).

#4 was previously documented as un-fusible because "the gating root needs each
expert output `o_i` to compute the router gradient." That is incorrect: the
router gradient `dL/dr_i = ⟨dOut, o_i⟩` is one scalar per `(token, expert)`,
computable at the expert (it holds `o_i` and receives `dy_i = g_i·dOut` in #3,
so `dL/dr_i = ⟨dy_i, o_i⟩/g_i`) and gathered alongside the fused `dx_i`. The
`dx_i` carry the gate weight already (folded in at #3), so relays sum them
exactly like #2. Scalar overhead ≈ `1/hidden`.

This is established analytically. The microbench is forward-only and the MLSynth
trace does not yet fuse #4 — implementing #4 fusion and confirming fwd/bwd byte
symmetry in simulation is open work. The wrong rationale was corrected in the
`moe-ep-optimizations` and `run-workload` skills and the DSv3 handoff.

## Current Open Questions

- What topology objective best captures useful token relay diversity in
  addition to diameter and spectral gap?
- What are the phase boundaries over endpoint count, degree, and top-k?
- How much local-fabric bandwidth does server-level relaying consume?
- Can the forwarding path remain transport-light once credits, replay,
  ordering, failures, and congestion are included?
- What equal-cost baseline should be used against a Fat-tree or regional
  reconfigurable fabric?
