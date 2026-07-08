# Routing Optimization Research Log

This log tracks the optimization versions and where to find the scripts, docs, and validation notes.

## V1.0: Exact Full Subset LP

Directory: `v1_0_subset_lp_full/`

Idea: optimize an independent probability for every `(source, destination, candidate subset, relay)` case.

Why it mattered: proved that global min-max relay routing can strongly reduce second-hop imbalance compared with local heuristics.

Limitation: also optimized the no-free-relay residual branch, while runtime later balanced that branch separately. Also does not scale to larger expanders.

Validation: deterministic verifier.

## V1.1: Exact Subset LP With Residual Background

Directory: `v1_1_subset_lp_residual_bg/`

Idea: keep exact subset optimization for free-relay cases, but treat no-free-relay residual traffic as fixed background load from round-robin/least-loaded runtime balancing.

Why it mattered: aligned the LP objective with the runtime policy.

Validation: deterministic verifier and ASTRA dispatch-only spot checks.

## V1.2: Subset Compression Attempts

Directory: `v1_2_subset_compression/`

Idea: reduce the exact subset table by pruning or tying rows.

Outcome: performance degraded quickly, so this did not become the scaling path.

Validation: verifier sweeps over table sizes.

## V2.0: Per-Link Weights

Directory: `v2_0_per_link_weights/`

Idea: replace per-subset independent variables with one weight per directed physical link `D -> C`.

Runtime:

```text
p(D | S, C) = w[D,C] / sum_{R in S} w[R,C]
```

Outcome: much smaller trainable state, but exact training can still be expensive if the candidate-case space is enumerated.

Validation: verifier/token trace metrics and ASTRA dispatch-only runs.

Caveat: optimizer-side expected-load numbers are in conditional units; use verifier/trace tables for end-to-end spread comparisons.

## V2.1: Monte Carlo Per-Link Training

Directory: `v2_1_per_link_monte_carlo/`

Idea: train the per-link weights from sampled candidate cases instead of enumerating all cases.

Outcome: worked well on 16-node graphs, but on the first 32-node graph the improvement was small because most tokens had zero or one available free relay.

Validation: MC holdout, token trace spread, ASTRA dispatch-only runs.

Caveat: MC holdout is an optimizer metric. The generic V2.1 script does not serialize a reusable 32-node policy artifact.

## V3.0: Diameter-2 Expander Generation

Directory: `v3_0_expander_generation/`

Idea: generate regular degree-8 diameter-2 expanders by starting from a known circulant and applying degree-preserving swaps while keeping diameter <= 2.

Outcome: produced valid 32-node and strong 16-node expanders.

Validation: graph degree/diameter checks, route validity checks, routing performance on generated 16-node graph.

Caveat: the generated graph is the best found along one reproducible randomized trajectory, not a global optimum certificate.

## V4.0: Staged Piggyback Routing

Directory: `v4_0_staged_piggyback/`

Idea: for each token, process destinations serially. Direct destinations are reached first; every handled indirect destination becomes newly reached and can relay later destinations in the same token.

Outcome: greatly reduced residual bandwidth tax on the 32-node expander.

Validation: token trace bytes/spread and ASTRA dispatch-only.

Update: stage-aware chained relay dependencies and split forward-flow tags were added to trace emission. The 16-node and 32-node staged ASTRA reruns completed cleanly.

Current 32-node ASTRA result: switch `5.98 ms`, one-shot RR `9.06 ms`, staged endpoint RR `6.72 ms`.

## V4.1: Staged Piggyback With MC Per-Link Weights

Directory: `v4_1_staged_monte_carlo_weights/`

Idea: train per-link weights for the staged candidate sets.

Outcome: after staged routing removes most bandwidth tax, MC weights further reduce edge spread and wall time.

Validation: token trace spread and ASTRA dispatch-only.

Caveat: the optimizer balances staged second-hop/link-placement load; full trace validation includes residual first-hop bytes.

Current 32-node ASTRA result: staged endpoint RR `6.72 ms`, staged endpoint weighted `6.32 ms`.

## V4.2: Staged Piggyback With Residual Middle Reached

Directory: `v4_2_staged_mid_reached_weights/`

Idea: when residual fallback routes `A -> D -> C`, mark both the middle relay `D` and endpoint `C` as reached for later destinations in the same token.

Outcome: slightly reduces residual bandwidth beyond V4.0/V4.1, especially on the 32-node graph, and gives a small additional gain when combined with MC-trained per-link weights.

Validation: relay-availability distributions, token trace bytes/spread, and ASTRA dispatch-only.

Caveat: staged-mid MC training uses the same reached-set rule, but only approximates the exact runtime fallback-selection dynamics.

Current 32-node ASTRA result: staged-mid RR `6.68 ms`, staged-mid weighted `6.25 ms`.

## V4.3: File-Distribution ASTRA Evaluation

Directory: `v4_3_file_distribution_astra/`

Idea: replace the mixed historical packet-size and traffic-distribution
comparison with one consistent dispatch-only matrix for the optimized 16- and
32-node graphs. Use the DeepSeek-V3 file distribution, 1,000 KiB packets, and
top-k 8, 10, and 12.

Outcome: exact-case trained weights reach switch parity at 16 GPUs. At 32
GPUs, the trained-weight slowdown is 11.40%, 8.99%, and 7.09% for top-k 8, 10,
and 12 respectively.

Validation: 24 ASTRA-sim runs completed, and all expected rank wall times were
present. Six separate weight artifacts were trained. Static direct,
source-to-relay residual, and relay-to-destination load are included in each
training objective.

Caveat: the dispatch-only table excludes expert computation and combine. The
matching complete forward evaluation includes both, but enforces non-pipelined
phase ordering: all local dispatch receives, then one sized expert-compute
block, then token-tree combine.

Complete-forward outcome: trained weights are within 0.25% of the switch at
16 GPUs. At 32 GPUs, slowdown is 8.34%, 6.56%, and 5.12% for top-k 8, 10, and
12. All 24 complete-forward ASTRA-sim runs finished with every expected rank
wall time.

Correction: this version used the explicitly extrapolated 256-expert traffic
file. It remains useful as an extrapolated scenario, but V4.4 replaces it as
the measured 32-GPU result.

## V4.4: 64-Expert File-Distribution Evaluation

Directory: `v4_4_64_expert_file_distribution/`

Idea: rerun the 32-GPU optimized expander with the measured 64-expert traffic
matrix, which assigns two experts to every GPU. Train a separate exact-case
weight artifact for top-k 8, 10, and 12.

Dispatch outcome: trained-weight slowdown versus the shared switch is 15.13%,
6.59%, and 5.78% for top-k 8, 10, and 12. The corresponding bandwidth tax is
9.47%, 4.69%, and 2.23%.

Complete-forward outcome: with dispatch, sized expert computation, and
combine, trained-weight slowdown is 10.60%, 4.60%, and 3.88%.

Validation: all 24 ASTRA-sim cases completed with 32 rank wall times. The
traffic metadata was checked as 32 ranks, 64 experts, and two experts per
rank. The full phase retains non-pipelined phase ordering.

## V4.5: Expert Count And Traffic Distribution

Directory: `v4_5_expert_count_distribution/`

Idea: evaluate uniform 64-expert traffic and both uniform and file-based
128-expert traffic on the optimized 32-GPU expander. Train every weighted
case independently.

Provenance: the available 128-expert file is explicitly extrapolated from
64x64 traffic. Its 128 source rows are aggregated in consecutive groups of
four to form the 32 GPU source profiles; all 128 expert columns are retained.

Outcome: trained-weight dispatch slowdown is 7.42% or less at top-k 12 and
10.79% or less at top-k 8 across these three workloads. Complete-forward
slowdown ranges from 2.87% to 9.88%.

Validation: 72 ASTRA-sim cases completed across the three workloads and two
phases, with every expected rank wall time present. Exact workload-specific
weights and machine-readable results are retained with the study.

## V4.6: Canonical File-Distribution Results

Directory: `v4_6_canonical_file_distribution/`

Decision: the final presentation uses a 16-GPU expander with 64 experts and a
32-GPU expander with 128 experts. Both have four experts per GPU and use file
traffic. Uniform and other expert-count combinations remain documented as
supporting results in V4.4 and V4.5.

Outcome: trained weights put the 16-GPU expander within 1.34% of the switch
for dispatch and within 0.47% for the complete forward phase. At 32 GPUs,
trained-weight slowdown is 9.96%, 5.79%, and 4.13% for dispatch, and 7.14%,
4.32%, and 2.87% for the complete forward phase.

Provenance: the 16-GPU traffic comes from measured 64x64 data grouped into 16
source profiles. The 32-GPU traffic comes from a 128x128 source explicitly
labeled as extrapolated from 64x64, grouped into 32 source profiles.

Validation: all 48 canonical ASTRA-sim cases completed with every expected
rank wall time. Six exact workload-specific weight artifacts were trained.
