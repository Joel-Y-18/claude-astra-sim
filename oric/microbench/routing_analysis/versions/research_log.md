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
