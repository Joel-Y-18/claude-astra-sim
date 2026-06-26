# V2.1 Monte Carlo Per-Link Training

## Issue

V2.0 reduces trainable memory, but exact optimization can still enumerate too many runtime candidate cases on larger expanders.

## Solution

Sample candidate cases with Monte Carlo and optimize the same per-link weights from those samples.

## Files

- `solve_link_weight_policy_mc_v2_1.py`: Monte Carlo per-link optimizer for the original 16-node helper topology.
- `solve_link_weight_policy_mc_generic_v2_1.py`: generic Monte Carlo optimizer from routes JSON; this version prints holdout stats but does not serialize a reusable policy artifact.
- `solve_link_weight_policy_v2_1.py`: shared per-link objective and gradient code.
- `routing_common_v2_1.py`: sampling helpers.

## Validation

Validation used MC holdout, deterministic/token-level trace evaluation, and ASTRA spot checks.
MC holdout ratios are optimizer-side load-balance metrics and should not be read as the same metric as trace edge spread.

16-node seed315-b reference, increasing samples per non-direct pair:

| samples / pair | verifier max/avg |
|---:|---:|
| 100 | 1.182 |
| 250 | 1.162 |
| 500 | 1.146 |
| 2000 | 1.137 |

The exact baseline was around `1.13`, so Monte Carlo approached the exact result.

32-node generated diameter-2 graph, non-staged:

| method | spread max/avg |
|---|---:|
| round-robin | 1.272 |
| MC/per-link weights | about 1.265 |
| exact per-link weights | 1.256 |

## Outcome

Monte Carlo training worked as a scalable optimizer. However, on 32-node non-staged routing, the routing choices were limited because many tokens had zero or one available free relay. This motivated looking at routing freedom itself, leading to V4 staged piggybacking.

## Caveats

- The generic 32-node script assumes a regular diameter-2 route table and uniform expert-deduplicated destination sampling.
- The generic script is useful for optimizer-scale experiments, but V2.1 does not by itself produce a reusable 32-node weight JSON for the trace generator.
- Run the versioned files as scripts from the repo root. They use sibling imports and are not packaged for module imports.
