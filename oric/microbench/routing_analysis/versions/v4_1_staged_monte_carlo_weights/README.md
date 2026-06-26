# V4.1 Staged Piggyback With Monte Carlo Per-Link Weights

## Issue

V4.0 staged piggybacking reduced residual bandwidth tax, but the staged route choices could still create imbalanced physical links.

## Solution

Train one per-link weight `w[D,C]` for the candidate subsets produced by staged piggybacking. The optimizer samples full token destination sets, runs the staged routing order, accumulates candidate subsets, and optimizes per-link weights from those Monte Carlo samples.

The optimized probabilities are serialized as:

```text
p(D | S, C) = w[D,C] / sum_{R in S} w[R,C]
```

In the validated trace generator, `subset_lp_rr` uses those probabilities as load-balancing targets rather than pure random sampling: deterministic fallback/one-candidate handling and weighted least-loaded selection are used at runtime.

Mathematically, for each directed second-hop edge `e=(D,C)`, the expected optimized load is:

```text
L_e(w) = B_e + sum_{(A,C,S,q): D in S} q * w[D,C] / sum_{R in S} w[R,C]
```

`B_e` is fixed residual/background load and `q` is the probability mass of staged cases that expose candidate subset `S`. The target is:

```text
min_w max_e L_e(w),  w_e > 0
```

The implementation uses `w_e = exp(theta_e)` and minimizes the smooth max:

```text
tau * log sum_e exp(L_e(exp(theta)) / tau)
```

with L-BFGS-B. Monte Carlo only estimates the exact `q` and `B_e`; the objective is the same as the exact enumeration formulation.

## Files

- `solve_link_weight_policy_staged_mc_v4_1.py`: staged Monte Carlo optimizer.
- `solve_link_weight_policy_v4_1.py`: shared per-link objective and gradient.
- `solve_link_weight_policy_mc_generic_v4_1.py`: generic route/adacency and MC helper code.
- `routing_common_v4_1.py`: sampling helpers.

## Validation

Validation used token-level trace matrices and ASTRA dispatch-only.
The optimizer objective models the staged second-hop/link-placement load. Full trace evaluation also includes residual first-hop bytes, so the trace table is the authoritative end-to-end traffic metric.
Stage-aware chained relay dependencies are now modeled in the trace emission. Split staged forward-flow tags are used so ASTRA can match the dependency-split send/recv groups.

32-node generated expander, `K=8`, 128 experts:

| method | expander GB | residual tax | edge spread | ASTRA dispatch |
|---|---:|---:|---:|---:|
| old one-shot RR | 22.77 | 6.03 GB | 1.272 | 9.06 ms |
| staged RR | 18.63 | 1.89 GB | 1.153 | 6.72 ms |
| staged + MC weights, 500 samples/source | 18.64 | 1.89 GB | 1.086 | 6.32 ms |

16-node generated expander, staged `K=8`, 64 experts:

| MC samples/source | residual GB | edge spread | max link MB |
|---:|---:|---:|---:|
| round-robin baseline | 0.0169 | 1.111 | 64.67 |
| 25 | 0.0168 | 1.297 | 75.49 |
| 50 | 0.0168 | 1.162 | 67.67 |
| 100 | 0.0168 | 1.097 | 63.84 |
| 200 | 0.0168 | 1.073 | 62.48 |
| 500 | 0.0168 | 1.057 | 61.54 |
| 1000 | 0.0168 | 1.052 | 61.21 |

## Outcome

Staged routing removed most of the bandwidth tax, and staged MC weights improved link balance on top. On 32-node `K=8`, trace edge spread improved from `1.153` to `1.086` after MC weighting, and ASTRA dispatch improved from `6.72 ms` to `6.32 ms`.

## Caveats

- Script-reported MC holdout ratios are optimizer metrics and are not the same as trace edge spread.
- Serialized staged artifacts set candidate probabilities to zero in this snapshot; the active trace loader consumes `link_weights`, so trace validation is unaffected.
- Run the versioned files as scripts from the repo root. They use sibling imports and are not packaged for module imports.
- `meta.json` records the policy mode but not the exact `--lp-weights-file` path, so keep the run command alongside result notes when comparing artifacts.
