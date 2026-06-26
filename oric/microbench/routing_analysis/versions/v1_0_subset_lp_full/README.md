# V1.0 Exact Full Subset LP

## Purpose

V1.0 is the first exact subset-aware LP. It optimizes an independent relay probability for every runtime candidate subset, including the no-free-relay residual case where the candidate subset is the full common-neighbor set.

This was the first strong routing baseline and showed that global min-max optimization can flatten second-hop relay traffic much better than local routing heuristics.

## Files

- `solve_subset_aware_lp_v1_0.py`: builds the full exact subset LP.
- `verify_subset_aware_lp_v1_0.py`: deterministic token-level second-hop verifier.
- `routing_common_v1_0.py`: shared 16-node topology and candidate distribution helpers.
- `subset_aware_lp_weights_expert_deduplicated_topk8.json`: canonical V1.0 simulator-style weight artifact.

## Mathematical Formulation

Let:

- `A` be a source GPU.
- `C` be a non-direct destination GPU.
- `F(A,C) = N(A) ∩ N(C)` be common relays.
- `S` be the runtime candidate subset. If a free relay exists, `S` is that non-empty free subset. If no free relay exists, `S = F(A,C)`.
- `p(A,C,S)` be the probability of candidate subset `S`.

Decision variable:

```text
x[A,C,S,D] >= 0   for D in S
```

Subset constraint:

```text
sum_{D in S} x[A,C,S,D] = 1
```

Expected directed physical link load:

```text
L[D,C] =
  sum over A
  sum over S containing D
    p(A,C,S) * x[A,C,S,D]
```

Objective:

```text
minimize z
subject to L[D,C] <= z for every directed physical link D -> C
```

## Regenerate

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/routing_analysis/versions/v1_0_subset_lp_full/solve_subset_aware_lp_v1_0.py \
  --sampling-mode expert_deduplicated \
  --experts-per-gpu 4
```

Expected output:

```text
subset_aware_lp_weights_expert_deduplicated_topk8.json
```

## Validate

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/routing_analysis/versions/v1_0_subset_lp_full/verify_subset_aware_lp_v1_0.py \
  --weights oric/microbench/routing_analysis/versions/v1_0_subset_lp_full/subset_aware_lp_weights_expert_deduplicated_topk8.json \
  --tokens-per-source 5120
```

Known results from this stage:

| method | second-hop verifier result |
|---|---:|
| local least-used baseline | max `780`, spread `601` |
| structural link weights | max `578`, spread `229` |
| V1.0 exact subset LP | max `517`, spread `89` for the original 1000-token verifier |

## Limitation

V1.0 optimizes the no-free-relay residual case directly. Later runtime behavior balanced that branch with round-robin/least-loaded, because every relay in that branch pays the same kind of residual first-hop cost. This mismatch led to V1.1: treat residual traffic as fixed background and optimize only free-relay subsets.

V1.0 also does not scale to larger expanders because the variable count grows with `(source, destination, candidate subset, relay)`.
