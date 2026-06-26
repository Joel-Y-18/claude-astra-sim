# V1.1 Exact Subset LP With Residual Background

## Purpose

V1.1 is the exact subset-aware LP after separating the no-free-relay residual case from the optimized free-relay case.

The issue that led to V1.1: in V1.0, the LP could assign weights for the full common-relay subset even when no relay was free. At runtime we decided that this residual branch should be balanced by round-robin/least-loaded, because every relay in that branch pays both the residual first hop and the second hop. If the LP also optimizes that branch, it can counteract the runtime residual balancing and make evaluation misleading.

V1.1 fixes this by treating residual traffic as a fixed background load and optimizing only the free-relay subset choices.

## Files

- `solve_subset_aware_lp_v1_1.py`: builds the residual-background exact subset LP and writes a subset probability table.
- `verify_subset_aware_lp_v1_1.py`: deterministic token-level verifier for second-hop link spread.
- `routing_common_v1_1.py`: shared 16-node topology, candidate distribution, and sampling helpers.

## Mathematical Formulation

Let:

- `A` be a source GPU.
- `C` be a non-direct destination GPU for source `A`.
- `F(A,C) = N(A) ∩ N(C)` be the common relay set.
- `S` be the runtime free-relay candidate subset, where `S ⊆ F(A,C)` and `S` is non-empty.
- `p(A,C,S)` be the probability that destination `C` is selected and the free-relay subset is exactly `S`.
- `q_bg(D,C)` be the fixed residual-background load on physical directed link `D -> C`, caused by no-free-relay cases balanced uniformly/round-robin over `F(A,C)`.

Decision variable:

```text
x[A,C,S,D] >= 0
```

for every `D ∈ S`.

Per-subset probability constraint:

```text
sum_{D in S} x[A,C,S,D] = 1
```

Expected optimized load on directed physical link `D -> C`:

```text
L_opt[D,C] =
  sum over A
  sum over S containing D
    p(A,C,S) * x[A,C,S,D]
```

Total expected link load:

```text
L[D,C] = q_bg(D,C) + L_opt[D,C]
```

Objective:

```text
minimize z
subject to L[D,C] <= z for every directed physical link D -> C
```

This is a linear program because the candidate probabilities and residual-background loads are constants.

## Runtime Policy

For each token and non-direct destination:

1. If at least one common relay is already a direct destination of the same token, use the LP table for that exact free subset.
2. If no common relay is free, ignore the LP table and use runtime balancing over the full common-relay set.

In the current generator this corresponds to `--mid-policy subset_lp_rr` for strict round-robin fallback or `subset_lp` for least-loaded fallback.

## Regenerate

From repo root:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/routing_analysis/versions/v1_1_subset_lp_residual_bg/solve_subset_aware_lp_v1_1.py \
  --sampling-mode expert_deduplicated \
  --experts-per-gpu 4 \
  --residual-background
```

Expected output:

```text
subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json
```

## Validate

Verifier:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/routing_analysis/versions/v1_1_subset_lp_residual_bg/verify_subset_aware_lp_v1_1.py \
  --weights oric/microbench/routing_analysis/versions/v1_1_subset_lp_residual_bg/subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json \
  --tokens-per-source 5120
```

Earlier validation on the 16-node seed315 expander gave:

| method | verifier max/avg |
|---|---:|
| full exact subset LP, no residual-background split | about 1.167 full edge max/avg in trace evaluation |
| V1.1 residual-background subset LP | about 1.13 second-hop verifier max/avg |

ASTRA dispatch-only validation on the 16-node seed315 graph showed the V1.1 path around `5.5 ms`, close to the best exact subset result and better than uniform routing.

## Notes

V1.1 is still not scalable to larger expanders because the number of `(A,C,S,D)` variables grows with the runtime subset space. It is the strongest exact baseline before the later memory-scaled per-link-weight versions.
