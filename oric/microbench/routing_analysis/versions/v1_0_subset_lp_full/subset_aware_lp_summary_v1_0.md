# Subset-Aware EP Routing Weights Summary

We studied routing one source GPU's MoE tokens over the 16-node degree-8 expander. The original local least-used-link rule balanced each source independently, but global physical links still straggled because several sources shared the same second-hop links.

The first structural link-weight approach improved the worst link from `780` to `578` tokens, but a single global weight per physical link cannot fully model the runtime candidate set. The exact global `W[r,d]` group-normalization formulation is infeasible.

The best formulation found here is subset-aware:

```text
x[source, destination, candidate_subset, relay]
```

For every runtime candidate subset, the relay probabilities sum to `1`. The LP minimizes the maximum expected physical-link load and reaches the theoretical normalized optimum `0.875`, equivalent to about `466.67` tokens/link for `1000` tokens/source and `topk=8`.

Runtime simulation with the subset-aware table produced:

```text
plain local least-used:      max 780, spread 601
structural link weights:     max 578, spread 229
subset-aware LP weights:     max 517, spread 89
```

The full weight table is in `subset_aware_lp_weights_topk8.json`. Regenerate it with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py
```

Regenerate weights for simulator-style sampling, i.e. 8 distinct expert picks
followed by expert-to-GPU deduplication, with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode expert_deduplicated --experts-per-gpu 4
```

When the runtime keeps round-robin for no-free-relay fallback, generate the
residual-background variant:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --residual-background
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode expert_deduplicated --experts-per-gpu 4 --residual-background
```

Verify the runtime spread from the generated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py
```

Verify the expert-deduplicated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_expert_deduplicated_topk8.json --tokens-per-source 5120
```

Verify the residual-background expert-deduplicated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json --tokens-per-source 5120
```

Each GPU only needs its own source entry. Table size is small: max `716` probabilities for one source GPU, `6952` probabilities total.
