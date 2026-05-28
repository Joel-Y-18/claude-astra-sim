# Subset-Aware Routing Result Handoff

This directory contains an offline LP for balancing second-hop physical links in the 16-node degree-8 expander for `topk=8`.

## What Was Computed

The LP computes probabilities:

```text
x[source, destination, candidate_subset, relay]
```

For each token, `candidate_subset` is the set of free relays available for that token. The LP enforces:

```text
sum relay probabilities within each candidate_subset = 1
```

and minimizes the maximum expected load on any physical second-hop link `relay -> destination`.

The generated weights are in:

```text
subset_aware_lp_weights_topk8.json
```

Regenerate:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py
```

Verify with the deterministic synthetic token simulation:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py
```

## The 1.11x Result

The verifier uses:

```text
16 sources
1000 tokens/source
topk = 8
uniform random destination choices
fixed random seeds
only second-hop token counts
```

Observed verifier result:

```text
total second-hop tokens = 59,742
directed physical links = 128
average link load       = 59,742 / 128 = 466.73
max link load           = 517
min link load           = 428
spread                  = 89
max / avg               = 517 / 466.73 = 1.108x
```

This is a token-count balance result, not a full ASTRA-sim timing or bandwidth result.

## Simulator-Style Sampling

The simulator uses 8 draws with replacement followed by dedup, giving an effective destination-set size around `6.4`. Generate weights matched to that sampling with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode replacement_dedup
```

This writes:

```text
subset_aware_lp_weights_replacement_dedup_topk8.json
```

Verify at `5120` tokens/source with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_replacement_dedup_topk8.json --tokens-per-source 5120
```

Observed replacement-dedup verifier result:

```text
total second-hop tokens = 243,321
average link load       = 243,321 / 128 = 1,901.0
target from expectation = 1,900.28
max link load           = 2,063
max / expected avg      = 2,063 / 1,900.28 = 1.086x
```

Important microbench caveat: `oric/microbench/gen_microbench.py` currently does
not apply the LP table to the no-free-relay fallback case. In
`mid_policy == "subset_lp"`, if `F ∩ dest_set` is empty it uses the same
round-robin counter as `least_loaded`; it only consults the LP table when a
free-ride subset is available. That choice was intended to avoid concentrating
residual `A -> D` traffic, but it means the microbench's reported forward-link
spread is not the same metric as `verify_subset_aware_lp.py`, which applies the
LP to every candidate subset including the fallback full-`F` subset.

For 256 experts, fallback/no-free cases are much more common than in the
16-expert case because 8 distinct expert picks collapse to only about 6.1-6.4
unique GPU destinations. Reproducing the 256-expert sampling in a token-count
check gives:

```text
LP on all subsets:             max / avg ~= 1.10
microbench case-1 round-robin: max / avg ~= 1.34
```

So a `1.3-1.4` forward spread in the microbench is expected unless the
`subset_lp` policy also uses the LP table for the fallback full-`F` subsets, or
the spread metric is changed to include the residual `A -> D` traffic that the
round-robin branch is trying to protect.

## Distinct Top-K Variants

The original distinct-destination LP can also be generated for other `topk` values:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --topk 6 --sampling-mode distinct
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --topk 7 --sampling-mode distinct
```

Generated files:

```text
subset_aware_lp_weights_topk6.json
subset_aware_lp_weights_topk7.json
```

Verifier results at `1000` tokens/source:

```text
topk=6:
  total second-hop tokens = 44,835
  target tokens/link      = 350.00
  min / max / spread      = 217 / 414 / 197
  max / avg               = 414 / 350.00 = 1.183x

topk=7:
  total second-hop tokens = 52,150
  target tokens/link      = 408.33
  min / max / spread      = 316 / 458 / 142
  max / avg               = 458 / 408.33 = 1.122x
```

## Why ASTRA-Sim May Show 1.4x

Possible causes if ASTRA-sim reports `max / avg ~= 1.4`:

1. The ASTRA workload token distribution may not match the verifier's uniform random destinations. The LP table assumes uniform top-k destination sampling.
2. The verifier balances token counts, not bytes, packets, flits, scheduling rounds, or link occupancy time.
3. ASTRA may include first-hop traffic, direct traffic, injection limits, receive-side contention, serialization, or scheduling effects that are outside the second-hop-only LP.
4. Runtime may be sampling probabilities differently. The verifier uses deficit-style deterministic rounding: pick the relay with smallest `local_count / probability` for the current `(source,destination,candidate_subset)`.
5. Candidate subset construction may differ. The LP assumes `candidate_subset = free relays if non-empty, else full common relay set`.
6. Token counts may be too small or skewed per source/destination in the ASTRA trace, so finite-sample imbalance is larger.
7. The ASTRA implementation might apply weights as scores instead of probabilities, or may not normalize within each candidate subset.

If comparing against this result, first reproduce `verify_subset_aware_lp.py` behavior exactly inside the ASTRA routing path, then add ASTRA effects one by one.
