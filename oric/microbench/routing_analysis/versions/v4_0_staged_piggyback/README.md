# V4.0 Staged Piggyback Routing

## Issue

On the generated 32-node graph, non-staged piggybacking left a large residual bandwidth tax. At `K=8`, many non-direct token destinations had no free relay:

| K | no free relay | avg available free relays |
|---:|---:|---:|
| 8 | 59.8% | 0.47 |
| 12 | 44.8% | 0.70 |
| 16 | 33.7% | 0.90 |

With so little routing freedom, per-link weights had limited room to improve load balance.

## Solution

Use staged piggybacking within a token:

1. Direct token destinations are reached first.
2. Route an indirect destination through any already reached destination that neighbors it.
3. After routing a destination, mark it reached.
4. Newly reached destinations can relay later destinations in the same token.
5. Use residual fallback only when no remaining destination has a reached relay.

## Files

- `gen_microbench_v4_0.py`: snapshot of the trace generator with `--exp-dispatch-mode piggyback_staged`.

## Validation

Validation used token-level byte matrices and ASTRA dispatch-only runs.
The byte/spread numbers are valid for the generated traces. The staged ASTRA timings should be treated as optimistic because this generator snapshot does not fully chain dependencies when a later relay was itself reached by an earlier staged forward.

32-node generated expander, `K=8`, 128 experts:

| method | expander GB | residual tax | spread | ASTRA dispatch |
|---|---:|---:|---:|---:|
| old one-shot RR | 22.77 | 6.03 GB | 1.272 | 9.06 ms |
| staged RR | 18.63 | 1.89 GB | 1.153 | 6.72 ms optimistic |

Switch baseline for the same `K=8` run was `5.98 ms`.

Availability also improved:

| K | old no-free | staged fallback | old avg avail | staged avg avail |
|---:|---:|---:|---:|---:|
| 8 | 59.8% | 16.5% | 0.47 | 1.06 |
| 12 | 44.8% | 4.0% | 0.70 | 1.59 |
| 16 | 33.6% | 1.0% | 0.90 | 2.06 |

## Outcome

Staged piggybacking directly attacked the bandwidth tax and made the 32-node expander much closer to switch performance before any weight optimization. The ASTRA timing claim needs a dependency-model rerun before it should be treated as final wall-time evidence.

## Caveats

- V4.0 marks only the endpoint as reached after residual fallback. V4.2 adds the residual middle relay too.
- The staged ASTRA trace emission can allow chained forwards to start too early when the relay was reached by a previous staged forward. Use the byte/spread validation as the stronger V4.0 evidence until this is fixed and rerun.
