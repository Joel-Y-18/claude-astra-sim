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
- Active 32-node ASTRA support lives in:
  - `../../../configs/system/1D_32npus.json`
  - `../../../configs/network/1D_32npus_fc.yml`
  - `../../../configs/network/1D_32npus_shared_switch.yml`
  - `../../../run_microbench_32.sh`

## Validation

Validation used token-level byte matrices and ASTRA dispatch-only runs.
The trace generator now emits stage-aware dependencies when a later relay was itself reached by an earlier staged forward. Split staged forward groups also get distinct `comm_tag` values so ASTRA can match send/recv flows unambiguously.

32-node generated expander, `K=8`, 128 experts:

| method | expander GB | residual tax | spread | ASTRA dispatch |
|---|---:|---:|---:|---:|
| old one-shot RR | 22.77 | 6.03 GB | 1.272 | 9.06 ms |
| staged RR | 18.63 | 1.89 GB | 1.153 | 6.72 ms |

Switch baseline for the same `K=8` run was `5.98 ms`. The 32-node run uses `100 GB/s` switch bandwidth and `12.5 GB/s` per directed expander edge, i.e. `8 * 12.5 = 100 GB/s` aggregate degree bandwidth.

Availability also improved:

| K | old no-free | staged fallback | old avg avail | staged avg avail |
|---:|---:|---:|---:|---:|
| 8 | 59.8% | 16.5% | 0.47 | 1.06 |
| 12 | 44.8% | 4.0% | 0.70 | 1.59 |
| 16 | 33.6% | 1.0% | 0.90 | 2.06 |

## Outcome

Staged piggybacking directly attacked the bandwidth tax and made the 32-node expander much closer to switch traffic volume before any weight optimization.

## Caveats

- V4.0 marks only the endpoint as reached after residual fallback. V4.2 adds the residual middle relay too.
- Stage-aware dependencies are now emitted for chained forwards. Split forward-flow tags were needed for 32-node ASTRA completion because multiple dependency groups can share the same `(src,dst)` pair.
