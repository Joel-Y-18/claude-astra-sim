# V4.2 Staged Piggyback With Residual Middle Reached

## Issue

V4.0/V4.1 staged piggybacking marked each handled destination as reached, but during residual fallback:

```text
A -> D -> C
```

only endpoint `C` became reached. Physically, the token also exists at middle relay `D`, so `D` can potentially relay later destinations in the same token.

## Solution

Add mode:

```text
--exp-dispatch-mode piggyback_staged_mid
```

In this mode, if staged fallback uses residual route `A -> D -> C`, then both `D` and `C` become reached:

```text
reached.add(D)
reached.add(C)
```

The staged MC optimizer also supports:

```text
--add-residual-relay-to-reached
```

so training uses the same reached-set rule. It is still an approximation of runtime policy dynamics: training samples the residual middle relay uniformly, while runtime fallback can use round-robin or least-loaded selection.

## Files

- `gen_microbench_v4_2.py`: trace generator snapshot with `piggyback_staged_mid`.
- `solve_link_weight_policy_staged_mc_v4_2.py`: staged MC optimizer with `--add-residual-relay-to-reached`.
- `solve_link_weight_policy_v4_2.py`: per-link objective/gradient.
- `solve_link_weight_policy_mc_generic_v4_2.py`: route and MC helpers.
- `routing_common_v4_2.py`: shared sampling helpers.

## Relay Availability

`K=8`, 4 experts/GPU. `0 relays` means residual/fallback.

| graph | mode | 0 relays | 1 | 2 | 3 | 4+ | avg relays |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | one-shot baseline | 4.84% | 23.03% | 37.27% | 25.94% | 8.91% | 2.120 |
| 16 | staged endpoint-only | 0.47% | 8.15% | 35.67% | 41.39% | 14.33% | 2.622 |
| 16 | staged middle+endpoint | 0.43% | 8.02% | 35.82% | 41.41% | 14.33% | 2.625 |
| 32 | one-shot baseline | 59.80% | 34.27% | 5.62% | 0.31% | 0.01% | 0.465 |
| 32 | staged endpoint-only | 16.48% | 61.44% | 21.52% | 0.55% | 0.01% | 1.062 |
| 32 | staged middle+endpoint | 13.82% | 61.84% | 23.77% | 0.57% | 0.01% | 1.111 |

## Round-Robin Trace Validation

`K=8`, round-robin relay choice.

| graph | mode | residual GB | spread max/avg | max link MB |
|---|---|---:|---:|---:|
| 16 | one-shot baseline | 0.1608 | 1.146 | 68.00 |
| 16 | staged endpoint-only | 0.0169 | 1.111 | 64.67 |
| 16 | staged middle+endpoint | 0.0154 | 1.111 | 64.64 |
| 32 | one-shot baseline | 6.0257 | 1.272 | 113.18 |
| 32 | staged endpoint-only | 1.8880 | 1.153 | 83.95 |
| 32 | staged middle+endpoint | 1.7116 | 1.157 | 83.42 |

## Load-Balanced Trace Validation

MC-trained per-link weights for this mode, explicitly passed to the trace generator:

- 16 graph: `1000` samples/source
- 32 graph: `500` samples/source

| graph | method | residual GB | spread max/avg | max link MB |
|---|---|---:|---:|---:|
| 16 | staged endpoint-only optimized | 0.0168 | 1.0515 | 61.21 |
| 16 | staged middle+endpoint optimized | 0.0155 | 1.0509 | 61.17 |
| 32 | staged endpoint-only optimized | 1.8906 | 1.0856 | 79.03 |
| 32 | staged middle+endpoint optimized | 1.7129 | 1.0826 | 78.06 |

## ASTRA Dispatch Validation

The trace emitter now models chained relay dependencies for forwards whose relay was itself reached earlier in the same token. Split staged forward-flow tags are used so ASTRA can match dependency-split send/recv groups. The rows below were rerun after the dependency and tag fixes.

| graph | switch | one-shot RR | staged endpoint-only RR | staged middle+endpoint RR |
|---|---:|---:|---:|---:|
| 16 | 5.56 ms | 5.44 ms | 5.18 ms | 5.18 ms |
| 32 | 5.98 ms | 9.06 ms | 6.72 ms | 6.68 ms |

Load-balanced:

| graph | switch | staged endpoint-only optimized | staged middle+endpoint optimized |
|---|---:|---:|---:|
| 16 | 5.56 ms | 4.90 ms | 4.89 ms |
| 32 | 5.98 ms | 6.32 ms | 6.25 ms |

## Improvement

Round-robin:

| graph | middle+endpoint vs one-shot | middle+endpoint vs staged endpoint-only |
|---|---:|---:|
| 16 | 5.0% faster | ~0.0% |
| 32 | 26.3% faster | 0.6% faster |

Load-balanced:

| graph | middle+endpoint vs staged endpoint-only |
|---|---:|
| 16 | 0.2% faster |
| 32 | 1.2% faster |

## Outcome

Treating the residual middle relay as reached is conceptually correct and helps the 32-node case, but the incremental gain over endpoint-only staged routing is modest. Most of the benefit still comes from staged piggybacking itself; load-balanced per-link weights remain useful on top.

## Caveats

- The trace generator now requires `--lp-weights-file` explicitly for `subset_lp*` policies. For the load-balanced rows here, pass the staged MC JSON generated for the same topology/top-k/dispatch mode.
- Stage-aware dependencies are implemented for staged dispatch. Split forward-flow tags are required when multiple dependency groups share the same physical `(src,dst)` pair.
- `meta.json` records the policy mode but not the exact `--lp-weights-file` path, so preserve run commands when comparing weight artifacts.
