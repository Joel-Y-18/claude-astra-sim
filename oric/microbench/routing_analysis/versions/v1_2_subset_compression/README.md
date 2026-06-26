# V1.2 Subset Compression Attempts

## Issue

V1.1 gives a strong exact baseline, but it still stores probabilities for many `(source, destination, candidate subset, relay)` cases. The first scaling idea was to keep the exact subset-table form and reduce the number of optimized rows or dimensions.

## Solution Attempts

We tried:

- Pruning subset rows by keeping only high-probability cases.
- Random pruning of subset rows.
- Tying dimensions, for example removing source dependence.

## Files

- `solve_compressed_subset_lp_v1_2.py`: budgeted subset-row compression.
- `sweep_compressed_subset_lp_v1_2.py`: sweep over compression budgets.
- `solve_tied_subset_lp_v1_2.py`: tied-dimension variants.
- `verify_subset_aware_lp_v1_2.py`: verifier used for token-level spread.
- `routing_common_v1_2.py`: shared 16-node topology and sampling helpers.

## Validation

Validation used the deterministic verifier and full edge-byte parsing from generated traces.

Pruned subset rows degraded quickly:

| kept subset weights | verifier max/avg |
|---:|---:|
| 512 | 1.402 |
| 1000 | 1.327 |
| 2000 | 1.266 |
| 3000 | 1.250 |
| 5000 | 1.147 |
| full V1.1 | 1.131 |

Tying dimensions was better than pruning but still not enough:

| variant | trainable weights | verifier max/avg |
|---|---:|---:|
| tie source, `x[C,S,D]` | 5094 | about 1.125 |
| tie source+destination, `x[S,D]` | 2122 | about 1.258 |

## Outcome

Subset compression was not the right scaling path. It either kept too many weights or lost performance quickly. This led to V2.0, the per-link-weight formulation.
