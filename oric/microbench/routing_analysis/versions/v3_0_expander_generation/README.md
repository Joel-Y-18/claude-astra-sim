# V3.0 Diameter-2 Expander Generation

## Issue

The existing 32-node seed graphs had diameter 3, but the routing experiments needed a regular degree-8 graph where every pair is reachable in at most 2 hops.

## Solution

Generate regular degree-8 diameter-2 graphs by:

1. Starting from a known diameter-2 circulant graph.
2. Applying degree-preserving edge swaps.
3. Rejecting swaps that break connectivity or increase diameter above 2.
4. Keeping the best spectral-gap graph found along that randomized edge-swap trajectory.

## Files

- `generate_regular_diameter_expander_v3_0.py`: graph generator.
- `compute_ep_routes_min_hops_v3_0.py`: min-hop route-table helper.

## Regenerate

32-node graph:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/routing_analysis/versions/v3_0_expander_generation/generate_regular_diameter_expander_v3_0.py \
  --node-count 32 \
  --degree 8 \
  --max-diameter 2 \
  --strategy randomized_circulant \
  --randomization-iterations 1000000 \
  --randomization-seed 20260621 \
  --top-k-routes 8
```

By default this writes into `oric/expander_switch_graph/...` and can overwrite same-named generated artifacts. Use `--output-dir` for scratch regeneration.

## Validation

Graph and route validation checked:

- all nodes have degree 8
- graph is connected
- graph diameter is 2
- route table has no missing pairs
- all route entries are valid
- route weights sum to 1

Generated 32-node graph:

| metric | value |
|---|---:|
| nodes | 32 |
| edges | 128 |
| degree | 8 |
| diameter | 2 |
| spectral gap | 5.431875 |
| directed one-hop pairs | 256 |
| directed two-hop pairs | 736 |

Generated 16-node graph using the same method:

| metric | value |
|---|---:|
| nodes | 16 |
| degree | 8 |
| diameter | 2 |
| spectral gap | 6.585786 |
| common relays, non-direct min/avg/max | 4 / 5.43 / 6 |

Routing validation on generated 16 showed it performed better than the seed315 reference under the per-link optimized policy.

## Outcome

The method produced valid diameter-2 graphs and a strong 16-node topology. It gave us a usable 32-node graph for later scaling experiments.

## Caveats

- This is a reproducible constructive search, not a proof of global optimality across all degree-8 diameter-2 graphs.
- Run the versioned generator by file path from the repo root. It uses a sibling import and is not packaged for module imports.
