# V2.0 Per-Link Weights

## Issue

V1.x exact subset LPs scale poorly because each runtime subset can have independent probabilities. We needed memory that scales with topology size rather than candidate-subset count.

## Solution

Use one trainable weight per directed physical second-hop link `D -> C`.

At runtime, for candidate relay subset `S`:

```text
p(D | S, C) = w[D,C] / sum_{R in S} w[R,C]
```

This reduces trainable state to:

```text
num_nodes * degree
```

For degree-8:

- 16 nodes: 128 trainable weights
- 32 nodes: 256 trainable weights

## Files

- `solve_link_weight_policy_v2_0.py`: exact per-link optimization for the fixed 16-node helper topology.
- `solve_link_weight_policy_for_graph_v2_0.py`: exact per-link optimization for a generated graph JSON with top-level `adjacency`.
- `routing_common_v2_0.py`: shared 16-node topology and sampling helpers.

## Validation

Validation used token-level trace matrices and ASTRA dispatch-only runs.
The optimizer's printed `expected_load_*` values are conditional optimizer units; the tables below use trace-derived edge spread / dispatch timing.

Generated 16-node diameter-2 graph:

| policy | trace edge spread | ASTRA dispatch |
|---|---:|---:|
| uniform | 1.138 | 5.40 ms |
| least-loaded | 1.129 | 5.36 ms |
| exact per-link optimized | 1.037 | 4.93 ms |

Seed315 16-node reference with per-link optimized weights:

| graph | max/avg | ASTRA dispatch |
|---|---:|---:|
| seed315 reference | 1.105 | 5.38 ms |
| generated 16 diameter-2 | 1.037 | 4.93 ms |

## Outcome

Per-link weights were a strong memory-scaled representation. The remaining issue was training scale: exact case enumeration can still be expensive for larger graphs, motivating V2.1 Monte Carlo training.

## Caveats

- Run the versioned files as scripts from the repo root. They use sibling imports and are not packaged for `python -m` style imports.
- The generic graph optimizer assumes a regular diameter-2 adjacency JSON. Passing a route-table JSON, an irregular graph, or a graph with non-direct pairs that have no common relay is outside this version's assumptions.
