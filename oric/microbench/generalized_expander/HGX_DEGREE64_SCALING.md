# Degree-64 HGX Supernode Byte-Tax Scaling

## Model

- One routing-visible node is an 8-GPU HGX server.
- Each server has degree 64, equivalent to eight pooled external ports per GPU.
- Each GPU owns four experts, so each HGX server owns 32 experts.
- Top-k experts are sampled without replacement and mapped to HGX servers.
- Multiple experts on one destination server share one external token copy and
  are replicated by the local server fabric.
- Byte tax means external physical-edge bytes divided by one-hop external
  switch bytes for the same remote server destinations.
- Local endpoint delivery and intermediate-server fabric traffic are not
  included in the external byte-tax number.
- Graphs are undirected random 64-regular graphs. Each result is the mean of
  three graph seeds; the detailed files contain each seed separately.
- Traffic uses at most 128 sampled source servers and 64 tokens per sampled
  source. This produces approximately 63,000 to 82,000 remote destination
  deliveries per graph and top-k setting.

Random regular graphs are used as reproducible strong expanders, not claimed
as topology-optimal degree-64 graphs.

The later diameter-two topology study uses the same traffic and appears after
the random-graph baseline.

## Top-k 8 External Byte Tax

| HGX servers | GPUs | Relay richness, degree squared divided by servers | Graph diameter | Unoptimized shortest paths | Complete-path round-robin | Newly-enabled-one-hop look-ahead |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1,024 | 32 | 2 | 1.496 | 1.005 | **1.004** |
| 256 | 2,048 | 16 | 2 | 1.747 | 1.118 | **1.086** |
| 512 | 4,096 | 8 | 3 | 1.876 | 1.381 | **1.222** |
| 1,024 | 8,192 | 4 | 3 | 1.951 | 1.627 | **1.375** |
| 2,048 | 16,384 | 2 | 3 | 2.097 | 1.795 | **1.554** |

For look-ahead, the three-seed ranges are `1.0044-1.0045`,
`1.0857-1.0869`, `1.2217-1.2225`, `1.3742-1.3760`, and
`1.5529-1.5543`, respectively.

## Top-k 10 External Byte Tax

| HGX servers | GPUs | Relay richness, degree squared divided by servers | Graph diameter | Unoptimized shortest paths | Complete-path round-robin | Newly-enabled-one-hop look-ahead |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1,024 | 32 | 2 | 1.496 | 1.001 | **1.001** |
| 256 | 2,048 | 16 | 2 | 1.751 | 1.066 | **1.052** |
| 512 | 4,096 | 8 | 3 | 1.875 | 1.295 | **1.172** |
| 1,024 | 8,192 | 4 | 3 | 1.952 | 1.558 | **1.318** |
| 2,048 | 16,384 | 2 | 3 | 2.096 | 1.751 | **1.486** |

For look-ahead, the three-seed ranges are `1.0008-1.0011`,
`1.0512-1.0528`, `1.1715-1.1727`, `1.3179-1.3184`, and
`1.4848-1.4870`, respectively.

## Topology Reachability

| HGX servers | Direct pair fraction | Two-hop pair fraction | Three-hop pair fraction |
|---:|---:|---:|---:|
| 128 | 50.39% | 49.61% | 0% |
| 256 | 25.10% | 74.90% | 0% |
| 512 | 12.52% | approximately 87.47% | less than 0.02% |
| 1,024 | 6.26% | approximately 92.37% | approximately 1.37% |
| 2,048 | 3.13% | approximately 84.21% | approximately 12.66% |

## Diameter-Two Topology Optimization

The follow-up topology optimizer applies the same broad method used for the
32-node expander: begin from a graph that can satisfy the hop bound, apply
degree-preserving edge swaps, reject every swap that violates the hop bound,
and retain the candidate with the best sampled spectral gap.

The starting constructions differ by scale:

- 128, 256, and 512 servers use diameter-two rook graphs augmented with
  off-axis Cayley links.
- 1,024 servers start from each random regular graph. Targeted
  degree-preserving swaps remove all original three-hop pairs, after which
  diameter-preserving swaps improve the spectral gap.
- 2,048 servers use a finite-field construction over the 32-element field:
  a biaffine incidence graph, same-coordinate cliques, and one perfect-matching
  link per node. Diameter-preserving swaps then improve its spectral gap.

All 15 saved graphs are connected, exactly degree 64, and diameter 2. Thus the
optimized reachability fractions are exactly the direct fraction and its
two-hop complement; the three-hop fraction is zero at every scale.

### Top-k 8 Optimized Diameter-Two Graphs

| Servers | GPUs | Unoptimized shortest paths | Complete-path round-robin | Newly-enabled-one-hop look-ahead |
|---:|---:|---:|---:|---:|
| 128 | 1,024 | 1.498 | 1.004 | **1.004** |
| 256 | 2,048 | 1.750 | 1.120 | **1.086** |
| 512 | 4,096 | 1.874 | 1.381 | **1.222** |
| 1,024 | 8,192 | 1.938 | 1.626 | **1.373** |
| 2,048 | 16,384 | 1.969 | 1.806 | **1.583** |

### Top-k 10 Optimized Diameter-Two Graphs

| Servers | GPUs | Unoptimized shortest paths | Complete-path round-robin | Newly-enabled-one-hop look-ahead |
|---:|---:|---:|---:|---:|
| 128 | 1,024 | 1.498 | 1.001 | **1.001** |
| 256 | 2,048 | 1.748 | 1.065 | **1.051** |
| 512 | 4,096 | 1.875 | 1.298 | **1.172** |
| 1,024 | 8,192 | 1.938 | 1.557 | **1.316** |
| 2,048 | 16,384 | 1.968 | 1.767 | **1.512** |

### Look-Ahead Comparison With Random Graphs

| Servers | Top-k 8 random | Top-k 8 diameter two | Top-k 10 random | Top-k 10 diameter two |
|---:|---:|---:|---:|---:|
| 128 | 1.0045 | **1.0043** | 1.0010 | **1.0010** |
| 256 | **1.0862** | 1.0864 | 1.0519 | **1.0511** |
| 512 | 1.2220 | **1.2217** | **1.1719** | 1.1721 |
| 1,024 | 1.3748 | **1.3730** | 1.3181 | **1.3163** |
| 2,048 | **1.5537** | 1.5831 | **1.4858** | 1.5122 |

The diameter-two constraint is neutral or slightly beneficial through 1,024
servers. At 2,048 servers it reduces unoptimized shortest-path tax but worsens
the staged look-ahead policy. This is not a measurement error: the optimized
graph spends more of its fixed two-hop-path budget on pairs that are already
directly connected. For seed 64001, directly connected pairs have 11.02 common
neighbors on average, versus 1.91 in the random graph. Nonadjacent pairs have
1.68 common relays on average, versus 1.97 in the random graph, and 46.76% have
exactly one common relay. The random graph leaves 13.06% of nonadjacent pairs
beyond two hops, but offers more choices for the remaining pairs. Runtime
piggybacking values those choices enough to overcome the occasional third hop.

The conclusion is therefore narrower than "diameter two is better": maximum
hop count can be guaranteed through 2,048 degree-64 servers, but a paper-facing
topology objective should jointly optimize diameter, useful common-relay
diversity, and physical-link load rather than spectral gap alone.

## Interpretation

Pooling eight degree-8 GPU port budgets into one degree-64 HGX endpoint is very
effective through roughly 2,048 GPUs. At that point relay richness is 16 and
look-ahead external byte tax is only 5-9%. The fixed degree does not scale to
16,384 GPUs: relay richness falls to 2 and look-ahead pays 49-55% extra external
bytes.

The architecture therefore moves the scaling knee; it does not remove the
degree-scaling requirement. Empirically, keeping relay richness around 16
would require approximately the following effective degrees:

| HGX servers | Degree for relay richness 16 |
|---:|---:|
| 128 | 46 |
| 256 | 64 |
| 512 | 91 |
| 1,024 | 128 |
| 2,048 | 182 |

An intermediate relay also consumes local fabric bandwidth inside the HGX
server. Relative to switch bytes, that transit traffic is approximately the
external byte tax minus one. For example, top-k 8 at 16,384 GPUs produces
about `0.554` local relay-transit bytes per switch byte in addition to endpoint
delivery. A finite-bandwidth NVSwitch model and physical-link load spread are
required before translating these byte ratios into execution time.

## Reproduction

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/evaluate_hgx_degree64_scaling.py
```

Generated data:

- `results/hgx_degree64_scaling_summary.csv`
- `results/hgx_degree64_scaling_detailed.csv`
- `results/hgx_degree64_scaling_topologies.csv`
- `results/hgx_degree64_scaling_metadata.json`

Generate and evaluate the optimized diameter-two family:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/optimize_hgx_degree64_graphs.py

extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/evaluate_hgx_degree64_scaling.py \
  --graph-dir \
  oric/microbench/generalized_expander/generated/hgx_degree64_optimized \
  --output-prefix \
  oric/microbench/generalized_expander/results/hgx_degree64_optimized_scaling
```

Additional generated data:

- `generated/hgx_degree64_optimized/manifest.json`
- `results/hgx_degree64_optimized_scaling_summary.csv`
- `results/hgx_degree64_optimized_scaling_detailed.csv`
- `results/hgx_degree64_optimized_scaling_topologies.csv`
- `results/hgx_degree64_optimized_scaling_metadata.json`
