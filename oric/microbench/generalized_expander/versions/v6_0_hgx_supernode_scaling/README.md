# V6.0 Degree-64 HGX Supernode Scaling

## Question

Can endpoint aggregation preserve the benefits of a sparse direct-connect
network without increasing the physical port count per GPU?

## Architecture

V6.0 groups eight GPUs into one routing-visible HGX server. The eight degree-8
GPU port budgets are pooled into a degree-64 external endpoint through a fast
local fabric. Thus the model keeps eight external ports per GPU while reducing
the number of routing endpoints by eight.

The local fabric must allow any source GPU to reach any external port and any
ingress port to reach or replicate data to destination GPUs. V6.0 evaluates
external byte tax only; it does not assume that this local routing is free in a
complete system.

## Traffic Model

- Eight GPUs per server.
- Four experts per GPU and 32 experts per server.
- Uniform distinct-expert top-k sampling.
- One external token copy per destination server, followed by local
  replication when several selected experts share that server.
- Top-k 8 and top-k 10.
- Three independent random 64-regular graphs at each scale.
- Complete-path round-robin and V5.2 newly-enabled-one-hop look-ahead.

## Headline Results

| HGX servers | GPUs | Relay richness | Top-k 8 look-ahead tax | Top-k 10 look-ahead tax |
|---:|---:|---:|---:|---:|
| 128 | 1,024 | 32 | 1.004 | 1.001 |
| 256 | 2,048 | 16 | 1.086 | 1.052 |
| 512 | 4,096 | 8 | 1.222 | 1.172 |
| 1,024 | 8,192 | 4 | 1.375 | 1.318 |
| 2,048 | 16,384 | 2 | 1.554 | 1.486 |

Degree-64 HGX endpoints provide near-switch external byte volume through 1,024
GPUs and remain within 5-9% at 2,048 GPUs. Fixed degree is insufficient at
8,192-16,384 GPUs even with runtime look-ahead.

## Files

- `../../evaluate_hgx_degree64_scaling.py`: scalable Monte Carlo evaluator.
- `../../HGX_DEGREE64_SCALING.md`: full model, results, caveats, and reproduction.
- `../../results/hgx_degree64_scaling_summary.csv`: three-seed summary.
- `../../results/hgx_degree64_scaling_detailed.csv`: individual graph results.
- `../../results/hgx_degree64_scaling_topologies.csv`: pair-distance distributions.

## Limitations

- These are external byte ratios, not ASTRA-sim execution times.
- Random regular graphs are not topology-optimized.
- Local NVSwitch contention, network-interface affinity, headers, credits,
  replay, and failures are not modeled.
- Link-load spread is not yet measured at these scales.
- The sampled workload is uniform; skewed expert traffic may change both reuse
  and bottleneck behavior.

## Outcome

Endpoint aggregation is a viable scaling mechanism, but a fixed eight-GPU,
degree-64 supernode only shifts the scaling knee. The next architecture should
either increase effective radix with scale, increase supernode size, or add
another hierarchy while preserving message-level direct routing.
