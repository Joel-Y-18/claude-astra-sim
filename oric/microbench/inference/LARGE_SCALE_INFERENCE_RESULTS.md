# Degree-64 HGX inference scaling: 128 to 2,048 supernodes

This experiment extends the inference byte-tax study to 128, 256, 512, 1,024,
and 2,048 routing nodes. Each routing node represents one eight-GPU HGX
supernode, so the corresponding system sizes are 1,024 through 16,384 GPUs.

The three traffic loads are 512, 1,024, and 2,048 unique tokens per HGX
supernode, before top-k multiplication. Equivalently, they are 64, 128, and
256 unique tokens per GPU under the assumed even eight-GPU contribution. With
top-k 8, one unique token selects up to eight destination supernodes.

## Method

- External topology: saved optimized degree-64 graphs, with three graph seeds
  (`64001`, `64002`, and `64003`) at every system size.
- Placement: eight GPUs and 32 experts per supernode (four experts/GPU).
- Routing: uniform expert selection, top-k 8, traffic seed `0xdeadbeef`.
- Sampling: 128 source supernodes. This covers every source at the 128-node
  scale and samples 128 sources at larger scales. Each sampled source emits the
  full stated 512/1,024/2,048-token load.
- Metric: external physical bytes divided by logical switch bytes. The switch
  is therefore exactly `1.0`. Results are means across the three graph seeds.

This is the established scalable Monte Carlo byte evaluator, not ASTRA-Sim.
It measures topology/routing byte tax but does not model link contention,
packet scheduling, latency, expert compute, combine, or the internal NVSwitch
traffic of each eight-GPU supernode. The source cap is suitable for estimating
the byte ratio; it is not a full-network offered-load simulation.

The routing columns are:

- **Full tax / no reuse**: each destination independently follows a shortest
  physical path. It receives no benefit when an earlier relay already holds
  the token.
- **Relay RR**: complete-path interleaved round-robin routing with reached-set
  relay reuse, without traffic-trained weights.
- **Aggressive look-ahead**: reached-set relay reuse plus the byte-saving
  newly-enabled-one-hop look-ahead policy. These large-scale graph artifacts
  do not have scale-specific learned traffic weights.

## Results

| Supernodes | GPUs | Tokens/supernode | Full tax / no reuse | Relay RR | Aggressive look-ahead |
|---:|---:|---:|---:|---:|---:|
| 128 | 1,024 | 512 | 1.4957 | 1.0043 | **1.0043** |
| 128 | 1,024 | 1,024 | 1.4959 | 1.0043 | **1.0042** |
| 128 | 1,024 | 2,048 | 1.4965 | 1.0044 | **1.0043** |
| 256 | 2,048 | 512 | 1.7492 | 1.1190 | **1.0861** |
| 256 | 2,048 | 1,024 | 1.7487 | 1.1188 | **1.0860** |
| 256 | 2,048 | 2,048 | 1.7490 | 1.1190 | **1.0862** |
| 512 | 4,096 | 512 | 1.8752 | 1.3813 | **1.2219** |
| 512 | 4,096 | 1,024 | 1.8749 | 1.3811 | **1.2217** |
| 512 | 4,096 | 2,048 | 1.8745 | 1.3809 | **1.2215** |
| 1,024 | 8,192 | 512 | 1.9368 | 1.6247 | **1.3719** |
| 1,024 | 8,192 | 1,024 | 1.9372 | 1.6248 | **1.3721** |
| 1,024 | 8,192 | 2,048 | 1.9374 | 1.6252 | **1.3724** |
| 2,048 | 16,384 | 512 | 1.9689 | 1.8062 | **1.5842** |
| 2,048 | 16,384 | 1,024 | 1.9689 | 1.8060 | **1.5844** |
| 2,048 | 16,384 | 2,048 | 1.9687 | 1.8059 | **1.5845** |

The aggressive-policy min-to-max ranges across graph seeds were at most about
0.0019 in absolute byte tax. Increasing traffic from 512 to 2,048 tokens per
supernode changes the mean tax by less than 0.0006 at every scale, showing that
these loads are already large enough for the byte-ratio estimate to converge.

## Interpretation

At 128 supernodes, aggressive relay reuse is nearly switch-equivalent in total
external bytes: about `1.004x`. At 256 supernodes it is `1.086x`, already above
a 5% parity boundary. It then rises to `1.222x`, `1.372x`, and `1.584x` at
512, 1,024, and 2,048 supernodes. The larger inference token population does
not improve the structural byte ratio; it mainly removes sampling noise.

Look-ahead remains materially better than no reuse at scale. At 2,048
supernodes it reduces byte tax from about `1.969x` to `1.584x`, but that still
means 58.4% more external bytes than the logical switch baseline before any
relay software overhead is added.

## Reproduction and generated data

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/evaluate_hgx_degree64_scaling.py \
  --node-counts 128 256 512 1024 2048 \
  --degree 64 --gpus-per-node 8 --experts-per-gpu 4 \
  --top-k 8 --graph-seeds 64001 64002 64003 \
  --tokens-per-source 512 1024 2048 --max-sources 128 \
  --graph-dir oric/microbench/generalized_expander/generated/hgx_degree64_optimized \
  --output-prefix oric/microbench/generalized_expander/results/hgx_degree64_inference_scaling
```

Generated files:

- `hgx_degree64_inference_scaling_summary.csv`: the 30 policy summary rows,
  including mean/min/max across graph seeds.
- `hgx_degree64_inference_scaling_detailed.csv`: all 90 per-seed evaluations.
- `hgx_degree64_inference_scaling_topologies.csv`: topology metrics for all 15
  graph instances.
- `hgx_degree64_inference_scaling_metadata.json`: exact command parameters.

They are stored under `../generalized_expander/results/` as generated,
currently untracked artifacts.
