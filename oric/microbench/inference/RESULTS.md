# Inference results

## Primary origin-faithful result: optimized 32-rank expander

This sweep changes only the number of source tokens per rank and the three
evaluation seeds. Every other parameter is inherited from the original
32-rank experiment:

- 32 ranks, 128 experts, 4 experts/rank, top-k 8.
- Hidden size 7168, BF16, uniform token distribution.
- Optimized degree-8, diameter-2 topology from the one-million-swap run.
- 100 GB/s/node switch versus eight 12.5 GB/s expander links/node.
- Dispatch-only, matching the original V4.0--V4.2 evaluation contract.
- Original 500-sample, 256-directed-link endpoint and staged-middle weights.

Command:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_32.py \
  --batch-sizes 1,2,4,8,16,32,64,128,256,512,1024 \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678
```

Five original policies were compared: one-shot RR, staged endpoint RR,
staged endpoint weighted, staged-middle RR, and staged-middle weighted.

| Local batch | Group tokens | Switch (ms) | Best expander (ms) | Best expander / switch | Best policy |
|---:|---:|---:|---:|---:|---|
| 1 | 32 | 0.003579 | 0.007355 | 2.060x | one-shot RR |
| 2 | 64 | 0.005152 | 0.009315 | 1.812x | one-shot RR |
| 4 | 128 | 0.007873 | 0.013139 | 1.672x | one-shot RR |
| 8 | 256 | 0.013365 | 0.021416 | 1.606x | staged-middle weighted |
| 16 | 512 | 0.024018 | 0.036567 | 1.525x | staged-middle RR |
| 32 | 1,024 | 0.045806 | 0.057159 | 1.248x | staged endpoint RR |
| 64 | 2,048 | 0.086284 | 0.100562 | 1.165x | staged-middle RR |
| 128 | 4,096 | 0.172109 | 0.187216 | 1.089x | staged endpoint weighted |
| 256 | 8,192 | 0.343855 | 0.346996 | 1.010x | staged-middle weighted |
| 512 | 16,384 | 0.679317 | 0.675542 | **0.995x** | staged-middle weighted |
| 1,024 | 32,768 | 1.328498 | 1.311112 | **0.987x** | staged-middle weighted |

The faithful 32-rank configuration does not compete at small decode batches.
It enters the 5% band after batch 128 and is within 1.0% at batch 256. The
apparent win at batch 512--1,024 is **not** a permanent crossover. Additional
points using the best staged-middle weighted policy show that the curves cross
back before the original T=5,120 workload:

| Tokens/rank | Switch (ms) | Expander (ms) | Expander / switch |
|---:|---:|---:|---:|
| 2,048 | 2.681100 | 2.550224 | 0.951x |
| 4,096 | 5.053128 | 5.013044 | 0.992x |
| 5,120 | 6.093707 | 6.280456 | **1.031x** |

For the original `0xdeadbeef` seed at T=5,120, the new driver reproduces the
old logs exactly: switch `5.980398 ms`, expander `6.246273 ms`, or 4.45% slower.
The three-seed mean is 3.08% slower.

### Why the apparent win reverses

The expander still carries about 10.2% more wire bytes throughout this window.
A raw serialization audit also shows no physical-load crossover:

| Tokens/rank | Switch critical serialization | Switch wall / serialization | Expander critical serialization | Expander wall / serialization |
|---:|---:|---:|---:|---:|
| 1,024 | 1.070 ms | 1.242x | 1.309 ms | 1.001x |
| 5,120 | 5.292 ms | 1.151x | 6.277 ms | 1.001x |

At T=1,024, the expander's maximum physical-link serialization time is already
about 22% worse than the switch's maximum source/destination-port load. It only
wins ASTRA wall time because its explicit-edge schedule runs essentially at
that bound, while the shared-switch random-queue schedule is 24% above its
bound. By T=5,120, the switch scheduling factor improves to 15%, exposing the
expander's larger physical load again. A flag audit confirms that random
queuing helps the switch (`2.090 ms` without it versus `1.350 ms` with it at
T=1,024); this is not packet splitting penalizing the switch.

The correct conclusion is therefore: ASTRA shows a mid-sized scheduling window
where the expander wins, but no asymptotic bandwidth win. At batch 1--4,
one-shot routing wins despite roughly 34% more wire bytes because it avoids
staged dependency latency. At larger batches, staged routing and trained
weights help, but the persistent 10% physical-byte tax ultimately wins out.

This is a dispatch result, exactly like the original experiment. It must not
be labeled a complete MoE forward-layer result until a valid reverse-tree
combine is added for the staged 32-rank traces.

## Separate 16-rank, 256-expert variant (not the original configuration)

The original 16-rank experiments used 64 experts (4/rank). The run below used
256 experts (16/rank), so it is retained as a separate sensitivity result and
not as a reproduction of the original 16-rank experiment.

The 16-rank experiment uses 256 experts, top-k 8, hidden size 7168, BF16,
uniform routing, and three token/routing seeds. The physical topology is the
optimized 16-node, degree-8, diameter-2 graph produced by one million
degree-preserving swaps. Each node has eight 12.5 GB/s links, matching the
switch's 100 GB/s per-node injection budget. Batch is local active decode
sequences per source rank, so group source tokens are `16 x batch`.

The command was:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_16.py \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678
```

This is the complete communication-only forward EP path: dispatch, barrier,
and PBFR combine. The optimized-topology per-link weights were retrained for
this exact 16-rank placement with 16 experts/GPU. The seed315 subset-LP profile
uses the existing exact subset-aware residual-background table.

| Local batch | Switch (ms) | Optimized RR ratio | Optimized per-link ratio | Seed315 subset-LP ratio | Best profile |
|---:|---:|---:|---:|---:|---|
| 1 | 0.006444 | 2.162x | **1.572x** | **1.572x** | per-link / subset-LP |
| 2 | 0.008732 | 1.784x | **1.643x** | 1.688x | per-link |
| 4 | 0.013223 | 1.683x | 1.711x | **1.524x** | subset-LP |
| 8 | 0.021920 | **1.414x** | 1.505x | 1.451x | RR |
| 16 | 0.043131 | 1.223x | **1.154x** | 1.231x | per-link |
| 32 | 0.074531 | 1.217x | 1.217x | **1.193x** | subset-LP |
| 64 | 0.158250 | 1.046x | **1.026x** | 1.049x | per-link |
| 128 | 0.294588 | 1.025x | **0.991x** | 1.042x | per-link |

The 16-rank design is competitive at local batch 64 and crosses over at 128:
optimized per-link routing takes `0.291980 ms` versus the switch's
`0.294588 ms`, 0.9% faster. Its wire-byte tax stays around 2.4% at batch 128,
instead of the roughly 39% seen in the 64-rank experiment.

Weights are not uniformly helpful at tiny batches. There are too few routing
decisions for an expected-load optimizer to converge to its target allocation;
round-robin or the exact subset table can win individual low-batch points. The
important crossover is therefore reported over three paired seeds, not a
single route sample.

### Earlier staged-middle proposal: dispatch only

The staged-middle proposal was evaluated separately because the legacy
16-rank combine emitter does not reverse arbitrary staged relay trees. These
numbers are valid for dispatch, but they are not presented as a complete
inference-layer result:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_16.py \
  --phase dispatch \
  --profiles optimized_staged_mid_rr,optimized_staged_mid_weighted \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
  --results-dir oric/microbench/inference/results_16_dispatch
```

| Local batch | Staged-middle RR / switch | Staged-middle weighted / switch |
|---:|---:|---:|
| 1 | 2.217x | **2.197x** |
| 2 | **1.926x** | 2.178x |
| 4 | **1.863x** | 2.006x |
| 8 | **1.425x** | 1.566x |
| 16 | **1.191x** | 1.195x |
| 32 | **1.075x** | 1.084x |
| 64 | 0.970x | **0.965x** |
| 128 | 0.921x | **0.915x** |

The MC weights were retrained with 5,000 samples/source and 16 experts/GPU.
They help once traffic is large enough, but often lose to deterministic
round-robin at small batches.

## Secondary result: 64-rank generalized expander

### Decode, communication-only

Command:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep.py \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
  --experts-compute none
```

Configuration:

- Optimized 64-node, degree-8, diameter-3 expander.
- Equal per-node injection budget: 100 GB/s switch versus eight 12.5 GB/s
  expander links.
- Top-k 8, 256 experts, hidden size 7168, BF16.
- Uniform expert routing; complete-path interleaved round-robin.
- Full forward EP path: dispatch, barrier-only expert stage, fused tree combine.
- Three routing/token-sampling seeds. Times are means across paired seeds and
  each seed uses the maximum simulated wall time across 64 ranks.

| Local decode batch | Group source tokens | Switch (ms) | Expander (ms) | Expander / switch | Wire bytes / switch |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 0.007492 | 0.032024 | 4.278x | 1.383x |
| 2 | 128 | 0.010305 | 0.037958 | 3.685x | 1.366x |
| 4 | 256 | 0.016790 | 0.054200 | 3.259x | 1.379x |
| 8 | 512 | 0.026384 | 0.087535 | 3.319x | 1.390x |
| 16 | 1,024 | 0.059285 | 0.143111 | 2.414x | 1.390x |
| 32 | 2,048 | 0.094405 | 0.216291 | 2.306x | 1.386x |
| 64 | 4,096 | 0.191678 | 0.336586 | 1.783x | 1.386x |
| 128 | 8,192 | 0.346478 | 0.576223 | 1.666x | 1.388x |

There is no crossover in the inference-shaped range tested. The expander is
not within 5% of the switch at any batch size; even at local batch 128 it is
66.6% slower. Small decode batches are especially unfavorable because
multi-hop dependencies and link latency dominate before bandwidth can be
amortized.

This is already an optimistic result for the expander. It excludes route
planning, metadata decode, relay launch/signaling, and streaming-reduction
software costs. It is not an end-to-end serving result: attention, KV-cache
access, sampling, and expert compute are absent. Adding common non-EP work can
dilute the ratio in end-to-end latency, while adding the expander-specific
relay costs will worsen its absolute EP latency. The next useful sensitivity
is `--experts-compute sized`, but that uses ideal roofline compute and should
not be mistaken for low-batch GPU efficiency.
