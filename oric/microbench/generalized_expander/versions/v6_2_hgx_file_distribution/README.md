# V6.2 HGX File-Distribution Evaluation

> **Status: stale / archived.** This study predates the canonical V5.5
> uniform MC1 x 1,000 selected-weight workflow. It is not a current BATON
> experiment and must not be used for paper claims. Source is retained for
> provenance; generated results, weights, traces, and logs were removed on
> 2026-07-19.

## Problem

V6.0 established that pooling eight GPUs into one degree-64 routing endpoint
makes large direct-connect expanders much more competitive in external byte
tax. That study used uniform traffic and only compared reached-set routing
policies. V6.2 evaluates the canonical four categories with traffic
extrapolated from the measured 64-rank distribution and begins exact ASTRA
evaluation one scale at a time.

## Fixed Configuration

- 128, 256, 512, and 1,024 HGX routing nodes;
- eight GPUs and 32 experts per node;
- optimized degree-64 topology, graph seed `64001`;
- 512 unique tokens per node, or 64 per GPU, before top-k multiplication;
- top-k 8, hidden size 7,168, BF16, expert intermediate size 2,048;
- traffic seed `0xdeadbeef`;
- 800 GB/s switch injection per node versus 64 expander ports at 12.5 GB/s;
- full-forward ASTRA compute model pools eight GPUs to 6,400 TFLOP/s and
  12,800 GB/s local-memory bandwidth;
- 14 KiB switch packets and 10,000 KiB expander packets, matching the
  established inference-shaped HGX experiment.

## File Distribution

The measured 64x64 source is not materialized as a giant dense target file.
Source profiles repeat modulo 64; expert weights tile to the target expert
count and receive one seeded permutation. Exact weighted-without-replacement
sampling uses sequential rejection. The extrapolation is explicit in the CLI
and recorded in every trace metadata file.

## Policies

1. Flat switch.
2. Independent shortest paths with no reuse.
3. Distance-reduction lookahead without link counters.
4. The same lookahead with source-private directed-edge counters.

## Results

The historical fast and ASTRA tables are retained in
[`../../hgx_file_evaluation/README.md`](../../hgx_file_evaluation/README.md).
Generated compact CSVs were removed during cleanup.

At 128 nodes, the tree load balancer has 1.0044x byte tax and reduces the
bandwidth-only maximum directed-link load from 2.093 MB to 1.548 MB. Its exact
full-forward ASTRA time is 0.307278 ms, 50.1% slower than the 0.204686 ms
switch, but 22.3% faster than the bandwidth-only tree.

At 256 nodes and above, source-local edge counters worsen global spread under
the repeated 64-profile traffic. The likely mechanism is cross-source
correlation: independent sources cannot see that similar profiles are
selecting the same remote links. This exposes a limitation of the current
decentralized policy and must be addressed before claiming that V5.4 balancing
scales unchanged to large HGX graphs.

A token-count convergence sweep shows that the apparent failure is strongly
sample-count dependent. At 256 nodes, the tree balancer's maximum/average
directed-link load falls from 3.4389 at 512 unique tokens/HGX to 2.3047 at
1,024 and 1.6793 at 2,048, while byte tax remains 1.0862x. Consequently the
512-token experiment is an inference-shaped low-token point, not a converged
load-balancing measurement. Historical sweep values remain in the archived
HGX README; the generated compact CSV was removed.

## Status

- Overall status: **stale / archived; the driver must be updated to the current
  selected-weight policy before reuse**.
- Fast evaluation: complete at 128/256/512/1,024 nodes.
- Fast top-k sweep: complete for 8/10/12/16 at every listed node count.
- ASTRA: complete at 128 and 256 nodes for the 512-token low-load point.
- 128-node ASTRA top-k sweep: complete for 8/10/12/16.
- 256-node ASTRA top-k 10/12/16: not started, pending scale-gate review.
- 512-node ASTRA: not started; progression remains one size at a time.

## Retained Files

- `../../hgx_file_evaluation/run.py`: fast and one-size-at-a-time ASTRA driver.
- `../../hgx_file_evaluation/README.md`: exact setup, tables, interpretation,
  and reproduction commands.
- Generated result, weight, trace, and log directories are intentionally not
  retained. Historical aggregate values remain in
  `../../hgx_file_evaluation/README.md`.
- `../../gen_microbench_generalized.py`: explicit efficient file-profile
  extrapolation and exact trace generation.
