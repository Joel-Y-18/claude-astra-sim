# V5.5 Weight-Training Sample Convergence

This document freezes the final offline-training requirement for BATON's V5.5
static directed-edge costs. It supersedes the larger exploratory training
budgets used to produce older saved paper artifacts; it does not rewrite their
historical provenance.

## Adopted Requirement

Train one cost table per `(topology, top-k)` with:

- policy: `source_local_weighted_edge_balance_lookahead`;
- synthetic uniform traffic, independent of every runtime traffic file;
- one Monte Carlo workload (`--monte-carlo-samples 1`);
- 1,000 unique source tokens/GPU in that workload
  (`--tokens-per-rank 1000`);
- base seed `0x0badf00d`;
- learning rate `0.05`;
- iterations `0` through `3` (`--iterations 3`);
- at most one continuation stage, run only when iteration `3` is the best
  point in the preceding stage.

The controller selects the candidate with the lowest realized maximum
directed-link load, then maximum/average link load. Runtime counters are reset
for every independent MC workload and optimizer iteration.

`MC1 x 1,000` means one independent workload containing 1,000 unique source
tokens per GPU. It is not 1,000 workloads and it is not an evaluation batch
size. Top-k multiplication happens after the unique source-token count.

## Why 1,000 Tokens

The convergence sweep trained k=8 tables independently for the 16-, 32-, and
64-node degree-8 expanders. Each table was evaluated on 5,120-token/GPU held-
out file traffic with seeds `0xdeadbeef`, `0xcafebabe`, and `0x12345678`.
Dispatch-only ASTRA used 1,000-KiB EP packets. Gaps below are three-seed means
relative to the former MC16 x 10,000 uniform-trained table.

| Training budget | 16-node analytical | 32-node analytical | 64-node analytical | 16-node ASTRA | 32-node ASTRA | 64-node ASTRA |
|---|---:|---:|---:|---:|---:|---:|
| MC1 x 5,000 | -0.037% | +0.012% | +0.084% | -0.037% | +0.012% | +0.084% |
| MC1 x 4,000 | -0.105% | +0.079% | +0.338% | -0.105% | +0.079% | +0.338% |
| MC1 x 3,000 | -0.045% | -0.073% | -0.159% | -0.045% | -0.073% | -0.159% |
| MC1 x 2,000 | -0.097% | +0.061% | -0.287% | -0.097% | +0.061% | -0.286% |
| **MC1 x 1,000** | **-0.052%** | **-0.098%** | **-0.633%** | **-0.042%** | **-0.095%** | **-0.633%** |
| MC1 x 500 | +0.030% | +0.104% | +0.104% | +0.041% | +0.104% | +0.103% |

Negative gaps are held-out sampling variation, not evidence that less
training is intrinsically better. At the adopted MC1 x 1,000 point, the worst
individual-seed analytical/ASTRA difference was 0.752%. MC1 x 500 also passed,
but 1,000 is retained as the required default to provide a 2x margin over the
smallest tested workload.

The required base optimizer cost quoted for the 64-node case is approximately
23 seconds. The isolated k=8 measurements at MC1 x 1,000 were:

| Topology | Required base | Conditional continuation observed | Total when triggered |
|---|---:|---:|---:|
| 16 nodes, degree 8 | 2.33 s | not triggered | 2.33 s |
| 32 nodes, degree 8 | 6.86 s | 6.87 s | 13.73 s |
| 64 nodes, degree 8 | 23.26 s | 23.69 s | 46.95 s |

The approximately 23-second figure is therefore the 64-node base weight
optimization, not ASTRA evaluation time. The continuation is a conditional
second stage and is reported separately rather than folded into that headline
cost.

## Scope And Provenance

- The sample-count convergence sweep is k=8 evidence. The adopted production
  rule applies the same independent uniform training procedure separately to
  every top-k; it does not reuse a k=8 table at another top-k.
- Existing MC16 x 10,000 result documents and figures remain valid records of
  the artifacts they actually consumed. They are legacy artifact provenance,
  not the required budget for newly reproduced weights.
- Evaluation traffic files and evaluation seeds must never be optimizer
  inputs. A table trained on a known traffic file is distribution-specific and
  cannot be presented as the canonical BATON result.
- V5.6, V5.7, and V5.8 are retained only as stale/rejected or negative
  ablations. They do not replace V5.5.
