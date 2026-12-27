# MoX-next: research log and knowledge base

Branch `mox-next` of `claude-astra-sim` (off `routing-baselines`). Folder `oric/microbench/mox_next/`.
Started 2026-12-27. Written for the user and for any agent that resumes this work.
Earlier knowledge: `../routing_baselines/design.md` (read §0, §4, §5, §9.10–§9.15 first) and the
notes in `notes/` (digest of the guides and the GPU planner, trace survey, theory survey).

Contents: 0 summary · 1 goals · 2 setup and rules · 3 the lab (code) · 4 data · 5 findings
(F1–F28, in the order they were found; negative results and limits are marked) · 6 experiment log and how to
reproduce · 7 open questions and limits · 8 pitfalls.

---

## 0. Summary (read this first)

**Result.** A new planner, **MoX-T**, replaces MoX's tree builder and its weights:

- *Planning a call* (the only step on the critical path; every token independent, one pass):
  token i takes one of R = 32 link-cost tables, table hash(source, position) mod R, and builds its
  tree with one greedy rule under that table:
  1. **Free first.** If a remaining destination can be attached by one arc from the tree that is
     (within 30% of) its cheapest way in, attach the one with the cheapest such arc.
  2. **Otherwise the best relay step.** For every remaining destination v and every in-neighbour u
     of v: value = (cost of the cheapest path from the tree to u, plus the arc u→v) − (v's current
     cheapest cost from the tree) − (how much closer the other remaining destinations get to the
     tree through u and v). Take the smallest value. Exact ties: a hash of (token, arc).
  With unit costs this is MoX's V5.5 order (direct, free relays, taxed relays by lookahead) and
  gives V5.5's copy counts; with learned costs it pays a relay copy where that relieves a link.
- *Training the tables* (in the background, between calls): R rounds of multiplicative weights on
  the previous call's tokens. Round r plans only the tokens with position ≡ r (mod R) under the
  current prices and adds their link loads to a running total C; the next prices are
  ∝ exp(0.5·C/W), W the largest slice load so far. The R price vectors, divided by capacity, are
  the R tables. All rounds together cost one planning pass. Retraining can be rare.
- No per-source counters, no in-call rounds, no all-reduce before dispatch. Any degree, any
  diameter, any capacities. Two knobs in the planner (30%, lookahead weight 1), neither sensitive
  (±2% over wide ranges), and ε, which makes no difference between 0.25 and 1.

**Headline numbers** (busiest link ÷ lower bound; lower is better; details in §5):

| Setting | MoX (fixed / updated every call) | MoX-T |
|---|---|---|
| FLAME-1.7B training traces, 32 GPUs, 6 layers × 44 calls (÷ LP bound) | 1.50 / 1.44 | **1.17** |
| FLAME-1.7B, 64 GPUs, 4 layers (÷ LP bound) | 1.96 / 1.83 | **1.19** |
| same, last call ÷ dedicated optimum | 1.36–2.58 | **1.08–1.28** |
| Qwen3-30B coding-agent sequences, 64 GPUs, 4 layers (÷ floor) | 1.32–2.29 | **1.11–1.15** |
| DeepSeek-R1 prefill, 64 GPUs, 3 layers (÷ floor) | 1.17–1.62 | **1.06–1.11** |
| Qwen3-30B / DeepSeek-R1, 128 GPUs, degree 8 (÷ floor) | 1.93–2.09 / 1.43 | **1.10–1.12 / 1.10** |
| Qwen3-235B prefill, 64 GPUs, 3 layers (few calls; ÷ floor) | 1.88–3.35 | **1.15–1.19** |
| Kimi-K2 prefill, 64 GPUs, 3 layers (few calls; ÷ floor) | 1.15–1.22 | 1.12–1.16 |
| uniform traffic (the MoX paper's model), 16 / 32 / 64 GPUs, T=1024 (÷ floor) | 1.05 / 1.12 / 1.40 | 1.13 / 1.20 / 1.43 |
| uniform, T=5120, 16 / 32 GPUs | 1.03 / 1.11 | 1.07 / 1.13 |

**What each goal got** (§1 has the list):
- G1 parallel: done. The cost of planning every token independently is visible only on uniform
  traffic: 2–8% behind MoX's counters (F13, F24), shrinking with batch size. It is noise that no
  planner without in-call feedback can remove (theory note §7).
- G2 simpler: one tree rule and one training rule replace the stages, counters, round-robin keys,
  3-hop special case and separate weight trainer.
- G3 degree and scale: the planner runs unchanged on degree 4–64 and 16–1,024 nodes (F25). Quality
  at degree 64 is limited by small per-link loads: still far ahead of MoX on real traces, behind a
  plain uniform table on uniform traffic; the guard picks the better of the two (F17).
- G4 co-selection: fixed. MoX-T is 1.08–1.28× the optimum where MoX was 1.4–2.6× (F11).
- G5 theory: a 10-page note with a full proof for the sample-split trainer, impossibility results
  that explain why a pool is needed, and an honest list of gaps (F16). The round-based idea is
  saved by moving the rounds off the critical path, onto the previous call's tokens.
- G6 other topologies: tori and hypercube 7–18% from the LP bound, Dragonfly better than MoX,
  BoardFly 1.54× LB on uniform traffic and 1.13× the floor on DeepSeek (F20, F21).
- Confirmations: ASTRA-sim follows the proxy for MoX-T trees within 0.33% (F19). A CUDA kernel
  of the planner, validated edge for edge, plans one source's 5,120 tokens in about 50 µs on the
  V100, against 24 / 41 / 105 µs for the existing counter-free V5.5 kernel at 16 / 32 / 64 ranks
  (F26).

**Not solved / limits** (§7): the gap to hindsight training (4–12% at degree 8, ~30% at degree
64) needs in-call feedback that two cheap schemes did not deliver (F18); an abrupt change of the
routing costs one call that is worse than MoX (F28); the theorem's constants are far from the
measured behaviour; MoX-T's first call after start-up uses tables trained on uniform traffic.

---

## 1. Goals (from the user, 2026-12-27)

Improve MoX (multicast-tree routing of MoE expert-parallel traffic on direct-connect networks):

| # | Goal | Status |
|---|---|---|
| G1 | Fully parallel planning (one independent thread per token), minimal loss | done in the lab: MoX-T (F10); cost on uniform traffic 2–6% (F13); GPU timing open |
| G2 | Simpler, conceptually pleasing algorithm instead of a stack of heuristics | MoX-T: one tree rule + one training rule (F10) |
| G3 | Arbitrary degree; scale to 128+ GPUs and high-degree expanders | runs on degree 4–64, 16–1,024 nodes (F25); degree 64 limited by small per-link loads (F17) |
| G4 | Fix the co-selection failure (MoX 1.9x the optimum on real FLAME routing) | done: 1.09–1.28× the optimum on FLAME (F11); 1.14× the floor on Qwen3-30B (F9) |
| G5 | A theoretical basis (in-call rounds are out: a planning pass takes ~200 us) | proof note `theory/moxt_theory.pdf` (F16); rounds moved to the background |
| G6 | Work on topologies other than random expanders (BoardFly converges poorly) | done: F20, F21 |

Method rules from the user: analytical max-link-load is the main proxy; ASTRA-sim only for small
final confirmations; commit occasionally; keep this file; use subagents; do not loop in thought.
The user doubts the trace quality (FLAME is a small model; the earlier DeepSeek "context" batches
were artificial): better traces are welcome if cheap in disk and time.

## 2. Setup and operating rules

- Machine: the user's laptop. **At most 8 threads in total, across all jobs and agents.** Memory is
  tight (14 GB, VS Code must stay usable): keep jobs under ~2 GB. Disk had 19 GB free at the start.
- Python: `claude-astra-sim/.venv-mox` (system site packages + pyarrow). Run with
  `../../../.venv-mox/bin/python` from this folder. Threads per job: `--threads` / `MOX_THREADS`.
- No GPU here. `ssh v100` (Quadro GV100) is allowed for kernel profiling only, with care.
- ASTRA-sim is not built here (submodules uninitialised); the user has installed protobuf.
- The BATON generator (`gen_microbench_generalized.py`) needs chakra's `et_def_pb2`; the lab does
  not import it (topologies are read from the repo's files directly).
- Hugging Face token: saved by the user with `hf auth login` (needed for the gated ISCA traces).

## 3. The lab (code in this folder)

| File | What |
|---|---|
| `pg.c` | C library, OpenMP over tokens. `pg_apsp`: all-pairs cheapest paths for V cost vectors. `pg_plan`: TM greedy ("nearest destination first") or shortest-path tree. `pg_plan_lg`: lookahead greedy with the safe-first rule (**the reference planner**), optional soft-min sampling and polish (F3–F5, F15). `pg_plan_hl`: hop-lookahead planner, link costs and hop distances only (**the kernel-shaped planner**, F14). Built automatically into `build/libpg.so`. |
| `lab.py` | `Graph` (named graphs of the earlier studies, random regular), `Batch` (one call: sources and destination sets, in-degree floor, token striping), planners `Greedy`, `Exact` (Dreyfus–Wagner, also LP dual bounds), `MoX` (exact V5.5 port + its offline prior), instances `Flame`, `Isca`, `Uniform`. |
| `methods.py` | Across-call methods: `MoXFixed`, `MoXUpdated(eta)`, `Trained` (**MoX-T**; options for sampling, history, guard, hindsight, LP bound), `Pool` (= algorithm B of design.md §9.15, generalised), `Quantal` (one price vector + randomised trees, negative), `Waves` / `GWaves` (in-call adaptation, negative). |
| `xp.py` | Runner: `xp.py --inst flame:layer_10 --G 64 --methods mox moxu1 B:oracle=exact Q:beta=8`. Prints load ÷ in-degree floor per call, saves `results/<instance>_<graph>.json` (merged by call). |
| `fetch_isca2.py`, `fetch_qwen30b.py` | Trace fetches (ISCA: largest files first, 8 layers kept; Qwen3-30B: range reads of 2,048-token windows). |
| `topos.py` | `load(name)`: expanders, `rr<n>d<d>`, `exp64d16`, `hgx<n>` (degree 64), Slim Fly, Dragonfly, tori, hypercube, BoardFly; `describe`, `check`. |
| `suite_*.sh`, `report_flame.py`, `summ.py` | The suites of §6 and their summaries. |
| `astra_confirm.py`, `depth_probe.py`, `selftest.py` | Simulator check (F19), tree shapes (F23), self-test of the lab (reference numbers, tree validity on 7 graphs, copy efficiency). |
| `theory/` | `moxt_theory.tex/.pdf` (copy in `Outputs/`). |
| `notes/` | `digest.md`, `traces_survey.md`, `theory_survey.md` (subagent reports; claims there are marked verified/unverified). |

Validation (2026-12-27): on FLAME layer 10, 32 and 64 GPUs, the lab reproduces the committed
numbers of `ra_training/results/bc/` exactly (in-degree floor, MoX fixed, MoX η=1, B-exact for the
first 8 calls). Greedy trees are checked for validity (every destination reached, one parent per
node, connected to the source).

Conventions: "load" = copies on the busiest directed link ÷ capacity. "floor" = in-degree floor.
"LB" = max(floor, exact-oracle LP dual). All methods plan a call before seeing its loads.

## 4. Data

| Set | Where (git-ignored) | Notes |
|---|---|---|
| FLAME-MoE-1.7B / 721M | `../ra_training/data/flame-moe-*` (1.4 GB) | 64 experts, top-6, 11 training checkpoints; row group 0 of every layer |
| DeepSeek-R1 (ISCA'26) | `../ra_training/data/isca2/deepseek-r1/` | 568,416 real prefill tokens + 388,413 decode tokens, 8 of 58 MoE layers, from the 3,287 largest files (11.3 GB streamed). 256 experts, top-8 |
| Kimi-K2-Thinking, Qwen3-235B (ISCA'26) | `../ra_training/data/isca2/kimi-k2/`, `qwen3-235b/` | 389,993 and 255,536 real prefill tokens from the largest files (7 GB streamed each), 8 layers; 384 and 128 experts, top-8. Short prompts, few calls: indications only (F27) |
| Qwen3-30B-A3B coding-agent trajectories | `../ra_training/data/isca2/qwen3-30b-swe/` (201 MB; `fetch_qwen30b.py`) | 1,536 windows × 2,048 consecutive tokens from 768 trajectories (system prompt skipped), layers 0 7 13 20 27 34 40 47 of 48, 128 experts, top-8. Real long contexts: with T=2048 every GPU holds one window. Fine-tune `nebius/SWE-rebench-openhands-Qwen3-30B-A3B`, dataset by an individual uploader, CC-BY-4.0 |

Character of the traces at 64 GPUs (one call; lift = P(u and v both destinations) ÷ P(u)P(v),
maximised over GPU pairs; "resampled" = each token's experts redrawn independently from its
source's counts, the MoX paper's method):

| Trace | max lift (99th percentile) | resampled | hottest destination ÷ mean | destinations per token |
|---|---|---|---|---|
| FLAME layer 10 (1 expert per GPU) | 3.2 (2.1) | 0.9 | 1.17 | 5.9 |
| Qwen3-30B layer 20 (2 per GPU) | 56 (5.9) | 15 (1.7) | 2.97 | 7.7 |
| DeepSeek-R1 layer 27 prefill (4 per GPU) | 2.2 (1.5) | 1.0 | 2.28 | 7.6 |
| uniform, 256 experts | 1.0 | | 1.03 | 7.6 |

Trace survey verdict (`notes/traces_survey.md`): nothing public beats ISCA for flagship models,
and FLAME is the only real training trajectory; the Qwen3-30B SWE-rebench set is the best source of
realistic long sequences. ISCA prompts are short (median ~16 prefill tokens), which is why the
earlier agent padded batches with decode tokens.

## 5. Findings

**F1 (2026-12-27). The subsampled gain estimate replaces B's shadow pass.** B needs the
best-response loads of its newest price vector. Scaling up the loads of the tokens that drew that
vector (1/|pool| of the call) works as well as a second planning pass: FLAME layer 10, medians of
load ÷ LB over calls 24–43: 64 GPUs 1.67 (shadow) vs 1.69 (subsample); 32 GPUs 1.45 vs 1.40.

**F2. B is only as good as its oracle.** With extreme MWU prices, a tree builder that is 2–4%
from the exact optimum in *cost* loses 15–30% in *busiest link*: FLAME layer 10, calls 24–43,
load ÷ LB: 64 GPUs B-exact 1.31, B with the fast builder 1.67 (MoX fixed 2.20, MoX η=1 2.07);
32 GPUs B-exact 1.28, B-fast 1.45 (MoX 1.45, MoX η=1 1.35). So B with a runtime-feasible oracle
still beats MoX where funnels dominate (64 GPUs) but not at 32 GPUs.

**F3. Tree builders vs the exact optimum** (cost ÷ exact cost, FLAME layer 10 call 0; "uniform" =
all costs 1, i.e. copy count; lognormal σ = spread of random arc costs):

| Builder | 32 GPUs: uniform / σ0.25 / σ0.5 / σ1 | 64 GPUs: uniform / σ0.25 / σ0.5 / σ1 | CPU µs/token |
|---|---|---|---|
| MoX V5.5 (copies only) | 1.0025 | 1.0177 | ~1 |
| TM greedy | 1.034 / 1.043 / 1.052 / 1.082 | 1.080 / 1.054 / 1.069 / 1.084 | 0.5 |
| TM + polish | 1.029 / 1.030 / 1.035 / 1.044 | 1.067 / 1.044 / 1.053 / 1.059 | 1 |
| Lookahead greedy (LG) + polish | 1.021 / 1.023 / 1.025 / 1.025 | 1.027 / 1.033 / 1.034 / 1.037 | 4–5 |
| **Safe-first LG (θ=0.3) + polish** | **1.0026 / 1.017 / 1.022 / 1.023** | **1.0185 / 1.029 / 1.033 / 1.036** | 2–4 |

- *Lookahead greedy*: greedy descent on Φ = cost so far + Σ over remaining destinations of their
  cheapest-path cost from the tree. A step attaches a destination v through an in-neighbour u; its
  value is (step cost − v's current distance) − Σ gains of the other destinations.
- *Safe-first*: a destination whose cheapest attachment is one arc from a tree node (and within
  1+θ of its cheapest in-arc) is attached at once. With unit costs this is provably safe (any
  completion pays at least one arc into v), and it makes the lookahead gains honest, because they
  are then measured only when a relay must be paid for.
- *Polish*: re-parent a tree node to another tree node when cheaper after dropping childless relays.
- **Safe-first LG with unit costs is MoX's V5.5 rule in price form** (same copy counts: 1.0026 vs
  1.0025, 1.0185 vs 1.0177), but it takes any link costs, any degree and any diameter.

**F4. Why the parallel version loses a few percent** (from the digest and theory survey, to be
re-measured): independent sampling gives binomial noise ~√L per link; the maximum over m links is
about √(2 L ln m) above the mean (6–8% at L≈1000; ~4% at T=5120). Per-source counters remove it
because they round deterministically. No index-only scheme can remove it (theory survey Q4).

**F5. A pool of price vectors can be deployed with a fast builder.** On one and the same pool
(B-exact's 14 vectors at FLAME layer 10, 32 GPUs, call 30) the busiest link is within ±2% of the
exact oracle's for LG+polish (0.984×), SF0+polish (0.988×) and SF.3+polish (1.023×); TM+polish is
1.32×. The pool's prices are mild (max ÷ median price ≤ 2), not extreme as assumed in F2.

**F6. The pool must be trained with the builder that deploys it.** FLAME layer 10, 32 GPUs, calls
24–43, load ÷ LB: learn with exact / deploy with fast 1.49; learn fast / deploy exact 1.54;
exact / exact 1.28 (committed reference); fast / fast with enough rounds 1.24 (F8). The loss in F2
is this mismatch plus too few rounds, not the builder's quality.

**F7 (negative). One price vector with a randomised (soft-min) tree choice does not work** ("Q":
MoX-style multiplicative update of one cost vector, every token samples each attach step with
probability ∝ exp(−β·step value)). FLAME layer 10, calls 24–43, load ÷ LB: 64 GPUs 1.53–1.63
(β 4–16; deterministic β=∞ 1.92), 32 GPUs 1.82–1.89, against MoX 1.45 at 32 GPUs. η=1 diverges.
This agrees with the theory survey: a single price vector cannot represent the mixture the LP
needs (§2.7 there), and a logit response needs an exact Gibbs sampler over trees and has a bias.

**F8. Background-trained pool + one parallel pass ("T") is the design that works.**
The pool for call t is trained on the tokens of call t−1 by R rounds of multiplicative weights
with the fast builder as the oracle; call t is planned in one pass, token i using pool vector
hash(i). Everything is off the critical path except that one pass.

FLAME layer 10 (training checkpoints 1,100 iterations apart, 4 batches each), load ÷ LB, median:

| | 64 GPUs: calls 0–7 / 8–23 / 24–43 | 32 GPUs: calls 0–7 / 8–23 / 24–43 |
|---|---|---|
| MoX fixed weights | 1.57 / 2.13 / 2.20 | 1.32 / 1.47 / 1.45 |
| MoX, weights updated every call (η=1) | 1.48 / 2.05 / 2.07 | 1.26 / 1.48 / 1.35 |
| B, exact oracle (committed study) | 1.56 / 1.70 / 1.31 | 1.44 / 1.92 / 1.28 |
| T, R=32, trained on 1/16 of the previous call | 1.32 / 1.32 / 1.31 | |
| T, R=32, trained on 1/4 | 1.28 / 1.29 / 1.28 | 1.27 / 1.27 / 1.24 |
| T, R=32, trained on all of it | **1.17 / 1.18 / 1.19** | |

- T is good from the second call on. **Correction (F28):** the phase medians hide the two calls at
  the boundaries of the routing collapse (calls 8 and 12), where T is much worse for one call.
- ε = 0.25 / 0.5 / 1 make no difference (1.29–1.30). R=16 ≈ R=32 (1.29); R=8 is worse (1.42).
  A warm start from the previous pool does not help.
- Builders, trained and deployed consistently: SF.3+polish 1.29, LG+polish 1.29, TM+polish 1.38.
  So the lookahead matters; the safe-first rule does not (inside this pipeline).
- More training tokens help (1.32 → 1.28 → 1.18): the pool overfits a small sample.
- **Never thin a trajectory by taking every other vector**: R=64 keeping every 2nd gives 1.82.
  MWU trajectories alternate (period 2); only consecutive vectors balance each other.

**F9. First results on the better traces** (64 GPUs, random even expert placement, load ÷ floor,
median over calls after the first; the floor is a lower bound, so these bound the gap to optimal):

| | MoX fixed | MoX η=0.25 | MoX η=1 | T, R=32 on 1/4 | T, R=32 sample-split |
|---|---|---|---|---|---|
| Qwen3-30B coding-agent sequences, T=2048 (one 2,048-token window per GPU), layer 20 | 1.91 | 1.87 | 1.91 | **1.14** | **1.14** |
| DeepSeek-R1 real prefill tokens, T=1024, layer 27 | 1.17 | 1.14 | 1.13 | 1.12 | **1.08** |

- On real long sequences MoX is 1.9× the floor and T is within 14% of it: a 40% lower busiest link.
- On DeepSeek prefill the floor is tight and MoX is already close; T still gains 4–8%.
- **Sample-split training** (round r plans only the tokens with index ≡ r mod R, so all R rounds
  cost one planning pass in total) is as good as R full rounds on a quarter of the tokens. It is
  also the form the theory covers (stochastic MWU with unbiased gains; theory survey §6.1 A′).
- The first call uses a pool trained on uniform-random tokens and is poor on skewed traffic
  (2.08 vs MoX 1.90 on Qwen): a start-up cost of one call.

**F10. The proposed algorithm, "MoX-T" (default configuration since 2026-12-27).**
- *Planner* (critical path, one fully parallel pass, no counters, no communication): token i takes
  cost table h(i) = hash(source, position) mod R and builds its tree with the safe-first lookahead
  greedy (F3) under that table.
- *Trainer* (background, between calls): the R cost tables are the price vectors of R rounds of
  multiplicative weights run on the previous call's tokens, **sample-split**: round r plans only
  the tokens with position ≡ r (mod R), with the planner's own builder, and adds their link loads
  to the cumulative loads that set the next prices (p ∝ exp(ε·C/W), ε = 0.5). All R rounds together
  cost one planning pass. R = 32.
- In `xp.py`: method spec `MT` (= `T:train=sfn:plan=sfn:R=32:split=1`).

**F11. FLAME-1.7B suite** (`suite_flame.sh`, `report_flame.py`; 44 calls per layer; medians over
calls 4–43 of load ÷ LB; last two columns: the last call against its dedicated optimum bracket;
rerun after the tie-breaking fix F15, numbers moved by ≤ 0.01; "HL planner" = F14's kernel-shaped
builder used for both training and planning):

| GPUs | Layer | MoX fixed | MoX η=0.25 | MoX η=1 | B exact (earlier) | **MoX-T** | MoX-T, HL planner | MoX-T ÷ MoX fixed | last call ÷ optimum: MoX fixed | MoX-T |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 02 | 1.39 | 1.37 | 1.37 | 1.53 | **1.11** | 1.13 | 0.85 | 1.43–1.49 | 1.10–1.14 |
| 32 | 06 | 1.59 | 1.55 | 1.54 | 1.45 | **1.14** | 1.14 | 0.73 | 1.63–1.67 | 1.08–1.11 |
| 32 | 10 | 1.45 | 1.40 | 1.37 | 1.45 | **1.19** | 1.19 | 0.82 | 1.44–1.49 | 1.17–1.21 |
| 32 | 12 | 1.39 | 1.37 | 1.35 | 1.40 | **1.17** | 1.18 | 0.85 | 1.41–1.46 | 1.11–1.15 |
| 32 | 14 | 1.73 | 1.70 | 1.70 | 1.44 | **1.21** | 1.22 | 0.73 | 1.71–1.78 | 1.14–1.19 |
| 32 | 18 | 1.43 | 1.33 | 1.32 | 1.53 | **1.22** | 1.22 | 0.85 | 1.36–1.43 | 1.14–1.19 |
| 64 | 02 | 1.75 | 1.71 | 1.68 | 2.06 | **1.16** | 1.17 | 0.71 | 1.71–1.81 | 1.11–1.18 |
| 64 | 06 | 1.45 | 1.37 | 1.31 | 1.50 | **1.17** | 1.16 | 0.83 | 1.44–1.47 | 1.10–1.13 |
| 64 | 10 | 2.17 | 2.08 | 2.05 | 1.49 | **1.19** | 1.20 | 0.56 | 2.00–2.10 | 1.11–1.17 |
| 64 | 14 | 2.45 | 2.27 | 2.28 | 1.76 | **1.23** | 1.24 | 0.50 | 2.43–2.58 | 1.20–1.28 |
| 32 | mean | 1.50 | 1.45 | 1.44 | 1.47 | **1.17** | 1.18 | 0.80 | | |
| 64 | mean | 1.96 | 1.86 | 1.83 | 1.70 | **1.19** | 1.20 | 0.65 | | |

- The busiest link is 20% lower than MoX at 32 GPUs and 35% lower at 64 GPUs, on every layer.
- MoX is 1.4–2.6× the optimum on these batches; MoX-T is 1.08–1.28×.
- The kernel-shaped HL planner is within 0.01–0.02 of the reference planner everywhere.

**F12. How much training, and what is left** (FLAME layer 10; load ÷ LB, median over all calls):

| Training of the pool | 64 GPUs | 32 GPUs |
|---|---|---|
| sample-split, R = 16 / 32 / 64 / 128 (one pass of work each) | 1.24 / 1.18 / 1.18 / 1.18 | 1.19 / 1.19 / 1.19 / 1.19 |
| R = 32 full rounds on the whole previous call (32 passes) | 1.18 | 1.19 |
| R = 64 full rounds | 1.17 | 1.19 |
| hindsight: trained on the call itself (not deployable; = in-call rounds) | 1.14 | 1.06 |

- Sample-split with R = 32 is as good as 32 full rounds: more training work buys nothing.
- The gap between next-call and hindsight (4% at 64 GPUs, 12% at 32) is the price of planning a
  call before seeing it: the pool is fitted to the previous call's tokens and the fresh call's
  loads fluctuate around their means. In-call rounds would recover it but cost R planning passes.

**F13. Uniform traffic (the MoX paper's model): MoX-T is a few percent behind MoX there.**
K = 8, 4 experts per GPU, load ÷ floor, median over 12 (T=1024) or 8 (T=5120) calls:

| | 16 GPUs | 32 GPUs | 64 GPUs |
|---|---|---|---|
| T = 1024: MoX fixed / MoX η=0.25 / MoX-T | 1.05 / 1.05 / 1.12 | 1.12 / 1.12 / 1.19 | 1.40 / 1.37 / 1.42 |
| T = 5120: MoX fixed / MoX η=0.25 / MoX-T | 1.03 / 1.03 / 1.07 | 1.11 / 1.10 / 1.14 | |
| T = 1024, MoX-T trained in hindsight | | 1.12 (= MoX) | |

- With hindsight training MoX-T equals MoX, so the deficit is not a weaker plan. It is the noise
  of deciding every token independently of the others (F4): ≈ 6% at T=1024, 2–3% at T=5120.
  MoX's per-source counters see the realised traffic of the call; no parallel planner can.
- This is the honest cost of full parallelism, and it shrinks with the batch size.

**F14. Which builder inside the pipeline** (sample-split R=32, train and plan with the same one):

| Builder | FLAME L10, 64 GPUs (÷LB) | copies vs MoX | Qwen3-30B, 64 GPUs (÷floor) |
|---|---|---|---|
| shortest-path tree (unicast-like) | | | 1.37 |
| TM greedy / + polish | 1.33 / 1.31 | +6.9% / +5.9% | 1.14 / 1.14 |
| lookahead greedy / + polish | 1.20 / 1.20 | +2.2% / +2.0% | 1.16 / 1.15 |
| **safe-first lookahead greedy** / + polish | **1.19** / 1.18 | +0.7% / +0.7% | 1.15 / 1.14 |
| hop-lookahead (HL: link costs + hop distances only, no price tables) | 1.21 | | 1.18 |

- The polish pass buys nothing in the pipeline: dropped. Safe-first is worth 1–2% and makes the
  builder cheaper. Plain TM is as good on skew-dominated traffic but loses 10% where relays are
  many (one expert per GPU).
- HL needs no all-pairs price tables (so no shortest-path computation in the trainer and a kernel
  shaped like the existing GPU planner) and is 0–3% behind. Candidate for the GPU kernel.

**F15 (bug found and fixed, 2026-12-27 afternoon). Ties must be broken by a hash of the token,
never by node order.** The first safe-first rule attached qualifying destinations in increasing
node number, so low-numbered destinations always became the parents of high-numbered ones and the
links u→v with u<v carried most relay traffic. The pool had been compensating for this. Now: among
qualifying destinations the cheapest tree arc wins, and exact ties (in both rules) are broken by
a hash of (token, arc). Effect:
- One uniform cost table ("flat" = no pool, no counters; essentially a counter-free MoX with unit
  weights) went from 3.7–14× the floor to: 1.21 (uniform, 32 GPUs; MoX 1.12, MoX-T 1.20),
  1.62 (uniform, 64 GPUs; MoX-T 1.43), **1.30 on the degree-64 graph hgx128 with uniform traffic
  (MoX 1.41, MoX-T 1.47)**, but 2.2–7.3 on real traces (MoX-T 1.15–1.6): it has no tax-for-balance.
- MoX-T itself changed by less than 1% on FLAME and Qwen. The suites F11/F14 were run before the
  fix and are to be rerun for the record.
- Results before the fix that involve "flat" (first scale suite) are void.

**F16. Theory note** (`theory/moxt_theory.pdf`, 10 pages, written by a subagent and to be checked by
a human; every citation there is marked read / abstract / secondary / not verified):
- *Why a pool*: any rule that gives every token type one tree under one price vector is a factor
  d off on d parallel routes; uniform tie-breaking is 3/2 off with capacities 1 and 2, and 4/3 off
  on a 5-node unit-capacity instance. A pool of R vectors needs R ≥ d/(1+ε) on the first instance,
  i.e. **the pool size must grow with the number of parallel routes** (matches F17 below).
- *Main theorem* (sample-split trainer, stationary traffic, gains clipped at a fixed width V):
  with probability ≥ 1−δ the pool policy's expected loads satisfy
  max ≤ (1+ε)²·ρ·λ*_P + 4V·ln(2m/δ)/(εR) + (clipping bias), ρ the builder's aggregate
  approximation factor. The next call's realised load adds √(2μ ln(m/δ')) + (2/3) ln(m/δ'),
  and drift between calls adds (1 + (1+ε)²ρ)·Δ(P, P').
- *Honest limits*: the bound is vacuous at R = 32 (it needs R in the thousands for 1.4×); it
  explains the design, not the measured 1.1–1.3. The code's running-max width, the lookahead
  builder (only ≤ k× per token is provable; plain TM is aggregate 4-good) and correlated tokens
  within a sequence are outside the theorem.
- *Design changes it asks for*: (1) a width fixed before training with clipped gains instead of the
  running maximum; (2) disjoint slices, cut as contiguous blocks when consecutive tokens are
  correlated; (3) train and plan with the same deterministic builder, and report an exact-oracle
  dual certificate. (1) and (2) are implemented as options `fixw` and `block` (to be tested).

**F17. Degree 64 (hgx128: 128 GPUs, 64 links each, diameter 2).** Per-link loads are small here
(130–280 copies per call), so everything is noisier. Load ÷ floor, medians:

| | MoX fixed | flat (1 uniform table, hashed ties) | MoX-T (split, R=32) | MoX-T, 4 past calls | MoX-T, 32 full rounds | hindsight (32 full rounds on the call itself) |
|---|---|---|---|---|---|---|
| uniform, T=1024 (≈130 copies per link) | 1.41 | **1.30** | 1.47 | 1.50 | 1.38 | 1.24 |
| Qwen3-30B sequences, T=2048 (≈280 per link) | 2.43 | 7.3 | 1.60 | **1.50** | 1.59 | 1.15 |

- On real traffic MoX-T is still far ahead of MoX (1.5–1.6 vs 2.4), but it is far from its own
  hindsight (1.15). Each GPU holds one sequence, and which experts that sequence favours changes
  from call to call; with so few copies per link this call-specific part dominates. At degree 8 the
  same gap is 4–12% (F12).
- On uniform traffic there is nothing to learn, and a pool fitted to 130 copies per link is fitted
  to noise: one uniform table with hashed ties is best. Smaller ε does not help (1.47–1.51): prices
  that are almost equal break ties deterministically per table, which is worse than hashing.
  Rounding prices to a grid (ties within e^δ, δ = 0.05–0.5) does not help either (1.47–1.50): the
  training noise in log-price (±0.5) is as large as any useful δ.
- **Guard** (`guard=1`): plan every call in the background with the flat table too and deploy
  whichever of the two did better on the previous call. Results in F19.
- The pool-size bound of the theory note (R ≥ number of parallel routes) is a second reason the
  pool is weak here: 32 tables against 64 links per node.

**F18 (negative). Cheap in-call adaptation does not recover the hindsight gap.**
- *Source-local waves* (`Waves`, spec `MW`): plan the call in K waves; after each wave a source
  raises the cost of the links its own tokens have loaded so far (what MoX's counters do, in K
  parallel batches). Qwen on hgx128: K = 2 / 4 / 8 give 1.56–1.86 against 1.63 for K = 1. No gain:
  the imbalance is created by many sources together, and no source can see it alone.
- *All-reduce waves* (`GWaves`, spec `MG`): the same with the global loads so far (one all-reduce
  per wave). K = 2–8 give 8–32× the floor: one common correction applied to all pool vectors makes
  the next wave herd onto the links that were empty. Multiplicative weights needs many small
  rounds (32 in hindsight); 2–8 large ones oscillate, as the feasibility study found (19 ↔ 224).
- So the hindsight gap is the price of one planning pass per call; closing it needs tens of
  in-call rounds, which the 200 µs kernel rules out.

**F19. ASTRA-sim confirms the proxy for MoX-T trees** (`astra_confirm.py`, `results/astra/`;
FLAME, call 5, one MoE block: dispatch, expert compute, combine on the reversed trees):

| Case | Max load MoX → MoX-T (ratio) | Simulated dispatch time ratio | MoE block ms MoX → MoX-T (ratio) |
|---|---|---|---|
| 16 GPUs, T=1024, layer 10 | 750 → 770 (1.027) | 1.027 | 2.477 → 2.512 (1.014) |
| 32 GPUs, T=1024, layer 10 | 1066 → 983 (0.922) | 0.922 | 3.171 → 2.988 (0.942) |
| 32 GPUs, T=1024, layer 14 | 1256 → 1101 (0.877) | 0.876 | 3.580 → 3.318 (0.927) |
| 32 GPUs, T=2048, layer 10 | 2144 → 1979 (0.923) | 0.923 | 6.378 → 6.006 (0.942) |

- Simulated dispatch time ÷ (max load × 1.147 µs) is within 0.12% for both planners; the time
  ratio and the max-load ratio agree within 0.1% (dispatch) and 0.33% (MoE block minus compute).
- MoX-T's trees are deeper at 16 GPUs (mean copy depth 2.00 vs 1.64) with no effect on agreement
  (the simulator charges 500 ns per hop; a real relay hop costs more: see the limits in §7).
- Expert compute is 20–30% of the block here, so an 8–12% lower busiest link is 6–7% less MoE time.
- At 16 GPUs and T=1024 MoX-T is 2.7% worse than MoX on this call (small batch, 4 experts per GPU:
  little co-selection structure left, and the parallel-planning noise of F13).

**F20. Other topologies, uniform traffic** (4 experts per node, top-8, T=1024, 5 calls;
load ÷ certified LB = max(floor, exact-oracle LP dual); `suite_topo.sh`):

| Topology (nodes, degree, diameter) | MoX fixed | flat | **MoX-T** | MoX-T, HL planner | MoX-T + guard |
|---|---|---|---|---|---|
| Slim Fly (50, 7, 2) | 1.06 | 1.09 | 1.13 | 1.13 | 1.09 |
| expander (64, 16, 2) | 1.11 | 1.24 | 1.22 | | 1.23 |
| Dragonfly (114, 8, 3) | 1.31 | 1.52 | **1.27** | 1.29 | 1.27 |
| torus 4×4 (16, 4, 4) | n/a | 1.06 | 1.07 | | 1.08 |
| torus 4×8 (32, 4, 6) | n/a | 1.25 | 1.15 | **1.13** | 1.15 |
| torus 4×4×4 (64, 6, 6) | n/a | 1.23 | 1.18 | **1.14** | 1.18 |
| hypercube (64, 6, 6) | n/a | 1.25 | 1.15 | **1.12** | 1.15 |

- MoX-T runs unchanged on every topology, including the tori and the hypercube where V5.5 does
  not work at all, and is within 7–18% of the LP bound there with one planning pass (the earlier
  study needed 32 in-call rounds of the exact oracle for 8–13%).
- Dragonfly: better than MoX (1.27 vs 1.31), because global links can be relieved by paying tax.
- On small-diameter graphs with uniform traffic there is nothing for prices to learn, and MoX's
  counters win by 3–10% (the parallel-planning noise, larger at degree 16 where links carry fewer
  copies). The guard recovers the flat planner where that is better.
- The kernel-shaped HL planner is 2–3% better than the reference planner on tori and the
  hypercube (it wastes fewer copies on long routes: 1.8% above the minimum copy count on the 3D
  torus against 4.1%), equal on Slim Fly, 1% worse on Dragonfly, and clearly worse on BoardFly
  (F21). Neither planner dominates; on expanders they are within 0–6% (F11, F24, F25).

**F21. BoardFly-256** (32 groups × 8 boards, cables of capacity 1 or 2; `suite_topo.sh`):

| Traffic | floor | certified LB | flat | **MoX-T** | MoX-T, 32 full rounds |
|---|---|---|---|---|---|
| uniform, 4 experts per board, T=256 | 134 | 288 (2.14× floor) | 1.65× LB | **1.54× LB** | 1.52× LB |
| uniform, 4 experts per board, T=1024 | 521 | 1,177 (2.26× floor) | 1.54× LB | **1.39× LB** | |
| DeepSeek-R1 prefill, 1 expert per board, T=512 | | (floor only) | 3.66× floor | **1.13× floor** | |

- For reference, the earlier study on its file traffic at T=256 had V5.5 at 1.71× LB, RA-V5.5
  (16 in-call rounds) 1.68 and in-call RA-Steiner (32 rounds) 1.45, with the LP optimum somewhere
  in [1, 1.35]× LB. MoX-T's single pass lands between them: pricing lets it pay tax to relieve the
  inter-group cables, which V5.5 cannot do. (Different traffic sample, so compare with care.)
- On the skewed DeepSeek traffic the busiest links are those into the hot boards, and MoX-T is
  within 13% of the in-degree floor.
- Uniform, T=256, further variants: the kernel-shaped HL planner is clearly worse here, 1.68× LB
  (its far-destination rule steps along hop-shortest directions and cannot take a cheaper longer
  route); hindsight training with 32 full rounds reaches 1.44× LB, so 1.54 is close to what this
  builder can do at this batch size. **On BoardFly use the reference planner, not HL.**
- The V5.5 C port stops at 128 nodes, so MoX itself was not rerun here.

**F22. Batch size** (64 GPUs, load ÷ floor, median over 24 / 16 calls; `suite_tsweep.sh`):

| Tokens per GPU | FLAME L10: MoX / MoX-T | Qwen3-30B L20: MoX / MoX-T |
|---|---|---|
| 256 | 2.09 / 1.62 | 2.01 / 1.34 |
| 512 | 2.35 / 1.57 | 1.98 / 1.27 |
| 1024 | 2.35 / 1.51 | 1.99 / 1.19 |
| 2048 | 2.41 / 1.49 | 1.91 / 1.15 |
| 4096 | 2.66 / 1.45 | |

- MoX-T keeps a 22–45% lower busiest link down to 256 tokens per GPU. Its own gap to the floor
  grows as batches shrink (fewer copies per link: noisier training and noisier calls).
- Training on the last 4 calls instead of the last one (`hist=4`) helps slightly on the stationary
  Qwen stream (1–2%; 6% at degree 64, F17) and hurts on FLAME, where consecutive calls can be
  1,100 training iterations apart (1.58 vs 1.51 at T=1024). Default stays: the previous call.
- A pool trained once on the first call and never again is 2.5% worse than retraining every call
  on Qwen (1.18 vs 1.15 over 16 calls); retraining every 4th call 1.17. The trainer can be lazy.

**F23. Tree shape: MoX-T pays at most a few percent more copies and its trees are shallower**
(`depth_probe.py`; one call each):

| Case | Planner | busiest link ÷ floor | copies per destination | mean copy depth (hops) | deepest copy: mean / 99th pct / max |
|---|---|---|---|---|---|
| FLAME L10, 64 GPUs | MoX | 1.56 | 1.390 | 3.18 | 5.2 / 8 / 11 |
| | MoX-T | 1.33 | 1.399 | 2.81 | 4.5 / 7 / 10 |
| Qwen3-30B L20, 64 GPUs | MoX | 1.83 | 1.289 | 3.25 | 5.3 / 8 / 11 |
| | MoX-T | 1.22 | 1.342 | 2.96 | 4.9 / 8 / 10 |
| FLAME L10, 32 GPUs | MoX | 1.37 | 1.136 | 2.54 | 4.1 / 6 / 8 |
| | MoX-T | 1.23 | 1.138 | 2.38 | 3.8 / 6 / 7 |

- The gain is not bought with tax: +0.1% to +4% copies. It comes from choosing different relays,
  and from paying a relay copy exactly where a free relay would create a funnel.
- Trees are 6–12% shallower on average, so per-hop relay latency (which the analytical proxy
  ignores) does not work against MoX-T. (At 16 GPUs, F19, they were deeper: 2.00 vs 1.64.)

**F24. Real inference traces and controls** (`suite_traces.sh`; expander, degree 8; load ÷ floor,
median over calls; the floor is a lower bound, so the MoX-T column bounds its gap to optimal):

| Traffic | GPUs | MoX fixed | MoX η=0.25 | flat | **MoX-T** | MoX-T, HL planner |
|---|---|---|---|---|---|---|
| Qwen3-30B sequences, layer 7 | 64 | 2.29 | 2.27 | 2.50 | **1.11** | 1.13 |
| layer 20 | 64 | 1.91 | 1.87 | 2.22 | **1.15** | 1.18 |
| layer 34 | 64 | 1.32 | 1.29 | 1.48 | **1.13** | 1.14 |
| layer 47 | 64 | 1.63 | 1.60 | 2.00 | **1.12** | 1.14 |
| DeepSeek-R1 prefill, first kept layer | 64 | 1.47 | 1.42 | 1.71 | **1.06** | 1.09 |
| middle layer | 64 | 1.17 | 1.14 | 1.32 | **1.10** | 1.11 |
| last layer | 64 | 1.62 | 1.52 | 1.92 | **1.11** | 1.14 |
| Qwen3-30B, layer 20 | 128 | 2.09 | 2.07 | 3.10 | **1.10** | 1.16 |
| Qwen3-30B, layer 47 | 128 | 1.93 | 1.88 | 2.22 | **1.12** | 1.20 |
| DeepSeek-R1 prefill, middle layer (T=512) | 128 | 1.43 | 1.31 | 1.59 | **1.10** | 1.12 |
| *Controls: experts redrawn independently per token (no co-selection)* | | | | | | |
| Qwen3-30B layer 20, resampled | 64 | 1.70 | 1.61 | 2.07 | **1.16** | 1.16 |
| DeepSeek-R1 middle layer, resampled | 64 | 1.12 | 1.10 | 1.28 | 1.11 | 1.10 |
| FLAME layer 10, resampled | 64 | 1.38 | 1.37 | 1.73 | 1.34 | 1.34 |
| *Uniform traffic, 4 experts per GPU* | | | | | | |
| T=1024 | 16 | 1.05 | 1.05 | 1.09 | 1.13 (guard 1.10) | 1.11 |
| T=1024 | 32 | 1.12 | 1.12 | 1.21 | 1.20 | 1.20 |
| T=1024 | 64 | 1.40 | 1.38 | 1.62 | 1.43 | 1.41 |
| T=5120 | 16 | 1.03 | 1.03 | 1.05 | 1.07 (guard 1.06) | 1.08 |
| T=5120 | 32 | 1.11 | 1.10 | 1.18 | 1.13 | 1.13 |

- On every real trace MoX-T is within 6–15% of the floor at 64 and 128 GPUs; MoX is 17–129% above.
- The floor is nearly tight on these traces: trained in hindsight the same planner reaches
  1.03–1.05× the floor (Qwen layer 20, DeepSeek two layers; tag `_lb`), so the optimum is at most
  5% above the floor and MoX-T's deployable 1.06–1.15 is 5–10% above its own hindsight. (The LP
  dual at the pool's mean price is only 0.45–0.65× the floor here and adds nothing.)
- **Popularity skew alone is enough**: on the resampled Qwen traffic (no co-selection) MoX is still
  1.70 and MoX-T 1.16. MoX's weights cannot move traffic off the links into a hot GPU's neighbours
  without paying tax; prices can.
- Where the MoX paper's assumptions hold (uniform traffic, or DeepSeek/FLAME resampled), the two
  are within a few percent: MoX-T is 0–4% better on the resampled traces and 2–8% worse on
  uniform traffic (the parallel-planning noise; the guard recovers part of it at 16 GPUs).

**F25. Scale and degree** (`suite_scale.sh`, after the tie fix; load ÷ floor, median over calls.
"rr" = random regular graph, "hgx" = the repo's degree-64 diameter-2 graphs. MoX's C port stops at
128 nodes. From 512 nodes only the kernel-shaped planner was run. With uniform traffic on large
sparse graphs the floor is loose, because relays lift the mean load well above it):

| Nodes, graph (degree) | Traffic | MoX fixed | flat | MoX-T | MoX-T, HL planner | with guard |
|---|---|---|---|---|---|---|
| 128, expander (8) | Qwen3-30B L20 / L47 | 2.09 / 1.93 | 3.10 / 2.22 | **1.10 / 1.12** | 1.16 / 1.20 | 1.10 / 1.13 |
| | DeepSeek-R1, T=512 | 1.43 | 1.59 | **1.10** | 1.12 | 1.10 |
| | uniform, T=1024 | 1.78 | 2.22 | 1.75 | 1.72 | 1.75 |
| 128, rr (16) | Qwen3-30B L20 | 2.76 | 3.26 | **1.17** | 1.15 | 1.19 |
| | DeepSeek-R1, T=512 | 1.82 | 2.15 | **1.18** | 1.18 | 1.18 |
| | uniform, T=1024 | 1.46 | 1.70 | 1.52 | 1.49 | 1.52 |
| 128, hgx (64) | Qwen3-30B L20 | 2.43 | 7.3 | **1.60** | 1.64 | 1.61 |
| | DeepSeek-R1, T=512 | 1.77 | 4.8 | **1.65** | 1.69 | 1.65 |
| | uniform, T=1024 | 1.41 | **1.30** | 1.47 | 1.49 | 1.30 |
| 256, rr (16) | DeepSeek-R1, T=512 | n/a | 2.10 | **1.15** | 1.21 | 1.15 |
| | uniform, T=1024 | n/a | 1.92 | 1.78 | 1.77 | 1.78 |
| 256, hgx (64) | DeepSeek-R1, T=512 | n/a | 3.19 | **1.45** | 1.43 | 1.45 |
| | uniform, T=1024 | n/a | **1.48** | 1.65 | 1.65 | 1.50 |
| 512, hgx (64) | uniform, T=1024 | n/a | **1.70** | | 1.80 | 1.70 |
| 1,024, hgx (64) | uniform, T=1024 | n/a | **1.86** | | 2.03 | 1.89 |
| 1,024, rr (16) | uniform, T=1024 | n/a | 2.39 | | **2.19** | 2.19 |

- The same code plans 16 to 1,024 nodes and degree 4 to 64 (F20 has degree 4–7); nothing in the
  planner depends on the degree or the diameter. The reference planner needs R all-pairs tables
  (32 × n² entries: 270 MB at n = 1,024, the reason it was not run there); the kernel-shaped planner
  needs only R × (number of links) costs and one n × n byte table of hop distances.
- Degree 8–16, real traces: 1.10–1.18× the floor at 128–256 GPUs, MoX 1.4–2.8×.
- Degree 64: per-link loads are 70–280 copies per call, and MoX-T is 1.45–1.65 on real traces
  (MoX 1.8–2.4). On uniform traffic the flat table wins and the guard selects it.
- Measured CPU cost of the kernel-shaped planner at 1,024 nodes (1.05 M tokens per call, 6 laptop
  threads): about 5 s per pass at degree 64 (27 µs per token per thread) and 1.4 s at degree 16
  (8 µs). At degree 8 and 64 nodes it is 2–4 µs per token per thread (F3).

**F26. GPU kernel of the planner, timed on the V100** (benchmark repo
`claude-connectx-relay-msgrate-benchmark`, branch `mox-next`, `mox_planner/`: `--algo hl`,
`HL_NOTES.md`, `run_hl.sh`, raw output `results/v100_hl_2026-12-27.txt`; written and run by a
subagent). The kernel-shaped planner (F14) was ported into the existing benchmark, one thread per
token, a pool of 32 cost tables, table = token position mod 32.
- **Correct:** GPU output equals a CPU reference edge for edge on every source for 16d8, 32d8, 64d8
  and 16d4 (655,360 tokens, T = 5120, K = 8), also with tie-heavy cost pools; the reference equals
  the lab's `pg_plan_hl` on 1.4 M tokens.
- **Time** (in-kernel span for one source's 5,120 tokens, median µs, warm Quadro GV100; each
  kernel at its best tokens-per-warp):

  | Topology | existing counter-free V5.5 kernel (`mox`) | new planner (`hl`) | ratio |
  |---|---|---|---|
  | 16 ranks, degree 8 | 23.6 | 46.9 | 1.99 |
  | 32 ranks, degree 8 | 41.0 | 47.1 | 1.15 |
  | 64 ranks, degree 8 | 104.5 | 53.2 | 0.51 |

- The new planner's pass costs about 50 µs on this GPU at every size tested; the existing kernel
  grows with the rank count. So full parallelism costs no extra planning time at 32 ranks and less
  at 64. The lookahead scoring of rule b is 65–77% of the loop; without it (different trees) the
  kernel is 24–35% faster.
- These spans are well below the ~200 µs the project had on record for a planning pass. The
  GV100 idles at a low clock and the first rows of a cold run are 15–30% slow; the agent added a
  warm-up option. Which kernel, GPU and conditions the 200 µs referred to is not recorded.
- Limits of this kernel: ≤ 64 ranks, degree ≤ 8, K ≤ 8, diameter ≤ 3 (a comment in the source
  says what must change). With exactly equal costs every decision takes the slow tie path
  (~220 µs at 64 ranks): train or perturb the tables so that ties are rare.
- V100 usage note: about 11 minutes of GPU time in total, including about 2.5 minutes in which
  three runs of a faulty first version spun until their 55 s timeouts. No other process was on
  the GPU at any check; `~/mox_planner_hl` (15 MB) was left there, nothing else touched.

**F27. Two more flagship-model traces** (ISCA set, fetched late: Kimi-K2 390k and Qwen3-235B 256k
real prefill tokens, 8 layers each; only 4–6 calls per case, so treat as indications; expander,
degree 8, load ÷ floor):

| Trace | GPUs (experts per GPU) | MoX fixed | MoX η=0.25 | **MoX-T** | MoX-T, HL planner |
|---|---|---|---|---|---|
| Qwen3-235B, layers 13 / 53 / 80 | 64 (2) | 3.35 / 1.88 / 2.54 | 3.35 / 1.83 / 2.52 | **1.19 / 1.15 / 1.16** | 1.15 / 1.10 / 1.15 |
| Qwen3-235B, layer 53, T=512 | 128 (1) | 1.27 | 1.22 | **1.12** | 1.11 |
| Kimi-K2, layers 9 / 35 / 52 | 64 (6) | 1.18 / 1.22 / 1.15 | 1.17 / 1.17 / 1.12 | 1.13 / 1.12 / 1.16 | 1.13 / 1.15 / 1.17 |
| Kimi-K2, layer 35, T=512 | 128 (3) | 1.31 | 1.21 | **1.16** | 1.15 |

- Qwen3-235B is the model whose expert popularity the MoX paper used. With its real per-token
  routing MoX is 1.9–3.4× the floor at 64 GPUs; MoX-T 1.15–1.19×.
- Kimi-K2 with 6 experts per GPU is the mild case (like DeepSeek's middle layers): MoX is already
  within 15–22% of the floor and MoX-T gains 0–8%; on one layer it is 1% behind.
- Pattern over all traces: the fewer experts per GPU and the more skewed or co-selected the
  routing, the larger MoX's loss and MoX-T's gain.

**F28 (limit, found 2026-12-27 evening while answering a question). Abrupt traffic changes cost
MoX-T one bad call.** In the FLAME runs consecutive checkpoints are 1,100 training iterations
apart, so every fourth call is the first after a jump, and calls 8 and 12 enter and leave the
routing collapse of checkpoint 3300. Load ÷ LB over the suite's layers (median, range):

| Call | 32 GPUs: MoX-T / MoX fixed / MoX η=1 | 64 GPUs: MoX-T / MoX fixed / MoX η=1 |
|---|---|---|
| inside a checkpoint (tables trained on a call of the same checkpoint) | 1.17 | 1.17 |
| first call after an ordinary 1,100-iteration jump | 1.22 (1.15–1.92) / 1.43 / 1.38 | 1.34 (1.20–2.25) / 1.84 / 1.92 |
| call entering the collapse | **3.29 (2.12–4.22)** / 2.66 / 2.70 | **4.26 (3.37–4.46)** / 3.16 / 3.42 |
| call leaving the collapse | **2.46 (2.08–2.77)** / 1.46 / 1.70 | **3.13 (2.67–3.21)** / 1.80 / 1.99 |

- Ordinary drift over 1,100 iterations costs 5–17 points for one call and MoX-T stays ahead of MoX.
- When the routing changes completely from one call to the next, tables trained on the old
  traffic are worse than MoX's neutral weights for that one call (by 25–70%); the next call is
  fine again because the tables are retrained. This is the drift term of the theory, visible.
- In real training consecutive calls are one iteration apart, not 1,100, so jumps of this size
  should be rare; a genuine sudden collapse would still cost one call. No detector can help the
  first call (it is planned before its traffic is seen). A cheap mitigation, untested: mix a few
  neutral (uniform-cost) tables into the pool so that part of the traffic is always planned
  without assumptions.
- Earlier statements that MoX-T is unaffected by the collapse (F8) were wrong and are corrected.

## 6. Experiment log and how to reproduce

All from this folder with `../../../.venv-mox/bin/python`; every run prints load ÷ floor per call
and merges into `results/<instance>_<graph><tag>.json`; `summ.py <file> [--ref ...]` summarises.
Method specs: `mox`, `moxu<eta>`, `MT` (MoX-T), `MT:train=hl:plan=hl` (kernel-shaped planner),
`MT:R=1` (flat: one uniform table), `MT:guard=1`, `MT:same=1` (hindsight), `MT:hist=4`,
`MT:split=0:stride=1` (full rounds), `MT:lb=1` (adds the exact LP bound), `B:oracle=exact|sf`,
`Q:beta=8`, `MW:K=4` / `MG:K=4` (in-call waves).

| Suite / script | What | Findings |
|---|---|---|
| `xp.py --inst flame:layer_10 --G 32 --methods mox moxu1 B:oracle=exact` | lab validation against the committed study | exact match |
| scratch `oracle_test.py`, `pool_probe.py` (not kept) | builders vs exact oracle; oracle swap on a fixed pool | F3, F5 |
| `suite_flame.sh` + `report_flame.py` | FLAME-1.7B, 10 layer × size cases, 44 calls | F11 |
| `suite_traces.sh` | Qwen3-30B, DeepSeek-R1 at 64/128 GPUs; resampled controls; uniform | F9, F13, F24 |
| `suite_tsweep.sh` | tokens per GPU 256–2048 | F22 |
| `suite_scale.sh` | 128–1,024 nodes, degree 8/16/64 | F17, F25 |
| `suite_topo.sh` | Slim Fly, Dragonfly, tori, hypercube, BoardFly, with LP bounds | F20, F21 |
| `astra_confirm.py --G 32 --T 1024 --layer layer_10 --call 5` | ASTRA-sim vs proxy | F19 |
| `depth_probe.py flame:layer_10 expander64 64 4096` | tax and depth of trees | F23 |
| ad-hoc `xp.py` runs (tags `_builders`, `_keep`, `_thy`, `_tie`, `_waves`, `_diag`, `_knobs`) | builder choice, pooling/staleness, theory variants, tie fix, in-call waves, degree-64 diagnosis, knob sweep | F8, F12, F14–F18, F22 |
| `../../../../claude-connectx-relay-msgrate-benchmark/mox_planner` (`--algo hl`) | GPU kernel on the V100 | F26 |

Run times on this laptop (4 threads): a FLAME case at 64 GPUs with MoX + MoX-T about 1–2 minutes;
`suite_flame.sh` 15 minutes; `suite_traces.sh` 25; `suite_topo.sh` 40 (exact bounds); the degree-64
cases at 1,024 nodes several minutes each.

## 7. Open questions, limits and suggested next steps

1. **The hindsight gap.** A pool trained on the call itself is 4–12% better at degree 8 and ~30%
   at degree 64 (F12, F17). Two cheap in-call schemes failed (F18). What is left: (a) tens of
   in-call rounds if a planning pass ever drops to ~10 µs; (b) placing sequences on GPUs so that
   per-GPU traffic is more alike from call to call; (c) accepting it.
2. **Uniform traffic and small loads.** MoX's counters are 2–8% better on uniform traffic, more
   at degree 16 (10%). A parallel planner cannot see the call's realised traffic; the theory note
   (§7) has the lower bound for private randomisation. The guard (flat table when it did better
   on the previous call) is a crude but effective protection; a trainer that only moves prices
   where the evidence is significant would be the principled version (not built).
3. **Start-up.** The first call uses tables trained on uniform-random tokens (poor on skewed
   traffic: 2.1× on Qwen). Use MoX's trees, or a pool saved from an earlier run, for call 0.
4. **Theory vs practice.** The proven bound needs R in the thousands; R = 32 works. The lookahead
   builder has no worst-case constant beyond k; plain TM has an aggregate 4. The code uses a
   running-maximum width; the theorem's fixed width with clipping costs 4–5% on Qwen (1.20 vs
   1.15) and nothing on FLAME (F16, tag `_thy`). Slicing by contiguous blocks instead of mod R,
   which the proof prefers for correlated tokens, is as good or 1% better.
5. **Relay hop latency and planning time are not in the proxy.** MoX-T's trees are not deeper
   than MoX's at 32–64 GPUs (F23), and its planning pass is one pass like counter-free MoX (F26).
6. **Trainer placement.** Decentralised (each rank plans its slice, 32 background all-reduces of
   m integers) or central (gather about 8 bytes per token once). Not built; only the cost is
   estimated (§0). With the kernel-shaped planner the trainer needs no shortest-path tables.
7. **Not done:** more than a few calls of Kimi-K2 and Qwen3-235B (F27); co-selection-aware expert
   placement (design.md §13 idea 2), which is complementary; top-k 10/12; a full MoE-block
   simulation at 64+ GPUs (memory); an optimum bracket for the Qwen and DeepSeek calls (the floor
   was used as the bound, which is conservative for MoX-T's gap).

## 8. Pitfalls

- A cheapest path to a relay can run through the destination being attached; the commit step must
  walk the path first and add the last arc only if the destination is still outside the tree
  (otherwise the "tree" has a cycle and the polish pass never terminates).
- **Tie-breaking by node order skews relay traffic** (F15). Any "first found" rule in a builder is
  suspect; break exact ties by a hash of (token, arc).
- **Do not thin an MWU trajectory** (F8): consecutive price vectors balance each other.
- Train and plan with the same builder (F6); a pool trained with the exact oracle is worse when
  deployed with a fast one than a pool trained with the fast one.
- Sample-split slices need enough copies per link per slice (tens). At degree 64 with ~130 copies
  per link per call they are noise (F17): use more calls or full rounds there.
- `tail` on a pipeline hides output until the command ends; long runs should write to a file.
- The lab's `MoX` (C port of V5.5) handles at most 128 nodes and drops destinations more than
  3 hops away (expander128 has diameter 4), so its loads are slightly undercounted there.
- Thread budget on the laptop: every `xp.py` takes `--threads`; suites take `TH=`. Two suites at
  4 threads each is the limit.
