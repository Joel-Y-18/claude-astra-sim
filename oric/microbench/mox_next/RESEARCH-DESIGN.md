# MoX-next: research log and knowledge base

Branch `mox-next` of `claude-astra-sim` (off `routing-baselines`). Folder `oric/microbench/mox_next/`.
Started 2026-12-27. Written for the user and for any agent that resumes this work.
Earlier knowledge: `../routing_baselines/design.md` (read §0, §4, §5, §9.10–§9.15 first) and the
notes in `notes/` (digest of the guides and the GPU planner, trace survey, theory survey).

Contents: 1 goals · 2 setup and rules · 3 the lab (code) · 4 data · 5 findings (numbered, dated)
· 6 experiment log · 7 open questions and queue · 8 pitfalls.

---

## 1. Goals (from the user, 2026-12-27)

Improve MoX (multicast-tree routing of MoE expert-parallel traffic on direct-connect networks):

| # | Goal | Status |
|---|---|---|
| G1 | Fully parallel planning (one independent thread per token), minimal loss | done in the lab: MoX-T (F10); cost on uniform traffic 2–6% (F13); GPU timing open |
| G2 | Simpler, conceptually pleasing algorithm instead of a stack of heuristics | MoX-T: one tree rule + one training rule (F10) |
| G3 | Arbitrary degree; scale to 128+ GPUs and high-degree expanders | open |
| G4 | Fix the co-selection failure (MoX 1.9x the optimum on real FLAME routing) | done: 1.09–1.28× the optimum on FLAME (F11); 1.14× the floor on Qwen3-30B (F9) |
| G5 | A theoretical basis (in-call rounds are out: a planning pass takes ~200 us) | survey done; proof note being written (`theory/`) |
| G6 | Work on topologies other than random expanders (BoardFly converges poorly) | open |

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
| `pg.c` | C library, OpenMP over tokens. `pg_apsp`: all-pairs cheapest paths for V cost vectors. `pg_plan`: TM greedy ("nearest destination first") or shortest-path tree. `pg_plan_lg`: lookahead greedy with optional safe-first rule, soft-min sampling and polish (see §5 F3–F5). Built automatically into `build/libpg.so`. |
| `lab.py` | `Graph` (named graphs of the earlier studies, random regular), `Batch` (one call: sources and destination sets, in-degree floor, token striping), planners `Greedy`, `Exact` (Dreyfus–Wagner, also LP dual bounds), `MoX` (exact V5.5 port + its offline prior), instances `Flame`, `Isca`, `Uniform`. |
| `methods.py` | Across-call methods: `MoXFixed`, `MoXUpdated(eta)`, `Pool` (= algorithm B of design.md §9.15, generalised), `Quantal` (one price vector + randomised trees). |
| `xp.py` | Runner: `xp.py --inst flame:layer_10 --G 64 --methods mox moxu1 B:oracle=exact Q:beta=8`. Prints load ÷ in-degree floor per call, saves `results/<instance>_<graph>.json` (merged by call). |
| `fetch_isca2.py` | ISCA trace fetch (largest files first, 8 layers kept). |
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
| Qwen3-30B-A3B coding-agent trajectories | `../ra_training/data/isca2/qwen3-30b-swe/` | being fetched (agent): 1,536 windows × 2,048 consecutive tokens, 8 of 48 layers, 128 experts, top-8. Real long contexts, one sequence per GPU; individual uploader, CC-BY-4.0 |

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

- T is good from the second call on, also across the routing collapse at checkpoint 3300
  (calls 8–11), where every across-call learner of the earlier study got worse.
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
calls 4–43 of load ÷ LB; last two columns: the last call against its dedicated optimum bracket):

| GPUs | Layer | MoX fixed | MoX η=0.25 | MoX η=1 | B exact (earlier) | **MoX-T** | MoX-T ÷ MoX fixed | last call ÷ optimum: MoX fixed | MoX-T |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 02 | 1.39 | 1.37 | 1.37 | 1.53 | **1.11** | 0.85 | 1.43–1.49 | 1.11–1.16 |
| 32 | 06 | 1.59 | 1.55 | 1.54 | 1.45 | **1.14** | 0.73 | 1.63–1.67 | 1.09–1.11 |
| 32 | 10 | 1.45 | 1.40 | 1.37 | 1.45 | **1.19** | 0.83 | 1.44–1.49 | 1.20–1.24 |
| 32 | 12 | 1.39 | 1.37 | 1.35 | 1.40 | **1.17** | 0.84 | 1.41–1.46 | 1.10–1.14 |
| 32 | 14 | 1.73 | 1.70 | 1.70 | 1.44 | **1.22** | 0.73 | 1.71–1.78 | 1.14–1.19 |
| 32 | 18 | 1.43 | 1.33 | 1.32 | 1.53 | **1.21** | 0.86 | 1.36–1.43 | 1.16–1.21 |
| 64 | 02 | 1.75 | 1.71 | 1.68 | 2.06 | **1.16** | 0.71 | 1.71–1.81 | 1.12–1.18 |
| 64 | 06 | 1.45 | 1.37 | 1.31 | 1.50 | **1.17** | 0.83 | 1.44–1.47 | 1.12–1.15 |
| 64 | 10 | 2.17 | 2.08 | 2.05 | 1.49 | **1.19** | 0.56 | 2.00–2.10 | 1.10–1.16 |
| 64 | 14 | 2.45 | 2.27 | 2.28 | 1.76 | **1.22** | 0.50 | 2.43–2.58 | 1.20–1.28 |
| 32 | mean | 1.50 | 1.45 | 1.44 | 1.47 | **1.17** | 0.81 | | |
| 64 | mean | 1.96 | 1.86 | 1.83 | 1.70 | **1.18** | 0.65 | | |

- The busiest link is 19% lower than MoX at 32 GPUs and 35% lower at 64 GPUs, on every layer.
- MoX is 1.4–2.6× the optimum on these batches; MoX-T is 1.09–1.28×.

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

## 6. Experiment log

| Date | Experiment | Command / file | Outcome |
|---|---|---|---|
| 12-27 | Lab validation | `xp.py --inst flame:layer_10 --G 32 --methods mox moxu1 B:oracle=exact` | exact match with committed results |
| 12-27 | Builders vs exact | scratch `oracle_test.py` | F3 |
| 12-27 | B with fast oracle, shadow vs subsample | `xp.py --inst flame:layer_10 --G {64,32} --methods mox moxu1 B:oracle=sf B:oracle=sf:est=sub` | F1, F2 |
| 12-27 | Oracle swap on a fixed pool | scratch `pool_probe.py 32 layer_10 30 2` | F5 |
| 12-27 | Q: one price vector, soft-min trees | `xp.py ... --methods Q:beta=4 Q:beta=8 Q:beta=16 Q:beta=8:eta=1 Q:beta=0` | F7 (negative) |
| 12-27 | Hybrids and first T | `xp.py --inst flame:layer_10 --G 32 --methods B:oracle=exact:deploy=sf B:oracle=sf:deploy=exact T:train=exact:plan=sf:R=16 T:train=sf:plan=sf:R=32` | F6, F8 |
| 12-27 | E4: T sweep (R, sample, builder, ε, warm) | scratch `e4.sh` | F8 |
| 12-27 | Qwen3-30B and DeepSeek prefill, 64 GPUs | `xp.py --inst isca:qwen3-30b-swe:3 --G 64 --T 2048 --calls 12 ...`, `--inst isca:deepseek-r1:3 --G 64 --T 1024` | F9 |

## 7. Open questions and queue

1. Q: one mild price vector + soft-min tree sampling (running). Does it reach B-exact's quality
   without a pool or an exact oracle?
2. Why does B need extreme prices? Can the pool be built from mild prices?
3. Fully parallel noise: measure it; try stratified randomness.
4. Degree 16/64 and 128–1024 nodes (graphs exist: `generalized_expander/generated/hgx_degree64_optimized/`).
5. BoardFly (capacities 1 or 2; LP bound 1.81× the floor; bottleneck = inter-group cables).
6. Theory: the survey recommends B as "stochastic Dantzig–Wolfe with a certified pool"; a single
   deterministic response to one price vector provably cannot be near-optimal.

## 8. Pitfalls

- A cheapest path to a relay can run through the destination being attached; the commit step must
  walk the path first and add the last arc only if the destination is still outside the tree
  (otherwise the "tree" has a cycle and the polish pass never terminates).
- `tail` on a pipeline hides output until the command ends; long runs should write to a file.
