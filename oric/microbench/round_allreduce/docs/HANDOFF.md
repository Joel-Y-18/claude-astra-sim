# Round-allreduce MoE routing: handoff notes

Everything a new agent needs to continue this study. It condenses a long working
session. The compiled report is `../report/round_allreduce_report.pdf`, also copied to
`Outputs/round_allreduce_report.pdf` at the repository root.

## 0. In one paragraph

MoE dispatch on a direct-connect topology is a multicast per token. MoX (the repository's
canonical policy, called **V5.5**) routes each token on a greedy tree and balances relay
choices with per-link weights trained **offline** under a uniform traffic prior. Those
weights are a surrogate for the **multicast packing LP**: minimise the maximum relative link
load over distributions of trees per token. We optimise that LP **online** (per MoE call)
and **decentralised** (*round-allreduce*). In each of a few rounds, every rank builds trees
for its own tokens with the current link prices, and one all-reduce of the per-link loads
gives every rank the same new prices. There are two instantiations:

- **RA-Steiner** is a multiplicative-weights (MWU) algorithm with a Steiner-tree oracle. It
  provably converges, and every round certifies a lower bound.
- **RA-V5.5** is MoX's own weight update applied online to the call's real loads; the best
  round is kept.

**Main findings:**
- **Expanders:** RA-V5.5 beats RA-Steiner. On 16 nodes it reaches within 0.2% of a certified
  optimum. Its gain grows with size: about 9% at 64 nodes and 21% at 128 nodes in
  bottleneck load, vs V5.5.
- **BoardFly:** RA-Steiner wins, with a 15% lower bottleneck than V5.5, while RA-V5.5 gains
  only 1.8%.
- **ASTRA-sim:** RA-V5.5 is faster than V5.5 end to end in every configuration, all-reduces
  included. Planning time (not simulated) decides deployment.

## 1. Repository, branch and environment

- **Repositories:**
  - `Joel-Y-18/claude-astra-sim`, deep clone with all submodules; base branch `mlsynth`
    (`addb750`).
  - All work is on the local branch **`round-allreduce`**, not pushed. It holds about 26
    commits on top of `mlsynth`.
  - `Joel-Y-18/claude-mlsynth` is cloned next to it (`/home/user/joel-y-18/claude-mlsynth`)
    but was not needed.
- **Submodules:** they use SSH URLs, so first run
  `git config --global url."https://github.com/".insteadOf git@github.com:`, and the same
  for `gitlab.com`. The private MLSynth submodule (`extern/MLSynth`) cannot be cloned. The
  traffic matrices used are in `tlos+baton/mlsynth/distribution_files/`.
- **Dependencies:**
  - apt: `protobuf-compiler` (protoc 3.21.12), `texlive-latex-recommended`,
    `texlive-latex-extra`, `texlive-fonts-recommended` (lmodern), `latexmk`.
  - Python venv `/home/user/venvs/astra`: numpy, protobuf 4.21 (must match protoc),
    matplotlib, scipy, networkx.
  - A C compiler with OpenMP, for the exact oracle.
- **Build ASTRA-sim:** run `build/astra_analytical/build.sh -t congestion_aware` from the
  repository root.
- **Read first:**
  - The MoX paper (Cohen, Krebs, Amir, Silberstein, arXiv:2607.20220): its §2.3 states the
    LP, and its Eq. 6 is the weight update.
  - The user's `algorithm-guide.tex/.pdf`. It is not in the repository; ask the user. It
    describes V5.5 and its online specification.
  - `AGENTS.md`: read `tlos+baton/RESULTS_INDEX.md` before using any TLOS/BATON number. This
    study uses none; it produces its own results.
- **Network:** paper sites (numdam.org, arxiv.org, dimacs) are blocked from the container
  and from the web-fetch helper. Web search works, and the user can upload PDFs. The user
  supplied Baltz–Srivastav, the MoX paper, Jansen–Zhang and Grigoriadis–Khachiyan this way.

## 2. Code map (`oric/microbench/round_allreduce/`)

No existing repository file was modified. MoE traces come from the unchanged
`generalized_expander/gen_microbench_generalized.py`.

| File | Purpose |
|---|---|
| `ra_core.py` | `Case`, workload sampling (mirrors the generator), V5.5 wrapper (`route_v55`), RA-V5.5 (`run_ra_v55`, `v55_cost_update`), fast Steiner oracle (`SteinerOracle`: KMB on symmetrised prices vs directed SPT, FTPL variants), RA-Steiner (`run_ra_steiner`), history sampling, validation |
| `ra_traces.py` | BFS-tree four-phase all-reduce emission, Chakra trace writing, ASTRA-sim runner |
| `run_ra_eval.py`, `run_all.sh` | resumable ASTRA-sim driver (one JSON per case in `results/<group>/cases/`) and its matrix |
| `tune.py` | held-out tuning (seed `0x0badf00d`) of η, ε and σ for the ASTRA-sim study |
| `steiner_exact.c`, `steiner_exact.py` | exact directed Steiner-arborescence oracle (Dreyfus–Wagner, OpenMP, `#pragma omp simd` min-reductions), ctypes wrapper; builds into `build/` |
| `analytic_eval.py` | planner-only evaluation: max relative link load over N rounds for V5.5, RA-V5.5, RA-Steiner with the fast and the exact oracle, plus certified lower bounds; topologies `expander16/32/64/128`, `boardfly256`; results in `results/analytic/` |
| `run_analytic.sh`, `tune_exact.sh`, `tune_boardfly_eta.sh` | analytical matrix and held-out tuning |
| `make_report.py`, `make_analytic.py`, `extra_analysis.py` | figures, LaTeX tables and number macros (`report/generated/*.tex`) |
| `report/` | LaTeX source (`sections/*.tex`), figures and the compiled PDF |
| `docs/feasibility/` | the earlier theory/feasibility study (`REPORT.md`) and its Python MWU simulator (`mcp_sim.py`, with an exact DP and column-generation LP) |

**Reproduce:**
```bash
cd oric/microbench/round_allreduce
python tune.py --rounds 32 --etas 0.5 1.0 2.0 4.0 --eps 0.3 1.0 3.0 --sigmas 0.1 0.25
./tune_exact.sh && ./tune_boardfly_eta.sh && ./run_analytic.sh   # analytical (about 1 h on 4 cores)
WORK=/tmp/ra_work ./run_all.sh                                    # ASTRA-sim (several hours)
python extra_analysis.py && python make_report.py && python make_analytic.py
cd report && latexmk -pdf round_allreduce_report.tex
```
Report numbers are LaTeX macros generated from the results: `\val{key}` prints the signed
value and `\uval{key}` drops a leading "+". **Never hand-type numbers into the prose.** In
this session several hand-typed ranges turned out wrong when checked.

## 3. Algorithms as implemented

**V5.5 (MoX).**
- Policy `source_local_weighted_edge_balance_lookahead`.
- Greedy per-token tree: destinations are attached preferring relays that are themselves
  destinations (minimum bandwidth tax first). Ties are broken by per-source counters scaled
  by the link costs.
- Costs: `generalized_expander/weights/v5_5_mc1_t1000/selected/` (16d8, 32d8, 64d8, ...).
  BoardFly uses the frozen `boardfly/results/dispatch_5k/k8/weights/weighted_tree_k8.json`.
- The repository uses costs c = 1/w relative to the paper's weights w.

**RA-V5.5.**
- Round 1 is V5.5.
- After each round's all-reduce: `log c += η (L/c_a / mean − 1)`. Then re-centre (weighted by
  capacity) and clamp: [0.1, 10] on expanders, [0.05, 20] on BoardFly.
- After N all-reduces, use the best of rounds 1..N.
- η = 1 on expanders and 0.5 on BoardFly, both tuned held-out; η = 1 oscillates on BoardFly.
  MoX offline uses η = 0.05.

**RA-Steiner.**
- Prices `p ∝ exp(η C)` over cumulative relative loads C, with η = ε/W, where W is the
  running maximum of the per-round max load. Round 0 uses uniform prices.
- Oracle weights are p/c.
- Fast oracle: KMB 2-approximation on z_uv = p_uv/c + p_vu/c, oriented and pruned, vs the
  directed shortest-path tree; keep the cheaper in directed prices. It is ρ ≤ 4 in the
  aggregate "ρ-good" sense.
- FTPL: 16 perturbed price copies with log-normal σ; token t of source s uses copy
  (7919 s + t) mod 16.
- With N all-reduces there are N+1 rounds; each token samples one of its own N+1 trees
  uniformly, with no communication.
- Tuned parameters: fast oracle (ε, σ) = (1, 0.25); exact oracle (0.5, 0). Perturbation hurts
  the exact oracle at 32 nodes.

**Exact oracle.**
- Directed Dreyfus–Wagner after Floyd–Warshall: O(3^K n + 2^K n²) per token, K ≤ 8 for
  top-8.
- Checked against brute force on 60 small digraphs and against the Python DP to 1e-15.
- Wall time per token on 4 threads: 9 µs (32 nodes), 28 µs (64), 111 µs (128), 512 µs (256).

**Lower bounds** (relative load; 1.0 = provably optimal):
- **In-degree floor:** `max_v in_v / Σ c(arcs into v)`.
- **LP dual:** Σ_i min_T p(T)/c for any normalised p, evaluated with the exact oracle at the
  MWU prices and at their running average.
- The floor binds on the 16/32-node expanders. There the dual reaches only 92–95% of it in 64
  rounds. The dual binds on 64/128 nodes and BoardFly, at 1.09×, 1.33× and 1.81× the floor.

**All-reduce in ASTRA-sim.**
- Runs on a BFS tree from rank 0 (depth 2 on the 16/32-rank expanders), in four phases:
  reduce, broadcast, ack, release.
- Payload: 4·|arcs| + 8 bytes (520 B for 16 ranks, 1,032 B for 32); ack and release carry
  8 B.
- Tags are 2e9 + 10r + phase; node ids are offset by 1e9.
- The MoE start node depends on the final release and has 8e6 FLOPs: a ~0 ns node triggers
  an ASTRA-sim event-queue assertion.
- Measured cost: 4.17 µs per round on 16 ranks and 4.34 µs on 32, exactly linear in R.
  Total time equals all-reduce time plus MoE-block time within 0.5% over 144 full
  simulations.
- **Note:** the release phase, and arguably the ack, is not needed for correctness. It only
  makes rounds a barrier, which simplifies measurement; the user pointed this out. Rough
  estimate without them: on 16 ranks at T=64 the RA-V5.5 gain grows from 0.8% to about
  1.8% (no release) or 2.7% (reduce and broadcast only), and by ≤0.3 points at T ≥ 1024.
  Not re-simulated.

## 4. Theory (no proofs; see report §2–3 and `docs/feasibility/REPORT.md`)

**Configuration LP:** λ* = min λ s.t. Σ_T x_iT = 1 per token, and per arc
Σ load ≤ λ c_a. Integral OPT ≥ λ*. This is MoX Eq. 3–5 without restricting trees to
minimum-tax ones.

**Guarantees with a ρ-good oracle** (Σ_i p(T_i)/c ≤ ρλ* for every p):
- The time average reaches (1+2ε)ρλ* after O(ω ln m/ε²) rounds, where ω = W/λ* is the
  width. Measured widths are 2.1–6.0, because rounds herd.
- The certificate S^t/ρ ≤ λ* comes from one scalar in the all-reduce.
- Rounding adds O(√(μ ln m) + ln m).
- Klein–Young: Ω(ρ ln m/ε²) rounds for oracle-only methods.
- Grigoriadis–Khachiyan 1996 and Jansen–Zhang 2008: width-independent
  O(m(ln m + ε⁻² ln ε⁻¹)) coordination rounds with logarithmic potentials. Their prices
  and step need extra global scalars.

**Hardness** (feasibility study): no constant factor in general unless NP ⊆
ZPTIME(n^polylog n), via undirected congestion minimisation. A bidirected graph makes
"directed" only a factor 2 away from undirected. A prior (pretrained weights) only changes
the ln m warm-up term.

**Baltz & Srivastav 2004** (RAIRO-OR 38:319–344), the closest prior work. MoX cites it
as [6]. It is undirected, unit-capacity and centralised.
- **Alg. 2.4/2.8 (PST):** one price vector exp(α c(e)) per iteration; all k requests
  best-respond to it, then step σ = 5ε/(9αk). Stop when c_max ≤ (1+6ε)·maxdual.
- **Alg. 2.13 (Radzik), 2.20/2.24 (Garg–Könemann, time average = counts/#iterations),
  2.27 (online):** prices update after every tree.
- **Thm 2.3 randomised rounding:** (1+ε)rOPT + (1+ε)(e−1)√(rOPT ln m) when rOPT ≥ ln m.
  Derandomisation in §2.3.2.
- **Alg. 3.1, their heuristic:** 100 sequential rip-up-and-reroute passes with prices
  A^{c(e)−c_max}. It beats the provable algorithms; they call proving this an open problem.
- RA-Steiner is closest to Alg. 2.4 with Alg. 2.20's averaging; one iteration = one
  all-reduce = a Grigoriadis–Khachiyan "coordination round".

**Changes needed for a decentralised, directed proof:**
1. A ρ-good arborescence oracle replaces the r-approximate Steiner tree.
2. Charge simultaneous best responses to the width (Alg. 2.4's σ ∝ 1/k needs about k rounds),
   or use GK/JZ.
3. Replicate the coordinator bit-exactly.
4. Carry the dual bound as one scalar in the all-reduce.
5. Use per-rank independent sampling, with a Las-Vegas check instead of derandomisation.
6. Analyse FTPL (perturbation) as a randomised oracle.

## 5. Results

**Analytical** (max relative load / certified lower bound; 3 seeds on 16/32 nodes, else
`0xdeadbeef`; top-8):

| Case | LB | V5.5 | RA-V5.5 N=4 | RA-V5.5 N=16 | RA-St. fast, N_max | RA-St. exact, N_max | LP* ≤ |
|---|---|---|---|---|---|---|---|
| 16 nodes, T=1024 | 884 | 1.041 | 1.006 | 1.002 | 1.061 | 1.071 | 1.002 |
| 32 nodes, T=1024 | 1044 | 1.072 | 1.029 | 1.024 | 1.080 | 1.043 | 1.017 |
| 16 nodes, T=256 | 221 | 1.060 | 1.010 | 1.005 | 1.110 | 1.107 | 1.005 |
| 32 nodes, T=256 | 260 | 1.125 | 1.052 | 1.035 | 1.131 | 1.094 | 1.016 |
| 64 nodes, T=1024 | 1233 | 1.157 | 1.092 | 1.049 | 1.202 | 1.045 | 1.027 |
| 128 nodes (uniform costs), T=256 | 385 | 1.401 | 1.157 | 1.102 | 1.289 | 1.105 | 1.036 |
| BoardFly 256 boards, T=256 | 291 | 1.707 | 1.676 | 1.676 | 1.446 | n/a | 1.353 |

N_max is 64 rounds (48 at 128 nodes, 32 on BoardFly). The exact oracle was skipped on
BoardFly because it takes 1–3 minutes per round; there the exact oracle only evaluates the
dual bound at rounds 0/8/16/32 of the fast run.

V5.5's tax (extra copies relative to destinations) is 0.2% at 16 nodes, 8.2% at 32, 29.5% at
64, 59.2% at 128 and 72.8% on BoardFly. The fast RA-Steiner's tax is higher: 4.8% at 16
nodes, 14.5% at 32 and 124.5% on BoardFly.

**ASTRA-sim** (16/32-rank expanders, top-8, recorded traffic; ms; 3 seeds, 1 at 32 ranks with
T=5120):

| Ranks, T | Bound | Switch | V5.5 | RA-V5.5 best total (R) | vs V5.5 | RA-Steiner best (R) | vs V5.5 |
|---|---|---|---|---|---|---|---|
| 16, 64 | 0.193 | 0.196 | 0.214 | 0.212 (2) | −0.8% | 0.239 (2) | +11.9% |
| 16, 256 | 0.760 | 0.762 | 0.788 | 0.782 (3) | −0.7% | 0.857 (4) | +8.8% |
| 16, 1024 | 3.034 | 3.102 | 3.117 | 3.064 (4) | −1.7% | 3.202 (8) | +2.7% |
| 16, 5120 | 15.156 | 15.248 | 15.318 | 15.198 (8) | −0.8% | 15.653 (16) | +2.2% |
| 32, 64 | 0.218 | 0.222 | 0.263 | 0.253 (3) | −3.8% | 0.264 (1) | +0.3% |
| 32, 256 | 0.856 | 0.858 | 0.932 | 0.906 (4) | −2.7% | 0.964 (2) | +3.5% |
| 32, 1024 | 3.442 | 3.496 | 3.614 | 3.527 (4) | −2.4% | 3.708 (16) | +2.6% |
| 32, 5120 | 16.899 | 16.974 | 17.526 | 17.181 (4) | −2.0% | 17.792 (16) | +1.5% |

- **Top-k 10/12:** RA-V5.5 is 0.2–1.6% better than V5.5. **Uniform traffic:** 0.6–2.4%
  better. RA-Steiner is 3–12% slower than V5.5 in all of these.
- **"Bound"** is the port-bandwidth bound max_v(2·in_v·B/100 GB/s + compute_v). The ideal
  switch is a packet model, not a bound, so RA-V5.5 beats it on 16 ranks at T ≥ 1024.

**Planning-time projection** (not simulated; the online V5.5 baseline also pays one
all-reduce and one planning pass). A planning pass is estimated at 0.5 µs/token sequential
C++, T·0.5/16 + 5 µs on a 16-core CPU, and about 8 µs on a GPU. With GPU planning RA-V5.5
keeps 0.6–1.9% at training-size batches; with sequential planning it keeps nothing.

## 6. Lessons and pitfalls

- **Long jobs:** the foreground Bash timeout is at most 10 minutes, and background jobs die
  at 2 hours. Launch drivers with `setsid nohup … &`, make them resumable, and wait with one
  `run_in_background` until-loop that also exits on `Traceback|Killed`. **Do not poll or
  chain sleeps; the user explicitly asked to avoid burning usage while idle.**
- **Memory:** one ASTRA-sim run at 32 ranks with T=5120 takes about 7 GB, against a 15 GB
  cgroup. Run those with `--jobs 1`.
- **Exact oracle:** the dense min-reductions needed `#pragma omp simd reduction(min:…)` to
  vectorise, a 2–6× speed-up. It is still about 0.5 ms/token at 256 nodes, too slow for
  BoardFly rounds.
- **Random 8-regular graphs:** the configuration-model generator in `mcp_sim.py` almost never
  produces a simple 8-regular graph, so it hangs. Use `networkx.random_regular_graph`.
- **Python V5.5 planner:** about 120 µs/token at 32 ranks, and 260–520 µs/token on BoardFly
  (17–34 s per pass for 65,536 tokens, depending on CPU contention). It dominates
  analytical run time at scale.
- **RA-Steiner herding:** all tokens best-respond to the same prices. Per-round routings
  reach 2–6× the bound; only the average converges. Naive simultaneous best response
  without averaging fails outright (feasibility study §5).
- **BoardFly:** V5.5's bottleneck is an inter-group cable, which the MoX paper also reports
  (Fig. 5). RA-V5.5 cannot move it because the weights only choose among equal-tax relays;
  RA-Steiner trades tax for balance. This mechanism is inferred and not yet tested.
- **Traffic:** the 16-rank runs use the measured 64-expert profile (Qwen2 per the TLOS2
  notes), 32 ranks its 128-expert extrapolation, and larger cases the 256-expert file tiled.
  The paper's DeepSeek-V3 per-rank files were not available.
- **Figures:** use the dataviz palette. V5.5 `#257de0`, RA-V5.5 `#f47230`, RA-Steiner fast
  `#00b894`, exact `#f2a600`, switch `#666666`. Validate with the skill's
  `validate_palette.js`.

## 7. User preferences and working agreements

- Work on a local branch. Deliverable PDFs go in `Outputs/`. Do not push unless the user says
  so; stop hooks repeatedly ask to push, and the user's instruction overrides them.
- Give brief answers when asked. Give an honest time estimate and keep wall time low; skip
  experiments that are disproportionately long and add little, and say so.
- Report negative or contrary results plainly; for example, BoardFly favours RA-Steiner.
- The user values the theory framing: a provably convergent decentralised algorithm that
  justifies the heuristic. The report's introduction follows that framing.

## 8. Open questions and next steps

1. **BoardFly:** let V5.5's tree builder trade tax for balance, for example a hybrid that
   uses RA-V5.5 weights with load-aware tree construction or a few RA-Steiner rounds. Run the
   exact oracle there (needs GPU/C++ planning or fewer tokens) to tighten the bound; the LP
   optimum is only known to be in [1, 1.353] × LB.
2. **Tighter certificates:** column-generation LP (`docs/feasibility/mcp_sim.py` has one) on
   the 16/32-node cases, to replace the floor-vs-dual sandwich.
3. **Amortise rounds across MoE calls** by warm-starting the costs from the previous call's
   all-reduce. This keeps one planning pass and one all-reduce per call; not simulated.
4. **Re-simulate without the release (and ack) phase**; see §3.
5. **More seeds** at 64/128/BoardFly, and an ASTRA-sim run at 64 ranks.
6. **Width-independent or polylog-round decentralised solvers** (Awerbuch–Khandekar style)
   for the implicit-column LP: the open theoretical piece.
7. **A real planning-time implementation** (GPU kernel) to replace the projection.

## 9. Follow-up study: routing baselines (branch `routing-baselines`)

The code is in `oric/microbench/routing_baselines/` and the report in
`Outputs/routing_baselines_report.pdf`. The study is analytical only: maximum link load
against the certified lower bounds of §5. No ASTRA-sim and no latencies.

- **Baselines** (`baselines.py`). Every baseline sends one copy per destination rank:
  - min-hop: the repo's `regular_generalized` mode, round-robin over all shortest paths;
  - KSP-K unicast: uniform random choice among the K shortest paths, K ∈ {1, 2, 4, 8, 16},
    up to 2 hops longer than shortest, random ties;
  - KSP-K multicast: union of the chosen paths, reduced to a tree;
  - Valiant;
  - UGAL-L: source-local first-link counter × hops;
  - optimal static unicast: an HiGHS LP over the K paths for the expected traffic, estimated
    from seed 0x0badf00d with 4×T tokens, then sampled per copy;
  - per-call unicast optimum: the same LP on the realised traffic. It is a bound, not a
    routing.
- **Topologies** (`topologies.py`):
  - expanders 16/32/64/128 and BoardFly 256, reusing the round-allreduce results and tokens;
  - Dragonfly 114: 19 groups × 6 routers, h=3, degree 8, diameter 3;
  - Slim Fly MMS q=5: 50 nodes, degree 7, diameter 2;
  - tori 4×4, 4×8, 4×4×4 and a 64-node hypercube.
  - V5.5 and RA-V5.5 are omitted on the tori and hypercube (diameter 4–6, degree 4–6), at the
    user's request. RA-Steiner runs everywhere.
- **Run:** `run_matrix.sh`. Every run has a 40-minute cap.
  - LP at K=16 is skipped at 128 nodes; LPs on BoardFly and Dragonfly stop at K ≤ 4.
  - The unicast optimum saturates at K=2 (K=4 on 16 nodes).
  - RA-V5.5's η=1 was confirmed held-out on Dragonfly and Slim Fly.
- **Findings:**
  - KSP with a random choice per token is *weaker* than min-hop on expanders. It adds relay
    copies (189% vs 74% on 32 nodes). Jellyfish's gains need load-aware splitting
    (MPTCP ≈ the per-call LP).
  - The strongest realistic unicast baseline is the optimal static split: 16–24% better than
    min-hop at 64–128 nodes.
  - Even the per-call unicast optimum is 1.36–1.69× the bound on expanders, vs 1.04–1.40 for
    V5.5 and 1.00–1.10 for RA-V5.5: the gap to MoX is a multicast gap.
  - Dragonfly and BoardFly are the exception: an optimised unicast split rivals V5.5,
    because the minimum-copy trees overload the global links.
  - Ranking at equal per-GPU bandwidth: expanders are best or tied at every size; Slim Fly
    matches them; tori and the hypercube fall behind beyond 16 nodes; Dragonfly and BoardFly
    are limited by their global links (lower bound 1.68–1.81× the port limit).
- **Gotcha:** on the 3D torus and the hypercube, the repo's min-hop is worse than a random
  minimal path. Its fixed sorted path order reuses the same paths when each pair has only
  about 30 copies.
- **Process lessons:**
  - Don't block in the foreground while waiting. Use one `run_in_background` until-loop with
    a hard `timeout`, and re-arm it after early exits.
  - Never edit a bash script while it is running.
  - The container can restart; drivers are resumable per section, so just relaunch the
    missing parts.
