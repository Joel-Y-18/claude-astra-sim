# Agent knowledge base: MoE multicast routing on direct-connect topologies

This file is written for other agents. It should give you the knowledge of the agent that did this
work: what was built, how it works internally, how every result was produced, what was found
(including negative results and corrected mistakes), what the user wants, and what is still open.

- It is long on purpose; read §0 first, then the sections you need.
- Reports already hold most final numbers; this file points to them instead of repeating them.
- The studies are listed in chronological order in §9.
- Everything is on branch `routing-baselines` of `Joel-Y-18/claude-astra-sim`. The previous,
  shorter version of this file is in git history (commit `40f6135`).

Contents:
0. Status snapshot and resume checklist
1. Repository, branches, paths, environment
2. Resources: what exists, what needs a human
3. The user: goals, preferences, constraints they gave
4. Concepts and definitions used everywhere
5. How the repository's MoX planner (V5.5) really works
6. MoX's offline weight trainer
7. Our code base: modules, drivers, data formats
8. The exact C port of the V5.5 planner
9. Studies, methods and findings (chronological)
10. Literature and datasets (what each says, what we used it for)
11. Questions the user asked and the answers given
12. Pitfalls, lessons and operating rules
13. Open threads and suggested next steps

---

## 0. Status snapshot and resume checklist (updated 2026-12-24, ~17:35 UTC)

**Commits on `routing-baselines`** (oldest first; `git log --oneline` gives the head):
- Study 2 and early follow-ups: `c5842da` routing-baselines study complete; `ac038e3` first
  design.md; `1c76d78` RA-Steiner proof sketch; `e944e36` mox_migration prototype; `2ae1228`
  ra_compression model.
- Across-iteration MoX (§9.10–§9.13): `d621f0b` FLAME fetch; `7b3fd58` C port and training driver;
  `9fee9b2`, `bc25c9a` partial results; `2e89807` control test; `e7020d7` final FLAME results and the
  ISCA pipeline; `40f6135` RA-Steiner across iterations; `baf227e` this file rewritten as the agent
  knowledge base; `40e7fcf` `--gamma` option; `e1fd434` DeepSeek-R1 prefill rounds; `f10bb5c`
  RA-Steiner across iterations, final.
- Theory and B/C (§9.14–§9.15): `9ec7ce2` theory; `ca9da31` the three algorithms; `3e7e229` DeepSeek
  optimum checkpoint; `749b680` B/C driver and C sweep; `22da75e`, `2924cd5`, `671d770`, `5e1ca2c`,
  `9e1daff`, `fcbb52a` queue checkpoints; `26922e0` B/C results in this file.

**Background jobs** (they die if the container restarts; check with `ps aux | grep python` before
relaunching):

| Job | Log | Output | "Done" marker | State / resume |
|---|---|---|---|---|
| `ra_training/bc_queue.sh` (B/C vs MoX vs optimum, §9.15): flame_G32 → isca_G64 (layers 3 13 33 60) → calib_flame → flame_G64 (layers 02 06 10 14) → isca_G128 (layers 3 60) → calib_isca_G128 (layer 3, 32 rounds, lb every 4) | `ra_training/bc_queue.log` (filtered: one line per finished item plus `== committed: <stage>`) | `ra_training/results/bc/*.json`, `results/calib_flame17b_11029_b3.json`, `results/isca/calib_deepseek-r1_context_G128_T2048.json` | `BC_QUEUE_DONE` | **Finished** at 17:33 UTC (`BC_QUEUE_DONE`; last commit `9048975`). isca_G128 hit its 4,200 s stage timeout after layer 3 (2,821 s), so **DeepSeek layer 60 at 128 GPUs was not run** (command in §9.15). The G128 calibration needed 3,065 s, beyond its 2,400 s `timeout`; that wrapper was killed by hand so it could finish (killing `timeout` leaves its child running). Size stage timeouts at 1.5× the estimate. Rerun: `setsid nohup ./bc_queue.sh > bc_queue.log 2>&1 &` (finished files are skipped; each stage commits and pushes) |

Older jobs (`ra_across.py`, the γ=0.9 rerun, `fetch_isca.py`, the DeepSeek control and rounds) all
finished; their results are in §9.12–§9.13. Relaunch commands for them, if ever needed (from
`oric/microbench/ra_training/`, venv `/home/user/venvs/astra`; always detach with
`setsid nohup ... &` plus a `timeout`, see §12):
```
setsid nohup timeout 5400 /home/user/venvs/astra/bin/python ra_across.py --threads 3 > ra_across.log 2>&1 &
setsid nohup timeout 5400 /home/user/venvs/astra/bin/python fetch_isca.py deepseek-r1 > fetch_isca.log 2>&1 &
/home/user/venvs/astra/bin/python isca_rounds.py --control --stream context --gpus 64 128 --tokens 2048 > isca_control.log 2>&1
/home/user/venvs/astra/bin/python isca_rounds.py --rounds  --stream context --gpus 64 128 --tokens 2048 > isca_rounds.log 2>&1
```

**Where the conversation stands** (all of the following was reported to the user):
1. RA-Steiner across iterations (§9.12), the DeepSeek-R1 control and across-batch weights (§9.13),
   and the DeepSeek optimum ("how far above optimal": §9.15 brackets) are done.
2. Theory across iterations (§9.14): algorithms A (in-call RA-Steiner), B (price-vector mixture,
   epoch form, memory 2H) and C (smooth fictitious play). Bounded memory does not kill B.
3. B/C vs MoX vs optimum (§9.15): **B converges across calls and, once past the uniform-traffic
   start, beats the best per-call-updated MoX by about 10–23%** (FLAME late epochs, DeepSeek 64 and
   128 GPUs), reaching 1.1–1.3× optimal where MoX is 1.2–2.6×. C does not work in its current
   smoothing. The user asked why the guarantees did not translate into wins everywhere; answer:
   the bounds are loose at these horizons (ε=0.5, pools of 8–16 vectors), the experiment breaks
   their assumptions (drift, restarts, learned width W), and C ran outside its regime.
4. The user then asked what is actually extracted across iterations (answer: stable distributional
   structure of the router: popularity, who sends to whom, co-selection; no token-level pattern),
   and **for ideas to improve MoX on co-selection that work "even under sampling"**. Two ideas were
   proposed (§13 item 3): tax-for-balance with a per-token random tolerance, and co-selection-aware
   expert placement. **The user has not yet chosen** between "both ideas" and "tax-for-balance
   only". When they answer, implement in `ra_training/v55c/v55_planner.c` (idea 1) or a placement
   search driver (idea 2), following §13 item 3.

**Immediate background:** the threads in §9.10–§9.15 came from the user's question: "can MoX learn
link weights across training iterations or serving batches, instead of extra in-call rounds that
real kernels (about 200 µs per planning pass) cannot afford?"

---

## 1. Repository, branches, paths, environment

| What | Where / value |
|---|---|
| Repo | `Joel-Y-18/claude-astra-sim`, cloned at `/home/user/joel-y-18/claude-astra-sim` (deep clone with submodules) |
| Base branch | `mlsynth` @ `addb750` |
| Branch `round-allreduce` | @ `65f51b4`, pushed. Study 1 (round-allreduce, RA-V5.5 / RA-Steiner, ASTRA-sim and analytical). Code in `oric/microbench/round_allreduce/` |
| Branch `routing-baselines` | Off `round-allreduce`; pushed and kept in sync. Holds everything after study 1 |
| Study 1 report | `Outputs/round_allreduce_report.pdf` (20 pages); source `oric/microbench/round_allreduce/report/` |
| Study 1 handoff | `oric/microbench/round_allreduce/docs/HANDOFF.md` (very detailed; §9 there summarises study 2) |
| Feasibility study | `oric/microbench/round_allreduce/docs/feasibility/REPORT.md` (+ `mcp_sim.py`, `run_experiments.py`, `results/`) |
| Study 2 report | `Outputs/routing_baselines_report.pdf` (9 pages); source `oric/microbench/routing_baselines/report/` |
| Proof sketch | `oric/microbench/round_allreduce/docs/theory/ra_steiner_proof_sketch.tex` (+ PDF; copy in `Outputs/`) |
| MoX-improvement prototype | `oric/microbench/mox_migration/migrate.py` (+ `results/`) |
| All-reduce compression model | `oric/microbench/ra_compression/model.py`, `results.txt` |
| Across-iteration / prefill study | `oric/microbench/ra_training/` (§7.4) |
| This file | `oric/microbench/routing_baselines/design.md` |
| Repo-level agent rules | `AGENTS.md` at the repo root: for TLOS/BATON results read `tlos+baton/RESULTS_INDEX.md` first; TLOS2 lives in `tlos+baton/tlos2/`; `oric/microbench/generalized_expander/paper/` and `oric/microbench/paper_evaluation/` are the BATON-paper evaluation; never use the excluded DeepSeek B256 exact run |
| Python venv | `/home/user/venvs/astra`: numpy, scipy, networkx, matplotlib, protobuf 4.21 (matches protoc 3.21), pyarrow 27, fsspec, aiohttp, requests |
| System packages | `protobuf-compiler`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `latexmk`, gcc with OpenMP |
| ASTRA-sim build | `build/astra_analytical/build.sh -t congestion_aware`. Binary: `build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware` |
| Compiled helpers | `round_allreduce/build/libsteiner_exact.so` (exact Dreyfus–Wagner oracle; rebuilt automatically); `ra_training/v55c/build/libv55.so` (C port of V5.5; rebuilt automatically when the .c is newer) |
| Machine | 4 cores, 15 GB RAM (cgroup), about 55 GB free disk. One ASTRA-sim run at 32 ranks and T=5120 takes about 7 GB, so run those with `--jobs 1` |
| Scratchpad | `/tmp/claude-0/-home-user/a9e6aca9-2d4f-520e-97dc-5deba22b42b7/scratchpad/` (temporary): `papers/*.txt` (text extracts of uploaded papers), `cards/` (HF dataset cards), `isca/listing.json` |
| User uploads | `/root/.claude/uploads/a9e6aca9-2d4f-520e-97dc-5deba22b42b7/` (outside the repo; may not survive; §10.1 lists them) |
| Push command | `git -c push.negotiate=true push` (retry with back-off on network errors) |

**Network.** The user switched the cloud environment ("Default", personal) to unrestricted network
access. Earlier it was a limited allowlist: huggingface.co, numdam.org and arxiv.org were blocked. A
Hugging Face read token is saved as a network secret on the Default environment for `huggingface.co`;
the agent proxy injects it as `Authorization: Bearer`, so code never sees it. Python `urllib`
honours the proxy; `aiohttp`/`fsspec` HTTP does not unless `trust_env=True` (we use our own
range-request reader instead, §7.4). The GitHub CLI cannot read repos other than this one unless
they are attached with `add_repo` (e.g. `cmu-flame/FLAME-MoE` returned 403).

**Branch protocol.** Work happens on `routing-baselines`. Commit and push at every checkpoint. A stop
hook fires at the end of every turn with untracked files present and asks you to commit and push them;
commit partial results as "checkpoint" commits. Commit trailers (required by the environment):
```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_019tYA23qMDPoLtNxuz9CuR3
```
Never put model names in commit messages or code. Large data (`ra_training/data/`) is git-ignored;
`data/isca_listing.json` was force-added.

---

## 2. Resources: what exists, what needs a human

**Already available:**
- **Network:** unrestricted (Default environment).
- **Hugging Face read token** (huggingface.co, proxy-injected). The user accepted the gated terms of
  `core12345/MoE_expert_selection_trace`.
- **Datasets on disk** (§10.2):
  - FLAME-MoE traces subset: about 1.4 GB in `ra_training/data/flame-moe-*`.
  - DeepSeek-R1 ISCA traces (being written to `ra_training/data/isca/deepseek-r1/`).
  - The repo's recorded traffic matrices: `tlos+baton/mlsynth/distribution_files/*.json` and
    `traffic_matrix_per_layer.json` at the repo root (counts per source rank × expert, 3 iterations ×
    28 layers, 64 ranks × 64 experts; the 128/256-expert files are extrapolated from 64×64).
- **Topologies and MoX weights in the repo:**
  - Expander routes: `oric/expander_switch_graph/...` (16, 32) and
    `generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/`.
  - BoardFly: `boardfly_256b_32g_seedb04df17`.
  - MoX weights: `generalized_expander/weights/v5_5_mc1_t1000/selected/baton_v5_5_{16d8,32d8,64d8,64d16,...}_K{8,10,12}_uniform_mc1_T1000_seed0badf00d.json`.
  - BoardFly weights: `oric/microbench/boardfly/results/dispatch_5k/k{8,10,12}/weights/weighted_tree_k*.json`.

**Ask a human for:**

| Need | When | Ask for |
|---|---|---|
| Network access to a new host | If the environment is limited again: the proxy answers 403 "host not in allowlist" | Allow the host (or unrestricted access); use the `update_environment`/`get_environment` tools, which show the user an approval card |
| A key for a gated dataset or API | 401 from huggingface.co | The user accepts the dataset's terms on its page, then saves a Read token via the `request_credential` tool (secure form; never via chat) |
| Paywalled papers | Grigoriadis–Khachiyan 1996, Jansen–Zhang 2008 and the like | The user uploads PDFs. Open-access ones (arXiv, ToC) can be fetched now that the network is open |
| Other GitHub repos | e.g. FLAME-MoE code | `add_repo` (read access) |
| GPUs | To generate routing traces ourselves from open checkpoints (OLMoE, OpenMoE intermediate checkpoints, DeepSeek-V2-Lite), or to measure a real planning kernel | None here; the user would have to provide a GPU environment |
| Real implementation numbers | Relay hop latency, kernel times, link bandwidth of a target system | The user gave pessimistic estimates (§3); ask before assuming others |
| Decisions | Which dataset is "respectable", what to prioritise, whether to write a report | Ask briefly with a recommendation |

---

## 3. The user: goals, preferences, constraints they gave

**Who and what.** A researcher on MoE expert-parallel dispatch over direct-connect fabrics (MoX /
BATON). The repository's MoX paper (Cohen et al., "MoX: Efficient MoE Routing on Direct-Connect
Topologies", arXiv 2607.20220) is their group's. Their theory background is advanced undergraduate
algorithms; they had not read the MWU papers when the theory work started. Explain plainly; define
terms; avoid jargon.

**Working style and preferences** (all stated explicitly at some point):
- **Brevity.** Answer briefly when they say "brief"; otherwise be concise and structured.
- **Planning and estimates.** Plan before big tasks, with realistic time estimates.
  - They asked "my time or human time?". Always say whose time an estimate is, and give both when
    useful: our hour of code is about half a day to a day for a human developer who knows the codebase.
  - They pushed back on padded estimates.
- **Compute.** Skip long computations that add little ("discard computations which take a long time
  but don't give much insight"). Prefer the analytical max-link-load proxy over ASTRA-sim for
  exploration ("analytical link load is a fine proxy").
- **Waiting.** "Sleep when you have nothing to do (but be sure to wake up)": use a `run_in_background`
  until-loop with a hard `timeout` that also exits on `Traceback|Killed|MemoryError`, then end the
  turn; you are re-invoked when it finishes. Never block in the foreground looking idle (they
  interrupted once), and never poll repeatedly.
- **Token efficiency.** "Be focused in the task so token use is efficient."
- **Git.** Keep `routing-baselines` synced with the remote.
- **Datasets.** They want respectable ones (peer-reviewed or known groups); they asked "is the chinese
  one good?" about the ISCA dataset.
- **Ideas.** They often propose ideas ("do you think this may work?") and want candid, quantified
  assessments, including "no".
- **Writing.** Report contrary results plainly, and correct your own earlier claims when data
  contradicts them (we did this several times, see §9). Never hand-type numbers into reports: generate
  LaTeX macros from results.
- **Focus.** It moved from RA-Steiner theory to making MoX itself better. "The focus is on MoX here not
  RA-Steiner" (for the across-iteration study), though they later asked to run RA-Steiner too.

**Constraints and estimates the user gave** (treat as ground truth unless they revise):
- A relay hop costs about **5 µs** (pessimistic), so 6 hops is 30 µs; tree planning is about 20 µs per
  round, for 50 µs per round.
- Later: "**the kernel takes around 200 µs**" per planning pass, measured by them. This killed in-call
  rounds and motivated across-iteration learning.
- A real deployment can afford **at most 4–6 rounds**.
- A **final all-reduce is required** to coordinate dispatch (destination counts), so "use round N+1
  unmeasured" is not allowed.
- 5,000 threads (one per token) do not saturate a GPU; about 150k threads would.
- MoX is mainly for training; expert distributions change gradually there.
- Combine reuses the dispatch trees, so the traffic is two dispatches' worth.

**Pending user-facing promises:** report the results of the running jobs (§0).

---

## 4. Concepts and definitions used everywhere

- **MoE expert-parallel (EP) dispatch.** Each GPU (rank) holds T tokens per MoE layer. A gate picks
  each token's top-k experts out of E; experts are spread over the G GPUs (E/G per GPU). The token's
  activation vector (hidden 7,168 × 2 bytes = 14,336 B in this repo's DeepSeek-like config) must reach
  every GPU that hosts one of its experts, its *destination set* D(t), minus its own GPU. **Combine**
  sends results back over the same trees reversed, so a layer's traffic is two dispatches' worth.
- **Direct-connect topology.** GPUs are nodes and links are full duplex (two directed *arcs*).
  - Main topologies: random 8-regular **expanders** with 16, 32, 64 and 128 nodes (diameter 2, 2, 3,
    4). The 16- and 32-node ones are swap-optimised circulants from `oric/expander_switch_graph`; the
    64-node one is the repo's swap-optimised graph; the 128-node one is
    `networkx.random_regular_graph(8, 128, seed 20261130)`.
  - Also: BoardFly-256 (multiplicity capacities), Dragonfly-114, Slim Fly-50, tori and hypercube
    (§9.3).
  - Bandwidth model: each GPU's bandwidth is split evenly over its links. The ASTRA-sim network
    config `1D_*_fc.yml` gives 12.5 GB/s per directed link (100 GB/s per GPU) and 500 ns latency.
- **Multicast tree.** An out-arborescence from the source reaching all of D(t).
  - **Bandwidth tax** = extra copies beyond |D(t)|, caused by relays that are not destinations.
  - **Relays** can be destinations (free) or not (taxed).
- **Max link load (the analytical proxy).** Copies on the busiest arc, or relative load
  ℓ_a = L_a / c_a.
  - Dispatch time on a bandwidth-bound fabric ≈ max_a L_a × bytes / link bandwidth.
  - ASTRA-sim matches this proxy within 0.06% at T ≥ 1024 and 0.3–1% at T=256 on expanders (study 1).
  - The MoX paper's Fig. 3 also validates it.
  - 1 copy of max load ≈ 1.15 µs per direction (14,336 B ÷ 12.5 GB/s). Our fitted slope of MoE-block
    time against max load is 2.28 µs per copy, i.e. dispatch plus combine.
- **Configuration LP.**
  - λ* = min λ such that Σ_T x_{iT} = 1 for every token i, and Σ_i Σ_{T∋a} x_{iT} ≤ λ c_a for every arc.
  - OPT (integral, one tree per token) ≥ λ*.
  - This is MoX's Eq. 3–5 without the restriction to minimum-tax trees, and the directed, capacitated
    version of Baltz–Srivastav's LP.
- **Certified lower bounds on λ*:**
  - **In-degree floor:** max_v (copies addressed to v) / Σ_{a into v} c_a.
  - **LP dual:** D(p) = Σ_i min_T Σ_{a∈T} p_a/c_a for any price vector p with Σ p = 1, by weak
    duality. Evaluating it needs the *exact* oracle.
  - LB = max(floor, best dual).
  - **Gap** = load ÷ LB, an upper bound on the true gap to optimal.
  - **Slowdown** = load ÷ floor, which equals dispatch time ÷ the ideal switch's port limit at equal
    per-GPU bandwidth.
  - **Caveat:** on FLAME traffic at 64 GPUs the floor is loose (the optimum is 1.22–1.29× the floor),
    because relaying on a diameter-3 graph lifts the *mean* load above the in-degree floor. At 32 GPUs
    it is within 4–9%. Use `calib.py` brackets there (§9.10).
- **Width** ω = (max single-round load) ÷ λ*. A **ρ-good oracle**: Σ_i p(T_i) ≤ ρλ* for every p. The
  exact oracle is 1-good; KMB symmetrised plus shortest-path tree is 4-good (proof sketch).
- **V5.5** = MoX's per-token tree builder (§5). **MoX weights** = per-arc costs
  (`link_costs`, cost = 1/weight) trained offline (§6).
- **Round-allreduce (RA).** A planning round, then an all-reduce of per-arc loads (|A| integers), repeated.
  - **RA-V5.5:** MoX's builder with weights updated online by MoX's update (η=1 in-call, best round
    kept).
  - **RA-Steiner:** MWU prices exp(εC/W) over cumulative loads; exact Dreyfus–Wagner or fast KMB
    oracle; per-token sampling from history for the output.
- **Floor vs optimum on FLAME traffic.** The LP optimum is within 5% of the *mean* link load (§9.10).
  So "max ÷ mean" is a good gap proxy there.
- **Co-selection lift.** For destination GPUs u and v: P(v ∈ D | u ∈ D) ÷ P(v ∈ D), maximised over
  pairs. Real FLAME routing reaches 4–8× at 64 GPUs; resampled (paper-style) traffic gives about 0.9×.

---

## 5. How the repository's MoX planner (V5.5) really works

Source: `oric/microbench/generalized_expander/gen_microbench_generalized.py` (4,240 lines; part of the
BATON-paper code, so **do not edit it; fork instead**).
- Entry point: `compute_per_token_routing(...)` (line about 638).
- Our wrapper: `round_allreduce/ra_core.py::route_v55`. It calls it with `distribution="uniform"`,
  `external_matrix=None`, `dirichlet_alpha=1e6`, `mid_policy="round_robin"`,
  `exp_dispatch_mode="piggyback_generalized"`,
  `staged_path_policy="source_local_weighted_edge_balance_lookahead"`, `max_hops=3`, `link_costs=costs`,
  and `expert_picks_by_source=picks`, shape (G, T, k).
- Output: `RoutingResult.token_tree_edges[A][t]`, a tuple of (u, v) arcs in emission order.
- Tokens with an empty destination set get **no entry**.

**Token sampling, when picks are not supplied** (this is how the MoX paper's traces were made):
- Per source GPU, `_per_source_distribution` gives expert probabilities. In `"file"` mode they come
  from the recorded traffic matrix (`src_rank × expert` counts), with expert columns permuted once
  per call via `dist_permutation` (`rng.permutation(num_experts)`). That is the random expert
  placement.
- Each token's k experts are drawn **independently** by Gumbel top-k (weighted, without replacement)
  from that distribution. So per-source skew is kept, but **co-selection within a token is lost**.
- Expert e maps to GPU `expert_to_gpu = np.repeat(active, experts_per_gpu)`, i.e. contiguous blocks
  e // (E/G).

**Per-source state:**
- `source_local_edge_load[(u,v)]`: counts of this source's own tree edges so far. This is the
  "counter" that makes planning sequential within a source.
- `path_rr_next[key]`: round-robin counters, keyed by tuples that include A.
- Sources never see each other's loads; `online_edge_load` exists only for a centralised-oracle
  experiment.

**Projected edge cost** = `(link_load_offsets.get(e, 0) + source_local_edge_load[e] + 1) * link_costs.get(e, 1.0)`.
Missing costs default to 1.0; offsets are None for this policy.

**Per token, for `source_local_weighted_edge_balance_lookahead` + `piggyback_generalized`:**
1. `dest_set = set(gpu_picks[t]) − {A}`. If empty, skip (no tree entry).
2. For C in sorted(dest_set):
   - If C neighbours A, emit the direct arc (A, C), increment its load, and mark C reached (stage 0).
   - Otherwise add C to `remaining`.
   - **Direct neighbours always use the direct arc**; the weights cannot change this (other policies,
     `direct_aware` and `direct_first`, can re-parent).
3. While `remaining` is not empty:
   - **Stage 1 (free one-hop with lookahead).**
     - holders = reached ∪ {A}. Masks: `current_one_hop` = OR of neighbour masks of holders;
       `current_within_two` = OR of within-two masks.
     - For each C in sorted(remaining) with candidates = sorted(reached ∩ adj(C)) non-empty: compute
       `lookahead_scores((C,), remaining_mask & ~bit(C), ...)` and take its second component, the
       distance reduction dr. With old_d2 = rem & c2 & ~c1, old_d3 = rem & ~c2 & ~c1,
       nd1 = rem & (c1 | nb[added]) and nd2 = rem & (c2 | w2[added]) & ~nd1:
       dr = 2·|old_d3 ∩ nd1| + |old_d2 ∩ nd1| + |old_d3 ∩ nd2|.
     - **Choose the destination** with max dr; ties go to min over (min over relays of projected cost
       (relay → C), then C).
     - **Choose the relay:** if there is one candidate, use it. Otherwise take the minimum projected
       cost; ties are broken by the **round-robin counter** keyed
       `("source_local_free1", A, C, tuple(candidates))`, using `tied[counter % len(tied)]`, then
       counter++.
     - Emit (relay, C); C becomes reached; remove C from remaining.
   - **Stage 2 (two-hop lookahead)**, only if stage 1 found nothing.
     - For C in sorted(remaining) and mid in sorted(adj(C)) with starts = holders ∩ adj(mid)
       non-empty: dr = lookahead((mid, C)). Score each start by `projected_path_score([h, mid, C])`,
       which is (max of the two projected costs, their sum, path tuple); the best start minimises it.
     - **Choose the action** with max dr, then min (max, sum, (C, mid, best_start)).
     - Emit [start, mid, C]. If start == A, the first hop (A, mid) is deduplicated by
       `residual_D_seen`. mid and C become reached; remove **only C** from remaining.
     - **Quirk:** if mid is itself a remaining destination, it stays in remaining. A later stage 1
       then gives it a *second* incoming arc, a duplicate copy. This is faithful behaviour, and the C
       port reproduces it.
   - **Stage 3 (residual shortest path from A)**, only if stage 2 found nothing (no holder within 2
     hops of any remaining destination).
     - For C in sorted(remaining), take `shortest_paths_up_to(adj, A, C, 3)`: all minimal simple
       paths of length ≤ 3, enumerated BFS-style over sorted neighbours.
     - **Choose the destination** by min (hops, −number of paths, C).
     - **Choose the path** by min `projected_path_score`, which breaks ties lexicographically by path.
     - Emit it (first hop deduplicated as above). If no destination has a path within 3 hops, all
       remaining are dropped ("unresolved") and the loop breaks. This is possible on Exp-128
       (diameter 4).
   - Stage "free 2-hop from reached relays" (`source_2hop_before_relay_2hop` and stage 2 of the
     generic code) is unreachable for this policy, because the two-hop lookahead covers it.
4. `token_tree_edges[A][t] = tuple(active_tree_edges)`.

**Consequences worth knowing:**
- **Tax-first.** Weights only break ties among equally cheap (tax-free) options; MoX never pays an
  extra copy to avoid a hot link. This is the root cause of the co-selection funnels (§9.10) and of
  the BoardFly weakness found in study 1.
- **Per-source counters spread a source's tokens** across equal options; this is what parallel
  versions lose (§9.8).
- **Fully deterministic.** No random numbers are drawn for this policy. With fixed picks the trees are
  a deterministic function of (adjacency, costs, picks).
- **Other policies exist in the same file and are worth knowing:**
  - `stateless_weighted_sampling_lookahead`: counter-free; samples relays ∝ 1/cost. Never evaluated
    by us.
  - `source_local_weighted_edge_balance_direct_aware` and `_direct_first`: may re-parent direct
    destinations.
  - `_forwarding_aware` and `_optional_forwarding`: use idle forwarding-only ranks.
  - `interleaved_rr*` and `firsthop_rr_weighted`.
- **Min-hop baseline** = `regular_generalized` mode: ECMP round-robin over shortest paths interleaved
  by first hop. It is not top-1.

---

## 6. MoX's offline weight trainer

Source: `generalized_expander/train_weighted_lookahead_costs.py`.
- **Defaults:** `--iterations 30`, `--learning-rate 0.05`, `--minimum-cost 0.1`,
  `--maximum-cost 10.0`, `--tokens-per-rank 512`, `--monte-carlo-samples 1`, `--seed 0xDEADBEEF`,
  `--distribution {uniform,file}`.
- **Shipped weights** were trained with uniform distribution, **1 Monte Carlo sample, 1,000
  tokens/rank, seed 0x0badf00d**: `weights/v5_5_mc1_t1000/selected/baton_v5_5_{tag}_K{k}_uniform_mc1_T1000_seed0badf00d.json`,
  with tags 16d8, 32d8, 64d8, 64d16, ...
- **The loop**, over iterations 0..30:
  - Costs = exp(log_costs). Route the **same fixed sample** (the seeds are fixed, so it is "replayed").
  - matrix = dispatch bytes per (src, dst) arc from the trees.
  - Metrics over all directed arcs: max, mean, max/mean.
  - Keep the iteration with the lowest max load (ties broken by lower max/mean).
  - **Update:** `log_costs[e] += lr * (L_e / mean − 1)`; re-centre (subtract the mean of log costs,
    i.e. geometric mean 1); clamp to [log 0.1, log 10].
- **MoX paper wording:** "starts with uniform weights, routes every sampled token...", η=0.05 (Eq. 6),
  1,000 tokens per GPU.
- **Our re-implementations:**
  - `ra_training/train_rounds.py::uniform_prior` (E=64, k=6) and `isca_rounds.py::uniform_prior`
    (E=256, k=8) reproduce this recipe with uniform random k-subsets, using the C planner.
  - Not bit-identical to the trainer's RNG stream, but statistically identical.
  - Cached in `results/prior_G{G}_K{k}_E{E}.json`.
- **The capacity-aware variant** in `round_allreduce/analytic_eval.py::run_ra_v55` (used for BoardFly):
  average = Σ L ÷ Σ c, rel = L/c, re-centred with capacity weights, clamp `topo.cost_clamp` ([0.1, 10]
  on expanders, [0.05, 20] on BoardFly). It is identical to the trainer when all capacities are 1.

---

## 7. Our code base: modules, drivers, data formats

### 7.1 `oric/microbench/round_allreduce/` (study 1; see HANDOFF.md for full detail)

- **`ra_core.py`**
  - `Case(ep_size, top_k, tokens_per_rank, seed, traffic)`. **`num_experts` is hard-coded to
    4·ep_size**; subclass it to change. hidden 7,168, BF16.
  - `DISTRIBUTION` maps 16 to the 64-expert file and 32 to the 128-expert file. These are the closest
    recorded matrices in this repo; the paper's per-rank files are in the private MLSynth repo.
  - `ROUTES`: the 16- and 32-node expander route files. `WEIGHTS_DIR`. `destination_sets`,
    `LinkIndex`, `tree_link_loads`.
  - `route_v55` (§5); `v55_cost_update` (mean-based MoX update).
  - `run_ra_v55`: rounds; best round kept; trees kept only for rounds that set a new best.
  - `SteinerOracle`: 16 variants, each a price copy × exp(σ·N(0,1)) plus a 1e-6 tie-break jitter.
    Token t of source s uses variant (7919s + t) mod 16. Per variant: all-pairs shortest paths for
    both the symmetrised prices z and the directed prices. Each tree is the cheaper, *in the perturbed
    directed prices*, of the KMB tree (MST on the metric closure of the terminals in z, expanded,
    oriented away from the root and pruned) and the directed shortest-path tree. Results are cached by
    (variant, source, dests).
  - `run_ra_steiner` (ε/W step, W the running max, cumulative loads) and `steiner_final_trees`
    (coupled per-token uniform draw over rounds).
- **`ra_traces.py`** writes Chakra traces with a BFS-tree all-reduce from rank 0 in 4 phases: reduce,
  broadcast, ack, release.
  - Payload 4·|arcs| + 8 B; ack and release carry 8 B. Tags 2e9 + 10r + phase; node ids offset by 1e9.
  - The MoE start node has 8e6 FLOPs, because a ~0 ns node trips an ASTRA-sim event-queue assertion.
  - `run_astra` uses `--network-configuration`, `--ep-packet-size` and the suppress flags.
- **`run_ra_eval.py`** is the ASTRA-sim driver (`--sizes --tokens --top-k --seeds --traffic
  --v55-rounds --steiner-rounds --total-rounds --eta --eps --sigma --dispatch-rounds --jobs --output
  --workdir`).
  - `run_all.sh` has the exact matrices used.
  - Results go to `results/main/cases/*.json`, with keys `sims[v55round{k}_moe].wall_ms`,
    `sim_seconds`, `rav55_total{R}`, `steiner{R}_moe`, `ar_only_ms`, `analytic.ra_v55_max[R]`,
    `ra_v55_choice[R]` (the chosen round), `compute_ms` and `case`.
  - Per-simulation times: about 15 s (16 ranks, T=1024), 45 s (32 ranks, T=1024), 141 s (16, 5120),
    388 s (32, 5120).
- **`analytic_eval.py`**, the analytical driver:
  - `Topology` (links, cap, capvec, tails, heads, adjacency, v55_costs, cost_clamp, diameter, label).
  - `load_topology(name, top_k)` accepts expander16/32/64/128 and boardfly256. `_v55_weights(tag)`.
  - `sample_picks`, `Requests.build` (roots, sources, tokens, dests, kcount, packed), `floor_bound`.
  - `run_ra_v55` (capacity-aware) and `run_ra_steiner(topo, req, rounds, eps, sigma, oracle, seed,
    checkpoints, lb_every, exact, log, variants=16, lb_rounds=())`. Rows have `max_rel`, `lb_price`,
    `lb_avgprice`, `avg_max_rel` and `sampled_max_rel` at checkpoints.
  - Results go to `results/analytic/*.json`. `run_analytic.sh` has the exact calls.
- **`steiner_exact.c` / `.py`:** exact directed Steiner arborescence (Dreyfus–Wagner), with OpenMP
  and `#pragma omp simd reduction(min:…)`.
  - `ExactSteiner(n, tails, heads, threads).solve(weights_per_arc, roots, packed=(kcount, packed))`
    returns (arcs [R × maxarcs] arc indices, narcs, cost per token).
  - Time per token, top-8, 4 threads: 9 µs (32 nodes), 28 µs (64), 111 µs (128), 512 µs (256).
    Top-6 is much faster.
- **`make_report.py` / `make_analytic.py` / `extra_analysis.py`** build the report figures, tables and
  LaTeX macros.

### 7.2 `oric/microbench/routing_baselines/` (study 2; report `Outputs/routing_baselines_report.pdf`)

- **`topologies.py`**: generators and `load(name)`. Names: expander16/32/64/128, boardfly256,
  dragonfly114 (a=6, h=3, g=19, 8 neighbours, diameter 3), torus4x4, torus4x8, torus4x4x4,
  hypercube64, slimfly50 (MMS q=5, ξ=2, X={1,4}, X'={2,3}).
  - `V55_FAMILIES` = {expander, boardfly, dragonfly, slimfly}. V5.5 is omitted on tori and the
    hypercube (degree 4–6, which it handles badly; the user agreed).
  - `sample_picks`: tile then truncate when the expert count doesn't divide.
- **`baselines.py`:**
  - `all_pairs_hops`.
  - `PathTable(topo, K=16, seed=0x5EED, slack=2, cap=256)`: DFS over exact lengths dist..dist+2,
    pruned with hops+1+dist[v][d] ≤ L, randomised neighbour order, capped at 256 per length, layers
    shuffled. K<16 uses prefixes of the K=16 list.
  - Baselines: `min_hop`; `ksp` (K-shortest random, unicast or multicast union reduced to a BFS
    tree); `valiant`; `ugal_local` (source-local counters); `pair_demand`.
  - `solve_static_lp` (scipy linprog "highs", sparse; x per (pair, path) plus λ) and
    `static_lp_routing`.
- **`run_baselines.py`:** `--topology --tokens --top-k --seed --rounds --v55-rounds --eta --lb-every
  --skip-lp --lp-time-limit --lp-ks --threads --only --tag`.
  - Output `results/<topo>_K<k>_T<T>_seed<seed><tag>.json`, merged on save.
  - It reuses `ra_v55` and `steiner_*` sections from `round_allreduce/results/analytic/...` and
    asserts the floor matches.
  - Expected demand for the static LP comes from seed 0x0BADF00D with 4T tokens, ÷4.
  - The LP section resumes per K.
- **`run_matrix.sh`:** every run under `timeout 2400`.
- **`make_report.py`:** `Case` class, figures (`expander_dots`, `ksweep`, `heatmap`,
  `topology_bars`), tables (`setup_table`, `tax_table`), macros in `numbers.tex` (`g-`, `gp-`, `s-`,
  `t-`, `vsmh-`, `lbfloor-`, `ugalmin-`, `bestbase-`, `g-bestmc-`, ...).
  - It imports round_allreduce's `make_report` via sys.path, so there is a name clash; import this one
    by path (`importlib.util.spec_from_file_location`).

### 7.3 `oric/microbench/mox_migration/` and `oric/microbench/ra_compression/`

- **`mox_migration/migrate.py`:** a prototype of excess-proportional migration for MoX.
  - Modes: `edge`, `replan`, `adopt`. Samplers: `iid`, `ld` (low-discrepancy). Inits: `v55`,
    `random`.
  - Findings in §9.8.
- **`ra_compression/model.py [h_us c_us]`:** timeline model of tree / all-gather / compressed-tree
  all-reduces, combined with stored RA-V5.5 gains. Findings in §9.9.

### 7.4 `oric/microbench/ra_training/` (across-iteration and prefill studies)

| File | Purpose | Key details |
|---|---|---|
| `hfrange.py` | `RangeFile(url)`: a seekable read-only file over HTTP Range requests (urllib, so it goes through the proxy; 8 MB blocks, cached) | Lets pyarrow read single parquet row groups without downloading 0.75 GB files |
| `fetch.py` | FLAME-MoE-Traces subset → `data/<model>/iter_NNNN/layer_NN_rg{0,1}.npy`, int8 (1,048,576 × 6) | Fetches row group 0 of all 17 layers × 11 checkpoints of FLAME-1.7B, row group 1 for layers 02 and 10 (tuning; unused in the end), and the 721M iters 8800/8815, all 11 layers. 231 files, 1.4 GB, about 1 minute, 8 threads |
| `v55c/` | Exact C port of V5.5 (§8): `v55_planner.c`, `v55c.py` (wrapper class `V55C`), `validate.py` | |
| `train_rounds.py` | FLAME across-iteration MoX driver (§9.10) | `Net(G, threads)`: topology expander{G}, E=64, k=6, contiguous placement, V55C, ExactSteiner. Functions `mox_update`, `uniform_prior`, `incall`, `floor_fast` (vectorised; matches `ae.floor_bound`), `requests`, `run`. CLI `--model --layers --gpus --tokens 4096 --batches 4 --etas 0.05 0.25 1.0 --rs --incall-rounds 4 --threads --tag` |
| `calib.py` | Brackets the LP optimum for one batch with a dedicated 48-round exact MWU (`ae.run_ra_steiner`, ε=0.5, σ=0, lb_every 8) | Output `results/calib_721m_layer06.json` |
| `control.py` | Real per-token routing vs MoX-paper-style resampling, plus the co-selection lift | Output `results/control_resampled.json` |
| `analyze.py` | `summarise(model)` (categories within / jump / short gap / collapse) and `forced_direct_diagnosis()` | |
| `handoff.sh` | Relaunched the 64-GPU sweep with 4 threads once the 32-GPU sweep finished | Pattern for sharing CPU between jobs |
| `ra_across.py` | RA-Steiner across iterations, sampling past price vectors (§9.12) | `--layers --gpus --H 16 1 --eps 0.5 --threads`. Output `results/ra_across/*.json` with keys `rs_H{H}_max` and `rs_H{H}_copies` per (ckpt, batch); `--gamma` (discount on cumulative loads, default 1) and `--out` (results subdirectory) |
| `ra_summary.py [subdir] [--skip 4]` | Summarises an RA results directory against the MoX runs on the same batches (ratio to fixed and η=1 MoX, win rate, copies, MoX ÷ floor) | |
| `fetch_isca.py` | Streams the gated ISCA'26 JSON traces (§10.2) | Keeps prefill and decode expert ids, uint8 (tokens, layers, top-k); 6 threads; about 42–63 s per 1,000 queries; about 0.6% download errors, skipped |
| `isca_rounds.py` | DeepSeek-R1 driver (§9.13) | E=256, k=8, random even placement (permutation seed 0x51ACE), topologies expander64 and expander128, streams `prefill` and `context`, `--control` and `--rounds` |
| `data/` (git-ignored) | FLAME subsets; `isca_listing.json` (force-added: per-model file list with sizes); `isca/deepseek-r1/` | |
| `results/` | Committed JSON | `flame-moe-{1.7b,721m}_layer_NN_G{32,64}_T4096.json`: rows with ckpt, batch, `static_max`, `static_copies`, `round_{eta}_max`, `round_{eta}_copies`, `incall4_static_max`, `incall4_round_max`, `floor`, `lb`, `seconds` |

**Batch construction for FLAME** (`train_rounds.run`):
- Checkpoint c, batch b: rows [b·G·T, (b+1)·G·T) of row group 0. The same rows are used at every
  checkpoint, so data is controlled across checkpoints.
- GPU g gets rows [g·T, (g+1)·T): 2 whole 2,048-token sequences at T=4096.
- Expert e lives on GPU e // (64/G).
- 11 checkpoints × 4 batches = **44 rounds per layer**.
- Round-based weights are applied first, then updated with that round's loads (as in training: use the
  current weights, observe, update).

---

## 8. The exact C port of the V5.5 planner (`ra_training/v55c/`)

- **Scope.** Reproduces §5 exactly for `piggyback_generalized` + `source_local_weighted_edge_balance_lookahead`,
  `max_hops` ≤ 7 (we use 3), all ranks active, no `link_load_offsets`, contiguous expert → GPU
  mapping (pass placed expert ids).
- **Data structures.**
  - 128-bit masks (`unsigned __int128`), so G ≤ 128 (`MAXN`).
  - Per-source dense int load matrix n×n.
  - The per-source round-robin hash table is keyed by (C, candidate mask), with capacity the next
    power of two ≥ 4·T·k.
  - All-pairs BFS distances for the stage-3 path enumeration: a DFS restricted to distance layers,
    choosing the best by (max, sum, lexicographic) and counting the shortest paths.
  - `MAXE` = 64 edges per token; overflow returns status −2.
- **Parallelism.** OpenMP over sources (sources are independent because the counters are
  source-local).
- **Exactness argument.**
  - Every choice in the Python code is either a strict lexicographic min/max over keys that include
    unique identifiers (C, mid, start, path), so the order of evaluation doesn't matter, or the
    round-robin counter, which is replicated by key.
  - Floating point is identical: (load+1)·cost, max and sums of two doubles.
  - The duplicate-mid quirk and the residual first-hop deduplication are replicated.
- **Interface.** `V55C(adjacency, n, threads).route(picks (n, T, k) int32 expert ids, experts_per_gpu,
  cost_matrix n×n [default 1.0]) → edges (n, T, 64, 2) int16, counts (n, T)`. `.loads(edges, counts)`
  gives the n×n arc counts; `.cost_matrix(dict)` builds the cost matrix.
- **Validation** (`v55c/validate.py`).
  - Compares every token's edge tuple, including order, with `rc.gen.compute_per_token_routing`.
  - Covers n=16/32/64/128, k=6/8, uniform, lognormal and coarse costs (coarse means many exact ties,
    which exercises the round-robin counter), and random and FLAME picks.
  - **77,824 tokens, 0 mismatches**.
  - Speed-up 26–464× on 4 threads, about 1 µs per token per thread. A 64-GPU × 4,096-token pass takes
    about 0.1 s.
- **Use it whenever you need V5.5 trees at scale;** the Python planner takes about 30–200 µs per token.

---

## 9. Studies, methods and findings (chronological)

Each subsection says: the question, what was done (code, parameters, commands), what was found,
the caveats, and where the full results are.

### 9.1 Feasibility study: distributed MWU multicast packing

**Where:** `round_allreduce/docs/feasibility/REPORT.md`, `mcp_sim.py`, `run_experiments.py`,
`results/`.

**Question:** can a round-based all-reduce algorithm provably achieve
max load ≤ (1+ε)ρ·OPT + O(log |A|)?

**Verdict:**
- **Yes:** MWU price coordination plus local rounding.
  - ρ = 1 with an exact Dreyfus–Wagner oracle (exponential only in the number of destinations,
    which is ≤ 8–12 here).
  - ρ ≤ 4 with the symmetrised MST/KMB oracle.
- **Constant factor in the dense-demand regime:** OPT ≥ NK/d̄ absorbs the additive term.
- **No constant factor in general,** unless NP ⊆ ZPTIME(n^polylog n): undirected congestion
  minimisation (Andrews et al.) transfers via Fact 1, and the LP's integrality gap is
  super-constant.
- **Fact 1 (our observation):** on a bidirected graph, directed and undirected trees are the same,
  so OPT ≤ OPT_und ≤ 2·OPT, and likewise for the LP.

**Simulator** (`mcp_sim.py`): Python MWU with an exact directed DP oracle, LP by column
generation, and a MILP; 64–144-node tori and random graphs. Findings:
- The average comes within 10% of LP* in 10–90 rounds and within 5% in 36–260.
- The dual certificate reaches 93–100% of LP*.
- Per-round loads don't converge; only the average does.
- A damped random "polish" reached OPT or OPT+1.
- **Undamped simultaneous best response flaps:** max load 19 ↔ 224, with an optimum of about 10.
- A pretrained prior saves at most a ln m factor.

**Pitfall:** the configuration-model 8-regular generator in `mcp_sim.py` effectively never yields
a simple graph (it hangs). Use `networkx.random_regular_graph`.

### 9.2 Study 1: round-allreduce (RA-V5.5 / RA-Steiner)

**Where:** report `Outputs/round_allreduce_report.pdf`, `round_allreduce/docs/HANDOFF.md` (read it
for full detail), branch `round-allreduce`.

**Idea.** Optimise the multicast packing LP online, per MoE call, and decentralised: rounds of
local tree building, each followed by one all-reduce of per-link loads.

**RA-Steiner:**
- **Algorithm:**
  - MWU over cumulative loads, with η = ε/W.
  - Oracle: fast (KMB on symmetrised prices vs a directed shortest-path tree) or exact
    Dreyfus–Wagner.
  - Follow-the-perturbed-leader (FTPL) perturbation; per-token sampling from history.
- **Properties:** it provably converges, and a certificate costs one scalar in the all-reduce.
- **Relation to Baltz–Srivastav 2004:** closest to Alg. 2.4 (PST, one price vector per iteration)
  with Alg. 2.20's averaging. An iteration is a Grigoriadis–Khachiyan coordination round.
- **Parameters:** fast (ε, σ) = (1, 0.25); exact (0.5, 0).
- **Width:** measured 2.1–6.0, because rounds herd.

**RA-V5.5:**
- MoX's weight update applied online to the call's real loads, with best-round selection (round 1
  = V5.5).
- η = 1 on expanders and 0.5 on BoardFly, tuned on held-out seed `0x0badf00d`; MoX's offline η is
  0.05.

**ASTRA-sim method:**
- `run_ra_eval.py` at 16 and 32 ranks, recorded traffic, top-8, T ∈ {64, 256, 1024, 5120}, 3 seeds
  (`0xdeadbeef 0xcafebabe 0x12345678`); top-k 10 and 12; uniform traffic.
- The 4-phase BFS all-reduce (reduce, broadcast, ack, release) is emitted in the Chakra traces.
- `run_all.sh` holds the exact matrices. Simulation times: about 15 s (16 ranks, T=1024), 45 s (32,
  1024), 141 s (16, 5120), 388 s (32, 5120).

**Analytical method** (`analytic_eval.py`, `run_analytic.sh`):
- Topologies: 16–128-node expanders and BoardFly.
- Exact oracle (0.5, 0) with LP dual bounds; `--lb-every 2` at 128 nodes; for BoardFly the exact
  oracle runs at the fast run's prices at rounds 0, 8, 16 and 32 (`--lb-rounds`).

**Key results:**
- **ASTRA-sim:** RA-V5.5 is faster than V5.5 end to end in every configuration, all-reduces
  included (−0.7% to −3.8%).
  - One all-reduce costs 4.17 µs (16 ranks) and 4.34 µs (32 ranks) with 500 ns links.
  - Top-k 10/12: 0.2–1.6% better. Uniform traffic: 0.6–2.4% better.
  - RA-Steiner is 3–12% slower than V5.5 in all of these. Its per-round routings herd; only the
    average is good.
- **Analytical, expanders** (gap to the certified bound at 16/32/64/128 nodes):

  | Method | 16 | 32 | 64 | 128 |
  |---|---|---|---|---|
  | V5.5 | 1.04 | 1.07 | 1.16 | 1.40 |
  | RA-V5.5, N=4 | 1.01 | 1.03 | 1.09 | 1.16 |
  | RA-V5.5, N=16 | 1.00 | 1.02 | 1.05 | 1.10 |
  | RA-Steiner exact, N=32 | 1.05 | 1.04 | 1.06 | 1.10 |

- **BoardFly:** RA-Steiner fast reaches 1.45 against V5.5's 1.71, a 15% lower bottleneck. V5.5's
  tax-first trees are the limit there.
- **Planning time:** with sequential planning nothing of the gain is left; GPU planning keeps
  0.6–1.9% at training-size batches.

**The all-reduce release phase.**
- The user noted the release (and arguably the ack) phase isn't needed for correctness: it only
  makes rounds a barrier for measurement.
- Dropping it would raise small-batch gains: at T=64 on 16 ranks, −0.8% becomes about −1.8%
  without release, and about −2.7% with reduce and broadcast only. These are estimates, not
  re-simulated.

**Traffic used:** "file" mode, i.e. per-source distributions from the recorded matrices with
independent draws per token, so there was **no co-selection** (§9.10).

**Relay time in ASTRA-sim** (if ever needed):
- In Chakra traces a relay is a receive followed by a dependent send.
- Inserting a 1 µs compute node (8e8 FLOPs at 800 TFLOP/s) serialises behind
  `HardwareResource`'s one-compute-op-per-rank assertion, which is too pessimistic.
- A realistic model needs a small C++ change (a delay-only node, or a multi-lane forwarding
  engine), about half a day.
- The crude alternative (adding the delay to link latency) also penalises direct hops.

### 9.3 Study 2: routing baselines (analytical)

**Where:** report `Outputs/routing_baselines_report.pdf` (full gap, slowdown and tax tables plus
the K-sweep); code `routing_baselines/`; results `routing_baselines/results/*.json`.

**User's choices:**
- These baselines; drop "MoX trees without weights" and "ECMP random".
- A new report and branch; analytical only (no latencies, no relay time).
- Expanders are the main focus.
- Omit V5.5 and RA-V5.5 on tori and the hypercube (V5.5 can't cope with degree 4–6), keep
  RA-Steiner, and say so in the report.

**Realism rules:**
- One copy per destination **rank** per token, not per expert, and no copy to the token's own rank
  (`rc.destination_sets`).
- Combine mirrors dispatch.
- Tokens are identical to study 1 on expanders and BoardFly (same sampler and seeds); the driver
  asserts that the floor matches.

**Baselines** (`baselines.py`):
- **min-hop:** the repo's `regular_generalized` mode, i.e. `gen.shortest_paths_up_to(adj, s, d,
  diameter)` plus `gen.interleave_by_first_hop`, round-robin per (s, d) across tokens. It is
  ECMP-like, not top-1.
  - **Gotcha:** on the 3D torus and hypercube its fixed sorted order with only about 30 copies per
    pair reuses the same paths (3.2× vs about 2.25× the bound for a random minimal path).
- **PathTable:** K shortest loopless paths per ordered pair, K ≤ 16.
  - DFS over lengths L = dist..dist+2, pruned with hops+1+dist[v][d] ≤ L, random neighbour order,
    ≤ 256 per length.
  - Each length layer is shuffled (seed 0x5EED); K < 16 uses prefixes of the K=16 list.
  - The BoardFly table takes about 28 s.
- **KSP-K unicast:** a uniform random path from the first K, per copy. K ∈ {1, 2, 4, 8, 16}; RNG
  seed `seed^0xB45E + K`.
- **KSP-K multicast:** the union of the token's chosen path arcs, reduced to a BFS out-tree from the
  source and pruned to the destinations.
- **Valiant:** a uniform intermediate w ∉ {s, d}, random shortest paths s→w→d, loops removed.
- **UGAL-L:** per copy, a minimal path vs a Valiant path. Pick minimal if
  (counter[first arc]+1)·hops ≤ the same product for Valiant. Counters are source-local. It ends
  90–97% minimal.
- **Optimal static unicast LP** (HiGHS via `scipy.optimize.linprog`):
  - Formulation: min λ subject to Σ_p x_sdp = 1 and Σ D_sd·x/cap ≤ λ.
  - D is the **expected** demand: pair counts from seed 0x0badf00d with 4T tokens, ÷4.
  - The split is sampled per copy on the evaluation tokens.
  - The reported value is the best over K ≥ 2.
- **Per-call unicast optimum:** the same LP on the call's realised demand. It is a fractional bound
  for unicast over those paths (MPTCP-like), not a routing, and saturates at K=2 (K=4 on 16
  nodes).
- **LP costs:**
  - Seconds up to 64 nodes.
  - 128 nodes: K=4 about 13 minutes, K=8 about 23; K=16 exceeded the 40-minute cap.
  - Dragonfly K=4: 8 minutes, so ≤ 4. BoardFly K=2: about 3 minutes, so ≤ 4.

**Topologies** (`topologies.py`): every node is a GPU with 4 experts; capacity 1, except BoardFly
(cable multiplicity 1 or 2; 16 cables per board).

| Name | Construction | n | deg | diam | arcs |
|---|---|---|---|---|---|
| expander16 / 32 | study 1 circulant swap graphs | 16 / 32 | 8 | 2 | 128 / 256 |
| expander64 | repo `optimized_64n_8d_swaps50000_seed20260626` | 64 | 8 | 3 | 512 |
| expander128 | networkx random 8-regular, seed 20261130 (`round_allreduce/results/analytic/topologies/`) | 128 | 8 | 4 | 1024 |
| boardfly256 | repo `boardfly_256b_32g_seedb04df17`, 32 groups × 8 boards | 256 | 12 nbrs / 16 cables | 3 | 3072 |
| dragonfly114 | Kim et al. 2008: a=6 clique per group, h=3 global links per router, g=19; port i of group G → group G+i+1 | 114 | 8 | 3 | 912 |
| slimfly50 | MMS q=5, ξ=2, X={1,4}, X'={2,3} | 50 | 7 | 2 | 350 |
| torus4x4 / 4x8 / 4x4x4 | wrap-around tori | 16 / 32 / 64 | 4 / 4 / 6 | 4 / 6 / 6 | 64 / 128 / 384 |
| hypercube64 | 6-cube | 64 | 6 | 6 | 384 |

**Traffic and V5.5 coverage:**
- Traffic files: the 64-expert profile for n=16, the 128-expert profile for n=32, and the
  256-expert file otherwise, tiled. For Slim Fly (200 experts) and Dragonfly (456) it is tiled then
  truncated by `tp.sample_picks`, which equals `analytic_eval.sample_picks` when the count divides.
- V5.5 starts from trained weights where they exist (16d8, 32d8, 64d8; BoardFly's `dispatch_5k/k8`),
  otherwise uniform (1/cap).

**Multicast algorithms:**
- Expanders and BoardFly reuse study 1's runs (`reused_from` key in the JSON).
- New topologies:
  - RA-V5.5: 16 rounds, η=1. Held-out check: Dragonfly 597 vs 612 with η=0.5; Slim Fly 361 vs 364.
  - RA-Steiner fast (1, 0.25) and exact (0.5, 0), 32 rounds, with the dual every round.
- No exact oracle on BoardFly (1–3 minutes per round).

**Metrics:**
- **Gap** = load ÷ LB, with LB = max(floor, best exact-oracle dual at MWU prices and at their
  running average). It is valid for any routing, unicast included.
- **Slowdown** = load ÷ floor.
- **Tax** = extra copies ÷ destination copies.
- Comparisons are at equal per-GPU bandwidth, not equal cost.

**Driver:** `run_baselines.py --topology T --tokens N [--seed] [--only sections] [--lp-ks] [--tag]`.
- Sections: `baselines`, `static_lp` (per K), `ra_v55`, `steiner_exact`, `steiner_kmb`.
- `run_matrix.sh`: expanders 16/32 at T 1024/256 × 3 seeds; Exp-64 at T 1024 and 256; Exp-128 at
  T=256; the rest at T=256 with one seed.

**Report generator:** `make_report.py`.
- Figures: `expander_dots`, `ksweep`, `heatmap`, `topology_bars`.
- Macro prefixes in `generated/numbers.tex`: `g-<alg>-<topo>-<T>`, `gp-`, `s-`, `t-`, `vsmh-`,
  `lbfloor-`, `ugalmin-`, `g-bestmc-`, `s-bestmc-`, `n-bestmc-`, `bestbase-`.
- `ALGS` keys: `min_hop`, `ksp_best_ucast`, `static_lp`, `valiant`, `ugal`, `ksp_best_mcast`, `v55`,
  `ra4`, `ra16`, `st_fast`, `st_exact`, and the bound `ucast_opt`. Per-K keys:
  `ksp{K}_ucast|mcast`, `static_lp_{K}`, `ucast_opt_{K}`.
- Report sections: summary, intro, setup, expanders, others ("Which topology is best?"),
  discussion, validity, references.

**Headline findings** (numbers in the report):
1. **Random KSP is weaker than min-hop on expanders.** It is worse at every K on 16–64 nodes and
   about 3% better at its best K on 128. Jellyfish's gains need load-aware splitting (MPTCP ≈ the
   per-call LP); with optimal splits 2–4 paths are enough.
   - Jellyfish used Yen k=8 + MPTCP on random-permutation traffic (light load, collisions); paths
     of 4–5 hops (+20% for an alternative). Ours are 1–2 hops (+50–100%).
   - KSP-1 (2.70) vs min-hop (2.02) on Exp-32 shows the value of ECMP.
2. **The optimal static split is the best realistic unicast baseline:** 16% (64 nodes) and 24%
   (128) better than min-hop. Valiant is 3–5× the bound. UGAL-L behaves like min-hop, because the
   bottleneck is at destination in-links, which a source can't see.
3. **On expanders the gap to MoX is a multicast gap:** the unicast optimum is 1.36–1.69× the bound;
   V5.5 1.04–1.40; RA-V5.5 1.00–1.10.
4. **Dragonfly and BoardFly:** an optimised unicast split rivals V5.5 (1.36 vs 1.40; 1.70 vs 1.71),
   because minimum-copy trees overload global links. Load-aware multicast is still best. The
   BoardFly mechanism is inferred, not tested, and its bound may be loose.
5. **Tori and hypercube:** RA-Steiner exact is within 8–13% of the bound; unicast is 2.0–2.8×.
6. **Topology ranking at equal per-GPU bandwidth:**
   - Expanders are best or tied: best multicast 1.00/1.04/1.16/1.47 × the port limit at
     16/32/64/128.
   - Slim Fly matches them: 1.12 multicast, 1.65 with the unicast optimum.
   - Tori and the hypercube fall behind beyond 16 nodes.
   - Dragonfly and BoardFly are capped by their global links (LB ÷ floor 1.68 and 1.81).
7. **Slim Fly with V5.5:** 1.19 with uniform weights; RA-V5.5 1.13 at N=4 and 1.07 at N=16 (the
   best); RA-Steiner exact 1.10. V5.5 relays 22% extra copies, min-hop 86%.

**ASTRA-sim vs analytical:**
- Expander dispatch matches busiest-link ÷ bandwidth within 0.06% (T ≥ 1024) and 0.3–1.0%
  (T=256).
- The ideal-switch packet model is 4.5–9.4% above its port limit.
- The proxy ignores hop latency, which slightly flatters long paths.

### 9.4 RA-Steiner theory

**Where:** proof sketch `round_allreduce/docs/theory/ra_steiner_proof_sketch.tex` (7 pages; every
statement with its proof idea and source; PDF next to it and in `Outputs/`). Pick up from there.

**Status:**
- The user wants to prove RA-Steiner's theory together, step by step (they first said RA-V5.5, then
  corrected it).
- Only the sketch exists; the full proof is not started.
- Testing the hybrids in the analytical framework (1–2 h) was offered, not chosen.

**What each paper contributes** (from re-reading; uploads in §10.1):
- **Baltz–Srivastav 2004:**
  - §2.1: the LP and its dual. Cor 2.2: weak duality.
  - Thm 2.3: randomised rounding, (1+ε)rOPT + (1+ε)(e−1)√(rOPT ln m).
  - Alg 2.4/2.8 (PST): every request responds to one price vector exp(α c(e)), step
    σ = 5ε/(9αk); iterations grow with the number of requests k.
  - Alg 2.20/2.24: Garg–Könemann with averaging.
  - Alg 3.1 (heuristic): sequential rip-up-and-reroute with prices A^(c(e)−c_max), A the current tree
    size; 100 passes; no proof (an open problem).
  - Setting: undirected, unit capacity, centralised.
- **Arora–Hazan–Kale (AHK):**
  - The core theorem is Cor 2.6 (gains form).
  - §3.2 is our structure (multiplicative weights over links, best responses from the router).
  - §3.4: Garg–Könemann with width reduction (scale each round by its bottleneck; stop when some edge
    reaches ln m/η², giving ≤ m⌈ln m/η²⌉ rounds); one-page proof.
  - §3.5 mentions rounding only.
  - §3.8 (FTPL, Kalai) does not directly cover our price perturbation.
- **DualColl (Ballan–Cohen):**
  - Garg–Könemann with an exact MST oracle. It is exact only because their tree cost counts a
    physical link once per logical edge; our multicast shares copies, so our oracle is a Steiner
    arborescence.
  - Divisible data, so no rounding.
  - Lemma 6.1 (tuple packing): each group's independent cheapest tree is one oracle call, i.e. one
    RA round.
  - Throughput converts to ours by z* = 1/λ*. Ours is their §6 max-min version, not the §4 sum.
    Garg–Könemann's final scaling equals weighting rounds by 1/M_t.
- **Grigoriadis–Khachiyan 1996:**
  - Log-potential price-directive decomposition: O(M(ε⁻² ln ε⁻¹ + ln M)) rounds.
  - **Lower bound:** a restricted decomposition needs Ω(R(M,K)) rounds to get within 2×, with R = M
    when M ≤ K. For us M = links ≤ K = tokens, so factor 2 needs Ω(m) rounds in the worst case.
- **Jansen–Zhang 2008:**
  - A (t,c)-approximate block solver gives O(M(ln M + ε⁻² ln ε⁻¹)) steps, independent of c.
  - For multicast, each block reduces to one Steiner tree.
  - Needs global scalars (θ, ν, τ) every round.

**Facts and decisions reached:**
- **Gaps between the code and the theorem:**
  1. **Learned W:** η = ε/W with W the running max, starting at 1; a round can exceed the W its
     prices used, which breaks the convexity step.
  2. **Noise:** σ = 0.25 log-normal on 16 price copies for the fast oracle; σ = 0 plus a 1e-9 jitter
     for the exact oracle.
- **The modified rule (for the proof):**
  - Recommended: Garg–Könemann per-round normalisation, i.e. gains ℓ_a/M_t, the final average
    weighting round t by 1/M_t, proof from AHK §3.4.
  - Fallback: restart with a doubled W, which reduces to the fixed-W theorem.
  - The coded rule stays a tuned variant.
- **Garg–Könemann correction:** width independence is not an improvement for us, since ω ≲ m/K̄;
  its value is removing W.
- **Step 5 (fast oracle ρ ≤ 4) is nearly trivial:** a factor 2 for directions (equal capacities both
  ways), a factor 2 for KMB; orienting and taking the best of it and the shortest-path tree only
  helps. It covers σ = 0 only.
- **The certified bounds in both reports are already proven by weak duality alone,** whatever the
  step size or noise (exact oracle).
- **Directed → undirected (Fact 1):** used only for hardness and for ρ ≤ 4.
- **Hybrids that keep the proof** (untested):
  - (a) Warm start with V5.5: k arbitrary rounds add ≤ kW/T.
  - (b) Best-of output.
  - (c) MoX as tie-breaker (keep the V5.5 tree if within (1+δ) of the cheapest): (1+δ)-good.
  - (d) MoX weights as the prior, mixed 50/50: costs + ln 2.
  - (e) Carry prices across calls (practical only; this became §9.12 across iterations).

**Proof plan** (my working time, not human time):

| Step | Purpose | Time | Confidence |
|---|---|---|---|
| 1. LP, dual, weak duality, certificate | defines λ*, validates all bounds | 10 min | ~99% |
| 2. Fractional convergence (exact oracle, fixed W) | "provably converges" | 20 min | ~95% |
| 3. Rounding (Chernoff + union bound) | the integral routing actually sent | 15 min | ~95% |
| 4. Decentralised = centralised; capacities | applies to RA on ranks | 10 min | ~98% |
| 5. Fast oracle ρ ≤ 4 | RA-Steiner fast with σ=0 | 15 min | ~90% |
| 6. Learned W as coded | the code's step rule | 45 min | ~70% (~90% with the modified rule) |
| 7. Noise σ > 0 | tuned fast variant | 45 min | ~85% loose e^(2σ·max noise); ~50% tight |
| 8. Compile + numerical check on recorded runs | guard against slips | 30 min | — |

- Core (1–4 plus the check): about 1 hour, 8–10 pages. Full: 2.5–3 hours.
- Human checking: half a day to a day for AHK plus about a day for the note (the user); 2–4 hours
  for a theorist.
- Recommended first write-up: steps 1–5 with the modified rule, step 7 as a remark.

**Reading list given to the user (final):**
1. Our report §2 (`report/sections/lp.tex`).
2. CLRS §29.4 (weak duality).
3. AHK §1.1 (optional), §2 Thm 2.1 with proof, §2.3 Thm 2.5 / Cor 2.6, §3.2.
4. DualColl §4.1, Alg 1, Lemma 6.1 (optional).
5. Chernoff (Mitzenmacher–Upfal ch. 4).

Later: AHK §3.4, §3.3, §3.8; Baltz–Srivastav §2.

**The DualColl/ForestColl objective question:** max-throughput and min-max-load are reciprocal on a
fixed instance (z* = 1/λ*), so their machinery transfers.

### 9.5 All-reduce latency ideas (analytical; the user's pessimistic costs h = 5 µs per hop, c = 20 µs per plan)

**Alternating all-reduce roots** (the user's idea; overlap reduce and broadcast of consecutive
rounds):
- The per-round critical path is c + h·max_v [d(r₁,v) + d(v,r₂)], against c + 2h·ecc(r) for one
  root. The fair baseline is the minimum-eccentricity (centre) root.
- Hops per round (verified by brute force on 2026-12-24):

  | Topology | Single root (2·radius) | Best alternating pair | Flooding all-gather (diameter) |
  |---|---|---|---|
  | Exp-16, Exp-32, Slim Fly-50 | 4 | 4 | 2 |
  | Exp-64 | 6 | 5 | 3 |
  | Exp-128, Dragonfly-114 | 6 | 6 | 4 / 3 |
  | Torus 4×4 | 8 | 4 | 4 |
  | Torus 4×8, hypercube-64 | 12 | 6 | 6 |

- The user's heuristic (min-eccentricity nodes, farthest apart) matched brute force.
- Alternating roots doesn't help on diameter-2 expanders: two roots' neighbourhoods cover at most
  18 nodes, so some node is 2 hops from both.
- The root-free flooding all-gather costs D hops per round. Each node forwards newly learned load
  vectors each step; message size is up to the largest sphere × 4|A| B.
- Net projections (R=4 gains appear mainly at T=5120 on 32 ranks; T ≤ 256 never pays) were quick
  estimates, not saved. **Use `ra_compression/model.py` (§9.9) for authoritative tree and
  all-gather numbers.**
- Dropping the ack and release phases halves the hops.
- Planned ASTRA-sim runs were never executed (the user moved on).

**Other ideas:**
- **Neighbour-only first re-plan** (the user's idea: replan first from neighbours' loads only). It is
  partial information (one hop covers 9/16 or 9/32 of sources), saving only 1 hop over a full
  all-gather on diameter-2 graphs. Assessed, not run.
- **Use round N+1 unmeasured:** rejected by the user, because a final all-reduce is needed.
- **"RA-V5.5 flat at the first step" in the plots:** a convention (N all-reduces give the best of
  rounds 1..N; round 2 rarely regresses: 2 of 33 cases, BoardFly +2.6%).
- **"MoE global loads" idea** (use the previous call's loads): it hinges on slow drift. It led to
  the literature search and the across-iteration study.

### 9.6 Rounds budget, hybrids, centralisation (discussion)

- **4–6 rounds cannot be guaranteed** by any price-coordination method (Grigoriadis–Khachiyan Ω(m)
  for factor 2 when arcs ≤ tokens; Klein–Young Ω(ρ ln m/ε²)).
  - What theory offers at that budget: never worse than MoX (best-of output), a per-call
    certificate (floor or dual), and convergence in the limit.
  - Positioning: theory = LP, certificates, limit convergence, impossibility, safety. Deployment =
    RA-V5.5 or hybrids, judged empirically.
- **Making RA-Steiner as good as MoX early:**
  - Warm start from MoX trees, then switch to MWU: convergence still holds, at an additive kW/T cost.
  - At uniform prices V5.5 is nearly a best response: its copy count is 1.000/1.002/1.016/1.030× the
    exact minimum on Exp-16/32/64/128.
  - **Multi-candidate all-reduce:** carry several candidates' load vectors in one all-reduce (4|A| B
    each), e.g. plan both the warm-started and the plain routing and keep the better.
- **RA-BS** (decentralised Baltz–Srivastav Alg 3.1, a fast heuristic with no guarantees): damping,
  sequential within a rank, their acceptance rule, best round. The user said "leave that".
- **Central GPU planning** (the user's idea):
  - One GPU gathers all (source, destination set) tuples, runs rounds locally and broadcasts.
  - Return the **cost table, not trees**: V5.5 is deterministic per source, so each GPU rebuilds its
    own trees. Gather volume: about 0.66 MB (32 ranks × 5120 × 4 B) to 10.5 MB (128 × 5120 × 16 B).
  - Per-source counters make planning sequential in T, so central planning needs a parallel builder.
    The user said: take the counter-free hit as orthogonal.
  - This led to §9.8 (parallel MoX) and §9.9 (compression).
- **GPU planning kernel time:** I estimated 5–20 µs per round; the user later measured about
  **200 µs**, which overrides this and makes in-call rounds expensive.

### 9.7 Combine cost and planning kernel (short answers that shaped later work)

- **Combine reuses the dispatch trees** (the user's point: two dispatches' worth). My answer: the
  numbers don't change, because the model already counts combine.
  - ASTRA-sim rows (16/32 ranks) use whole MoE-block times: dispatch, compute and combine on the
    reversed trees.
  - The extrapolated rows use 2.28 µs per copy = 2 × 1.15 µs (14,336 B ÷ 12.5 GB/s), i.e. dispatch
    plus combine.
  - Reversing the trees reverses every arc's load, so combine's max load equals dispatch's. The
    benefit is counted twice against a planning cost paid once.
  - **The exception:** if one micro-batch's combine overlaps the next one's dispatch, each link
    carries its dispatch in one direction plus reversed combine traffic. The objective then becomes
    the per-link sum of both directions; RA-V5.5's update would need that combined load, and the
    gains would need re-measuring.
- **Planning kernel time** (my estimate, before the user's measurement):
  - Counter-free: 5–10 µs for a few thousand tokens and 10–20 µs near 150k, plus 3–5 µs launch
    (1–2 µs with CUDA graphs or a persistent kernel).
  - Reasoning: about 1,000 dependent operations per token (5–8 attachments with bitmask AND and
    popcount, cost-table lookups from 1–4 KB of shared memory); throughput about 150M thread-ops at
    roughly 30T/s on an H100-class GPU; load tally with shared-memory histograms.
  - With MoX's per-source counters, tokens run in sequence at 0.5–1 µs each, so T=5120 takes
    milliseconds.
  - **The user then measured about 200 µs per planning pass**, which overrides this.

### 9.8 Improving MoX itself: excess-proportional migration (`mox_migration/migrate.py`)

**Goals (the user's):**
1. Responsive: each round should use the new load information well, so fewer rounds are needed.
2. Fully parallel planning: V5.5's per-source counters make planning sequential within a source.

**Hypothesis.** Replace deterministic tie-breaking with random decisions driven by global loads, and
replace the small multiplicative step with moving the excess.
- After each all-reduce every rank knows each ℓ_a. Pick a target τ = mean + α(max − mean).
- **Who moves:** a tree edge or token on a link with ℓ_a > τ is re-planned with probability
  β(ℓ_a − τ)/ℓ_a, so exactly the excess leaves in expectation.
- **Where to:** alternatives ∝ headroom (τ − ℓ_b)₊, tax-free first.
- **Round 1:** a tax-first random builder weighted by MoX's weights.
- One GPU thread per token; the step comes from the data, not a tuned η.

**Link to Wardrop equilibria and selfish-routing dynamics:**
- A Wardrop equilibrium minimises Beckmann's potential Σ∫ℓ. With steep latencies (x/c)^p the
  potential tends to the max load as p → ∞, the same smoothing role as MWU's exp potential.
- **Naive simultaneous re-planning on stale information oscillates** (Mitzenmacher, "How useful is
  old information?"); the feasibility study measured 19 ↔ 224.
- **The cure is migration probability proportional to gain:**
  - Fischer–Räcke–Vöcking (STOC 2006, adaptive sampling): rounds independent of network size.
  - Berenbrink et al. (distributed selfish load balancing: move i→j with probability 1 − ℓ_j/ℓ_i).
  - Ackermann–Berenbrink–Fischer–Hoefer (PODC 2009, concurrent imitation).
  - Our rule is the bottleneck version, with τ as a global coordination signal.
- **Caveats:**
  - Selfish bottleneck equilibria can be arbitrarily bad (Banner–Orda); that is why τ is global.
  - Tokens are atomic (Rosenthal's potential covers sequential best response, as in Baltz–Srivastav's
    rip-up-and-reroute); simultaneous moves need damping.
  - Citations are from memory, not re-checked.

**Prototype:**
- Inputs: the study 1 tokens and bounds (`round_allreduce/results/analytic/*.json`).
- Modes:
  - `edge`: re-parent one tree edge to another in-tree in-neighbour of the same child, keeping
    copies; `--tax` also allows detours through a new relay.
  - `replan`: re-plan selected tokens with the parallel builder, using headroom weights.
  - `adopt`: V5.5 re-plans everything with RA-V5.5's costs, but only excess-selected tokens adopt
    (isolates goal 1).
- Samplers: `iid`, or `ld` (low-discrepancy u = frac(i·φ + k·plastic + round salt)).
- Inits: `v55` or `random` (parallel tax-first, one destination at a time).
- Tuned on the held-out seed 0x0BADF00D, Exp-32, T=1024 (floor 1014).

**Results:**

| Variant | Max per round (rounds 1–6), or final | Comment |
|---|---|---|
| RA-V5.5 η=1 (= `adopt`, all adopt) | 1088 1071 1050 1050 1048 1044 | reproduced exactly |
| RA-V5.5 η=3 | 1088 1060 1064 1067 1058 1070 | faster at round 2, then oscillates |
| `adopt` η=1, α=0.5/0.75, β=1 | 1070 / 1077 | damping is slower |
| `adopt` η=3, α=0.5/0.75 | 1071 / 1070 | |
| `edge`, v55 init, α=0.75, β=1 | 1077–1079 | only about 30 of 250k edges can move |
| `replan`, v55 init, α=0.75, β=1 | 1073 | |
| Parallel random builder, round 1 | 1194–1213 | +10%, same copies (imbalance, not tax) |
| `replan`, random init, α=0.5, β=1 | 1136 | |

**Verdict: not supported.**
- Goal 1: moving exactly the excess moves too few tokens, without coordination. RA-V5.5's full
  re-plan changes many trees coherently, because the counters spread the changes.
- Goal 2: dropping the counters costs about 10%, a structural loss.

**Partitioned counters** (G interleaved groups per source, independent counters):

| Groups G | Max load | vs one group |
|---|---|---|
| 1 | 1088 | — |
| 4 | 1094 | +0.6% |
| 16 | 1191 | +9% |
| 64 | 1425 | +31% |

Groups start from identical zero counters, so they make identical choices.

**Bugs fixed:** the low-discrepancy sequence didn't vary by round (results froze), so a per-round
salt was added; the batch-attach builder was weak, so it now attaches one destination at a time.

**Next steps:**
1. Partitioned counters with de-correlated starts (staggered, or seeded from global loads).
2. An η schedule in RA-V5.5 (3, then 1) with best-round selection. Test with
   `migrate.py --mode adopt --alpha -1` plus a per-round η option.

Not worth pursuing: single-edge re-parenting; excess-proportional adoption on top of V5.5.

### 9.9 Compressing the all-reduce tree (`ra_compression/model.py`, `results.txt`)

**The idea (the user's).** Leaves send destination sets inward to depth k (k=1: root plus children,
i.e. 9 GPUs; k=0: one GPU). The compute GPUs run RA-V5.5 rounds with 2k hops per round, then
scatter the trees back (about 16 B per token over each leaf's own link). The scatter carries the
destination counts, so no final all-reduce is needed. Motivation: about 150k tokens fit in one
planning wave.

**Assumptions:**
- Quality is RA-V5.5 with counters; compression doesn't change the trees (counters are per source).
- Planning costs c per wave of ≤ 150k tokens.
- Time before dispatch: tree R(c + 2·radius·h); all-gather R(c + D steps), with message size max
  sphere × 4|A|; hybrid gather + R(c·waves + 2k hops) + scatter.
- Transfers use the BFS subtrees at 12.5 GB/s.
- Baseline: online V5.5 (one plan plus one all-gather).
- Gains: 16/32 ranks from stored ASTRA-sim MoE times; 64/128 from stored analytical max loads ×
  2.28 µs per copy, scaled linearly in T. The 64/128 rows are extrapolations (one seed; T=1024 on
  Exp-64, T=256 on Exp-128).

**Results** (net change vs online V5.5 at the best R; h = 5 µs, c = 20 µs):

| Ranks, T | Tree | All-gather | Hybrid k=1 | Central k=0 |
|---|---|---|---|---|
| 16, 1024 | +0.28% | −0.35% | +0.01% | 0.00% |
| 16, 5120 | −0.03% | −0.28% | −0.17% | −0.04% |
| 32, 1024 | −0.14% | −0.71% | −0.44% | −0.74% |
| 32, 5120 | −1.32% | −1.54% | −1.45% | −0.89% |
| 64, 1024 | −1.36% | −1.87% | **−2.14%** | −1.94% |
| 64, 5120 | −4.52% | −4.80% | **−5.01%** | −3.08% |
| 128, 1024 | −12.1% | −9.9% | **−13.2%** | −12.6% |
| 128, 5120 | **−15.0%** | −14.3% | −14.6% | −12.1% |

- At T=256 nothing beats V5.5.
- With optimistic costs (h = 0.5 µs, c = 8 µs) everything wins: 1–2% at 16/32, 4–6% at 64, about
  15% at 128.

**Takeaways:**
- Hybrid k=1 is best or near-best at 64–128 ranks.
- At 16/32 ranks all-gather is best.
- k=0 only helps at small T (central gather and scatter cost 0.2–1 ms at T=5120).
- The routing gain matters more than the scheme; the best R is 6–8 at scale.
- Hops are modelled as latency only; the planning budget is an assumption.

**Combine note:** the user then pointed out that combine reuses the trees (two dispatches' worth).
See §9.7.

### 9.10 MoX with rounds across training iterations (FLAME-MoE)

**The idea (the user's):**
- Real planning kernels take about 200 µs, so in-call rounds are costly.
- MoX is mainly for training, where expert distributions change gradually.
- So treat each training iteration as one round, per MoE layer: start from MoX's uniform-prior
  weights and apply MoX's update after each pass. Compare per iteration with fixed uniform-prior
  weights. No runtime cost (the loads are known after dispatch anyway).

**Literature on drift** (searched on request; details in §10.3):
- Evidence for slow drift: Cong et al. 2404.16914, Pro-Prophet 2411.10003, SmartMoE and Prophet
  (use history), RL post-training 2606.11867, OpenMoE "early routing learning", OLMoE "routing
  saturates early".
- Against: SwiftMoE 2504.19925 (16× change in 3 iterations, early training) and LAER-MoE
  2602.11686.

**Datasets considered:**
- Chosen for training: FLAME-MoE-Traces (§10.2).
- Others found: `whitebadlabs/moe-routing-traces` (CC-BY-4.0, small, inference) and the ISCA'26
  dataset (inference, later used in §9.13).
- Ruled out: the batching report's data source.

**Planner:** the exact C port of V5.5 (§8), required for speed.

**Design decisions (the user's):** 64 GPUs as the priority, skip 16 GPUs; no η tuning for RA-Steiner
("the focus is on MoX"); then 3–4 layers each at 64 and 32 GPUs. In the end all 17 layers were run
at both sizes, because the C port made it cheap.

**Method** (`train_rounds.py`):
- E=64, k=6, G ∈ {32, 64}, contiguous expert placement, T=4096 tokens per GPU (2 sequences).
- 11 checkpoints × 4 batches = 44 rounds per layer; the same token rows at every checkpoint (data
  controlled).
- Weights:
  - uniform prior (§6 recipe);
  - round-based η ∈ {0.05, 0.25, 1.0} (apply, observe, update);
  - 4 in-call RA-V5.5 rounds (η=1, best round), from both the fixed and the round-based weights.
- Metrics: max load; copies; in-degree floor; LB.
- Runs: all 17 layers of FLAME-1.7B at 32 and 64 GPUs; FLAME-721M 8800/8815 (all 11 layers) at 32
  and 64. About 2–4 minutes per (layer, G) with 3–4 threads; the 64-GPU sweep was relaunched with 4
  threads after the 32 finished (`handoff.sh`).

**Results** (ratio to fixed-weight MoX, median over rounds; `analyze.py` prints everything):

| | η=0.05 | η=0.25 | η=1.0 | 4 in-call rounds |
|---|---|---|---|---|
| 1.7B, 32 GPUs, all 731 comparisons | 0.989 | 0.968 | 0.955 | 0.934 (99% of rounds better) |
| 1.7B, 32 GPUs, short gap (11000→11029) | 0.968 | — | 0.938 | — |
| 1.7B, 32 GPUs, collapse, mean | 1.001 | 1.020 | 1.042 | — |
| 1.7B, 64 GPUs, all | 0.986 | 0.963 | 0.944 | 0.934 |
| 1.7B, 64 GPUs, short gap | 0.963 | 0.944 | 0.934 | 0.937 |
| 1.7B, 64 GPUs, collapse (ckpts 3300/4400), mean | 0.994 | 1.002 | 1.015 | 0.960 |
| 721M 8800→8815, 32 / 64 GPUs, η=1 | | | 0.939 / 0.944 | 0.929–0.941 (95–100% better) |

- The win rate vs fixed is 79–87% at η 0.25–1.
- Fixed MoX ÷ floor (median): 1.43 at 32 GPUs, 2.05 at 64.
- In-call rounds from the learned weights equal those from fixed weights (0.934 both).

**Interpretation:** a free 1–6% gain. η=1 matches 4 in-call rounds on short gaps but is risky at
sudden routing changes; η=0.05 is safe but small. Possible fixes: clipping or a trust region
(accept new weights only if the previous iteration's loads improve), or an adaptive η.

**Drift measured in the data** (TV distance of expert popularity):
- 1,100 iterations apart: 0.02–0.04, about batch noise (0.024).
- 29 iterations: 0.008. 721M 8800→8815: 0.006.
- 1.7B checkpoint 3300: a collapse, with the hottest expert about 10× the mean (TV 0.73), recovered
  by 4400.
- Expert popularity is otherwise balanced (hottest 1.1–1.2× the mean; FLAME trains with an
  auxiliary balance loss).

**Calibration** (`calib.py`; 721M layer 06, checkpoint 8815, batch 3; 48 exact MWU rounds):
- LP optimum in [3,203, 3,375] at 32 GPUs (static 4,449) and [4,095, 4,324] at 64 (static 8,118).
- The optimum is within about 5% of the **mean** link load.
- So fixed MoX is 1.32–1.39× the optimum at 32 GPUs and 1.88–1.98× at 64.
- For that batch the in-degree floor is 3,086 at 32 GPUs (mean 3,211), within 4–9% of the optimum.
  At 64 it is 3,349 (mean 4,164), so the optimum is 1.22–1.29× the floor: relays lift the mean above
  the floor on a diameter-3 graph.
- So MoX ÷ floor (median 2.05 at 64) overstates the gap; use ÷ optimum (about 1.9).

**The user's question "this is on random expander? Why is it almost 2× worse?" Diagnosis:**
- `analyze.forced_direct_diagnosis`: forced direct sends are only 4–16% of the busiest link's load,
  so they are **not** the cause.
- **Co-selection funnels** (64 GPUs, checkpoint 11029):
  - Layer 10: arc 39→53 carries 8,624 copies (mean 4,174). 7,949 are relayed for 57 other sources;
    86% of those tokens also go to 39, so the relay is tax-free. P(53|39) = 0.404 vs P(53) = 0.093
    (4.3×).
  - Layer 18: 29→44 carries 9,382; 97% tax-free; lift 6.0×.
  - Per-source concentration is mild: a GPU's most-used destination gets 13–16% of its tokens vs 9%.
- **Mechanism:** tax-first relaying sends a co-selected expert's copies through its partner's GPU.
  Weights can't avoid it, because the alternative costs an extra copy. The LP pays a little tax.
- Worse at 64 than 32: one expert per GPU and diameter 3, so more relaying.

**Control test** (`control.py`; the user asked whether the MoX paper also samples from traffic
matrices, then "Sure try it"):
- Resample each token's experts independently from its source's empirical counts (the paper's
  method), checkpoint 11029, batch 3.
- The top co-selection lift falls from 2× (32 GPUs) and 3.9–8.0× (64) to 0.9×.
- MoX max/mean falls:
  - 32 GPUs: 1.48→1.14, 1.49→1.11, 1.42→1.12.
  - 64 GPUs: 1.78→1.12, 2.07→1.10, 2.21→1.14.
- **Co-selection is the cause. MoX's paper numbers likely rely on traffic without it.**

**FLAME limit:** 64 experts, so at most 64 GPUs (no 128).

### 9.11 How the MoX paper generated its traffic

**From the paper (§3):**
- "We record all layers in three late-training DeepSeek-V3 runs on 16, 32, and 64 GPUs with 256
  experts", plus Qwen-3 235B popularity.
- Popularity is "stable over the sampled iterations and similar across layers"; they "evaluate a
  randomly selected layer"; experts are "randomly and evenly placed".
- Training: 5,120 BF16 tokens of width 7,168 per GPU. Inference: 64–256 tokens.
- 800 Gbps per endpoint, as eight 100 Gbps links; a degree-8 low-radius expander; also TPUv8i
  BoardFly (1,024 TPUs; a 4K-expert projection).
- Claims: within 0.6/3.0/15.1% of an ideal switch at 16/32/64 GPUs (top-8); top-12 0.5/0.6/7.3%;
  inference 2.1–3.6% (16) and 3.1–6.4% (32); min-hop 42–98% slower.

**From the repo:**
- Recorded files are count matrices `traffic_matrices[iteration][src_rank][dst_expert]` (from 64×64
  recordings; the 128/256 files are extrapolated).
- The generator draws each token's experts independently given its source (Gumbel top-k), so the
  **token traces have no co-selection**.

**Caveat:** DeepSeek-V3 uses group-limited routing (≤ 4 of 8 groups) and a different balance method
than FLAME, so its co-selection may differ. The DeepSeek-R1 control answers this.

### 9.12 RA-Steiner across iterations (`ra_across.py`), done

**The problem:** RA-Steiner's output is per-token sampling from the token's own history, but across
iterations the tokens are new.

**The fix (proposed to the user, who said "Yes run RA as well"):** keep the last H price vectors;
each token draws one; take the exact min-price tree. This plays the time-averaged price strategy.
- **Theory sketch:** with stationary or slowly drifting traffic, the expected load equals the
  average induced load, which the MWU guarantee covers; many tokens concentrate around it. Drift
  calls for a sliding window or fixed-share.
- **Why it might win:** min-price trees trade tax for balance, so they can dissolve funnels.

**Implementation:**
- MWU state per H: cumulative loads C, running max W (starting at 1), ε=0.5.
- Prices p = softmax(εC/W). Append to history, keep the last H.
- Token pick = (7919·src + tok + 131·iteration) mod len(history).
- Exact oracle per history vector (`ExactSteiner.solve` on the token subset).
- After each round: C += loads; W = max(W, max load).
- Variants: H=16 ("mix") and H=1 (current prices only).
- **Round 0 uses uniform prices**, i.e. min-copy trees, which are 1.6× worse than MoX on FLAME
  (funnels; no balancing).

**Smoke test** (721M layer 06, 32 GPUs, 8 rounds):
- H=16 goes 1.61× → 0.86–0.90× fixed MoX by rounds 3–8, beating MoX with updated weights
  (0.91–0.94), with copies equal to MoX's (ratio 1.00).
- H=1 herds at 1.36–1.49×.

**Full run:** 1.7B layers 02 06 10 12 14 18, G=32 and 64, 44 rounds each; about 1 s per round at 32
GPUs and about 7–9 s at 64.

**Final result** (FLAME-1.7B, layers 02 06 10 12 14 18; rounds 4–43; `ra_summary.py ra_across`; ratio
to fixed-weight MoX, median over rounds):

| Layer | 32 GPUs, H16 | 32 GPUs, H1 | 64 GPUs, H16 | 64 GPUs, H1 | MoX ÷ floor (32 / 64) |
|---|---|---|---|---|---|
| 02 | 1.31 | 1.38 | 1.21 | 0.98 | 1.39 / 1.76 |
| 06 | 1.12 | 1.25 | 1.15 | 1.06 | 1.62 / 1.69 |
| 10 | 1.18 | 1.27 | 0.79 | **0.63** | 1.50 / 2.69 |
| 12 | 1.19 | 1.27 | 0.90 | **0.79** | 1.44 / 2.14 |
| 14 | 1.00 | 1.03 | 0.82 | **0.67** | 1.75 / 2.87 |
| 18 | 1.15 | 1.21 | 0.95 | **0.70** | 1.46 / 2.32 |

- **At 64 GPUs, on layers with severe funnels** (MoX ÷ floor > 2.1), RA-Steiner with current prices
  (H1) cuts the busiest link 21–37% vs fixed MoX, and 16–34% vs MoX's own across-iteration learning
  (η=1).
- **At 32 GPUs, and on milder 64-GPU layers, it loses** by 0–38%.
- Copies equal MoX's (0.98–1.005), so the gain comes from choosing different relays, not from extra
  tax.
- **H1 beats H16 at 64 GPUs; H16 beats H1 at 32.** The herding story is therefore incomplete:
  responding to current prices is strong where funnels dominate.
- **Discounted loads** (γ=0.9, 32 GPUs, `results/ra_across_g0.9/`): H16 improves 7–13% (median about
  1.16 → 1.09; layers 06 and 14 drop below MoX at 0.98 and 0.87), but it doesn't flip 32 GPUs
  overall. H1 gets worse with discounting.
- **Per-iteration switching** (choose, per layer and iteration, the method with the lowest busiest-link
  load in the previous iteration among MoX η=1, RA H1 and RA H16, all planned in shadow):

  | | MoX η=1 | RA H1 | RA H16 | Switch (previous best) | Per-round oracle best |
  |---|---|---|---|---|---|
  | 32 GPUs (median / mean) | 0.957 / 0.970 | 1.257 / 1.293 | 1.160 / 1.179 | 0.954 / 0.978 | 0.950 / 0.955 |
  | 64 GPUs (median / mean) | 0.938 / 0.947 | 0.838 / 0.926 | 0.942 / 0.998 | **0.820 / 0.828** | 0.796 / 0.802 |

  The switch captures most of RA-Steiner's 64-GPU wins with no loss at 32 GPUs: 18% below fixed MoX at
  64 GPUs.
- **Caveats:**
  - The exact Dreyfus–Wagner oracle is not runtime-feasible on CPU. A GPU exact DP for top-6/8, or the
    fast KMB oracle, is needed and untested here.
  - Shadow planning multiplies planning cost.
  - Shadow loads can share the all-reduce (the multi-candidate idea, §9.6).
  - One token stream per layer; FLAME only.

**Analysis to do:**
- Join with `results/flame-moe-1.7b_<layer>_G<G>_T4096.json` on (ckpt, batch).
- Report rs_H16/static, rs_H1/static, rs/round_1.0, and copies vs MoX copies, per category (within,
  jump, short gap, collapse), skipping the first 2–4 warm-up rounds.

**If 64 GPUs is weak, try:**
- warm-starting C from MoX's loads (or skipping the uniform round in the history);
- a smaller H or recency weighting;
- ε 0.25 or 1;
- the fast KMB oracle (the runtime-feasible version);
- a best-of with MoX's tree per token at the current prices (hybrid (c) of §9.4).

### 9.13 DeepSeek-R1 serving traces (prefill), done

**Why prefill (explained to the user):**
- Prefill processes whole prompts in one pass: thousands of tokens per GPU, bandwidth-bound like
  training, and on the critical path of time-to-first-token.
- Decode is one token per request per step (64–256 per GPU): latency-bound, so link balance barely
  matters.
- A server runs the same model all day; popularity and co-selection are properties of the model, so
  weights learned across batches stay useful.
- DeepSeek-style serving runs prefill on large EP groups, which makes 64–128 GPUs relevant.

**The user's original question:** "Is there any point trying this with inference for an
already-trained model? For 64-128 GPUs." My answer: prefill yes (bandwidth-bound), decode no.

**Dataset:** ISCA'26 (§10.2), DeepSeek-R1-AWQ.
- 24,062 queries, 48.5 GB of JSON.
- Per file: element 0 is the prefill (per layer `selected_experts`, prompt tokens × 8); elements
  1..128 are decode steps (1×8).
- Layers 0–2 are dense (None); MoE layers 3–60; 256 routed experts; top-8.
- Prompts are short in early benchmarks (about 15 tokens per MMLU query), longer later. At 17,000
  queries: 732k prefill and 1.97M decode tokens.

**Fetch** (`fetch_isca.py deepseek-r1`):
- Streams the files listed in `data/isca_listing.json`, 6 threads, urllib through the proxy (the
  token is injected).
- Keeps uint8 arrays `prefill.npy` and `decode.npy` of shape (tokens, 58, 8), plus `meta.json`
  (`moe_layers`, `top_k`, per-query `path`, `start`, `tokens`, `decode_start`, `decode_tokens`,
  `errors`).
- About 0.6% of downloads fail (timeouts) and are skipped.
- Prints progress every 1,000 queries and `ISCA_FETCH_DONE` at the end.

**Driver** (`isca_rounds.py`):
- `Net(G)`: expander64 or expander128, random even placement `slot` (permutation seed 0x51ACE),
  V55C, prior cached at `results/isca/prior_G{G}_K8_E256.json`.
- `stream(model, kind)`: `prefill` (prompts only) or `context` (each query's prompt followed by its
  128 decode tokens, a re-prefill proxy); queries shuffled with seed 0xD5EE4 and concatenated.
- `batches()`: G×T chunks.
- `resample()`: the paper-style control, independent draws from each source's counts.
- `lift()`: max co-selection lift over GPU pairs.
- `incall()`: 4 in-call rounds.
- `control()`: all 58 layers, first batch: MoX max/mean real vs resampled, plus lift. Output
  `results/isca/control_{model}_{stream}_G{G}_T{T}.json`.
- `rounds()`: layers [3, 13, 23, 33, 43, 60]; η ∈ {0.05, 0.25, 1.0}; 4 in-call rounds; every
  available batch. Output `results/isca/rounds_{tag}.json`.
- Calibration with the exact oracle is skipped at 128 GPUs (too slow at k=8).
- Smoke-tested on synthetic data (random picks give lift about 1.1–1.2×, max/mean about 1.2).

**Control result** (`results/isca/control_deepseek-r1_context_G{64,128}_T2048.json`; context
stream, first batch, all 58 MoE layers):

| | 64 GPUs | 128 GPUs |
|---|---|---|
| MoX max load, real ÷ resampled (median over layers) | 1.10 (0.99–1.48; worse in 57/58 layers) | 1.135 (1.03–1.41; worse in 58/58) |
| Co-selection lift, real vs resampled (median) | 1.7× (1.5–3.9) vs 0.97× | 3.8× (3.0–27) vs 1.03× |
| MoX ÷ floor, real vs resampled | 1.21 vs 1.16 | 1.25 vs 1.15 |
| Floor ÷ mean load (popularity skew) | 1.50 | 1.87 |

- **Co-selection is real in DeepSeek-R1 and costs MoX about 10–14%**, less than on FLAME (where
  resampling cut max/mean from about 2 to 1.1 at 64 GPUs).
- DeepSeek's bottleneck is mostly **expert-popularity skew**: hot destination GPUs push the in-degree
  floor to 1.5–1.9× the mean. No routing can fix that; placement or replication can.
- Caveats: one batch per layer; quantised checkpoint; a context-stream proxy.

**Rounds result** (`results/isca/rounds_deepseek-r1_context_G{64,128}_T2048.json`):
- Setup: layers 3, 13, 23, 33, 43, 60; 29 batches at 64 GPUs and 14 at 128; batch 0 excluded (the
  round-based weights equal the prior there). Ratios are to fixed-weight MoX, median over layers ×
  batches, with the win rate in brackets.

| | η=0.05 | η=0.25 | η=1.0 | 4 in-call (fixed start) | 4 in-call (learned start) |
|---|---|---|---|---|---|
| 64 GPUs (168 comparisons) | 0.968 (100%) | 0.947 (99%) | 0.965 (93%) | 0.923 (100%) | 0.921 |
| 128 GPUs (78 comparisons) | 0.962 (100%) | 0.926 (100%) | 0.930 (100%) | 0.896 (100%) | 0.893 |

- **Across-batch learning works well on a fixed, trained model:** 3–7.5% at no runtime cost, winning
  in almost every batch.
  - It is more consistent than in training (there is no drift: shuffled queries form a stationary
    stream).
  - η=0.25 is the sweet spot; η=1 over-reacts at 64 GPUs.
  - Gains are larger at 128 GPUs.
- 4 in-call rounds reach 8–11%; starting them from the learned weights adds about 0.3%.
- Fixed MoX: max ÷ mean load 1.5–3.25; ÷ in-degree floor 1.17–1.64 (popularity skew keeps the floor
  high).
- **Caveat:** real serving traffic shifts with the workload mix, so the stationarity here is
  optimistic. Use η ≈ 0.25 with a safeguard.

**Questions to answer:**
- Real DeepSeek co-selection lift vs chance (answered above).
- MoX's max/mean on real vs resampled traffic.
- Whether across-batch weights help.

**If the funnels are confirmed on DeepSeek:**
- Co-selection-aware expert placement (cluster co-selected experts onto the same or neighbouring
  GPUs, e.g. by graph partitioning on the co-selection matrix).
- A tax-for-balance variant of V5.5.
- RA-Steiner across batches.


### 9.14 Theory for rounds across iterations (discussion with the user, 2026-12-24)

**The user's concern:**
- RA-Steiner's guarantee is for the average over rounds, realised by each token sampling from its
  own history. That makes no sense when every iteration has new tokens.
- MoX generalises naturally because its routing depends only on its current weights.
- Wanted: a theory of the form "with identical traffic it converges; with slightly different traffic
  it degrades gracefully".

**Answer: average over strategies, not over trees.**
- The time-averaged routing equals a *mixed strategy over price vectors*: draw p uniformly from
  {p_1..p_T}, then best-respond to it.
- For identical tokens this is exactly the old algorithm: a token's tree in round r is its best
  response to p_r.
- The mixed strategy is a policy, so it applies to *new* tokens.

**The right model:**
- Each iteration draws N i.i.d. tokens (source, destination set) from a distribution P_t. "Same each
  time" means P_t = P (tokens never literally repeat). "Slightly different" means bounded drift of
  P_t, or of the expected load profile.

**Theorem shapes (sketch; constants not worked out):**
1. **Stationary.** Deploy the mixture over all past vectors per token. Update MWU with the
   *best-response* loads of the newest vector p_t. Then the per-iteration max load is at most
   (1+ε)ρλ*(NP) + O(W ln m/(εT)) + O(√(λ* ln m)) with high probability. The steps:
   - the realised MWU regret inequality, using p_t·L_t^BR ≤ ρλ*(D_t), since each token picks its
     cheapest tree;
   - a martingale step from realised to expected BR loads (tokens are fresh each iteration);
   - λ*(D_t) concentrates around λ*(NP);
   - the deployed mixture's expected load is the average of the expected BR loads;
   - Chernoff plus a union bound for the realised max.

   The identical-token case recovers the in-call theorem.
2. **Drift.** Use fixed-share MWU (Herbster–Warmuth) or a sliding window or discounting, and mix over
   a window of H vectors. The excess becomes O(W ln(mT)/(εH)) + (drift of the load profile over H
   iterations). Choosing H trades the two terms, giving an excess of roughly O(√(W·drift·ln(mT)/ε))
   that vanishes as drift → 0.
   - A crude drift measure (N × TV per step) is very pessimistic.
   - A "load-Lipschitz" measure (the change in any fixed policy's per-arc expected load) is the right
     refinement.
3. **Why it fits training:** there are thousands of iterations, so MWU's O(1/T) convergence is
   affordable. The 4–6-round in-call limit does not apply; drift is the only cost.

**Two implementation changes required by the theorem** (the `ra_across.py` run in §9.12 violated
both, so the theory-consistent variant is **untested**):
- (a) The MWU gains must be best-response loads for p_t, not the deployed mixture's loads; the
  inequality p_t·L ≤ ρλ* fails for the mixture. Cheap unbiased estimate: n × (loads of the tokens that
  drew p_t, about N/n of them); or plan a shadow best response for all tokens.
- (b) The mixture must be the uniform average over all rounds (stationary), or a fixed-share/discounted
  weighting with a matching horizon. A hard window over undiscounted MWU prices keeps only late,
  extreme vectors.

Also: **warm-start offline**, like MoX's uniform-prior training. Run R₀ in-call MWU rounds on a sample
batch and store those vectors as the initial mixture. This removes the bad early rounds (uniform
prices give min-copy trees, 1.6× worse than MoX on FLAME).

**Alternative with no averaging in deployment (closest to MoX's structure):**
- Regularised dynamics with last-iterate convergence.
  - Prices = logit, at a *fixed* temperature, of the discounted average loads ("smooth fictitious
    play").
  - Router = perturbed best response to the current prices (per-token noise on prices, as the fast
    oracle's σ already does).
- In zero-sum games stochastic fictitious play converges globally (Hofbauer & Sandholm, Econometrica
  70(6) 2002). Entropy-regularised zero-sum games have linear last-iterate convergence (Cen, Wei &
  Chi, NeurIPS 2021, from memory).
- A linear rate gives tracking under drift: error ≲ drift per step ÷ contraction rate.
- Cost: a regularisation bias, λ_reg* − λ* ≲ temperature × log terms.
- Time-varying zero-sum games with dynamic-NE-regret bounds in terms of payoff variation: Zhang, Zhao,
  Luo & Zhou, ICML 2022 (arXiv 2201.12736). Also Duvocelle, Mertikopoulos, Staudigl & Vermeulen (Math.
  OR 2023, from memory); Besbes–Gur–Zeevi (non-stationary stochastic optimisation, variation budget).

**The three algorithms side by side** (as laid out for the user):
- **A (RA-Steiner in-call):** the same tokens for R rounds. Prices exp(εC/W) sharpen each round.
  Every token best-responds to the same prices, so any single round herds. Output: each token
  dispatches on its tree from one uniformly random round (code: a per-token uniform u_i drawn once
  per call, round ⌈u_i R⌉; `steiner_final_trees`, `sampled_loads`). Only the average converges.
- **B (price-vector mixture across calls):** one pass per call. Each new token draws a vector from
  the pool of past price vectors and best-responds to it. MWU is fed the best-response loads of the
  newest vector (shadow pass, or the scaled subsample). The deployed mixture converges per call.
- **C (smooth fictitious play / perturbed best-response dynamics):**
  - State: average loads L̄ (1/t average for stationary traffic, EMA for drift).
  - Prices p = softmax(β L̄/W) at a fixed temperature. This is the gradient of the convex potential
    Φ(L) = (W/β) ln Σ_a exp(βL_a/W), a smooth max.
  - Each token adds its own random noise to p (e.g. log-normal per link, like the fast oracle's σ)
    and takes its cheapest tree. Then L̄ ← average including the new loads.
  - With σ=0 this is Frank–Wolfe on Φ: only the average converges, and the deployed routing still
    herds.
  - With σ>0 the response is continuous. A fixed point L̃ = F(L̃) exists and is attracting
    (perturbed BR dynamics in a convex potential / stable game). So the *deployed* routing converges
    per call, with nothing sampled from history.
  - Bias ≈ (W/β) ln m plus the noise's cost.
  - Theory: Hofbauer–Sandholm 2002 (SFP converges in zero-sum and potential games); Hofbauer–Sandholm
    2009 "Stable games and their dynamics" (from memory).
  - **C is a principled MoX:** MoX's state is also accumulated loads, and its routing uses only the
    current costs. Its clamp [0.1, 10] acts like a fixed temperature. Its round-robin counters are a
    deterministic stand-in for C's per-token noise. But MoX only considers tax-first trees.

**MoX for comparison:** no convergence theorem even for stationary traffic. Its weights only break
ties among tax-first trees, so even a perfect equilibrium of its dynamics is limited to the best
tax-first routing (the funnels, §9.10).

**Next step (offered):** test the theory-consistent variant (best-response gains, full mixture,
offline warm start), plus the regularised last-iterate variant. A few minutes per layer at 32 GPUs.


### 9.15 B and C vs MoX vs the optimum, across calls (training and prefill)

**Request (the user's):**
- Test B (price-vector mixture, epoch form) and C (smooth fictitious play) against MoX (uniform-prior
  fixed weights, and per-call updated weights) and the theoretical optima.
- Both training (FLAME) and prefill (DeepSeek-R1).
- Hot loops in C; light tuning only; sleep on long jobs.

**Driver:** `ra_training/bc_rounds.py`.
- All methods run on identical batches in one process. Hot loops are C: V55C for MoX trees and
  `ExactSteiner` (Dreyfus–Wagner) for B and C. Python loops over at most 2H or V vectors per call.
- Per call it records:
  - `floor`;
  - MoX `mox_fixed_max`, `mox_0.25_max`, `mox_1.0_max` (MoX's update after each call), `mean`;
  - B `B_max`, `B_copies`, `B_br_max` (the shadow pure best response; shows herding), `lb_dual`;
  - C `C_max`, `C_copies`.
- `lb_dual` is the shadow pass's total price with prices summing to 1. It is a **certified LP lower
  bound for that batch, for free**. Use LB = max(floor, lb_dual) per call. The best method's max is an
  integral upper bound on OPT.
- Datasets:
  - `flame`: FLAME-1.7B, 11 checkpoints × 4 batches, T=4096, contiguous placement.
  - `isca`: the DeepSeek-R1 context stream, T=2048, placement seed 0x51ACE. 29 calls at 64 GPUs, 14 at
    128.
- Output: `results/bc/<dataset>_<layer>_G<G>_T<T>.json`. Summarise with `python bc_summary.py`: per
  file, the medians vs MoX-fixed and vs LB, B's win rate vs the best per-call-updated MoX, and ratios
  to the dedicated optimum brackets where the batch matches.

**Fairness:** every method gets offline training on uniform-random tokens only.
- MoX: its prior (30 iterations, 1,000 tokens per GPU).
- B: epoch −1 = H MWU rounds on 512 uniform tokens per GPU.
- C: initial L̄ from H rounds of its own dynamics on fresh uniform tokens.

**B parameters (chosen, not tuned):**
- H=8, so memory is 2H = 16 vectors; ε=0.5; width W learned (running max).
- Epoch warm start: log q = log(0.9·mean(previous pool) + 0.1·uniform), with C reset to 0.
- Deployed pool = previous epoch plus the current epoch so far, uniform weights. Token draw =
  (7919·src + 104729·tok + 131·t + 17) mod |pool|.
- The shadow pass feeds MWU (the best-response loads the theorem needs).

**C parameters and the sweep that chose them** (FLAME layer_10, 32 GPUs, 16 calls, C only;
`results/bc/sweep_C/`; median C/MoX-fixed over calls 4–15, copies vs MoX in brackets):

| Smoothing | Settings and results |
|---|---|
| Per-arc log-normal noise (`--perturb arc`) | β1 σ0.5: 1.73 (copies 1.22); β2 σ0.5: 1.87; β2 σ1.0: 2.62 (1.49); β4 σ1.0: 2.79; β4 σ2.0: 3.27 (1.80) |
| Random congestion sensitivity, βu with u~U(0,2), plus σ=0.05 jitter (`--perturb beta`, default) | β1: **1.30** (0.999); β2: 1.50 (1.02); β4: 2.43; β8: 3.18; β16: 6.61 |

- The first version (β=6, σ=0.3 per arc) gave 2–10× MoX.
- Chosen for the main runs: random sensitivity, β=1, σ=0.05, V=32 variants, EMA step α=0.2 (constant).
- **Diagnosis: C does not work in this form.**
  - Per-arc noise large enough to smooth the response makes the exact oracle choose trees with extra
    relays (copies +22–80%).
  - Random sensitivity rescales the prices but keeps every token's *ranking* of arcs identical, so
    tokens still move in lockstep.
  - Stronger congestion response herds harder.
  - B works because its pool vectors (successive MWU rounds) rank arcs *differently*, so the mixture
    of best responses is diverse.
  - A tax-neutral smoothing (noise only among equal-copy trees, e.g. a per-copy base cost plus
    congestion and noise) is the untested fix.

**Smoke check (B):** FLAME layer_10 at 32 GPUs, calls 0–2: B is 1.07–1.16× MoX-fixed (using the
offline pool).

**DeepSeek-R1 optimum brackets** (`calib_isca.py`, 64 GPUs, context batch 1, 48 rounds;
`results/isca/calib_deepseek-r1_context_G64_T2048.json`):

| Layer | Optimum bracket | MoX fixed vs optimum | 4 in-call rounds vs optimum |
|---|---|---|---|
| 3 | [3,402, 3,567] | 1.47–1.54× | 1.37–1.43× |
| 33 | [3,621, 3,765] | 1.13–1.17× | 1.03–1.07× |
| 60 | [3,117, 3,195] | 1.49–1.53× | 1.32–1.35× |

The in-degree floor *equals* the lower bound in all three, and the optimum is within 2.5–5% of it: on
DeepSeek the floor is nearly tight (unlike FLAME at 64 GPUs).

**128 GPUs, layer 3, batch 1** (`calib_isca.py --gpus 128 --layers 3 --rounds 32 --lb-every 4`;
3,065 s; `results/isca/calib_deepseek-r1_context_G128_T2048.json`):
- Optimum in **[4,575, 4,898]**; the floor again equals the LB. The bracket is wider (7%) because only
  32 rounds were run.
- At this batch (call 1): fixed MoX 6,344 = 1.30–1.39×; in-call 4 rounds 5,759 = 1.18–1.26×; updated
  MoX η=1 1.19–1.28×; B 1.69–1.81× and C 1.72–1.84× (both still on the offline pool at call 1).
- Since the floor is a valid lower bound for every batch, B's epoch-1 ratio to the floor
  (1.09–1.16×) certifies that **B is at most 9–16% above optimal in epoch 1**.

**Results** (`python bc_summary.py`; ratios of busiest-link load; DeepSeek at 128 GPUs is layer 3
only, see below):

*Median over calls 1.. vs fixed MoX* (B / C / best updated MoX), and B's win rate against the best
updated MoX:

| Case | Layer: B / C / best updated MoX (B's win rate) |
|---|---|
| FLAME 32 GPUs | 02: 1.13 / 1.16 / 0.97 (9%) · 06: 0.97 / 0.94 / 0.96 (40%) · 10: 1.04 / 1.08 / 0.95 (33%) · 12: 1.01 / 1.10 / 0.95 (40%) · 14: 0.91 / 0.88 / 0.97 (65%) · 18: 1.05 / 1.08 / 0.93 (23%) |
| FLAME 64 GPUs | 02: 1.21 / 0.95 / 0.94 (16%) · 06: 1.06 / 1.05 / 0.94 (2%) · **10: 0.71 / 0.68 / 0.94 (91%)** · **14: 0.74 / 0.64 / 0.93 (77%)** |
| DeepSeek 64 GPUs | **3: 0.73 / 0.86 / 0.96 (79%)** · 13: 0.92 / 1.08 / 0.94 (61%) · 33: 0.97 / 1.20 / 0.96 (46%) · **60: 0.76 / 0.89 / 0.92 (75%)** |
| DeepSeek 128 GPUs | 3: 1.10 / 1.20 / 0.91 (46%) over all 13 calls; **epoch 1 only (calls 8–13): B 0.78–0.83, best updated MoX 0.90–0.91, B wins 6/6** |

**DeepSeek 128 GPUs, layer 3, in detail** (`results/bc/isca_3_G128_T2048.json`; 14 calls; about 200 s
per call with 4 threads, 2,821 s total):
- Only 14 calls exist at 128 GPUs, so epoch 0 (calls 0–7, deploying the offline uniform-traffic
  pool) is 8 of the 13 calls in the median. The all-calls median therefore mostly measures the
  uniform start.
- B vs the best updated MoX by call: 1.35 1.42 1.40 1.30 1.26 1.30 1.19 1.21 | **0.90 0.90 0.91 0.91
  0.87 0.87** (the bar marks the epoch switch).
- C vs the best updated MoX: epoch 0 median 1.36, epoch 1 median 1.18 (1.12–1.60).
- Against the in-degree floor (≈ 4,540–4,640, which is the LB here; B's shadow dual is weak at 128
  GPUs, 3,086–3,239): in epoch 1, B is **1.09–1.16×**, fixed MoX 1.38–1.41×, and the best updated
  MoX 1.25–1.28×.
- The pure best response to B's newest price vector (`B_br_max`) is 1.2–1.8× B's mixture in epoch 1
  (6,398–8,988 vs 4,982–5,312). This is the herding the theory predicts; the mixture is essential.
- Layer 60 at 128 GPUs was killed by the 4,200 s stage timeout, which was too short (layer 3 alone
  took 2,821 s). Rerun it alone if needed:
  `bc_rounds.py --dataset isca --gpus 128 --layers 60 --beta 1 --sigma 0.05` (about 47 min).

*Median vs LB = max(floor, B's shadow dual)*, as fixed MoX / best updated MoX / B / C:

| Case | Range over layers |
|---|---|
| FLAME 32 GPUs | 1.38–1.72 / 1.31–1.70 / 1.39–1.54 / 1.51–1.60 |
| FLAME 64 GPUs | 1.44–2.45 / 1.31–2.25 / 1.43–2.05 / 1.49–1.61 |
| DeepSeek 64 GPUs | 1.19–1.54 / 1.13–1.47 / **1.12–1.16** / 1.31–1.42 |
| DeepSeek 128 GPUs (layer 3) | all calls: 1.39 / 1.27 / 1.52 / 1.65; **epoch 1: 1.38–1.41 / 1.25–1.28 / 1.09–1.16 / 1.41–2.00** |

On DeepSeek at 64 GPUs LB ≈ OPT within about 5%, so B is about 1.1–1.15× optimal there.

*At the dedicated optimum brackets, last FLAME checkpoint (11029, batch 3 = call 43)*, as multiples of
the optimum: fixed MoX / updated MoX η=1 / B / C:

| GPUs | Layer: fixed MoX / updated MoX / B / C |
|---|---|
| 32 | 02: 1.43–1.49 / 1.36–1.41 / **1.21–1.26** / 1.39–1.44 · 06: 1.63–1.67 / 1.55–1.58 / **1.15–1.18** / 1.36–1.40 · 10: 1.44–1.49 / 1.32–1.37 / **1.19–1.23** / 1.33–1.37 · 12: 1.41–1.46 / 1.33–1.38 / **1.12–1.16** / 1.45–1.51 · 14: 1.71–1.78 / 1.65–1.72 / **1.12–1.17** / 1.42–1.48 · 18: 1.36–1.43 / 1.28–1.34 / **1.21–1.27** / 1.50–1.57 |
| 64 | 02: 1.71–1.81 / 1.54–1.63 / **1.32–1.40** / 1.43–1.52 · 06: 1.44–1.47 / 1.21–1.24 / **1.20–1.23** / 1.40–1.44 · 10: 2.00–2.10 / 1.89–1.98 / **1.15–1.21** / 1.39–1.45 · 14: 2.43–2.58 / 2.25–2.39 / **1.58–1.68** / 1.73–1.83 |

- FLAME optimum brackets at that batch: 32 GPUs ≈ [3,236–3,301, 3,326–3,456]; 64 GPUs ≈ [4,103–4,137,
  4,241–4,365] (`results/calib_flame17b_11029_b3.json`).
- The DeepSeek brackets are at batch 1 (call 1), where B and C are still on the offline pool. Do not
  read those as B/C's steady state (there B is 1.60–1.71× at call 1, against a median of 1.12–1.16× LB).

*Trend over epochs* (median ratio to the best updated MoX, epochs of 8 calls):

| Case | B, epochs 0 → 5 | C |
|---|---|---|
| FLAME 32 GPUs | 1.12, 1.12, 1.33, 1.08, **0.92, 0.90** | 1.39 → about 1.1 |
| FLAME 64 GPUs | 1.11, 1.06, 1.05, 0.94, **0.86, 0.77** | 1.28 → 0.73–0.82 |
| DeepSeek 64 GPUs | 1.09, **0.93, 0.89, 0.89** (epochs 0–3) | about 1.0–1.06 |
| DeepSeek 128 GPUs (layer 3) | 1.30, **0.90** (epochs 0–1) | 1.36, 1.18 |

- Epoch 2 at FLAME 32 GPUs deploys epoch 1's pool, which was learned during the checkpoint-3300
  routing collapse.

**Interpretation:**
- **B converges across calls, as the theory predicts.** Early epochs are handicapped by the
  uniform-traffic offline start.
- By the end, B beats the best per-call-updated MoX by 10–23%. At the last FLAME checkpoint it is
  1.12–1.27× optimal at 32 GPUs (MoX 1.28–1.72×) and 1.15–1.68× at 64 GPUs (MoX 1.21–2.58×).
- On stationary prefill it converges within about 1 epoch, to about 1.1–1.15× optimal.
- The median over all calls understates B for long runs. Real training has thousands of iterations,
  so the steady state is what matters.
- **C is unexpectedly strong at FLAME 64 GPUs** on the funnel-heavy layers (0.64–0.68× fixed MoX), but
  worse elsewhere. Its smoothing problem (above) limits it.
- **Caveats:**
  - The exact oracle is not runtime-feasible. A GPU exact DP or the fast oracle needs testing.
  - B needs a shadow pass, i.e. 2 planning passes per call.
  - One token stream per layer; H, ε and β were not tuned beyond the small C sweep.

---

## 10. Literature and datasets

### 10.1 Papers the user uploaded

Uploads are in `/root/.claude/uploads/a9e6aca9-2d4f-520e-97dc-5deba22b42b7/`, outside the repo; they
may not survive a new session, so ask the user to re-upload if needed. They are not committed
(several are paywalled). Text extracts are in the scratchpad `papers/*.txt` (also temporary).

| File (prefix) | Paper | Use |
|---|---|---|
| `890e97a7-RO_2004__38_4_319_0.pdf` | Baltz & Srivastav 2004, RAIRO-OR 38:319–344, "Fast approximation of minimum multicast congestion" | Closest prior work: the LP, MWU (PST, Garg–Könemann) and the heuristic Alg 3.1 |
| `c908b32e-v008a006.pdf` | Arora, Hazan & Kale 2012, Theory of Computing 8:121–164 | The MWU meta-algorithm; Cor 2.6 is the core of the convergence proof |
| `039a5496-2610.15704v1.pdf` | Ballan & Cohen, DualColl, arXiv 2610.15704 | Garg–Könemann for collectives; Lemma 6.1 (decentralised = centralised) |
| `da366be3-moor.21.2.321.pdf` | Grigoriadis & Khachiyan 1996, Math. OR 21(2) | Coordination-round complexity and lower bound (scanned; read as images) |
| `c75c7c4b-Approximation_algorithms_for_general_packing_probl.pdf` | Jansen & Zhang 2008, Math. Prog. 114 | Block-solver framework |
| `593aa2ba-multicast-packing.pdf` | Chen, Günlük & Yener 2000 | Multicast packing (background) |
| `843a5dd7-2607.20220v1.pdf` | The MoX paper (Cohen et al., arXiv 2607.20220) | §9.11 |
| `ce19e9c8-1110.1687v3.pdf` | Jellyfish (Singla et al.) | KSP + MPTCP comparison (§9.3) |
| a batching report PDF | The user's "batching report" | Mostly irrelevant; it pointed to the ISCA dataset and gave the 200 µs kernel figure context |

**Other references used** (not uploaded; from memory or search):
- Andrews et al. (hardness of congestion minimisation).
- Klein–Young (MWU lower bound Ω(ρ ln m/ε²)).
- Garg–Könemann.
- Mitzenmacher ("How useful is old information?").
- Fischer–Räcke–Vöcking (STOC 2006).
- Berenbrink et al.
- Ackermann–Berenbrink–Fischer–Hoefer (PODC 2009).
- Banner–Orda (bottleneck routing games).
- Rosenthal (congestion-game potential).
- Kim et al. 2008 (Dragonfly).
- Besta–Hoefler (Slim Fly, MMS graphs).

### 10.2 Routing-trace datasets

| Dataset | What | Access / licence | Used? |
|---|---|---|---|
| [CMU-FLAME/FLAME-MoE-Traces](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces) | FLAME-MoE (CMU; Apache-2.0 models trained with Megatron, aux balance loss): 3 models, 64 routed experts, top-6, 11 checkpoints across pretraining. Every checkpoint routes the same 52.4M tokens. Parquet per (checkpoint, layer), 50 row groups of 1,048,576 rows, columns of 6 expert ids. 1.7B: 17 MoE layers (we used layers 02–18); checkpoints 1100…11000 every 1,100 plus 11029. 721M: checkpoints 8800 and 8815 only, 11 MoE layers | Public, Apache-2.0 | **Yes** (training study) |
| [core12345/MoE_expert_selection_trace](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) | Companion to "Patterns behind Chaos" (arXiv [2510.05497](https://arxiv.org/abs/2510.05497), ISCA 2026; UCSD Yufei Ding's group + Po-An Tsai, NVIDIA). DeepSeek-R1 (AWQ 4-bit), Kimi-K2-Thinking, Qwen3-235B (FP8), Llama-4-Maverick on MMLU, HellaSwag, LiveCodeBench, HuggingFaceH4, Chinese-SimpleQA and Chinese MMLU. JSON per query: element 0 prefill (tokens × 8 per layer), 1..128 decode steps. DeepSeek 24,062 queries / 48.5 GB; Kimi 31,593 / 58 GB; Qwen 23,756 / 78 GB | Gated (auto-approve after accepting terms); **no licence stated**; token saved | **Yes** (prefill study, DeepSeek-R1) |
| [whitebadlabs/moe-routing-traces](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces) | Qwen3-30B-A3B, Qwen3.6-35B, gpt-oss-120b, DeepSeek-V2-Lite, GLM-5.3-Flash; WildChat, math and code prompts | CC-BY-4.0, public; a small independent lab, December 2026; about 350–400k prefill tokens per model (2–3 batches at 128 GPUs) | No (backup) |
| `phi-tiny-moe-fineweb-edu-topk-router-traces` | Phi-tiny-MoE, 10M tokens of FineWeb-Edu | HF hub | No |
| `moe-anywhere-routing-traces` | One Qwen3.6-35B fine-tune, about 19k generated tokens | HF hub | No |
| The repo's traffic matrices | Count matrices per (iteration, source rank, expert); 64×64 recorded, larger extrapolated | In repo | Studies 1–2 (resampled) |

The user's question "is the Chinese one good?" referred to the ISCA dataset. Answer: respectable
(ISCA'26, UCSD + NVIDIA), and not actually Chinese (only 2 of 6 benchmark subsets are in Chinese).
Weaknesses: no licence, quantised checkpoints, short prompts.

**FLAME-MoE-Traces is the only public dataset found with routing across training checkpoints.**
Generating more would need GPUs (OLMoE and OpenMoE released intermediate checkpoints; MoE-Beyond
has DeepSeek-V2-Lite traces).

### 10.3 Literature on expert-distribution drift (small search, on request)

**Stable** (supports learning across iterations):
- Cong et al., arXiv 2404.16914: expert loads are predictable from history.
- Pro-Prophet, arXiv 2411.10003: locality of expert loads across iterations; plans placement from
  recent loads.
- SmartMoE and Prophet: use load history for placement.
- RL post-training (arXiv 2606.11867): routing stable within RL.
- OpenMoE (arXiv 2402.01739): "early routing learning", expert preferences fixed early, almost
  identical across checkpoints.
- OLMoE (arXiv 2409.02060): routing saturates early in pretraining.

**Fluctuating:**
- SwiftMoE (arXiv 2504.19925): load can change 16× within 3 iterations, early in training.
- LAER-MoE (arXiv 2602.11686): fluctuations motivate per-iteration re-layout.

**Takeaway:** slow drift after early training, with occasional disruptions; consistent with our
FLAME measurements (§9.10). These summaries are abstract-level, from search results.

---

## 11. Questions the user asked, and the answers given (to avoid re-deriving)

| Question (paraphrased) | Answer given |
|---|---|
| Why `oric/`; aren't we on a local branch? | `oric/microbench` already exists on `mlsynth`; we're on a local branch that also tracks its remote, because the user asked to keep it in sync |
| Where does directed → undirected come from? | Fact 1 of our feasibility study (our own observation): on bidirected graphs the trees coincide and OPT ≤ OPT_und ≤ 2·OPT; used only for hardness and ρ ≤ 4 |
| Minimal resources for the proof? | §9.4 reading list; Baltz–Srivastav only as related work |
| Could DualColl help? How to reconcile max-throughput with min-max-load? | Yes: Garg–Könemann structure and Lemma 6.1. On a fixed instance throughput z* = 1/λ*, and their §6 max-min version is ours |
| Does AHK change anything? | It supplies the core theorem (Cor 2.6) and the GK variant (§3.4); the plan stands |
| Use Baltz–Srivastav's fast heuristic (§3) as a variant? | Possible (RA-BS), no guarantee; the user said "leave that" |
| How long for the full proof, and how confident? | §9.4 table (my time); human checking half a day to two days |
| What are the learned W and the random price noise for? | W sets the MWU step (η = ε/W) without knowing the max load in advance; noise de-correlates tokens' best responses (FTPL-like) to reduce herding |
| Isn't step 5 trivial? | Nearly: half a page (2 × 2 factors) |
| Any change to make RA-Steiner as good as MoX early? | Warm start from MoX, best-of output, MoX as tie-breaker, MoX prior; guarantees survive with additive costs (§9.4) |
| 4–6 rounds only | No price method can guarantee that; theory gives certificates, best-of safety and limit convergence (§9.6) |
| Human time or my time? | Always state which; my hour of code ≈ half a day to a day for a human |
| Alternating roots / overlap | §9.5 |
| Ideas for a responsive, parallel MoX | §9.8 (tested; negative) |
| Why is the RA-V5.5 first step flat in the plots? | Convention: N all-reduces give the best of rounds 1..N; real regressions are rare |
| Neighbour-only replanning | Partial information; little saving (§9.5) |
| Do expert distributions drift slowly? | §10.3 plus our measurements (§9.10) |
| Central GPU planning | Return the cost table, not trees; it needs a parallel builder (§9.6) |
| Hybrid compression | §9.9 |
| How easy is it to evaluate compression with counters? | Easy analytically, since the trees are unchanged (§9.9) |
| Combine reuses the trees | Already counted (§9.7) |
| Kernel time per round? | My estimate 5–20 µs; the user measured about 200 µs |
| Is 16 GPUs needed? Will 64 GPUs show gains? | Skip 16; gains are expected to be larger at 64 |
| Inference at 64–128 GPUs? Planner speed-ups (is it Python)? | Prefill yes, decode no. The planner was Python (about 30–200 µs per token); porting it to C gave 26–464× (§8) |
| "Respectable datasets; is the Chinese one good?" | §10.2 |
| How to request access to the gated dataset? | Accept the terms on the dataset page, then a token via the secure credential form |
| Why is MoX almost 2× worse on the expander? | Co-selection funnels (§9.10) |
| Does the MoX paper also sample from traffic matrices? | Yes: independent per-token draws from per-source distributions, so no co-selection (§9.11). Control test done |
| Why is this useful for prefill? | §9.13 |
| Can RA-Steiner work across iterations? | Sample price vectors instead of trees; running (§9.12) |

---

## 12. Pitfalls, lessons and operating rules

**Running long jobs:**
- **Detach background jobs from the tool's shell:** `setsid nohup timeout N cmd > log 2>&1 &`.
  - Jobs started with plain `&` inside a Bash tool call can die when the call returns; tool-run
    background shells die on container restarts.
  - Container restarts kill everything: check the logs and re-run resumable drivers.
- **Waiting:** one `run_in_background` until-loop with a hard `timeout` that greps the log for the
  done marker or `Traceback|Killed|MemoryError`, then end the turn. Never chain sleeps, never block in
  the foreground, never poll.
- **Never edit a bash script while it is running** (bash reads scripts incrementally).
- **CPU sharing:** 4 cores. Give concurrent jobs 3 + 1 threads, or chain them (`handoff.sh`). The
  exact oracle and V55C both use OpenMP.
- **Memory:** an ASTRA-sim run at 32 ranks and T=5120 takes about 7 GB, so use `--jobs 1`.
  `fetch_isca.py` holds about 1 GB of arrays.

**Network:**
- **Proxy:** use urllib (it honours `HTTPS_PROXY`). aiohttp and fsspec don't, and fail with DNS
  errors.
- **Hugging Face paths:** some tree paths contain non-ASCII characters; quote them with
  `urllib.parse.quote`.
- **Credential forms:** `request_credential` can be interrupted by worker restarts; retry until it
  returns "saved". Never ask for secrets in chat.

**Correctness:**
- **The planner comes from the BATON paper code:** never edit `gen_microbench_generalized.py`; fork
  or port. Validate any port token-by-token (`v55c/validate.py`).
- **Tokens with empty destination sets** get no tree entry in the Python planner; handle missing
  keys.
- **Floating-point ties:** V5.5 tie-breaks depend on exact equality of (load+1)·cost. Ports must use
  the same arithmetic (double, same operation order).
- **Bounds:** the in-degree floor can be loose on skewed or co-selected traffic. Use the exact-oracle
  dual or a dedicated MWU bracket (`calib.py`) before claiming "gap to optimal".

**Interpreting results:**
- Synthetic resampled traffic hides co-selection; check real per-token traces before generalising
  MoX results (§9.10).
- Report per-category medians, means and win rates for across-iteration effects; sudden routing
  changes (collapses) behave differently from slow drift.

**Reports:**
- Generate numbers as LaTeX macros (`\val{key}`, `\uval{}` drops a leading "+"); hand-typed ranges
  were wrong in study 1.
- Compiled PDFs go to `Outputs/`.
- Style: structured and insight-led, with takeaway boxes, comparison figures, and tables as backup.

**Earlier pitfalls (study 2):**

| Problem | Fix |
|---|---|
| Exact-oracle min-reductions weren't vectorised | `#pragma omp simd reduction(min:best)` (2–6×) |
| A resumable section skip left BoardFly's LPs at K ≤ 2 | Resume per K (`lp_missing` check) |
| A waiter exited early on `FAILED_OR_TIMEOUT` | Wait for `MATRIX_DONE` or `Traceback` only |
| Container restart during Dragonfly LP K=8 | Rerun with `--lp-ks 1 2 4` |
| Overfull LaTeX table | `\footnotesize` with `\tabcolsep` 4pt |
| Heatmap contrast | White text above 1.55 |
| Doubled signs ("+4% above") | `\uval` and unsigned macros |
| Python V5.5 is slow (about 120 µs per token at 32 ranks; 260–520 µs on BoardFly) | Use the C port (§8) |
| RA-Steiner fast herds (per-round max 2–6× the bound) | Report the sampled routing; only the average converges |

**Bugs in this session's code:**
- `mox_migration`: the low-discrepancy sequence needed a per-round salt; batch attach was replaced
  with one-at-a-time attach.
- `fetch_isca.py`: the first version dropped decode tokens; it was restarted to keep them.

---

## 13. Open threads and suggested next steps (priority order)

1. **Co-selection fixes for MoX (proposed to the user on 2026-12-24; awaiting their choice of
   "both ideas" or "tax-for-balance only").** Item 3 has the design; implement it there.
2. **RA-Steiner across iterations, next steps:**
   - The fast KMB oracle (runtime-feasible) in place of the exact one.
   - The switching policy with real shadow costs.
   - Why H1 wins at 64 GPUs and H16 at 32.
   - A warm start from MoX's loads.
   - DeepSeek-R1 (k=8 makes the exact oracle slow at 128 GPUs; use 64).
3. **Attack the co-selection funnels**, the biggest lever found: MoX is 1.3–2× the optimum on real
   traffic. The user asked (2026-12-24): "Any ideas on how to improve mox for co-selection? Ideally
   this would improve the actual algorithm performance even under sampling." The answer given, as
   two ideas:
   - **Why MoX can't fix funnels as it stands:**
     - Stage 1 always takes a *free* relay (from a destination already reached) if one exists, and
       weights only choose *among* free relays.
     - If u and v are often co-selected and adjacent, u is often v's only reached neighbour, so
       every source's copy for v crosses u→v. Per-source counters see only their own small share.
     - FLAME layer 10 at 64 GPUs: 86% of the worst link's 8,624 copies (mean 4,174) arrived as
       tax-free relays.
   - **Idea 1: tax-for-balance with a per-token random tolerance** (inside the algorithm; C port
     `ra_training/v55c/v55_planner.c`, stage 1):
     - Also price the best 2-hop *detour* for v through a non-destination GPU (one extra copy).
     - Take the detour if the free relay arc's projected cost exceeds the detour's by more than the
       token's own tolerance τ_i, drawn from a hash of the token id (deterministic, reproducible).
     - MoX's existing across-call weight update learns where the funnels are, since funnels are
       stable; the tax option is what lets those costs act.
     - The random tolerance makes the fraction of detouring tokens grow smoothly with the cost gap
       (no herding): the "noise only on the tax decision" smoothing that C lacked (§9.15).
     - Per call, no averaging across calls; deterministic and parallel per source.
     - On resampled traffic (no co-selection) relay arcs are not hot, so it rarely triggers.
     - Halving the 39→53 funnel adds only about 0.2% to total copies. Hoped-for gains approach
       RA-Steiner's on funnel layers (21–37%).
     - Regression test: τ = ∞ must reproduce MoX exactly (`ra_training/v55c/validate.py`).
     - Test plan: FLAME 32/64 GPUs and DeepSeek 64/128 GPUs, with fixed and across-call weights,
       plus the resampled-traffic control (`ra_training/control.py`, `isca_rounds.py --control`).
   - **Idea 2: co-selection-aware expert placement** (offline, zero runtime cost):
     - Co-locate co-selected experts when a GPU holds ≥2 (DeepSeek: 4 per GPU at 64 GPUs, 2 at
       128), so fewer destination GPUs per token.
     - Spread each GPU's co-selection partners across several neighbours, so relays into a hot GPU
       arrive on several in-links.
     - Local search: swap two experts' GPUs; keep the swap if V55C's max load on a sample batch
       improves (about 0.1 s per evaluation). Refresh occasionally: co-selection is a property of
       the trained model.
     - FLAME at 64 GPUs has 1 expert per GPU: only the neighbour arrangement can help there.
   - The two combine: placement removes most co-selection structurally; tax-for-balance plus
     across-call weights handles the rest per call. Estimate: about 1 hour of agent time plus
     minutes of compute per idea.
   - **RA-Steiner or LP-guided trees** across iterations (B in §9.15 is the working version).
4. **Across-iteration MoX robustness:** a trust region or clipped η (accept new weights only if they
   would have improved the previous iteration), or an adaptive η. Check the collapse checkpoints.
5. **Prefill on more models:** Kimi-K2 (384 experts, top-8) and Qwen3-235B (128 experts, top-8),
   same pipeline (adjust E and k in `isca_rounds.py`; the listing has their files).
6. **A paper-relevance check:** rerun MoX's own paper configurations (DeepSeek-like 256 experts,
   top-8, 16/32/64 GPUs) with real DeepSeek-R1 per-token routing instead of resampled matrices, to
   see how its "within 0.6/3.0/15.1% of an ideal switch" claims change.
7. **Theory:** the full RA-Steiner proof write-up (§9.4) whenever the user returns to it; hybrids
   (a)–(d) testable analytically in 1–2 hours.
8. **Older open items (study 2):**
   - ASTRA-sim validation of the strongest baselines (static LP, KSP multicast) via
     `token_noopt_paths`.
   - A source-adaptive KSP (MPTCP-like, offered, not built) and RA-KSP (online per-pair weights).
   - A cost-normalised topology comparison.
   - The exact oracle on BoardFly (needs C++ or GPU planning).
   - Relay-time modelling in ASTRA-sim.
   - Re-simulating without the release phase.
   - Partitioned counters with de-correlated starts (§9.8); an η schedule for RA-V5.5.
