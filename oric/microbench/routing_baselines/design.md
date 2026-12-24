# Design notes: round-allreduce and routing-baselines studies

This file preserves the context of a long working session: decisions, definitions,
parameters, results, answers to the user's questions, pitfalls, and the user's working
preferences. Read it together with `../round_allreduce/docs/HANDOFF.md`, which covers the
round-allreduce study in more detail. The result tables below are generated from
`results/*.json`; rebuild them with `make_report.py` if anything changes.

---

## 1. Where things are

| What | Where |
|---|---|
| Repository | `Joel-Y-18/claude-astra-sim`, checked out at `/home/user/joel-y-18/claude-astra-sim` (deep clone with submodules) |
| Base branch | `mlsynth` @ `addb750` |
| Study 1 (round-allreduce) | branch `round-allreduce` (pushed), code `oric/microbench/round_allreduce/`, report `Outputs/round_allreduce_report.pdf` (20 pages) |
| Study 2 (routing baselines) | branch `routing-baselines` (pushed; created off `round-allreduce`), code `oric/microbench/routing_baselines/`, report `Outputs/routing_baselines_report.pdf` (9 pages) |
| Handoff for study 1 | `oric/microbench/round_allreduce/docs/HANDOFF.md` (§9 summarises study 2) |
| Earlier theory and feasibility study | `oric/microbench/round_allreduce/docs/feasibility/REPORT.md`, plus the Python MWU simulator `mcp_sim.py` (exact DP, column-generation LP) |
| Sibling clone (unused) | `/home/user/joel-y-18/claude-mlsynth` |
| Python venv | `/home/user/venvs/astra`: numpy, protobuf 4.21 (matches protoc 3.21), matplotlib, scipy, networkx |
| apt packages | `protobuf-compiler`, `texlive-latex-recommended`, `texlive-latex-extra`, `texlive-fonts-recommended`, `latexmk` |
| Exact Steiner oracle | `round_allreduce/steiner_exact.c` and `.py`; compiled to `round_allreduce/build/libsteiner_exact.so` (rebuilt automatically) |
| ASTRA-sim build | `build/astra_analytical/build.sh -t congestion_aware` |
| Git push | `git -c push.negotiate=true push`. Write access was granted (Claude GitHub App). The user asked to keep `routing-baselines` in sync with the remote, so push at every checkpoint. |

### Network constraints

numdam.org, arxiv.org and dimacs are blocked, both from the container and from the web-fetch
helper. Web search works. The user uploads PDFs when asked; they arrive under
`/root/.claude/uploads/<session>/` and do not survive the context.

### Container restarts

The container can restart and kill background jobs. All drivers are resumable per section:
relaunch only the missing pieces.

---

## 2. User preferences and working agreements

- **Brevity.** Give brief answers when asked ("be brief").
- **Plan first.** Present a plan with a realistic time estimate before big tasks. The user
  pushed back on padded estimates: code takes minutes, and wall time is compute plus
  round-trips. State estimates honestly.
- **Compute.** Skip disproportionately long experiments that add little, and say what was
  skipped.
- **Waiting.**
  - Never block silently in the foreground; the user interrupted a foreground until-loop
    because it looked idle.
  - Use one `run_in_background` until-loop with a hard `timeout`, which wakes you on
    completion or error, then end the turn.
  - Don't chain sleeps, don't poll, and don't burn usage while idle.
  - Make waits exit on `Traceback|Killed|MemoryError` too, so they can't wait forever.
- **Scripts.** Never edit a bash script while it is running (bash reads scripts
  incrementally).
- **Honesty.** Report contrary results plainly, for example the BoardFly finding and "KSP is
  weaker than min-hop". Don't hand-type numbers into reports: generate LaTeX macros from
  results (`\val{key}`; `\uval{}` drops a leading "+"). In study 1 several hand-typed ranges
  were wrong when checked.
- **Deliverables.** Compiled PDFs go into `Outputs/`.
- **Pushing.** Originally "work on a local branch, don't push". After write access was
  granted the user approved pushing, and for study 2 asked to keep the new branch in sync
  with the remote.
- **Stop hooks.** They repeatedly ask to commit and push; for study 2 do so at checkpoints.
- **Report style.** Structured and insight-led: takeaway boxes, figures that compare, tables
  as backup.

---

## 3. Study 1 in brief: round-allreduce (see HANDOFF.md)

- **Idea.** Optimise the multicast packing LP online (per MoE call) and decentralised:
  rounds of local tree building plus one all-reduce of per-link loads.
- **RA-Steiner.**
  - The algorithm: MWU over cumulative loads with η = ε/W; a fast oracle (KMB on symmetrised
    prices vs directed shortest-path tree) or an exact Dreyfus–Wagner oracle; FTPL
    perturbation; per-token sampling from history.
  - It provably converges; there is a certificate via one scalar in the all-reduce.
  - It is closest to Baltz–Srivastav 2004 Alg. 2.4 (PST, one price vector per iteration)
    with Alg. 2.20's averaging. An iteration is a Grigoriadis–Khachiyan coordination round.
- **RA-V5.5.**
  - MoX's weight update applied online to the call's real loads, with best-round selection
    (round 1 = V5.5).
  - η = 1 on expanders and 0.5 on BoardFly, tuned on the held-out seed `0x0badf00d`.
    MoX's own offline η is 0.05.
- **Key results.**
  - **Expanders:** RA-V5.5 is within 0.2% of the certified bound on 16 nodes and beats
    RA-Steiner at equal round counts. V5.5's gap grows with size (16% at 64 nodes, 40% at
    128 with uniform weights); RA-V5.5 cuts it to 5% and 10%.
  - **BoardFly:** RA-Steiner wins (15% lower bottleneck than V5.5); V5.5's tax-first trees
    are the limit.
  - **ASTRA-sim:** RA-V5.5 is faster than V5.5 end to end in every configuration,
    all-reduces included (−0.7% to −3.8%). One all-reduce costs 4.17 µs (16 ranks) and
    4.34 µs (32 ranks).
- **All-reduce model.** Reduce, broadcast, ack and release on a BFS tree from rank 0. The
  user noted that the release (and arguably the ack) phase isn't needed for correctness: it
  only makes rounds a barrier for measurement. Dropping it would raise RA-V5.5's small-batch
  gains (T=64, 16 ranks: −0.8% → about −1.8% without release, about −2.7% with reduce and
  broadcast only). This was estimated, not re-simulated.

---

## 4. Study 2 design: routing baselines (analytical only)

The user's choices: the baselines below; drop "MoX trees without weights" and "ECMP random";
a new report and branch; analytical only (no ASTRA-sim, no latencies, no relay time); extend
the topology list but keep expanders the main focus; omit V5.5 and RA-V5.5 where V5.5 can't
cope (tori and hypercube), keep RA-Steiner, and say so in the report.

### 4.1 Realism rules

- One copy per destination **rank** per token, not per destination expert, and no copy to
  the token's own rank. Destination sets come from `rc.destination_sets` (a set of ranks).
- The combine is assumed to mirror the dispatch. All metrics are dispatch link loads.
- Tokens are identical to study 1 for expanders and BoardFly (same sampler and seeds); the
  driver asserts that the floor matches.

### 4.2 Baselines (`baselines.py`)

- **min-hop.**
  - The repo's `regular_generalized` mode: `gen.shortest_paths_up_to(adj, s, d, diameter)`
    and `gen.interleave_by_first_hop`, round-robin per (s, d) across tokens in order.
  - It is ECMP-like, not top-1.
  - **Gotcha:** on graphs with dozens of equal-length shortest paths (3D torus, hypercube),
    its fixed sorted order with only about 30 copies per pair reuses the same paths. It ends
    worse than a random minimal path (3.2× vs about 2.25× the bound).
- **PathTable** (K shortest loopless paths per ordered pair, K up to 16).
  - Paths are enumerated by length L = dist, dist+1, dist+2 (slack 2), with DFS pruned by
    `hops+1+dist[v][d] ≤ L` and random neighbour order.
  - At most 256 paths per length; each length layer is shuffled (random tie-breaking, seed
    0x5EED), then the first K are taken.
  - The paths for K < 16 are the prefixes of the K=16 list.
  - BoardFly table build takes about 28 s.
- **KSP-K unicast.** Uniform random path from the pair's first K entries, per copy.
  K ∈ {1, 2, 4, 8, 16}; K=1 is a single fixed shortest path. RNG seeds are `seed^0xB45E + K`.
- **KSP-K multicast.** The union of the token's chosen path arcs, reduced to a BFS out-tree
  from the source and pruned to the destinations.
- **Valiant.** Uniform intermediate w ∉ {s, d}, then a random shortest path s→w and w→d,
  with loops removed.
- **UGAL-L.** Per copy, a random minimal path vs a Valiant path. Pick the minimal path if
  (counter[first arc]+1)·hops is less than or equal to the same product for the Valiant path.
  Counters are source-local (incremented only on the source's own first-hop arcs). It ends
  90–97% minimal.
- **Optimal static unicast (LP, HiGHS via `scipy.optimize.linprog`).**
  - Formulation: minimise λ subject to Σ_p x_sdp = 1 for each pair with demand,
    Σ D_sd·x/cap ≤ λ for each arc, and x ≥ 0.
  - D is the **expected** demand: pair counts from seed 0x0badf00d with 4×T tokens, divided
    by 4.
  - The split is sampled per copy on the evaluation tokens.
  - It is solved for each K in `--lp-ks`, resumable per K. The reported value is the best
    over K ≥ 2.
- **Per-call unicast optimum.** The same LP on the call's realised demand. It is a fractional
  bound for unicast over those paths (the analogue of MPTCP or ideal transport), not a
  routing. It saturates at K=2 (K=4 on 16 nodes).
- **LP costs.**
  - Seconds up to 64 nodes.
  - 128 nodes: K=4 took about 13 minutes and K=8 about 23 minutes; K=16 exceeded the
    40-minute cap and was skipped.
  - Dragonfly: K=4 took 8 minutes, so its LPs stop at K ≤ 4.
  - BoardFly: K=2 took about 3 minutes, so its LPs stop at K ≤ 4 (K=16 would be about 1M
    variables).

### 4.3 Topologies (`topologies.py`)

Every node is a GPU with 4 experts and equal total bandwidth, split evenly over its links.
Link capacity is 1, except BoardFly, where capacity is the cable multiplicity (1 or 2; 16
cables per board).

| Name | Construction | n | degree | diameter | arcs |
|---|---|---|---|---|---|
| expander16 / 32 | study 1 graphs (repo's swap1000000 seed20260621 circulants) | 16 / 32 | 8 | 2 | 128 / 256 |
| expander64 | repo `optimized_64n_8d_swaps50000_seed20260626` | 64 | 8 | 3 | 512 |
| expander128 | networkx random 8-regular graph, seed 20261130, stored in `round_allreduce/results/analytic/topologies/` | 128 | 8 | 4 | 1024 |
| boardfly256 | repo `boardfly_256b_32g_seedb04df17` (32 groups × 8 boards, multiplicity 1 or 2) | 256 | 12 neighbours / 16 cables | 3 | 3072 |
| dragonfly114 | Kim et al. 2008, balanced: a=6 routers per group in a clique, h=3 global links per router, g=19 groups, one global link per group pair; port i of group G connects to group G+i+1, with the matching port in G2 being g−off−1 | 114 | 8 | 3 | 912 |
| slimfly50 | MMS graph, q=5, ξ=2, X={1,4}, X'={2,3} | 50 | 7 | 2 | 350 |
| torus4x4 / 4x8 / 4x4x4 | wrap-around tori | 16 / 32 / 64 | 4 / 4 / 6 | 4 / 6 / 6 | 64 / 128 / 384 |
| hypercube64 | 6-cube | 64 | 6 | 6 | 384 |

**Traffic.** The 64-expert profile for n=16, 128-expert for n=32, and the 256-expert file
otherwise, tiled. For Slim Fly (200 experts) and Dragonfly (456 experts) it is tiled then
truncated with the custom sampler `tp.sample_picks`. When the count divides exactly, that
sampler equals `analytic_eval.sample_picks`.

**V5.5 coverage.** `V55_FAMILIES = {expander, boardfly, dragonfly, slimfly}`. V5.5 starts
from trained weights where they exist (16d8, 32d8 and 64d8 expanders, and BoardFly's frozen
`dispatch_5k/k8` weights); otherwise from uniform weights (1/cap).

### 4.4 Multicast algorithms and parameters

- **Reused from study 1** for expanders and BoardFly (`reused_from` key in the JSON).
- **New topologies:**
  - RA-V5.5: 16 rounds, η=1. Held-out check on seed 0x0badf00d over 6 rounds: Dragonfly
    best 597 vs 612 for η=0.5; Slim Fly 361 vs 364.
  - RA-Steiner fast: (ε, σ) = (1, 0.25), 32 rounds.
  - RA-Steiner exact: (0.5, 0), 32 rounds, with the LP dual bound computed every round.
  - Read at N=32 all-reduces (sampled routing); RA-V5.5 at N=4 and N=16 (best round so far).
- **Not run:** the exact oracle on BoardFly (1–3 minutes per round). BoardFly's dual bound
  comes from the exact oracle at the fast run's prices at rounds 0, 8, 16 and 32 (`--lb-rounds`
  in `analytic_eval`).

### 4.5 Metrics

- **Gap:** load ÷ LB, where LB = max(in-degree floor, best LP dual bound from the exact
  oracle at MWU prices and at their running average). The bound holds for any routing,
  unicast included.
- **Slowdown:** load ÷ floor. For regular graphs with equal capacities this equals the
  dispatch time relative to an ideal switch's port limit at the same per-GPU bandwidth. It is
  the cross-topology metric.
- **Tax:** extra copies ÷ destination copies.
- These compare topologies at equal per-GPU bandwidth, **not equal cost** (cabling, radix and
  cable length aren't modelled).

### 4.6 Files, outputs and how to run

- **Driver:** `run_baselines.py --topology T --tokens N [--seed] [--only sections] [--lp-ks ...] [--tag]`.
  Sections: `baselines`, `static_lp` (per K), `ra_v55`, `steiner_exact`, `steiner_kmb`.
  Output goes to `results/<topo>_K8_T<T>_seed<seed>[tag].json`, merged on save. Tuning files
  are in `results/tuning/`.
- **Matrix:** `run_matrix.sh` (every run under `timeout 2400`). It covers:
  - expanders 16/32 at T 1024 and 256 with 3 seeds;
  - the 64-node expander at T=1024 and T=256 (the latter for like-for-like comparison with
    the 3D torus and hypercube);
  - the 128-node expander at T=256;
  - BoardFly, the tori, the hypercube, Slim Fly and Dragonfly at T=256, one seed.
- **Report generator:** `make_report.py` produces:
  - figures `expander_dots` (2×2), `ksweep`, `heatmap` (algorithms × topologies, gap) and
    `topology_bars` (slowdown);
  - tables `setup_table` and `tax_table`;
  - macros in `generated/numbers.tex`, with these prefixes:

    | Prefix | Meaning |
    |---|---|
    | `g-<alg>-<topo>-<T>` | gap |
    | `gp-` | gap as a percentage above the bound |
    | `s-` | slowdown |
    | `t-` | tax |
    | `vsmh-` | percent lower load than min-hop |
    | `lbfloor-` | LB ÷ floor |
    | `ugalmin-` | UGAL-L's minimal-path fraction |
    | `g-bestmc-`, `s-bestmc-`, `n-bestmc-` | best multicast routing, and its name |
    | `bestbase-` | best baseline |

  - `ALGS` keys: `min_hop`, `ksp_best_ucast`, `static_lp`, `valiant`, `ugal`,
    `ksp_best_mcast`, `v55`, `ra4`, `ra16`, `st_fast`, `st_exact`, and the bound
    `ucast_opt`. Also per-K keys: `ksp{K}_ucast|mcast`, `static_lp_{K}`, `ucast_opt_{K}`.
  - **Gotcha:** both studies have a `make_report.py`. Import this one by path
    (`importlib.util.spec_from_file_location`) if you need it from Python.
- **Report:** `report/routing_baselines_report.tex`. Sections: summary, intro, setup,
  expanders, others ("Which topology is best?"), discussion, validity, references.

---

## 5. Study 2 results (generated from `results/*.json`)

### Gap = max relative link load / certified lower bound (1.00 = provably optimal)

| Case | seeds | LB/floor | min-hop | KSP rand best K | static LP best K | Valiant | UGAL-L | KSP mcast best K | V5.5 | RA-V5.5 N=4 | RA-V5.5 N=16 | RA-St fast N=32 | RA-St exact N=32 | unicast opt (bound) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Exp-16, T=1024 | 3 | 1.00 | 1.65 | 2.44 | 1.57 | 2.99 | 1.58 | 1.76 | 1.04 | 1.01 | 1.00 | 1.08 | 1.05 | 1.37 |
| Exp-32, T=1024 | 3 | 1.00 | 2.02 | 2.65 | 1.74 | 3.68 | 1.99 | 1.88 | 1.07 | 1.03 | 1.02 | 1.07 | 1.04 | 1.55 |
| Exp-16, T=256 | 3 | 1.00 | 1.65 | 2.45 | 1.62 | 3.18 | 1.61 | 1.76 | 1.06 | 1.01 | 1.00 | 1.10 | 1.08 | 1.36 |
| Exp-32, T=256 | 3 | 1.00 | 2.05 | 2.67 | 1.80 | 3.74 | 2.03 | 1.92 | 1.13 | 1.05 | 1.04 | 1.15 | 1.07 | 1.55 |
| Exp-64, T=1024 | 1 | 1.09 | 2.27 | 2.56 | 1.91 | 4.22 | 2.21 | 1.95 | 1.16 | 1.09 | 1.05 | 1.21 | 1.06 | 1.69 |
| Exp-64, T=256 | 1 | 1.08 | 2.27 | 2.66 | 2.00 | 4.09 | 2.24 | 2.01 | 1.22 | 1.13 | 1.07 | 1.28 | 1.12 | 1.69 |
| Exp-128, T=256 | 1 | 1.33 | 2.55 | 2.47 | 1.95 | 4.81 | 2.52 | 2.07 | 1.40 | 1.16 | 1.10 | 1.27 | 1.10 | 1.67 |
| BoardFly-256 | 1 | 1.81 | 2.77 | 2.76 | 2.02 | 5.10 | 2.79 | 2.46 | 1.71 | 1.68 | 1.68 | 1.45 | – | 1.70 |
| Dragonfly-114 | 1 | 1.68 | 2.06 | 2.34 | 1.60 | 3.97 | 2.05 | 1.90 | 1.40 | 1.23 | 1.22 | 1.23 | 1.26 | 1.36 |
| SlimFly-50 | 1 | 1.05 | 1.78 | 1.78 | 1.79 | 3.15 | 1.77 | 1.44 | 1.19 | 1.13 | 1.07 | 1.24 | 1.10 | 1.57 |
| Torus 4x4 | 1 | 1.01 | 2.05 | 2.87 | 2.10 | 3.55 | 2.07 | 1.84 | – | – | – | 1.11 | 1.08 | 1.99 |
| Torus 4x8 | 1 | 1.33 | 2.92 | 3.37 | 3.00 | 4.93 | 3.00 | 2.09 | – | – | – | 1.18 | 1.13 | 2.83 |
| Torus 4x4x4 | 1 | 1.25 | 3.23 | 2.72 | 2.35 | 4.13 | 2.25 | 2.05 | – | – | – | 1.24 | 1.10 | 2.09 |
| Hypercube-64 | 1 | 1.25 | 3.30 | 2.83 | 2.31 | 4.14 | 2.30 | 2.02 | – | – | – | 1.23 | 1.09 | 2.09 |

### Slowdown = load / in-degree floor (= dispatch time / ideal-switch port limit, equal per-GPU bandwidth)

| Case | LB/floor | min-hop | static LP | unicast opt | KSP mcast | V5.5 | RA-V5.5 N=16 | RA-St fast | RA-St exact |
|---|---|---|---|---|---|---|---|---|---|
| Exp-16, T=1024 | 1.00 | 1.65 | 1.57 | 1.37 | 1.76 | 1.04 | 1.00 | 1.08 | 1.05 |
| Exp-32, T=1024 | 1.00 | 2.02 | 1.74 | 1.55 | 1.88 | 1.07 | 1.02 | 1.07 | 1.04 |
| Exp-16, T=256 | 1.00 | 1.65 | 1.62 | 1.36 | 1.76 | 1.06 | 1.00 | 1.10 | 1.08 |
| Exp-32, T=256 | 1.00 | 2.05 | 1.80 | 1.55 | 1.92 | 1.13 | 1.04 | 1.15 | 1.07 |
| Exp-64, T=1024 | 1.09 | 2.48 | 2.09 | 1.85 | 2.13 | 1.27 | 1.15 | 1.32 | 1.16 |
| Exp-64, T=256 | 1.08 | 2.46 | 2.17 | 1.83 | 2.18 | 1.32 | 1.16 | 1.38 | 1.21 |
| Exp-128, T=256 | 1.33 | 3.38 | 2.59 | 2.22 | 2.75 | 1.86 | 1.47 | 1.69 | 1.47 |
| BoardFly-256 | 1.81 | 5.01 | 3.65 | 3.08 | 4.45 | 3.08 | 3.04 | 2.61 | – |
| Dragonfly-114 | 1.68 | 3.46 | 2.68 | 2.29 | 3.20 | 2.35 | 2.05 | 2.06 | 2.11 |
| SlimFly-50 | 1.05 | 1.87 | 1.88 | 1.65 | 1.51 | 1.25 | 1.12 | 1.30 | 1.15 |
| Torus 4x4 | 1.01 | 2.07 | 2.12 | 2.00 | 1.86 | – | – | 1.12 | 1.09 |
| Torus 4x8 | 1.33 | 3.88 | 3.99 | 3.77 | 2.78 | – | – | 1.57 | 1.50 |
| Torus 4x4x4 | 1.25 | 4.04 | 2.94 | 2.62 | 2.56 | – | – | 1.55 | 1.38 |
| Hypercube-64 | 1.25 | 4.13 | 2.89 | 2.62 | 2.53 | – | – | 1.54 | 1.36 |

### Relay overhead (extra copies / destination copies)

| Case | min_hop | ksp1_ucast | ksp2_ucast | ksp4_ucast | ksp16_ucast | valiant | ugal | ksp4_mcast | v55 | st_fast | st_exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Exp-16, T=1024 | 47% | 47% | 64% | 100% | 170% | 175% | 47% | 36% | 0% | 5% | 0% |
| Exp-32, T=1024 | 74% | 74% | 100% | 142% | 189% | 227% | 74% | 72% | 8% | 15% | 8% |
| Exp-16, T=256 | 47% | 47% | 64% | 100% | 170% | 175% | 47% | 36% | 0% | 5% | 0% |
| Exp-32, T=256 | 74% | 74% | 100% | 142% | 189% | 227% | 74% | 72% | 8% | 15% | 8% |
| Exp-64, T=1024 | 112% | 112% | 144% | 171% | 235% | 299% | 113% | 109% | 29% | 44% | 27% |
| Exp-64, T=256 | 113% | 113% | 144% | 171% | 235% | 299% | 113% | 109% | 29% | 44% | 28% |
| Exp-128, T=256 | 155% | 155% | 181% | 207% | 266% | 381% | 156% | 149% | 59% | 73% | 55% |
| BoardFly-256 | 158% | 158% | 173% | 200% | 259% | 398% | 161% | 159% | 73% | 125% | – |
| Dragonfly-114 | 157% | 157% | 181% | 217% | 270% | 383% | 160% | 149% | 67% | 93% | 69% |
| SlimFly-50 | 86% | 86% | 109% | 150% | 214% | 247% | 86% | 97% | 22% | 36% | 21% |
| Torus 4x4 | 113% | 113% | 113% | 193% | 255% | 259% | 113% | 55% | – | 13% | 10% |
| Torus 4x8 | 209% | 209% | 209% | 272% | 338% | 424% | 210% | 117% | – | 55% | 46% |
| Torus 4x4x4 | 204% | 204% | 204% | 242% | 302% | 452% | 205% | 145% | – | 63% | 48% |
| Hypercube-64 | 205% | 205% | 205% | 243% | 302% | 453% | 205% | 144% | – | 63% | 48% |

### K-sweep, 32-node expander (T=1024, 3 seeds): gap per K

| K | KSP random unicast | KSP multicast | static LP | unicast opt |
|---|---|---|---|---|
| 1 | 2.70 | 2.70 | 2.70 | 2.70 |
| 2 | 2.76 | 2.02 | 1.74 | 1.55 |
| 4 | 3.08 | 1.88 | 1.74 | 1.55 |
| 8 | 2.81 | 2.03 | 1.75 | 1.55 |
| 16 | 2.87 | 2.05 | 1.77 | 1.55 |

### Headline findings (as stated in the report)

1. **Random KSP is weaker than min-hop on expanders.** It is worse at every K on 16–64
   nodes and only about 3% better at its best K on 128. Extra copies outweigh the spread.
   Jellyfish's gains need load-aware splitting (MPTCP ≈ the per-call LP): with optimal
   splits, 2–4 paths per pair are enough.
2. **The optimal static split is the strongest realistic unicast baseline.** It is 16%
   (64 nodes) and 24% (128 nodes) better than min-hop. Valiant is 3–5× the bound. UGAL-L
   behaves like min-hop, because the bottleneck is at the destinations' incoming links,
   which a source can't see locally.
3. **On expanders the gap to MoX is a multicast gap.** The unicast optimum is 1.36–1.69×
   the bound; V5.5 is 1.04–1.40 and RA-V5.5 1.00–1.10.
4. **Dragonfly and BoardFly are the exception.** An optimised unicast split rivals V5.5
   (1.36 vs 1.40 on Dragonfly; 1.70 vs 1.71 on BoardFly), because the minimum-copy trees
   overload the global links. Load-aware multicast (RA-V5.5 or RA-Steiner) is still best.
5. **Tori and the hypercube.** RA-Steiner exact is within 8–13% of the bound; unicast is
   2.0–2.8×.
6. **Topology ranking at equal per-GPU bandwidth.**
   - Expanders are best or tied at every size: best multicast is 1.00, 1.04, 1.16 and 1.47
     × the port limit at 16, 32, 64 and 128 GPUs.
   - Slim Fly matches them: 1.12 with multicast, 1.65 with the unicast optimum.
   - Tori and the hypercube fall behind beyond 16 nodes: the 4×4 torus reaches 1.08 with
     multicast but 2.00 with unicast.
   - Dragonfly and BoardFly are capped by their global links: LB ÷ floor is 1.68 and 1.81.
7. **Slim Fly with V5.5** (user question): V5.5 with uniform weights is 1.19, RA-V5.5 1.13
   after 4 all-reduces and 1.07 after 16 (the best routing there). RA-Steiner exact is 1.10.
   V5.5 relays 22% extra copies, min-hop 86%.

---

## 6. Answers given to the user (in case they're asked again)

- **ASTRA-sim vs analytical agreement.**
  - Expander dispatch time in ASTRA-sim matches busiest-link load ÷ bandwidth to within
    0.06% at T ≥ 1024, and 0.3–1.0% at T=256 (latency and start-up).
  - The MoX paper's Fig. 3 shows the analytical overhead and the ASTRA-sim slowdown
    overlapping.
  - The ideal-switch packet model is the exception: 4.5–9.4% above its port limit.
  - The proxy ignores hop latency, so it slightly flatters long-path routings.
- **Relay (forwarding) time in ASTRA-sim.**
  - Easy version: in Chakra traces each relay is a receive followed by a dependent send.
    Insert a compute node of 1 µs (8e8 FLOPs at 800 TFLOP/s).
  - Catch: `astra-sim/workload/HardwareResource` asserts one GPU compute op in flight per
    rank, so the delays would serialise with each other and with expert compute (a
    single-engine model, too pessimistic).
  - Realistic version: a small C++ change, adding a delay-only node that doesn't occupy the
    compute resource, or a multi-lane forwarding engine. About half a day.
  - Crude version: add the delay to link latency, which penalises direct hops too.
- **Why KSP disagrees with Jellyfish.**
  - Jellyfish used Yen's algorithm with k=8 plus MPTCP (8 subflows, congestion-aware), on
    random-permutation traffic: lightly loaded links, with collisions as the issue.
  - MoE traffic is dense and skewed, so every extra hop costs everyone.
  - Jellyfish's paths are 4–5 hops (+20% for an alternative); ours are 1–2 hops (+50–100%).
  - For neighbouring ranks, KSP-8 sends about 7/8 of copies on detours.
  - The repo's min-hop is already ECMP; KSP-1 (2.70) vs min-hop (2.02) shows the value of
    equal-cost spreading.
- **Why BoardFly is worse.** The report offers an inferred mechanism, not a tested one:
  V5.5's weights only choose among equal-tax relays, and the bottleneck is an inter-group
  cable (MoX paper Fig. 5). The remaining gap to the bound on BoardFly may partly reflect a
  loose bound, since there is no converged exact-oracle run there.
- **Which topology is best:** see finding 6 above.

---

## 7. Pitfalls met, and their fixes

| Problem | Fix |
|---|---|
| The configuration-model 8-regular generator in `mcp_sim.py` effectively never yields a simple graph (it hangs) | use `networkx.random_regular_graph` |
| Exact-oracle min-reductions weren't vectorised | `#pragma omp simd reduction(min:best)`, a 2–6× speed-up. Timing per token (4 threads): 9 µs at 32 nodes, 28 at 64, 111 at 128, 512 at 256 |
| A resumable section skip left BoardFly's LPs at K ≤ 2 after a killed probe | the static-LP section now resumes per K (`lp_missing` check) |
| A background waiter exited early on `FAILED_OR_TIMEOUT` (the 128-node LP cap) | re-armed it to wait for `MATRIX_DONE` or `Traceback` only |
| The container restart killed the matrix during Dragonfly's LP at K=8 | relaunched Dragonfly only, with `--lp-ks 1 2 4` |
| LaTeX overfull tax table | `\footnotesize` with `\tabcolsep` 4pt |
| Heatmap text contrast | white text above 1.55 |
| Doubled signs ("+4% above") | `\uval` and unsigned `vsabs`-style macros |
| The Python V5.5 planner is slow at scale (about 120 µs per token at 32 ranks; 260–520 µs on BoardFly) | plan budgets around it |
| RA-Steiner fast herds (a round's busiest link reaches 2–6× the bound) | only the time average converges; report the sampled routing |

---

## 8. Open questions and suggested next steps

1. ASTRA-sim validation of the strongest baselines (optimal static unicast, KSP multicast),
   using the generator's unicast emitter with injected paths (`token_noopt_paths`).
2. A source-adaptive KSP that imitates MPTCP with local information only. The user may want
   this: it was offered and not yet built.
3. RA-KSP: online per-pair path weights from all-reduces, the unicast analogue of RA-V5.5.
4. A hybrid V5.5 tree builder that may trade relay copies for balance (BoardFly, Dragonfly).
5. Cost-normalised topology comparison (cables, radix, length).
6. The exact oracle on BoardFly (needs C++ or GPU planning, or fewer tokens) to tighten its
   bound; more seeds for non-expanders.
7. Relay-time modelling in ASTRA-sim (§6), and re-simulating without the release phase.
8. Amortising RA rounds across MoE calls (warm-starting costs).

---

## 9. RA-Steiner theory work (started Dec 2026)

The user wants to prove the theory of **RA-Steiner** together, step by step. (They first said
RA-V5.5, then corrected to RA-Steiner.) Their background is advanced undergraduate algorithms,
and they had not read the papers when this started, so explain plainly and avoid jargon.

The proof sketch, with every statement, the proof idea and its source, is in
`oric/microbench/round_allreduce/docs/theory/ra_steiner_proof_sketch.tex` (PDF next to it and
in `Outputs/`). Pick up from there.

### 9.1 Papers the user uploaded

Uploads live in `/root/.claude/uploads/a9e6aca9-2d4f-520e-97dc-5deba22b42b7/`, outside the
repo; they may not survive a new session. Ask the user to re-upload if needed. They are not
committed because several are paywalled.

| File (prefix) | Paper |
|---|---|
| `890e97a7-RO_2004__38_4_319_0.pdf` | Baltz & Srivastav 2004, RAIRO-OR 38:319–344 |
| `c908b32e-v008a006.pdf` | Arora, Hazan & Kale 2012, Theory of Computing 8:121–164 |
| `039a5496-2610.15704v1.pdf` | Ballan & Cohen, DualColl, arXiv 2610.15704 (Oct 2026) |
| `da366be3-moor.21.2.321.pdf` | Grigoriadis & Khachiyan 1996, Math. OR 21(2):321–340 (scanned; read it as images) |
| `c75c7c4b-Approximation_algorithms_for_general_packing_probl.pdf` | Jansen & Zhang 2008, Math. Prog. 114:183–206 |
| `593aa2ba-multicast-packing.pdf` | Chen, Günlük & Yener 2000 |
| `843a5dd7-2607.20220v1.pdf` | the MoX paper |
| `ce19e9c8-1110.1687v3.pdf` | Jellyfish |

Text extracts are in the scratchpad (`.../scratchpad/papers/*.txt`), which is also temporary.

### 9.2 Reading list given to the user (final version)

1. Our round-allreduce report §2 (`report/sections/lp.tex`): the LP and the duality fact.
2. LP duality basics if rusty (CLRS §29.4; weak duality only).
3. Arora–Hazan–Kale:
   - §1.1 (warm-up, optional);
   - §2, Thm 2.1 and its proof (the potential argument);
   - §2.3, Thm 2.5 / Cor 2.6 (the "gains" version: ours, since prices rise with load);
   - §3.2, zero-sum games (the mental model: link picker vs router).
4. DualColl §4.1, Alg. 1 and Lemma 6.1 (optional warm-up in a networking setting).
5. A Chernoff bound (Mitzenmacher & Upfal ch. 4), or just state it in the note.

Later: AHK §3.4 (Garg–Könemann inside MW, needed for the per-round-normalised variant), §3.3
(PST/width), §3.8 (follow-the-perturbed-leader); Baltz–Srivastav §2 for related work.

### 9.3 What each paper contributes (from re-reading)

- **Baltz–Srivastav.**
  - §2.1: the LP and its dual. Cor. 2.2 is weak duality.
  - Thm 2.3: randomised rounding, (1+ε)rOPT + (1+ε)(e−1)√(rOPT ln m).
  - Alg. 2.4/2.8 (PST): every request responds to one price vector exp(α c(e)), with step
    σ = 5ε/(9αk). The iteration count grows with the number of requests k.
  - Alg. 2.20/2.24: Garg–Könemann with averaging.
  - Alg. 3.1, their heuristic: sequential rip-up-and-reroute with steep prices
    A^(c(e)−c_max), where A is the size of the current tree; 100 passes. No proof; they call
    proving it an open problem.
  - Their setting is undirected, unit capacity and centralised.
- **Arora–Hazan–Kale.**
  - The core theorem is Cor 2.6 (gains form).
  - §3.2 is exactly our structure: multiplicative weights over the links, and best responses
    from the router.
  - §3.4 derives Garg–Könemann with width reduction: scale each round by its own bottleneck,
    stop when some edge's congestion reaches ln m/η², which gives at most m⌈ln m/η²⌉ rounds.
    The proof is one page.
  - §3.5 only mentions rounding; it doesn't prove Chernoff.
  - §3.8 (Hannan/Kalai): a Gumbel-type perturbation of decision totals reproduces Hedge. It
    does not directly cover our perturbation of link prices.
- **DualColl.**
  - It uses Garg–Könemann with an exact oracle.
  - That oracle (an MST on a projected graph) is exact only because their tree cost counts a
    physical link once per logical edge. Our multicast shares copies, so our oracle is a
    Steiner arborescence and theirs does not transfer.
  - Their data is divisible, so they have no rounding step.
  - Lemma 6.1 (tuple packing) shows that each group's independent cheapest tree is one oracle
    call: exactly one RA round.
  - Their throughput objective converts to ours by z\* = 1/λ\*. Our problem is their §6
    max-min version (one class per token), not their §4 sum objective. Garg–Könemann's final
    scaling corresponds to weighting rounds by 1/M_t.
- **Grigoriadis–Khachiyan 1996.**
  - Log-potential price-directive decomposition (PDD) takes O(M(ε⁻² ln ε⁻¹ + ln M))
    coordination rounds.
  - **Lower bound:** any restricted PDD needs Ω(R(M,K)) rounds to get within 2× (1-approx),
    with R = M when M ≤ K.
  - For us M = links ≤ K = tokens, so getting within 2× needs Ω(m) rounds in the worst case.
- **Jansen–Zhang.**
  - A (t,c)-approximate block solver gives O(M(ln M + ε⁻² ln ε⁻¹)) coordination steps,
    independent of c.
  - For multicast, the block problem is a product of simplices, so each block reduces to one
    Steiner tree.
  - It needs global scalars (θ, ν, step τ) every round.

### 9.4 Facts and decisions reached in discussion

- **Directed → undirected (Fact 1 of the feasibility study, our own observation).**
  - The trees are the same, and OPT ≤ OPT_und ≤ 2·OPT; the same holds for the LP.
  - It is used only for the hardness transfer and for the fast oracle's ρ ≤ 4.
  - The exact-oracle proof does not need it.
- **Gaps between the code and the textbook theorem.**
  - (1) **Learned W.** `analytic_eval.run_ra_steiner` and `ra_core.run_ra_steiner` use
    η = ε/W, where W starts at 1 and becomes the running maximum of each round's max relative
    load. A round can exceed the W its prices used, which breaks the convexity step.
  - (2) **Noise.** The fast oracle uses σ = 0.25 multiplicative log-normal noise on 16 price
    copies, and compares trees in perturbed prices. The exact oracle uses σ = 0 plus a 1e-9
    tie-break jitter.
- **The modified rule (for the proof).** The recommendation is Garg–Könemann per-round
  normalisation:
  - gains ℓ_a/M_t, where M_t is the round's max relative load;
  - final average weighting round t by 1/M_t;
  - proof from AHK §3.4.

  The fallback is to restart with a doubled W, which reduces to the fixed-W theorem. Either
  way, the code's current rule stays a tuned variant.
- **Correction (stated to the user).** Garg–Könemann's width independence is *not* an
  improvement for us, because ω ≤ ~m/K̄ in our model (K̄ = average number of destinations per
  token). So ω ln m/ε² ≤ m ln m/(K̄ε²), which is already at least as good as Garg–Könemann's
  m ln m/ε². Its real value is removing the need for W.
- **Step 5 (fast oracle, ρ ≤ 4) is nearly trivial.** Carry ρ through the theorem, and show the
  oracle is 4-good in half a page:
  - a factor 2 for directions, which needs equal capacity in both directions (true on all our
    topologies);
  - a factor 2 for KMB;
  - orienting and taking the best-of with the SPT can only help.

  It covers σ = 0 only; the tuned fast variant also needs the noise step.
- **Certified bounds in both reports are already proven by weak duality alone.** That holds
  independently of the step size and noise, because the bounds were computed with the exact
  oracle.
- **The 4–6-round constraint.** The user says a real deployment needs 4–6 rounds, like MoX.
  - No worst-case convergence theorem can cover that, for any price-based method
    (Grigoriadis–Khachiyan Ω(m) for factor 2; Klein–Young Ω(ρ ln m/ε²)).
  - At 4–6 rounds the theory can give: never worse than MoX (best-of output); a per-call
    certificate (the in-degree floor is free and often tight); and convergence in the limit
    as justification.
  - Positioning: theory = LP, certificates, convergence in the limit, the impossibility
    result and the safety guarantee. Deployment = RA-V5.5 or a hybrid, judged empirically.
- **Hybrid ideas that keep the proof** (all untested):
  - (a) Warm start with V5.5 trees in round 1. k arbitrary rounds add at most k·W/T to the
    bound. At uniform prices V5.5 is nearly a best response: its copy count is
    1.000/1.002/1.016/1.030× the minimum (the exact oracle's round-0 copy count at uniform
    prices) on Exp-16/32/64/128.
  - (b) Best-of output, never worse than MoX; one extra all-reduce for the sampled routing.
  - (c) MoX as a tie-breaker inside the oracle: keep the V5.5 tree if its price is within
    (1+δ) of the cheapest, otherwise take the cheapest. This is (1+δ)-good, or 4(1+δ) when
    the test is against KMB.
  - (d) MoX weights as the prior, mixed 50/50 with uniform: costs + ln 2.
  - (e) Carry prices across calls (practical only; no per-call proof).
- **RA-BS (a decentralised version of Baltz–Srivastav Alg. 3.1).** Damping, sequential within
  a rank, their acceptance rule, best round. Discussed; the user said **"leave that"**.
- **Current standings (expanders, gap to the certified bound).**
  - RA-Steiner exact at N=32: 1.05/1.04/1.06/1.10.
  - V5.5: 1.04/1.07/1.16/1.40.
  - RA-V5.5 at N=4: 1.01/1.03/1.09/1.16; at N=16: 1.00/1.02/1.05/1.10.

### 9.5 Proof plan, my estimates (my working time, not human time)

| Step | Purpose | Time | Confidence |
|---|---|---|---|
| 1. LP, dual, weak duality, certificate | defines λ\*; key inequality; validates all certified bounds | 10 min | ~99% |
| 2. Fractional convergence (exact oracle, fixed W) | "provably converges" | 20 min | ~95% |
| 3. Rounding (Chernoff + union bound) | guarantee holds for the integral routing actually sent | 15 min | ~95% |
| 4. Decentralised = centralised; capacities | applies to RA on ranks | 10 min | ~98% |
| 5. Fast oracle ρ ≤ 4 | covers RA-Steiner fast with σ = 0 | 15 min | ~90% |
| 6. Learned W as coded | covers the code's step rule | 45 min | ~70% (or ~90% with the modified rule) |
| 7. Noise σ > 0 | covers the tuned fast variant | 45 min | ~85% loose bound e^(2σ·max noise); ~50% tight |
| 8. Compile + numerical check on recorded runs | guard against algebra slips | 30 min | — |

- **Core** (1–4 plus the check): about 1 hour, 8–10 pages.
- **Full:** about 2.5–3 hours.
- **Human checking:** the user needs half a day to a day for AHK plus about a day for the
  note; a theorist about 2–4 hours.
- **Recommended first full write-up:** steps 1–5 with the modified rule; step 7 as a remark.

### 9.6 Pending decisions

- Full proof write-up: not started. The user asked only for the sketch so far.
- Testing the hybrids (a)–(d) in the analytical framework: offered (1–2 h), not chosen yet.

---

## 10. Improving MoX itself: excess-proportional migration (hypothesis and prototype)

### 10.1 Goals (from the user)

1. **Responsive.** Each round should use the new load information well, so that fewer rounds
   are needed. Real deployments can afford only 4–6 rounds (§9.4).
2. **Fully parallelisable planning.** V5.5's per-source counters make planning sequential
   within a source; that was the obstacle identified in the round-allreduce planning-time
   section.

### 10.2 Hypothesis

Replace MoX's deterministic tie-breaking (per-source counters) with **random decisions driven by
the global loads**. Replace the small multiplicative weight step with **moving the excess**.

After each all-reduce, every rank knows every link's relative load ℓ_a. Pick a target
τ = mean + α·(max − mean).

- **Who moves.** A tree edge, or a whole token, on a link with ℓ_a > τ is re-planned with
  probability β·(ℓ_a − τ)/ℓ_a. In expectation exactly the excess leaves, and nothing else
  moves.
- **Where to.** Alternatives are chosen with probability ∝ headroom (τ − ℓ_b)₊, tax-free
  options first. The expected inflow onto a link is then limited by its spare capacity.
- **Round 1.** A tax-first random builder weighted by MoX's offline weights.

Every decision depends only on the global loads, the token's own data and its own random
number: one GPU thread per token. The step size comes from the data (the excess), not from a
tuned η.

### 10.3 Link to Wardrop equilibria and selfish-routing dynamics

- **Wardrop equilibria.** A Wardrop equilibrium is the state of non-atomic (splittable) traffic
  in which every unit of flow uses a currently cheapest path. It minimises Beckmann's potential
  Σ_a ∫₀^{x_a} ℓ_a(t)dt.
  - With steep latencies ℓ_a(x) = (x/c_a)^p, the potential is the p-norm of the loads. As
    p → ∞ that tends to the max load, so steep-latency equilibria approximate our min-max
    objective.
  - This is the same smoothing role MWU's exp potential plays in RA-Steiner.
- **Why naive simultaneous re-planning fails.** When every agent re-routes at once on stale
  (all-reduced) information, everyone jumps to the same cheapest option and loads oscillate.
  This is the "bulletin board" or "old information" problem (Mitzenmacher, "How useful is old
  information?"). The feasibility study measured it: undamped simultaneous re-planning flapped
  between max loads of 19 and 224.
- **The cure in the literature: migration probability proportional to the gain.**
  - Fischer, Räcke & Vöcking, "Fast convergence to Wardrop equilibria by adaptive sampling
    methods" (STOC 2006): each agent samples an alternative path and migrates with probability
    proportional to the latency gain, damped by the latency functions' elasticity.
    Approximate equilibria are reached in a number of rounds that does not grow with the size
    of the network.
  - Atomic analogues:
    - Berenbrink et al., "Distributed selfish load balancing": a task on machine i moves to a
      sampled j with probability 1 − ℓ_j/ℓ_i. Convergence is fast.
    - Ackermann, Berenbrink, Fischer & Hoefer, concurrent imitation dynamics in congestion
      games (PODC 2009).
  - Our rule (β·(ℓ_a − τ)/ℓ_a, headroom-proportional destination) is the bottleneck version
    of these. τ acts as a global coordination signal.
  - (Citations recalled from memory, not re-checked this session.)
- **Caveats.**
  - Our objective is a *bottleneck* (min-max) one. Selfish bottleneck equilibria can be
    arbitrarily bad: Banner–Orda show an unbounded price of anarchy.
  - So the dynamics need the global target τ (or a steep-p surrogate) rather than pure selfish
    gain.
  - Tokens are unsplittable, which makes this an atomic congestion game. Rosenthal's potential
    guarantees convergence for *sequential* best responses; Baltz–Srivastav's sequential
    rip-up-and-reroute heuristic is of that kind. Simultaneous moves need the damping above.

### 10.4 Prototype (`oric/microbench/mox_migration/migrate.py`, analytical max-link load)

- **Inputs:** the same tokens and certified bounds as the round-allreduce analytic study. It
  reads `round_allreduce/results/analytic/*.json` for the bound and the RA-V5.5 rows.
- **Modes:**
  - `edge`: re-parent a single tree edge to another in-tree in-neighbour of the same child.
    This keeps the copy count; `--tax` additionally allows detours through one new relay.
  - `replan`: re-plan the whole tree of a selected token with the parallel builder, using
    headroom weights.
  - `adopt`: V5.5 re-plans every token with RA-V5.5's updated costs, but only the
    excess-selected tokens adopt their new tree. This isolates goal 1 from goal 2.
- **Samplers:** `iid`, or `ld` (low-discrepancy: u = frac(i·φ + k·plastic + round salt), a
  pure function of the token index, so it stays parallel while splitting a source's tokens
  evenly).
- **Inits:** `v55` (canonical round 1) or `random` (parallel tax-first builder; attaches one
  destination at a time).
- Tuned on the held-out seed 0x0BADF00D, Exp-32, T=1024. On that seed: floor 1014; V5.5 1088;
  RA-V5.5 (η=1) max per round 1088, 1071, 1050, 1050, 1048, 1044.

### 10.5 Results (held-out seed, Exp-32, T=1024; max load in copies; floor 1014)

| Variant | Max per round, rounds 1–6 | Comment |
|---|---|---|
| RA-V5.5, η=1 (= `adopt` with all tokens adopting) | 1088 1071 1050 1050 1048 1044 | reference; the prototype reproduces it exactly |
| RA-V5.5, η=3 | 1088 1060 1064 1067 1058 1070 | faster at round 2, then oscillates |
| `adopt`, η=1, α=0.5/0.75, β=1 | ends at 1070 / 1077 | damping makes it *slower* |
| `adopt`, η=3, α=0.5/0.75 | ends at 1071 / 1070 | |
| `edge` (re-parenting), v55 init, best α=0.75 β=1 | ends at 1077–1079 | only about 30 of 250k edges can move per round |
| `replan`, v55 init, α=0.75 β=1 | ends at 1073 | |
| Parallel random builder, round 1 | 1194–1213 | +10% vs V5.5, the same number of copies |
| `replan`, random init, α=0.5 β=1 | ends at 1136 | |

**Verdict: the hypothesis is not supported in this form.**

- **Goal 1 (responsiveness).** Moving exactly the excess moves too few tokens, and in an
  uncoordinated way. RA-V5.5's full re-plan with new costs changes many trees *in a coordinated
  way*, because the counters spread the changes. Damping only slows it.
  - A larger η speeds up round 2 but oscillates. A step-size schedule (large, then η=1) is the
    obvious untested next step.
- **Goal 2 (parallelism).** Dropping the counters costs about 10% in round 1 even with
  low-discrepancy sampling. The loss is structural: V5.5 balances a source's tokens
  *sequentially* through its counters and lookahead. Independent random draws don't reproduce
  that.

**Partitioned counters, a quick extra test.** Each source's tokens were split into G
interleaved groups, each running V5.5 with its own counters, so the groups can be planned in
parallel.

| Groups G | Tokens per group | Max load | vs one group |
|---|---|---|---|
| 1 | 1024 | 1088 | — |
| 4 | 256 | 1094 | +0.6% |
| 16 | 64 | 1191 | +9% |
| 64 | 16 | 1425 | +31% |

The likely cause is that every group starts from identical (zero) counters with deterministic
tie-breaking, so the groups make identical choices.

### 10.6 Most promising next steps

1. **Parallel V5.5 via partitioned counters, with de-correlated starts.** Stagger each group's
   initial counter state, or seed it from the all-reduced global loads in rounds ≥ 2, so that
   groups don't herd. 4-way parallelism is already nearly free; the question is whether 16–64
   groups (warp- or block-level parallelism on a GPU) can be made nearly free too.
2. **Responsiveness through an η schedule in RA-V5.5** (for example 3, then 1), with best-round
   selection. Cheap to test with `migrate.py --mode adopt --alpha -1`; this needs a per-round
   η option.
3. Not worth pursuing further: single-edge re-parenting, and excess-proportional adoption on
   top of V5.5.

---

## 11. Compressing the all-reduce tree (analytical evaluation)

### 11.1 The idea (the user's)

- Leaves of the BFS tree send their tokens' destination sets inward, to depth k:
  - k = 1: the root plus its children (9 GPUs) become the compute layer;
  - k = 0: one central GPU.
- The compute GPUs run RA-V5.5 rounds among themselves, with 2k hops per round.
- At the end they send the trees back out (about 16 B per token over each leaf's own link). The
  same scatter carries the destination counts, so no final all-reduce is needed.
- Motivation: GPUs plan about 150k tokens in one wave at the same latency, so concentrating
  tokens costs no planning time until that budget is exceeded.

### 11.2 Assumptions

- **Counter-free parallelism is treated as orthogonal.** Routing quality per round is RA-V5.5's
  with counters. Compression doesn't change the trees, because the counters are per source.
- **Planning time:** c per wave of ≤ 150k tokens.
- **Model and data:** `oric/microbench/ra_compression/model.py`; output in `results.txt`.
- **Time before dispatch, per scheme:**

  | Scheme | Time before dispatch |
  |---|---|
  | Tree | R·(c + 2·radius·hop) |
  | All-gather (flooding) | R·(c + D flooding steps), each step's message size = max sphere × 4\|A\| B |
  | Hybrid, depth k | gather + R·(c·waves + 2k hops) + scatter |

- **Gather and scatter transfers** use the actual BFS subtrees and 12.5 GB/s links.
- **Baseline:** online V5.5 = one planning pass + one all-gather exchange.
- **Gains:**
  - 16/32 ranks: stored ASTRA-sim MoE times.
  - 64/128 ranks: stored analytical max loads × a fitted 2.28 µs per copy of max load
    (dispatch + combine), scaled linearly in T.
  - The 64/128 rows are extrapolated: one seed, and the analytical inputs are at T=1024
    (Exp-64) and T=256 (Exp-128).

### 11.3 Results: net change vs online V5.5 at the best R

Pessimistic costs (hop h = 5 µs, c = 20 µs):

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

At T=256 nothing beats V5.5.

With optimistic costs (h = 0.5 µs, c = 8 µs), every scheme wins: 1–2% at 16/32 ranks, 4–6% at
64, about 15% at 128. The choice of scheme then matters little.

### 11.4 Takeaways

- **Compression helps most at 64–128 ranks,** where the all-reduce tree is deep (diameter 3–4).
  - Hybrid k=1 is best or near-best there.
  - All-gather loses at 128 ranks because its flooding messages grow to hundreds of KB.
- **At 16/32 ranks the all-gather is the better choice.** The gather and scatter cost more
  than the 2 hops they save.
- **Full centralisation (k=0) only helps at small T.** At T=5120, gathering token sets and
  scattering trees through one GPU costs 0.2–1 ms.
- **The size of the routing gain matters more than the communication scheme.** Schemes differ by
  0.2–1 percentage point, while RA-V5.5's gain grows from about 0–2% at 16/32 ranks to about 15%
  at 128 ranks, where V5.5 is 1.40× the bound.
- More rounds pay at scale: the best R is 6–8 at 64/128 ranks.
- **Caveats:**
  - The 64/128 rows are extrapolations with no ASTRA-sim at that size.
  - Hops are modelled as latency only, with no per-message processing.
  - The planning budget per wave (c, 150k tokens) is an assumption.

---

## 12. MoX with rounds across training iterations (FLAME-MoE traces)

### 12.1 Question (the user's)

- Real kernels take about 200 µs per planning pass, so in-call rounds are too expensive.
- Instead, treat each training iteration as one round, per MoE layer. Start from MoX's
  uniform-prior weights and apply MoX's update after every iteration from that iteration's
  loads.
- Compare, per iteration, with the fixed uniform-prior weights.
- The approach adds no rounds or all-reduces at runtime.

### 12.2 Data and tools

- **Traces:** [CMU-FLAME/FLAME-MoE-Traces](https://huggingface.co/datasets/CMU-FLAME/FLAME-MoE-Traces)
  (Apache-2.0, not gated).
  - Three models, 64 routed experts, top-6, 11 checkpoints each; every capture routes the same
    52M tokens.
  - Fetched by `ra_training/fetch.py` as int8 into `ra_training/data/` (git-ignored, 1.4 GB):
    - FLAME-1.7B: all 17 layers, first 1M tokens per checkpoint.
    - FLAME-721M: the 8800/8815 pair.
- **Planner:** `ra_training/v55c/`, an exact C port of the V5.5 policy (piggyback_generalized,
  source_local_weighted_edge_balance_lookahead).
  - `validate.py`: 77,824 tokens over 16–128 GPUs, top-6/8 and three cost regimes; all trees
    identical, edge order included.
  - 26–460× faster than Python on 4 threads (about 1 µs per token per thread).
- **Driver:** `ra_training/train_rounds.py`.
  - Per layer: 11 checkpoints × 4 batches = 44 rounds.
  - Each batch is G GPUs × 4,096 tokens (whole sequences per GPU), experts placed contiguously.
  - Uniform-prior weights follow MoX's trainer recipe exactly: 1 Monte Carlo sample, 1,000
    tokens/rank, 30 iterations, lr 0.05, clamp [0.1, 10], best iteration kept.
  - Round-based weights use MoX's update with η ∈ {0.05 (MoX's), 0.25, 1.0}.
  - Reference: 4 in-call RA-V5.5 rounds (η=1, best round).
- **Analysis:** `analyze.py`. Calibration: `calib.py`. Control test: `control.py`.

### 12.3 Results (ratio of max link load to fixed-weight MoX; median over rounds)

| | η=0.05 | η=0.25 | η=1.0 | 4 in-call rounds |
|---|---|---|---|---|
| 1.7B, 32 GPUs, all 731 rounds | 0.989 | 0.968 | 0.955 | 0.934 |
| 1.7B, 64 GPUs, all 731 rounds | 0.986 | 0.963 | 0.944 | 0.934 |
| 1.7B, 64 GPUs, short gap (11000→11029) | 0.963 | 0.944 | 0.934 | 0.937 |
| 1.7B, 64 GPUs, collapse (ckpts 3300/4400), mean | 0.994 | 1.002 | 1.015 | 0.960 |
| 721M, 64 GPUs, 8800→8815 | 0.987 | 0.960 | 0.944 | 0.941 |

- **Size of the gain.** Learning across iterations gives a consistent gain at no runtime cost:
  about 1–1.5% with MoX's η, 4.5–5.5% with η=1.
  - With η=0.25–1 it is better than fixed weights in 79–87% of rounds.
  - Across short checkpoint gaps it matches what 4 in-call rounds achieve (about 6–7%).
- **Risk at sudden routing changes.** At the checkpoint-3300 collapse (one expert takes about
  10× its share), larger η is worse on average (+0.2 to +4%); η=0.05 is safe.
- **In-call rounds.** Starting them from the learned weights adds nothing over starting from
  the fixed ones (0.934 for both).

### 12.4 Why MoX is far from optimal on this traffic, and the co-selection finding

- **Calibration** (`calib.py`; a dedicated 48-round exact MWU on one 721M batch):
  - The LP optimum lies within 5% of the mean link load: [3,203, 3,375] at 32 GPUs and
    [4,095, 4,324] at 64 GPUs.
  - Fixed MoX is 1.32–1.39× the optimum at 32 GPUs and 1.88–1.98× at 64 GPUs.
- **Not forced direct traffic.** Direct sends make up only 4–16% of the busiest link's load.
- **The cause is co-selection funnels.**
  - Layer 10, 64 GPUs: link 39→53 carries 8,624 copies against a mean of 4,174. 7,949 of them
    are relayed for 57 other sources, and 86% of those tokens also go to 39, so the relay is
    tax-free.
  - P(53 | 39) = 0.40 against P(53) = 0.093, i.e. 4.3× chance. In layer 18 it is 6× chance.
  - Mechanism: MoX's tax-first rule routes most of a hot GPU's incoming copies through one
    neighbour that the same tokens also visit. Weights only break ties among equally cheap
    options, so they cannot move this. The LP pays a little tax to spread the copies.
- **Control test** (`control.py`, `results/control_resampled.json`): resample each token's
  experts independently from its source GPU's counts, the MoX paper's methodology (its generator
  draws Gumbel top-k from per-source traffic matrices, so co-selection is lost).
  - The top co-selection lift falls to 0.9×.
  - MoX's max/mean falls from 1.42–1.49 to 1.11–1.14 (32 GPUs) and from 1.78–2.21 to 1.10–1.14
    (64 GPUs).
  - So the MoX paper's near-switch results probably depend on traffic without co-selection.
- **Implications:**
  - Tax-for-balance: allow one extra copy when a relay link is hot.
  - Co-selection-aware expert placement: co-locate experts that are picked together.
  - Check real frontier-model routing (DeepSeek-R1 below).

### 12.5 ISCA'26 inference traces (DeepSeek-R1), in progress

- **Dataset:** [core12345/MoE_expert_selection_trace](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace).
  Companion to "Patterns behind Chaos" (arXiv 2510.05497, ISCA 2026).
  - Gated; a Hugging Face read token is now saved on the user's Default environment for
    huggingface.co.
  - No license is stated. Checkpoints are quantized.
  - DeepSeek-R1: 24,062 queries (48.5 GB of JSON); 58 MoE layers; 256 experts, top-8.
  - Prompts are short: about 15 prefill tokens per query. Each query also has 128 decode tokens.
- **Fetch:** `fetch_isca.py` streams the files and keeps only the expert ids:
  `data/isca/deepseek-r1/{prefill,decode}.npy` (tokens, 58, 8) uint8, plus `meta.json`.
- **Driver:** `isca_rounds.py`.
  - Streams: `prefill` (prompts only) and `context` (prompt plus generated tokens per query, a
    re-prefill proxy).
  - Experts placed randomly and evenly, as in the MoX paper.
  - Topologies: Exp-64 and Exp-128.
  - Modes: `--control` (real vs resampled, all 58 layers) and `--rounds` (across-batch weights).
