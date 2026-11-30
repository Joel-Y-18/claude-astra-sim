# Distributed directed multicast packing: feasibility study

This study looks at the question as posed. The topology is undirected with full-duplex links, so load is counted per direction. Every node owns N multicast requests of K destinations each. The algorithm runs in rounds of local tree building plus one all-reduce of a small vector. The study covers what can be proven, how far a proof can be taken now, what provably cannot be done, and a plan for the rest.

---

## 0. Verdict

| Question | Answer | Confidence |
|---|---|---|
| Can a round-based all-reduce algorithm provably converge to max link load ≤ (1+ε)·ρ·OPT + O(log \|A\|)? | **Yes.** It uses multiplicative-weights (Lagrangian) price coordination, then each node rounds its own requests locally. ρ = 1 if nodes compute exact min-price Steiner arborescences, which is cheap for K ≲ 10–12. ρ ≤ 4 for any K. The proof composes standard results, and every step is sketched in §4. | ~95% |
| In *your* model, is that a genuine constant-factor approximation? | **Yes, once demand is dense.** Your model forces OPT ≥ N·K/d̄, where d̄ is the average degree. So when N·K ≳ d̄·ln\|A\|/ε², the additive term is absorbed and the bound becomes (1+O(ε))·ρ·OPT. | ~95% |
| A constant factor on *every* instance, including sparse demand such as N = K = 1? | **No, for any algorithm, centralized or distributed**, unless NP ⊆ ZPTIME(n^polylog n). The problem contains undirected congestion minimization, which has Ω(log log n / log log log n) hardness. Without any complexity assumption, no LP- or price-based certificate can prove a constant either, because the LP's integrality gap is super-constant. | ~90% |
| Fast convergence? | **Polynomial, provably:** O(ω·ln\|A\|/ε²) rounds. ω is the "width", and ω ≤ \|A\|/K in your model. This is tight for black-box Lagrangian methods (Klein–Young). Polylog rounds look reachable with width-independent solvers, but that part is research. In simulation on 64–144-node networks, the algorithm gets within 10% of the LP optimum in 10–90 rounds and within 5% in 36–260 rounds, with no growth in round count from 64 to 144 nodes. | 95% (poly) / ~60% (polylog) |
| Do pretrained per-link weights help? | **Not theoretically.** A prior only changes the ln\|A\| warm-up term, so it saves at most a ln\|A\| factor in rounds and never changes the guarantee. The uniform prior is minimax-optimal. Your intuition is right. | ~90% |

**Why it works.** The topology is undirected and links are full duplex, so your "directed" problem is the undirected multicast-congestion problem up to a factor of 2. That sidesteps directed-Steiner-tree hardness. Min-max packing problems with this block structure are exactly what Lagrangian/MWU price coordination solves, and it needs one all-reduce of the arc-load vector per round. The distributed model loses nothing in approximation quality: the guarantee has the same form as the best centralized multicast-congestion bounds I found (Carr–Vempala; Baltz–Srivastav). It only costs rounds.

**Why the strongest version fails.** With N = K = 1 your problem already contains integral min-congestion routing. Its approximability is a well-known open problem with a super-constant lower bound.

---

## 1. The problem, formally

* G = (V,E) is undirected with n = |V|. A = {u→v, v→u : {u,v} ∈ E}, m = |A| = 2|E|, and d̄ = m/n is the average degree.
* Request i has a root r_i and a destination set D_i with |D_i| = K and r_i ∉ D_i. Every node is the root of exactly N requests, so there are nN requests in total.
* 𝒯_i is the set of out-arborescences rooted at r_i that reach all of D_i.
* Choose one T_i ∈ 𝒯_i per request. The load of arc a is L_a = #{i : a ∈ T_i}. The goal is to minimize max_a L_a; the optimum is **OPT**.
* **Configuration LP:** λ\* = min λ subject to Σ_{T∈𝒯_i} x_{iT} = 1 for all i, Σ_i Σ_{T∋a} x_{iT} ≤ λ for all a, and x ≥ 0. Then λ\* ≤ OPT.
* **LP dual:** λ\* = max over probability vectors y on the arcs of Σ_i min_{T∈𝒯_i} y(T), where y(T) = Σ_{a∈T} y_a.

This is the directed, unit-traffic, no-dilation-penalty analogue of Chen–Günlük–Yener's formulation (1)–(3). The dual is exactly their **Lower Bound 1 (eq. 11)**.

---

## 2. Three facts that decide feasibility

### Fact 1: on a bidirected graph, the directed problem is the undirected one up to a factor of 2

An out-arborescence never uses both u→v and v→u, so its underlying graph is a Steiner tree. Conversely, any Steiner tree oriented away from r_i is an arborescence. So the feasible sets coincide. Let the undirected edge load be U_e = L_{u→v} + L_{v→u}. Then:

&nbsp;&nbsp;&nbsp;&nbsp;OPT ≤ OPT_und ≤ 2·OPT  and  λ\* ≤ λ\*_und ≤ 2·λ\*.

* **Good news: none of the directed-graph barriers apply.**
  * On general digraphs, each request's subproblem is directed Steiner tree, which has no log^{2−ε} n approximation [Halperin–Krauthgamer 2003].
  * Even unicast congestion minimization on general digraphs has a Θ(log n / log log n) LP gap [Leighton–Rao–Srinivasan 1998] and hardness of the same order [Chuzhoy–Guruswami–Khanna–Talwar 2007].
  * A symmetric topology avoids all of this.
* **Bad news:** every lower bound for *undirected* congestion minimization carries over, losing only the factor 2.
* **A subtlety:** the algorithm's prices are directed, so they are asymmetric. Directed Steiner tree with asymmetric prices on a bidirected graph is as hard as on a general digraph: just give reverse arcs a huge price. Lemma 2 avoids this in two ways. One is an exact DP that is exponential only in K. The other is a symmetrized oracle that loses exactly the factor 2 above.

### Fact 2: it is a block-angular min-max packing LP

Requests interact only through arc loads. Given arc prices, each request's best response is an independent min-price arborescence that its own root can compute. This is exactly the structure that Lagrangian relaxation and multiplicative weights exploit: Plotkin–Shmoys–Tardos; Grigoriadis–Khachiyan; Garg–Könemann; Arora–Hazan–Kale. The centralized multicast-congestion literature already uses it [Vempala–Vöcking 1999; Carr–Vempala 2002; Jansen–Zhang 2008; Baltz–Srivastav 2004].

Chen–Günlük–Yener note that maximizing their Lower Bound 1 over w "is a difficult task". MWU approximately maximizes that bound and builds a matching primal solution at the same time.

### Fact 3: your demand model gives free lower bounds on OPT

Every tree has at least K arcs, and each node's N trees must leave through its own out-arcs. So:

&nbsp;&nbsp;&nbsp;&nbsp;OPT ≥ λ\* ≥ max{ nNK/m = NK/d̄,  N / min_v deg(v),  max_t (#requests targeting t) / deg(t) }.

These bounds are what turn the additive rounding error into a multiplicative one (Corollary 5).

---

## 3. The algorithm (distributed MWU)

Every node keeps a replicated copy of the cumulative arc loads C ∈ ℕ^A. It builds this from the all-reduce results, so nothing extra has to be communicated. Each node also keeps a list of the trees each of its own requests has used.

```
round t:
  1. prices    y_a = exp(η · C_a) / Z         -- identical at every node, computed locally
  2. best resp T_i ← Oracle(y, i)             -- for each request i the node owns (local; topology is known)
  3. all-reduce(sum) of [ local arc loads ℓ_v ∈ ℕ^A ,  s_v = Σ_{i owned by v} oracle_cost(T_i) ]   -- |A|+1 numbers
        (oracle_cost = y-price for the exact oracle, z-price for the symmetrized one)
        → global loads L^t and the scalar S^t
  4. C ← C + L^t;   UB_t = max_a C_a / t      -- max load of the time-averaged solution
                    LB_t = max_{s ≤ t} S^s / ρ -- certified lower bound on OPT (Lemma 3)
     stop when UB_t ≤ (1+ε)·ρ·LB_t, or after T rounds
final: each request independently picks one of its recorded trees uniformly at random (no communication);
       one more all-reduce gives the real loads; resample if above target (Las Vegas).
optional polish: damped local search over each request's recorded trees, keeping only improvements
       (this cannot hurt the guarantee).
```

Set η = ε/W, where W bounds any single round's max arc load. W = nN always works; in practice a running maximum is fine.

The only communication is the all-reduce of the |A| arc loads (small integers) plus one scalar. Prices are never sent.

---

## 4. What can be proven (proof sketches)

**Definition.** Call an oracle *ρ-good* if, for every price vector y with Σ_a y_a = 1, the trees it returns satisfy Σ_i y(T_i) ≤ ρ·λ\*. This is weaker than being a ρ-approximate best response, and it is all MWU needs.

**Lemma 2 (oracles).**

* **(a) Exact min-price arborescence: ρ = 1.** This follows from weak duality: Σ_i min_T y(T) ≤ λ\*. The Dreyfus–Wagner DP computes it in O(3^K·n + 2^K·n²) per request, after one all-pairs shortest-path computation per round under the current directed prices. The DP is valid for directed graphs, and `mcp_sim.py --check` verifies it against brute force. This is practical up to K ≈ 10–12.
* **(b) Symmetrized oracle: ρ = 2·ρ_ST.**
  * Let z_{uv} = y_{u→v} + y_{v→u}. Compute a ρ_ST-approximate undirected Steiner tree with respect to z and orient it away from the root.
  * ρ = 4 with the MST/Mehlhorn 2-approximation, or about 2.78 with Byrka et al.'s ln 4 + ε approximation.
  * *Proof.* y(oriented T_i) ≤ z(T_i) ≤ ρ_ST·min_T z(T). Since Σ_e z_e = 1 and by Fact 1, Σ_i min_T z(T) ≤ λ\*_und ≤ 2λ\*.
  * This oracle is *not* a 2ρ_ST-approximate best response, since directed Steiner tree with asymmetric prices is log²-hard. MWU does not need that.
* **(c) Best-of:** run several oracles and keep the tree that is cheapest in y. The result is ρ-good for the smallest ρ among them.

**Theorem 1 (fractional convergence).** Take a ρ-good oracle, η = ε/W and T ≥ W·ln m / (ε²·ρ·λ\*). For each request, let x̄_i be its empirical distribution over the trees it used. Then the average solution x̄ satisfies max_a L_a(x̄) ≤ (1+2ε)·ρ·λ\*.

*Proof sketch.*
1. Define the potential Φ_t = Σ_a exp(η·C_a^t), so Φ_0 = m.
2. Since 0 ≤ L_a^t ≤ W, convexity of exp gives Φ_t ≤ Φ_{t−1}·(1 + (e^ε−1)/W · y^t·L^t).
3. The price-weighted load is y^t·L^t = Σ_i y^t(T_i^t), which is at most ρλ\* because the oracle is ρ-good.
4. Hence η·C_a^T ≤ ln Φ_T ≤ ln m + T·(e^ε−1)·ρλ\*/W.
5. So C_a^T/T ≤ ((e^ε−1)/ε)·ρλ\* + W·ln m/(εT) ≤ (1+2ε)ρλ\*. ∎

With a decreasing step η_t ∝ 1/√t, the average converges to at most ρ·λ\* in the limit, at rate O(1/√t). That is the "eventual convergence to a theoretical bound" you asked for.

**Lemma 3 (self-certification).**
* S^t/ρ ≤ λ\* ≤ OPT in every round, where S^t is the sum of the oracle's own objective values.
* For the exact oracle, S^t = Σ_i y^t(T_i^t) and ρ = 1. This is weak duality.
* For the symmetrized oracle, S^t = Σ_i z^t(T_i^t) and ρ = 2ρ_ST. This holds because Σ_i z(T_i)/ρ_ST ≤ Σ_i min_T z(T) ≤ λ\*_und ≤ 2λ\*.
* So after each all-reduce, every node knows a certified bound UB_t/LB_t on its own suboptimality. This is Chen–Günlük–Yener's Lower Bound 1 evaluated at the MWU prices.

**Theorem 4 (integral solution).**
* Let μ = (1+2ε)ρλ\*, and let each request independently sample one tree from x̄_i.
* By a Chernoff/Bernstein bound and a union bound over the m arcs, with probability at least 1 − 1/m:

&nbsp;&nbsp;&nbsp;&nbsp;max_a L_a ≤ μ + O(√(μ·ln m) + ln m) ≤ (1+O(ε))·ρ·OPT + O(ln m / ε).

* When OPT = O(1), this is the Raghavan–Thompson O(ln m / ln ln m) multiplicative regime.
* Checking takes one extra all-reduce per attempt, and the expected number of attempts is O(1).
* This bound has the same form as the best centralized bounds known: r(1+ε)(r·OPT + e·ln m) [Baltz–Srivastav] and O(1)·OPT + O(log n) [Carr–Vempala].

**Corollary 5 (the constant-factor regime of your model).**
* By Fact 3, OPT ≥ NK/d̄.
* If NK ≥ C·ρ·d̄·ln m / ε² for a suitable constant C, the additive term is at most ε·OPT.
* Then max load ≤ (1+O(ε))·ρ·OPT with high probability.
* That is a (1+O(ε))-approximation with the exact oracle, and a 4(1+O(ε))-approximation with the MST-based oracle for any K.
* Equivalently, the relative rounding error scales like √(d̄·ln m / (NK)). The simulation in §8 shows this decay.

**What converges.**
* The time-averaged loads converge; the per-round tree sets do not. In simulation, the per-round max load stays at 1.8–2.9× the LP optimum.
* The output is therefore the randomized rounding of the history, not the last round's trees.
* If you need the *distribution* itself to converge in the last iterate, optimistic or extra-gradient variants of MWU give that for zero-sum games. The realized trees are still samples.

---

## 5. What cannot be done, and why

**Theorem 6 (no constant factor in general).** For no constant c is there a polynomial-time algorithm, centralized or distributed, that outputs trees with max load ≤ c·OPT on every instance of your model, unless NP ⊆ ZPTIME(n^polylog n).

*Proof sketch.*
1. Undirected congestion minimization (unit demands, one path each) has no (log log n)^{1−ε}-approximation [Andrews–Zhang 2005]. This was strengthened to Ω(log log n / log log log n) [Andrews–Chuzhoy–Guruswami–Khanna–Talwar–Zhang 2010], under the same assumption.
2. For paths, bidirected and undirected congestion are within a factor of 2 of each other (Fact 1).
3. The uniform model with N = K = 1 embeds any unit-demand instance:
   * give every original node v a request to a fresh pendant leaf d_v, and give d_v a request back to v;
   * move each real demand s→t onto a fresh pendant leaf attached to s.

   All padding routes are forced onto private arcs of load 1, so OPT is unchanged whenever it is at least 1. For any fixed N and K, similar pendant gadgets add load only on private arcs, at most O(N·K), which is a constant. The super-constant gap therefore survives.
4. A distributed algorithm with polynomial local work and polynomially many rounds can be simulated by a polynomial-time centralized algorithm. ∎

With unbounded local computation and unboundedly many rounds the question becomes trivial: the all-reduce can be abused to gather every request at every node. Ruling that out is what makes the question meaningful, and once it is ruled out, step 4 applies.

**Theorem 7 (the LP barrier, unconditional).**
* Every guarantee obtained by comparing against λ\* is limited by the integrality gap OPT/λ\*. That covers all MWU, Lagrangian and price-based methods, and also Chen–Günlük–Yener's lower bounds.
* In undirected graphs this gap is Ω(log log n / log log log n) and O(log n / log log n). The same padding carries it to your model, up to a factor of 2.
* The exact order is a well-known open problem. In general directed graphs the gap is Θ(log n / log log n).
* So even a better heuristic could not be *proven* constant-factor without a new lower-bound technique that goes beyond the LP.

**How large is the barrier in practice?**
* log log n / log log log n grows extremely slowly: about 2.7 at n = 10⁶, before constants.
* For realistic sizes, the real cost is the additive rounding term O(√(OPT·ln m) + ln m), which Corollary 5 controls.
* Hardness instances are also special graphs. Restricted topology classes such as tori, expanders or fat-trees may well have constant gaps, but that would need new proofs.

**Why "everyone just best-responds" fails.**
1. Simultaneous best response to last round's loads flaps. In simulation, with sharp prices the max load alternates between 19 and 224. With soft prices it settles around 40, which is 4× the optimum and worse than not coordinating at all (§8).
2. Even when such dynamics settle, equilibria of unsplittable bottleneck games can be arbitrarily bad. Banner–Orda show an unbounded price of anarchy.

Coordination through cumulative prices, plus averaging over rounds, is what makes MWU provable.

---

## 6. Convergence speed

* **Upper bound.** T = O(ω·ln m/ε²), where ω = W/λ\* is the herding width.
  * In your model W ≤ nN and λ\* ≥ nNK/m, so ω ≤ m/K and the worst case is T = O(m·ln m / (K·ε²)).
  * In the simulations ω ≈ 2–3. The first round, with uniform prices, uses shortest-path trees, whose max load is about 2× LP\*.
* **Lower bound.** Klein–Young prove that any Dantzig–Wolfe-type (black-box best-response) method needs Ω(ρ·ln m/ε²) iterations. So the MWU bound is tight within that class, and going faster means exploiting more structure.
* **Ways to converge faster:**
  * **Width control through the all-reduce.** A second all-reduce per round fixes a common step size γ_t so that no arc's fractional load moves by more than ε·λ̂. This is Garg–Könemann style and should give a width-independent O(m·ln m/ε²) bound. I expect that proof to be routine.
  * **Polylog rounds.** Port the width-independent distributed packing/covering solvers to the configuration LP: Awerbuch–Khandekar (stateless, polylog rounds); Allen-Zhu–Orecchia; Õ(1/ε²)-iteration solvers. The LP's columns are implicit, so this needs column generation over the trees each node has produced. Awerbuch–Khandekar–Rao did the analogous thing for multicommodity flow. **This is the one genuinely open piece of the plan.**
  * **Practical tricks:** an adaptive step (AdaHedge-style), damping, and warm starts from the previous epoch.

---

## 7. Pretrained per-link weights

Run Theorem 1 with initial weights p (a prior) instead of uniform weights. Then:

&nbsp;&nbsp;&nbsp;&nbsp;C_a^T ≤ (W/ε)·ln(1/p_a) + ((e^ε−1)/ε)·T·ρλ\*.

* The guarantee must hold for every arc, so what matters is max_a ln(1/p_a). That is at least ln m, with equality exactly when p is uniform.
* So a prior never changes the approximation guarantee. At best it saves a ln m factor in rounds, if it concentrates on the eventual bottlenecks. At worst it causes an unbounded slowdown, unless it is mixed with uniform: p = ½q + ½·uniform costs at most ln 2.
* **Recommendation.** Use the uniform prior for the theory. In practice, warm-start C from the previous epoch's cumulative loads (that is a prior), mixed with uniform.

A different kind of pretrained input, an oblivious routing (Räcke 2008), gives an O(log n)-competitive *zero-round* guarantee for unicast. I did not find a verified multicast analogue. It would be the right tool if you need a guarantee before any communication happens.

---

## 8. Simulation evidence (small scale)

This is a Python simulation of the algorithm in §3: `mcp_sim.py` and `run_experiments.py`, with raw outputs in `results/`.

**Setup.**
* The oracle is the exact directed Dreyfus–Wagner DP (ρ = 1), checked against brute force.
* η = 0.3/W, with W the running maximum of the per-round max load.
* The exact LP optimum comes from column generation. OPT comes from a MILP over the generated columns, where it finished.
* Each request has K uniformly random destinations.

| Instance (n = 64, 256 arcs unless noted) | LP\* | OPT | indep. min-hop trees | seq. greedy † | CGY local search † | MWU time-avg (rounds) | certified LB | random rounding (median of 20) | rounding + polish |
|---|---|---|---|---|---|---|---|---|---|
| 8×8 torus, N=1, K=4 | 2.70 | 3 | 6 | 4 | 4 | 2.77 (600) | 2.65 | 6 | 4 |
| 8×8 torus, N=2, K=4 | 5.33 | 6 | 12 | 7 | 7 | 5.42 (600) | 5.22 | 9 | **6** |
| 8×8 torus, N=4, K=4 | 9.95 | 10–11 | 21 | 13 | 12 | 10.10 (600) | 9.92 | 14 | 11 |
| 8×8 torus, N=8, K=4 | 19.70 | ≥ 20 | 33 | 24 | 23 | 19.94 (600) | 19.64 | 25 | 21 |
| 8×8 torus, N=16, K=4 | 39.56 | ≥ 40 | 69 | 46 | 45 | 39.94 (300) | 39.56 | 49 | 41 |
| 8×8 torus, N=2, **K=8** | 8.38 | ≥ 9 | 17 | 10 | 10 | 8.50 (200) | 7.75 | 12 | **9** |
| random 4-regular, N=4, K=4 | 10.25 | 11 | 22 | 12 | 12 | 10.29 (600) | 9.61 | 14 | **11** |
| CGY-style random sparse (\|E\| = 2n), N=4, K=4 | 20.00 | 20 | 21 | 20 | 20 | 20.00 | 20.00 | 20 | **20** |
| **12×12 torus** (n = 144, 576 arcs), N=4, K=4 | 15.15 | ≥ 16 | 35 | 18 | 18 | 15.43 (400) | 14.84 | 21 | **16** |

† These baselines are centralized and sequential. They route one request at a time, so they cannot run in the all-reduce model without about nN rounds. **Bold** means the result equals OPT, or equals ⌈LP\*⌉ and is therefore optimal.

Rounds until the time-averaged max load is within 10% / 5% / 2% of LP\*:

| Instance | 10% | 5% | 2% |
|---|---|---|---|
| N=1 | 75 | 257 | not reached by round 600 (2.4% at the end) |
| N=2 | 87 | 202 | 515 |
| N=4 | 33 | 130 | 412 |
| N=8 | 25 | 83 | 335 |
| N=16 | 10 | 36 | 122 |
| K=8 | 34 | 66 | 144 |
| random 4-regular | 27 | 53 | 121 |
| 12×12 torus | 26 | 121 | 345 |

**What the numbers say.**
1. **Theorem 1 holds in practice.**
   * The time-averaged max load reaches within 10% of the LP optimum in 10–90 rounds and within 5% in 36–260 rounds. Every run ends within 2.5%.
   * The 2.25× larger torus needs no more rounds than the small one. That fits T ∝ ω·ln m: on tori the width ω stays roughly constant and ln m grows slowly.
   * Denser demand converges faster, because the width is smaller. The per-round max load is about 2.9× LP\* at N = 1 and about 1.8× at N = 16.
2. **The certificate is tight.** The best lower bound from the price sums reaches 93–100% of the true LP optimum. At N = 16 it equals the optimum to four digits. So nodes can verify their own quality without a centralized solver.
3. **The per-round solution does not converge, only the average does.** In late rounds the per-round max load stays at 1.8–2.9× LP\*, as the remark in §4 predicts.
4. **The rounding gap is the additive term of Theorem 4, and it shrinks with demand density as Corollary 5 predicts.**
   * Median rounded load divided by LP\* is 2.22, 1.69, 1.41, 1.27 and 1.24 for N = 1, 2, 4, 8 and 16.
   * At small N, raw sampling alone is worse than the centralized heuristics.
5. **Adding the polish step reaches OPT or OPT+1 on every instance.**
   * The polish is a damped local search over each request's own recorded trees, with a random 5% of requests moving per round, for 60 extra all-reduce rounds.
   * It hits ⌈LP\*⌉ exactly on five of the nine instances, and so is provably optimal on those.
   * It matches or beats both centralized heuristics everywhere. On the 12×12 torus it gets 16 against 18; at N = 16 it gets 41 against 45.
6. **Naive simultaneous best response never works.**
   * Every node re-optimizes against the previous round's loads; on the N = 4 torus, LP\* is about 10.
   * With sharp prices exp(1.0·L) it flaps between 19 and 224.
   * With softer prices exp(0.2·L) it oscillates between 47 and 69.
   * With very soft prices exp(0.05·L) it settles around 40, which is 4× LP\* and worse than doing nothing (min-hop trees give 21).
7. **The symmetrized oracle**, which works for any K, gives a time-average of 11.37 against 10.10 for the exact directed oracle. That is about 13% worse, far from the worst-case factor of 2. Its certificate (9.76) is within 2% of LP\*.
8. **The step size is forgiving.** Across η·W from 0.1 to 3, the round-400 time-average varies by under 4% (10.16–10.54); η·W ≈ 0.3–1 is best.
9. **Random sparse graphs like CGY's** are often dominated by a forced bottleneck: a degree-1 node's single link has to carry everything addressed to it. That is Fact 3's in-degree bound, and in that case every method is optimal.

Caveats: these are small instances (at most 144 nodes and 576 requests) on synthetic, uniformly random traffic. The theory does not depend on them; they show that the constants are benign and that the predicted regimes are real.

To reproduce, install `numpy` and `scipy`, then:
* `python mcp_sim.py --check` runs the oracle-vs-brute-force check.
* `python run_experiments.py` regenerates `results/` in about 15 minutes on 4 cores; `--quick` runs fewer rounds.

---

## 9. Attack plan

| Phase | Content | Risk |
|---|---|---|
| 1. Positive theory | Write Lemma 2, Theorem 1, Lemma 3, Theorem 4 and Corollary 5 formally. Everything is standard; the only non-standard pieces are the ρ-good symmetrized oracle and the exact directed DP, and both are a few lines. | low |
| 2. Lower bounds | Padding reduction, the cited hardness and gap results, and the directed-graph contrast. | low |
| 3. Rounds | (a) Unknown W: adaptive step or doubling. (b) Width-independent variant with step control through the all-reduce. (c) **Polylog rounds** via a width-independent positive-LP solver on the column-generated master LP. (d) Tolerance to stale or asynchronous all-reduces (delayed-feedback MWU). | (a, b, d) low–medium; (c) medium–high |
| 4. Sharper rounding | Lovász Local Lemma / partial-resampling rounding [Leighton–Lu–Rao–Srinivasan 2001; Harris–Srinivasan 2019] replaces ln m with a local quantity, roughly ln of the maximum tree size; it is known for path routing, and since it depends only on column sparsity it should extend to trees. Moser–Tardos resampling is itself an all-reduce algorithm: flag the overloaded arcs, and their users resample. | medium |
| 5. Engineering | Oracle cost at scale: all-pairs shortest paths every round costs O(n·m·log n) per node, so use the symmetrized Mehlhorn oracle per request for large n or K, or restrict the DP to a corridor. Quantize the all-reduce (loads are small integers; or send only the top-k heavy arcs). Make price computation bit-identical across nodes. Add the polish phase. | low |
| 6. Validation | Real topologies (torus, dragonfly, fat-tree with hosts only as sources). Compare against the CGY heuristic and exact LP/MILP; measure rounds to 5%. | low |

**Open questions worth tracking.**
* The exact approximability of undirected congestion minimization. A constant would be a breakthrough.
* Whether your production topology classes admit constant integrality gaps.
* Whether polylog rounds can be achieved with an implicit-column oracle.

---

## 10. Sources

**The paper you supplied**
* Chen, Günlük, Yener, "The Multicast Packing Problem", *IEEE/ACM Trans. Networking* 8(3), 2000. [NJIT record](https://digitalcommons.njit.edu/fac_pubs/15520)

**Centralized multicast congestion**
* Vempala, Vöcking, "Approximating multicast congestion", ISAAC 1999: an O(log n) approximation via an LP plus iterated randomized rounding. [Springer](https://link.springer.com/doi/10.1007/3-540-46632-0_37)
* Carr, Vempala, "Randomized metarounding", STOC 2000 / RSA 2002: constant·OPT + O(log n) for multicast congestion. [OSTI](https://www.osti.gov/biblio/751128), [Sandia](https://www.sandia.gov/research/publications/details/randomized-metarounding-2000-01-25/)
* Jansen, Zhang, "Approximation algorithms for general packing problems and their application to the multicast congestion problem", *Math. Programming* 114, 2008: Lagrangian decomposition with an approximate Steiner block solver. [researchr](https://researchr.org/publication/JansenZ08)
* Baltz, Srivastav, "Fast approximation of minimum multicast congestion – implementation versus theory", *RAIRO-OR* 38, 2004: an r(1+ε)(r·OPT + e·ln m) bound. [Numdam](https://www.numdam.org/item/RO_2004__38_4_319_0)

**Congestion minimization: hardness and integrality gaps**
* Andrews, Zhang, "Hardness of the undirected congestion minimization problem", STOC 2005. [Bell Labs](https://www.nokia.com/bell-labs/publications-and-media/publications/hardness-of-the-undirected-congestion-minimization-problem)
* Andrews, Chuzhoy, Guruswami, Khanna, Talwar, Zhang, "Inapproximability of edge-disjoint paths and low congestion routing on undirected graphs", *Combinatorica* 2010. [PDF](https://www.cis.upenn.edu/~sanjeev/papers/combinatorica_edpwc.pdf)
* Chekuri, CS 583 lecture notes (2021): states the undirected LP gap and hardness as Ω(log log n / log log log n) against the O(log n / log log n) upper bound. [PDF](https://courses.grainger.illinois.edu/cs583/fa2021/approx-algorithms-lecture-notes.pdf)
* Chuzhoy, "Flows, cuts and integral routing in graphs" (ICM survey). [PDF](https://home.ttic.edu/~cjulia/papers/ICM-survey.pdf)
* Leighton, Rao, Srinivasan, "Multicommodity flow and circuit switching", HICSS 1998: tight directed gap. [PDF](https://www.cs.umd.edu/~srin/PDF/disj-conf.pdf)
* Chuzhoy, Guruswami, Khanna, Talwar, "Hardness of routing with congestion in directed graphs", STOC 2007. [PDF](https://www.cis.upenn.edu/~sanjeev/papers/stoc07_diredpwc.pdf)

**Directed Steiner tree (the oracle on general digraphs)**
* Halperin, Krauthgamer, "Polylogarithmic inapproximability", STOC 2003: no log^{2−ε} n approximation. [PDF](https://www.wisdom.weizmann.ac.il/~robi/papers/HK-GroupSteiner2-STOC03.pdf)
* Grandoni, Laekhanukit, Li, STOC 2019: a quasi-polynomial-time O(log² k / log log k) algorithm, which is tight. [PDF](https://cse.buffalo.edu/~shil/papers/DST-STOC2019.pdf)
* Dreyfus–Wagner for directed Steiner trees (FPT in the number of terminals): see the discussion in [arXiv 2407.07543](https://arxiv.org/pdf/2407.07543) and [arXiv 2110.02830](https://arxiv.org/pdf/2110.02830).

**Lagrangian / MWU and its limits**
* Arora, Hazan, Kale, "The multiplicative weights update method", *Theory of Computing* 8, 2012. [ToC](https://theoryofcomputing.org/articles/v008a006/)
* Klein, Young, "On the number of iterations for Dantzig–Wolfe optimization and packing-covering approximation algorithms", IPCO 1999 / SICOMP 2015: an Ω(ρ·log m/ε²) lower bound. [arXiv](https://arxiv.org/abs/cs/0205046)
* Plotkin–Shmoys–Tardos (1995), Garg–Könemann (1998/2007), Raghavan–Thompson (1987), Young (1995): the standard references.

**Distributed and parallel LP solving**
* Awerbuch, Khandekar, Rao, "Distributed algorithms for multicommodity flow problems via approximate steepest descent framework", SODA 2007. [researchr](https://researchr.org/publication/AwerbuchKR07)
* Awerbuch, Khandekar, "Stateless distributed gradient descent for positive linear programs", STOC 2008 / SICOMP 2009. [SIAM](https://epubs.siam.org/doi/10.1137/080717651)
* Allen-Zhu, Orecchia, "Using optimization to solve positive LPs faster in parallel". [arXiv](https://arxiv.org/pdf/1407.1925)
* "Solving packing and covering LPs in Õ(1/ε²) distributed iterations with a single algorithm and simpler analysis". [arXiv](https://arxiv.org/pdf/1710.09002)

**Rounding with the Local Lemma**
* Leighton, Lu, Rao, Srinivasan, "New algorithmic aspects of the Local Lemma with applications to routing and partitioning", SICOMP 2001. [UMIACS](https://umiacs.umd.edu/node/17631)
* Harris, Srinivasan, "The Moser–Tardos framework with partial resampling", JACM 2019. [arXiv](https://arxiv.org/pdf/1406.5943)
* Srinivasan, "An extension of the Lovász Local Lemma, and its applications to integer programming". [arXiv](https://arxiv.org/pdf/cs/0307043)

**Games and selfish routing**
* Banner, Orda, bottleneck routing games: unbounded price of anarchy with single-path (unsplittable) users. [Technion abstract](https://ece.technion.ac.il/wp-content/uploads/2021/01/publication_abstract_461-1.pdf)

**Systems relevance (tree packing for collectives)**
* Blink (MWU-based spanning-tree packing). [arXiv](https://arxiv.org/pdf/1910.04940)
* ForestColl (exact arborescence packing, NSDI '26). [arXiv](https://arxiv.org/pdf/2402.06787)
* Edmonds' branching theorem with multiple roots, as stated in Matsuoka–Szigeti. [arXiv](https://arxiv.org/pdf/1908.10795) For full broadcast (K = n−1) this makes the integral problem exactly solvable, so there is no integrality gap. That boundary case shows the hardness sits in *sparse* multicast.
