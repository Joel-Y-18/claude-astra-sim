# Theory survey: what can be proven about across-call price-based multicast routing

Written 2026-12-27. Scope: the algorithm family of `routing_baselines/design.md` §9.12–§9.15
(prices learned across calls; every token plans alone, one pass per call; state = a few vectors of
size m). Citations are marked **[V]** (I read the statement in the paper or its abstract during
this survey) or **[M]** (from memory or a secondary source; check before citing). Statements
labelled "Proposition/Theorem (derived here)" are my own short derivations from standard tools;
they are not in the literature in this form and must be checked before they go into a paper.

## 0. Bottom line

1. **No published theorem covers the setting as is.** The online stochastic packing results that
   reach (1+ε) with λ* ≥ c·log m/ε² (DJSW, Agrawal–Devanur, Gupta–Molinaro) do cover min-max
   congestion with one-of-many options and a best-response oracle, but they update prices after
   *every* request and bound a *horizon-aggregate* load. With prices frozen inside a call they say
   nothing about a single call: best responses herd, and only the time average is balanced.
2. **The fix is an online-to-batch conversion of the policy, and it is provable** (Theorem 1):
   run MWU across calls on unbiased best-response loads; deploy the mixture over the price
   vectors. Fresh i.i.d. tokens make every price vector independent of the call it is used on, so
   no uniform convergence is needed. This is algorithm B. It is the recommended story.
3. **A single price vector with a type-determined best response provably cannot work** (factor d
   on d parallel routes; 4/3 even with uniform random tie-breaking). The split among tied trees is
   primal information that prices do not carry. It must come from a mixture (B), from a smooth
   response (logit, C), or from per-type state.
4. **"Learn prices on a sample, apply them" (Devanur–Hayes, Agrawal–Wang–Ye, Molinaro–Ravi) is
   vacuous here**: it needs λ* ≳ m·log(·)/ε², and we have λ*/m between 0.5 and 30.
5. **A pool of H = 16 is not defensible a priori.** Worst-case theory needs H = Θ(ω ln m/ε²)
   vectors (upper bound from MWU, lower bound from Klein–Young's support theorem). It is
   defensible *a posteriori*: a fixed pool's quality on fresh calls is measurable and certifiable.
6. **Last-iterate, no-pool schemes (C) are provable only as convergence to a regularised
   equilibrium** with bias ≈ temperature × N ln|trees|, need an exact Gibbs sampler over trees, and
   have worse worst-case rates. Per-arc i.i.d. noise is not that sampler.
7. **The √(2 λ ln m) sampling loss (5–8% here) is the price of obliviousness, not of rounding.**
   An integral routing within 2t arcs of the fractional optimum always exists (Beck–Fiala), but no
   scheme in which a token sees only its index and shared tables can beat order √λ per arc.

## 1. Setting, notation, three elementary facts

- A token has a type θ = (s, D). Source s holds N_s tokens per call, drawn i.i.d. from P_s;
  N = Σ_s N_s; P denotes the whole family. T(θ) is the set of arborescences; t = max arcs per tree.
- A *policy* x maps a type to a distribution over T(θ). Its expected relative load is
  ℓ_a(x) = (1/c_a) Σ_s N_s E_θ[x_θ(a)], with x_θ(a) the probability that the tree uses a.
- **Fluid LP:** λ*_P = min_x max_a ℓ_a(x). **Fluid dual:** D_P(p) = Σ_s N_s E_θ[min_T p(T)] ≤ λ*_P
  for every p on the simplex (same proof as Lemma 1 of the in-call sketch).
- ℓ(p) = expected load vector when every token uses the oracle's tree at prices p. A ρ-good
  oracle gives p·ℓ(p) ≤ ρ·D_P(p) ≤ ρλ*_P. Width ω = W/λ*_P, with W a bound on best-response loads.
- Regime: λ* ≈ 3–5·10³, m = 128…8192, t ≈ 8–16, ln m ≈ 5–9, so λ* ≫ ln m but λ* is *not* ≫ m.

Three facts tie the fluid benchmark to a realised call D (N fresh tokens), unit capacities:

- **F1.** λ*_P ≤ E[λ*(D)]. (Average the batch-optimal routing over the draw; by exchangeability
  the mean load vector is achieved by a policy; Jensen.)
- **F2.** With probability ≥ 1−δ, |λ*(D) − λ*_P| ≤ √(2 λ*_P ln(m/δ)) + ln(m/δ). (Upper side: apply
  the fluid-optimal policy fractionally and use Bernstein per arc. Lower side: D_D(p*) is a sum of
  N independent terms in [0,1] with mean λ*_P.)
- **F3 (Proposition 5 below).** OPT_int(D) ≤ ⌈λ*(D)⌉ + 2t − 1.

So λ*_P, λ*(D) and OPT_int(D) agree within about ±7% in our regime, and the first is the natural
benchmark for a policy that cannot see the call.

## 2. Q1 — online stochastic packing/routing, batches, sample-then-apply, ties

### 2.1 What the cited theorems say

| Paper | Model | Statement (as read) | Price updates |
|---|---|---|---|
| Aspnes–Azar–Fiat–Plotkin–Waarts, JACM'97 **[V abstract]** | adversarial | O(log n)-competitive max congestion for permanent virtual circuits; matching lower bound | per request |
| Devanur–Hayes, EC'09 **[M; bound as quoted in AWY Table 1]** | random order, adwords | 1 − O((π_max m² log n / OPT)^{1/3}); learn duals once on a prefix | once |
| Agrawal–Wang–Ye, Oper. Res.'14 **[V]** | random order, packing LP; Thm 3: k options per request | Thm 1: 1−O(ε) if B ≥ Ω(m log(n/ε)/ε²). Prop. 1 (learn once): B ≥ 6m log(n/ε)/ε³. Thm 3: B ≥ Ω(m log(nk/ε)/ε²). Thm 2: B ≥ log m/ε² is necessary for any algorithm | at t = εn, 2εn, 4εn, … |
| Molinaro–Ravi, ICALP'12 **[V abstract]** | random order, packing | (1−ε) if B ≥ Ω((m²/ε²) log(m/ε)), independent of n; covering argument over dual-price classifiers | geometric |
| Kesselheim–Radke–Tönnis–Vöcking, STOC'14 **[V abstract]** | random order, packing | 1 − O(√(log d / B)), d = column sparsity; solves a scaled primal LP per request and rounds it | per request (LP re-solve) |
| Devanur–Jain–Sivan–Wilkens, EC'11/JACM'19 **[V]** | i.i.d. unknown; adversarial stochastic input | Thm 2.2: W_E(1−O(ε)) w.p. 1−ε if γ = O(ε²/log(n/ε)), γ = max consumption/capacity. Thm 2.3: tight even with the distribution known. Thm 2.5 (offline): mixed packing–covering gap problem in Θ(γ m log(n/δ)/ε²) oracle calls by sampling requests | per request |
| Agrawal–Devanur, SODA'15 **[V]** | random order and i.i.d. | Thm 2.1: concave objective f of the *average* chosen vector plus convex constraint; average regret O(√(C/T)), C = log d for the L∞ norm. Thm 2.2: packing, 1−O(ε) if min(B, T·OPT) ≥ log d/ε² | per request |
| Gupta–Molinaro, ESA'14/MOR'16 **[V]** | random order | **Thm 3.3 (generalised load balancing):** jobs with k options, each option a load vector on m machines; best response to MWU weights gives makespan ≤ λ*(1+c₁γε)+2R w.p. 1−δ if λ* ≥ 3M log(m/δ)/ε² (M = largest entry, R = learner's regret, their γ ≥ 1 a boundedness parameter) | per job |

(DJSW's n is the number of resources and m the number of requests; I keep m = arcs elsewhere.)

### 2.2 Do they cover min-max congestion with a Steiner oracle, exact or approximate?

- **Yes for the model, with sequential updates.** Gupta–Molinaro Thm 3.3 is exactly our problem
  (machines = arcs, options = trees, M = 1): (1+O(ε))λ* w.h.p. once λ* ≥ 3 log(m/δ)/ε², i.e.
  ε ≈ 0.08 at λ* = 4000, m = 512. They credit the i.i.d. case to DJSW §3. Agrawal–Devanur covers it
  with f(v) = −max_a v_a (1-Lipschitz in L∞). DJSW's oracle assumption is literally "given a
  request and a price vector, return the best option", and they name routing (shortest path) as
  the case with exponentially many options (§2.1, §7.1) **[V]**.
- **Tree oracle:** nothing in these proofs uses the structure of the option set; a Steiner
  arborescence oracle is as good as a path oracle.
- **Approximate oracle:** none of the four states it. By inspection, the only place the oracle
  enters is the inequality "price of my choice ≤ price of the benchmark's choice" (AD Lemma 4.1;
  GM primal step). A ρ-approximate oracle turns it into "≤ ρ ×", and, because loads are
  non-negative, the guarantee becomes ρ(1+ε)λ*. This matches the ρ-good device of the in-call
  sketch and Klein–Young's remark that Dantzig–Wolfe analyses tolerate (1+ε)-approximate
  oracles **[V]**. DJSW §3.4 treats approximate *estimates of OPT*, not approximate oracles.

### 2.3 Why none of them gives a per-call guarantee under frozen prices

All four bound the load accumulated over the *whole horizon*: max_a Σ_t L_{t,a}. Our cost is per
call: max_a L_{t,a} for each t. With per-request updates the two coincide (one horizon = one
call). With prices frozen inside a call:

- treat a call as one super-request whose option is the joint routing. The theorems then apply
  with the single-option size M replaced by W = max load one best-response call puts on an arc,
  and need #calls ≥ c·ω log(m/δ)/ε² (ω = W/λ*). The result bounds Σ_t L_{t,a}, i.e. the *average
  over calls*, while individual calls may be far worse (the measured `B_br_max` is 1.2–1.8× the
  mixture; the feasibility study saw 19 ↔ 224 against an optimum of 10);
- so the missing step is to make each call's routing equal in distribution to the time average.
  With fresh i.i.d. tokens this is the mixture over price vectors (§3). I found no paper that
  states this conversion for congestion.

### 2.4 Batched, delayed and learn-then-apply results

- **Delayed feedback.** Constant delay τ: run τ+1 interleaved learners; regret (τ+1)·R(n/(τ+1))
  (Weinberger–Ordentlich 2002, as summarised in Joulani–György–Szepesvári 2013, Table 1 and
  Thm 1 **[V]**). Adversarial delays with total D: gradient descent and FTPL have regret O(√D)
  (Quanrud–Khashabi 2015, Thms 2.1 and 3.1 **[V]**). Consequence: with b requests per frozen batch
  the average regret is √(log m / #batches), not √(log m / #requests). The number of *calls* is
  the horizon.
- **Infrequent price updates in online LP.** AWY's dynamic learning updates at geometric times
  but rests on general position and B ≥ m log n/ε². Xu–Glynn–Ye 2024 **[V abstract]**: K price
  updates give Θ(log K) regret when rewards have continuous support (their Assumption 2(a) is a
  non-degeneracy condition); they note that finite-support theory gives much worse bounds. Both
  are "frozen prices work if ties are negligible".
- **Balanced allocations in batches.** Two-Choice with load information frozen for a batch of b
  balls herds onto the lightest bins; the gap is Θ(b/n) for b ≥ n log n. Mixing with One-Choice
  (the (1+β)-process) brings it to O(√((b/n) log n)), which is optimal: Observation 5.1 and
  Thm 5.2 of Los–Sauerwald SPAA'23 give Ω(√((b/n) log n)) for *any* process that uses one
  allocation distribution per batch **[V]**. Earlier: Berenbrink et al. 2012; Los–Sauerwald
  SPAA'22 **[V abstract]**. Herding with stale load data was first analysed by Mitzenmacher
  (TPDS 2000) and Dahlin (1999) **[V via search]**, and for routing by Fischer–Vöcking (PODC'05):
  best-response rerouting on a periodically updated bulletin board oscillates; smooth
  (proportional-migration) policies converge if the update period is short relative to the slope
  of the latency functions **[V abstract]**. The last needs persistent agents; our tokens are new.

### 2.5 PAC / uniform convergence over price policies: vacuous here

- AWY Lemma 9 **[V]**: n requests with k options induce at most n^m k^{2m} distinct price
  policies. A union bound over them is why AWY/DH need B ≳ m log(nk)/ε² and Molinaro–Ravi m².
- For us B = λ* and log k = ln|T(θ)| ≈ t ln(d t) ≈ 30–40. The requirement m(ln N + 2 ln|T|)/ε²
  is ≈ 10⁴/ε² already at n = 16 (m = 128), against λ* ≈ 4·10³. **No ε < 1 is certified.** The
  improvement from "m log" to "log m" in DJSW/AD/GM/KRTV comes precisely from *not* fitting prices
  to a sample: each decision uses prices fixed before its request was drawn.
- **What N does make a fixed policy generalise?** For any policy chosen before the call (a pool
  and its weights), Bernstein and a union bound over arcs give, w.p. ≥ 1−δ,
  max_a L_a ≤ μ + √(2 μ ln(m/δ)) + (2/3) ln(m/δ), μ = max_a ℓ_a(policy).
  So (1+ε) needs only λ* ≥ 2 ln(m/δ)/ε², i.e. N ≥ 2 m ln(m/δ)/(t̄ ε²) with t̄ the mean tree size.
  At λ* = 4000, δ = 0.05: ε = 6.3%, 6.8%, 7.8% for m = 128, 512, 8192.
- Across calls the split is automatic: prices used in call t depend only on calls < t. This is
  the whole basis of §3 and the cleanest reading of "learn across calls with fresh tokens".

### 2.6 How ties and herding are handled in those proofs

- **Sequential MWU proofs (DJSW, AD, GM):** not at all, because they do not arise. Prices move
  after every request, so identical consecutive requests take different options; the regret bound
  controls the cumulative load. Ties are resolved by time-averaging at the granularity of one
  request. GM even restart the learner at n/2 only to keep enough randomness, not for ties.
- **Dual-price proofs (DH, AWY, MR):** by assumption. AWY Assumption 3 (general position: for any
  p at most m requests are tied) and Lemma 1 (the price rule x(p*) differs from the LP optimum in
  at most m requests); justified by adding an infinitesimal independent perturbation to each
  objective coefficient (AWY, after Assumption 3 and note 4 for the k-option case; MR perturb
  columns) **[V]**.
- **Translation to us.** Our objective coefficients are all equal (every token must be routed) and
  the columns are 0/1 tree indicators shared by all tokens of a type, so the instance is maximally
  degenerate. Making it generic means giving every (token, tree) pair a private random cost and
  learning prices finer than that noise. That is a random-utility (logit/probit) response in
  disguise: algorithm C, with the sample requirement of §2.5.
- **Primal approach (KRTV):** sample the request's option from a fractional primal solution. No
  tie issue, but it needs the primal solution (an LP per request there; per-type state for us).

### 2.7 Can a single price vector suffice? Counter-example

Graph: s → u_j → t for j = 1..d, unit capacities. N tokens of type (s, {t}).

- λ* = N/d. Any rule tree = f(type, p) sends all N tokens down one path: load N = d·λ*, for every
  p. **A deterministic best response to one price vector is a factor d from optimal.**
- Uniform random tie-breaking fixes this symmetric instance (p uniform ties all paths). Add a
  second type: N' tokens from s' whose only route is s' → u_1 → t. Take d = 2, N' = N/2. Then
  λ* = 3N/4 with type 1 split (1/4, 3/4). One price vector with uniform tie-breaking can only
  produce splits (1,0), (0,1) or (1/2,1/2): max load at least N in each case. **Ratio ≥ 4/3.** In
  general a price vector with uniform tie-breaking realises only uniform distributions over
  subsets of trees.
- The optimal split is a primal quantity. Three ways to carry it: a pool of H vectors (splits in
  multiples of 1/H; this instance needs H = 4 to be exact, d parallel routes need H ≥ d); a smooth response
  (price *differences* of the order of the temperature encode the split); per-type state.
- A single vector does suffice when ties are negligible: general position (AWY Lemma 1), or a
  type-diverse population in which each best response already spreads. That is an instance
  property, consistent with H1 winning on some 64-GPU layers and losing at 32 GPUs (§9.12).

## 3. Q2 — the mixture over price vectors (algorithm B) with stochastic gains

### 3.1 Stationary P

**Algorithm.** p_1 uniform. In call t every token is served by the deployed mixture (below). An
estimate ℓ̂_t of the best-response load vector of the newest vector p_t is formed (§3.2);
Ĉ_t = Ĉ_{t−1} + ℓ̂_t; p_{t+1} ∝ exp(ε Ĉ_t / W). Deployed policy after T calls: x̄_T = "draw τ
uniformly from 1..T, use the oracle's tree at p_τ".

**Theorem 1 (derived here).** Assume (i) calls are independent, each with N_s i.i.d. tokens from
P_s; (ii) the oracle is ρ-good with a fixed tie rule; (iii) E[ℓ̂_t | past] = ℓ(p_t) and
0 ≤ ℓ̂_t ≤ W; (iv) 0 < ε ≤ 1. Then with probability ≥ 1−2δ, simultaneously for all T,

    max_a ℓ_a(x̄_T) ≤ (1+ε)² ρ λ*_P + 4 W ln(m/δ) / (ε T).

To first order the bound is (1+ε)ρλ*_P + 2W ln(m/δ)/(εT). On a fresh call served by x̄_T with
pool indices assigned independently of types, with probability ≥ 1−δ' the realised maximum load
is at most μ + √(2 μ ln(m/δ')) + (2/3) ln(m/δ'), μ being the bound above (unit capacities).

*Proof idea.*
1. Potential Φ_t = Σ_a exp(εĈ_{t,a}/W). Pathwise, Φ_t ≤ Φ_{t−1}(1 + (e^ε−1) p_t·ℓ̂_t / W)
   (convexity of e^y on [0, ε]; AHK Cor. 2.6).
2. p_t is fixed before call t's tokens are drawn, so E[p_t·ℓ̂_t | past] = p_t·ℓ(p_t) ≤ ρ D_P(p_t)
   ≤ ρλ*_P (fluid weak duality). This is the step Agrawal–Devanur use in Lemma 4.1 for i.i.d.
   inputs **[V]**.
3. Hence Φ_t (1+κ)^{−t}, κ = (e^ε−1)ρλ*_P/W, is a non-negative supermartingale started at m.
   Ville's inequality: w.p. ≥ 1−δ, Φ_t ≤ (m/δ) e^{κt} for all t. Taking logs, the *realised*
   cumulative best-response loads satisfy Ĉ_{T,a}/T ≤ ((e^ε−1)/ε) ρλ*_P + W ln(m/δ)/(εT).
4. From realised to expected: for X ∈ [0,1], E e^{−εX} ≤ exp(−(1−e^{−ε}) E X). A second
   supermartingale per arc and a union bound give
   Σ_t ℓ_a(p_t) ≤ (1+ε) Ĉ_{T,a} + (1/ε + 1) W ln(m/δ). The left side is T·ℓ_a(x̄_T).
5. Fresh call: given the pool, tokens are independent, so every arc load is a sum of independent
   indicators; Bernstein and a union bound.

*Remarks.*
- No √T martingale term appears: both concentration steps are multiplicative.
- Relation to the literature: this is the in-call fractional theorem (AHK) run on the fluid
  instance with unbiased gains; the same mechanism as DJSW Thm 2.5 (sampled requests) and
  Grigoriadis–Khachiyan 1995 **[M]** (sampled MWU for matrix games), Freund–Schapire 1999 **[M]**.
- Numbers (ω = 2, m = 512, δ = 0.05, first-order form): 20%, 10%, 5% excess need about 3,700,
  14,800 and 59,000 calls. The in-call bound is equally pessimistic (≈5,000 rounds for 10%, against
  10–90 observed), so these are shapes, not predictions. ε = 0.5 as run is outside the range where
  the bound is below 1.3 λ*.
- W: use a fixed bound, or double W (and restart) when a gain exceeds it; clipping gains at W
  only lowers them. The per-round normalisation of the sketch's variant GK breaks unbiasedness.
- Early vectors (uniform prices) stay in the mixture and cost O(k₀W/T); restart epochs or drop a
  prefix once T is large.

### 3.2 Three ways to feed the MWU, and what each costs

| Feedback | One pass per call? | Status |
|---|---|---|
| Shadow pass: all tokens also best-respond to p_t (as in `bc_rounds.py`) | no (2 passes) | Theorem 1 as stated |
| Tagged group: a fraction w of tokens draws p_t, arcs count that group separately, ℓ̂_t = (group loads)/w | yes; needs one extra load vector per call | Theorem 1; the estimate is unbiased, W grows by ≈ 4√(λ/w) (noise), a few tens of percent at w = 1/16 |
| Total loads of the deployed window mixture (as in `ra_across.py`) | yes; nothing extra | Proposition 2 |

**Proposition 2 (derived here; fluid version).** Let the deployed policy be the uniform mixture
over the last H vectors and feed the MWU with its total loads. Then Σ of the fed loads lags the
ideal Σ_t ℓ(p_t) by at most (H−1)W/2 per arc, so the actual prices are within a factor
e^{±ε(H−1)/2} of the ideal ones, the oracle is e^{ε(H−1)/2}ρ-good with respect to the ideal
prices, and

    max_a (1/T) Σ_t ℓ_a(p_t) ≤ ((e^ε−1)/ε) · e^{ε(H−1)/2} · ρ λ*_P + W ln m / (ε T).

So total-load feedback is delayed-feedback MWU (Weinberger–Ordentlich; Joulani et al.;
Quanrud–Khashabi) and is sound only for ε ≲ 2ε'/(H−1), at the price of a factor ≈ H/2 in calls.
`ra_across.py` ran ε = 0.5, H = 16: the factor is e^{3.75} ≈ 42, i.e. no guarantee. The bound is
on the average over all T vectors, not on the window (§3.3).

### 3.3 Drift, windows, and whether H = 16 is defensible

- **Drift measure.** Δ(P,Q) = sup_p ‖ℓ^P(p) − ℓ^Q(p)‖_∞ (change in any best-response load
  profile). It is at most N·TV(P,Q) and usually far smaller.
- **Interval guarantee.** Steps 1–4 on a window I of H calls give, for every arc,
  (1/H) Σ_{t∈I} ℓ_a^{P_t}(p_t) ≤ (1+ε)² ρ max_{t∈I} λ*_{P_t} + c·W ln(1/(δ p_{start,a}))/(εH),
  where p_start is the price vector at the start of the window. Plain MWU lets p_{start,a} become
  exponentially small; Fixed Share (Herbster–Warmuth 1998 **[M]**; Cesa-Bianchi et al. 2012
  **[M]**) keeps p_a ≥ α/m, and Adamskiy–Koolen–Chernov–Vovk (JMLR 2016) show Fixed Share is the
  optimal algorithm for exactly this adaptive (interval) regret **[V abstract]**; also
  Hazan–Seshadhri 2009 **[M]**. With α = 1/H:

      window mixture on call s+1:  (1+ε)² ρ max_I λ*_{P_t} + c·ω λ* ln(mH/δ)/(εH) + max_{t∈I} Δ(P_t, P_{s+1}).

- **Trade-off.** The second term falls as 1/H, the third grows like H × (drift per call).
  Balancing gives excess ≈ √(ω λ* ln(mH) · drift / ε), the shape of §9.14. The same
  variance/variation trade-off is Besbes–Gur–Zeevi (Thm 2 lower bound and Thm 3, restarted
  gradient descent: regret Θ(V_T^{1/3} T^{2/3})) **[V]**. Zhang–Zhao–Luo–Zhou ICML'22 bound
  individual regret, dynamic NE-regret and duality gap of time-varying matrix games by
  path-length/variation measures (Thms 4, 6, 8) **[V]**; both players run prescribed learners
  there, so it is supporting context, not a tool for a best-responding population.
- **H = 16.** With ω = 2, m = 512, δ = 0.05 the interval term is 1.5 λ* at ε = 1 and 3 λ* at
  ε = 0.5: vacuous. A (1+ε') window needs H ≈ ω ln(mH/δ)/(ε ε'), hundreds of vectors.
  Lower bounds agree in the worst case: d parallel routes need H ≥ d, and Klein–Young's support
  theorem (Thm 5.6 / Cor. 3.1; random 0/1 games) needs Ω(ω ln m/ε²) best responses in any
  (1+ε)-optimal mixture **[V]**; Althöfer 1994 and Lipton–Young 1994 give the matching
  O(ln m/ε²) upper bound **[V via search]**. Those instances are single-type; real traffic is
  type-diverse, each best response is already spread, and a short pool only has to undo residual
  herding. That is an empirical fact, not a theorem.
- **Also wrong in the window design:** a hard window over *undiscounted* MWU keeps only late,
  extreme vectors (design.md §9.14 (b)). A uniform reservoir sample of H past vectors is unbiased
  for the full mixture; its deviation per arc is ≈ σ_a √(2 ln(m/δ)/H), σ_a the spread of
  best-response loads over the history. With σ_a = 0.3 λ*, H = 16: ±32% worst case.

### 3.4 What makes a small pool rigorous: a posteriori certification and a restricted master

Algorithm B is Dantzig–Wolfe decomposition at the level of policies: a column is "best-respond
to p_h", summarised by its expected load vector g_h ∈ R^m. For a *fixed* pool:

- per-column loads can be estimated from tagged per-group counts and averaged over J calls;
  relative error ≈ √(2H ln(Hm/δ)/(λ J)) (3% at H = 16, J = 100);
- the best weights solve a tiny restricted master, min_w max_a Σ_h w_h g_{h,a} (H variables). Its
  value is a certified statement about fresh calls by §2.5, since only H·m numbers are fitted;
- an exact oracle gives the lower bound D(p) (per call, pathwise for that call's tokens if a
  shadow pass exists; otherwise the scaled group estimate, in expectation). Upper and lower
  bounds together are an online optimality certificate.

So the honest claim for H = 16 is: "MWU generates columns with the Theorem 1 guarantee for the
full mixture; a restricted master weights and prunes them; the pruned pool is certified on fresh
calls". Pruning to H < m+1 columns has no a priori bound (Carathéodory needs up to m+1).

## 4. Q3 — last-iterate alternatives without a pool

### 4.1 What is actually proven

- **Entropy-regularised matrix games.** Cen–Wei–Chi (NeurIPS'21) Thm 1: the predictive update
  (extragradient) and optimistic MWU converge linearly in the last iterate to the quantal response
  equilibrium, KL ≤ (1−ητ)^t KL₀ for η ≤ 1/(τ+2‖A‖∞) (PU); τ = (ε/4)/(log|A|+log|B|) turns the QRE
  into an ε-Nash equilibrium **[V]**. Both players run the prescribed update on *exact* payoff
  vectors; PU needs two evaluations per step.
- **One gradient per step.** Sokota et al. (ICLR'23), Thm 3.4: magnetic mirror descent converges
  linearly, (1+ηα)^{−t}, for η ≤ α/L², to the solution of the α-regularised variational
  inequality; both players updating simultaneously reach the α-QRE **[V]**.
- **No regularisation.** Daskalakis–Panageas Thm 1.1: optimistic MWU converges in the last iterate
  if the equilibrium is *unique*, with a small problem-dependent step **[V]**. Wei–Lee–Zhang–Luo
  Thm 3: linear rate for OMWU, constant step, again under uniqueness ("critical for our analysis");
  Thm 5/8: projected optimistic gradient descent converges linearly on any polytope without
  uniqueness, with an unspecified game-dependent constant **[V]**. Our game has many optimal
  routings, and Euclidean projection onto distributions over trees is not implementable.
- **Why plain MWU needs averaging.** FTRL dynamics in zero-sum games cycle (Mertikopoulos–
  Papadimitriou–Piliouras, SODA'18) **[V abstract]**; discrete MWU moves away from interior
  equilibria (Bailey–Piliouras, EC'18) **[M]**.
- **Stochastic fictitious play.** Hofbauer–Sandholm (Econometrica 2002): global convergence in
  zero-sum games, potential games, supermodular games and games with an interior ESS, by
  stochastic approximation and a Lyapunov function; any additive random-utility response equals a
  deterministic regularised response **[V abstract]**. Step 1/t, almost-sure convergence, no rate.
- **Population games.** Hofbauer–Sandholm (JET 2009): stable games (zero-sum, concave-potential)
  have globally stable equilibria under several dynamics; perturbed best response is credited to
  their 2007 paper **[V abstract/intro]**.
- **Traffic assignment.** Logit stochastic user equilibrium is the minimiser of a convex program
  with an entropy term (Fisk 1980); the method of successive averages with unbiased stochastic
  loading converges (Sheffi–Powell 1982) **[V via search; originals not read]**.

### 4.2 Does it apply to a population best-responding with private noise?

- **Qualitatively yes, in the right model.** C is not a two-player learning dynamic; it is a
  population congestion game. With prices p = ∇Φ_β(L̄), Φ_β(L) = (W/β) ln Σ_a e^{βL_a/W}, and
  tokens drawing trees from a Gibbs distribution at temperature τ, the fixed point is the unique
  minimiser of Ψ(x) = Φ_β(ℓ(x)) − τ Σ_s N_s E_θ[H(x_θ)]. This is Fisk's program with non-separable
  but integrable arc costs, and averaging the loads is the method of successive averages.
  Each call's realised loads are an unbiased sample of the Gibbs loading, so Sheffi–Powell /
  Hofbauer–Sandholm / Benaïm–Hirsch give almost-sure convergence for step 1/t. A constant step
  (EMA, needed for drift) converges only to a noise ball; I found no usable rate.
- **A cleaner equivalent (Proposition 3, derived here).** Logit response to one price vector plus
  plain MWU on the observed loads is mirror ascent on the *smoothed dual*
  D_τ(p) = Σ_s N_s E_θ[−τ ln Σ_T e^{−p(T)/τ}], which is concave with ∇D_τ(p) = ℓ(x^τ(p)) and
  D(p) − τN ln|T| ≤ D_τ(p) ≤ D(p) (Nesterov 2005 smoothing **[M]**). For step ≤ 1/L (L the
  Lipschitz constant of p ↦ ℓ(x^τ(p)) in ℓ₁→ℓ∞, at most N_a/τ with N_a the number of tokens that
  can reach one arc) the *last iterate* satisfies D_τ(p*) − D_τ(p_T) ≤ L ln m/T, and its deployed
  routing has max_a ℓ_a ≤ λ*_P + τ N ln|T| + L√(8 ln m/T). No pool, one pass, last iterate.
- **But the constants are poor.**
  - Bias: τ N ln|T|. For ελ* it needs τ ≤ ε·(mean tree price)/ln|T|, a relative temperature of
    ε/ln|T| ≈ ε/30: the response is almost hard, and L ∝ 1/τ.
  - Rate: with the crude L the bound above is astronomically slow. The optimal first-order rate
    for this bilinear problem (Nesterov's smoothing; Cen–Wei–Chi's Õ(1/ε) in the same spirit) is
    about 4 (N/λ*) √(ln|T| ln m)/ε iterations, N/λ* ≈ m/t̄ ≈ 70 (n = 64) to 1100 (n = 1024):
    ≈ 4·10⁴ calls for ε = 10% at n = 64, with exact (noise-free) gradients and an extragradient
    step. The mixture's bound (≈ 50/ε² in-call form, ≈ 150/ε² in Theorem 1's form) is better for
    every ε above roughly 1–4% at n = 64, and it tolerates sampling noise. These are my estimates
    from the standard bounds, not literature statements.
- **Control view of the same fact.** Smooth best response is a feedback loop with gain
  ≈ (price sensitivity β/W) × (load sensitivity ≈ mass at stake / noise scale) × (step). A small
  bias needs large β and small noise, which forces a tiny step. Averaging over a pool is open-loop
  and needs no smoothness. This is the reason B is easier than C, not an accident of tuning.

### 4.3 Sampling a tree from the Gibbs distribution

- **Exact, by dynamic programming (proposal).** Run Dreyfus–Wagner in the (log-sum-exp, +)
  semiring and sample backwards. It samples a Gibbs distribution over DW *derivations*; make the
  subset split canonical (the part containing the lowest terminal first) so that each tree has one
  derivation, and restrict relay walks to "efficient" arcs to exclude cycles. Cost is that of the
  exact oracle. The path analogue is classical: Dial 1971 and Akamatsu 1996 for logit loading
  **[M]**; Takimoto–Warmuth 2003 (path kernels, weight pushing) for Hedge over paths
  **[V via search]**. I know of no reference for Steiner trees.
- **Perturb-and-MAP.** Independent Gumbel noise on every *configuration* (tree) and one MAP call
  give an exact Gibbs sample (Papandreou–Yuille 2011 **[M]**). With low-dimensional noise (one
  variable per arc) one obtains only bounds on the partition function and a different
  distribution (Hazan–Jaakkola 2012 **[V abstract]**). Per-arc noise is a probit-like model: a
  tree's noise variance grows with its number of arcs and the many larger trees each get a chance
  to be the lucky minimum.
- **FTPL.** Per-coordinate noise on *cumulative* costs is a valid no-regret learner for a
  combinatorial decision set (Kalai–Vempala 2005, edge perturbations for paths **[V via
  search]**); FTPL equals FTRL with the regulariser induced by the noise (Abernethy–Lee–Sinha–
  Tewari 2014 **[V abstract]**; Hofbauer–Sandholm's discrete-choice lemma). That regularises the
  player whose cumulative vector is perturbed. Used on the token side it means "best-respond to
  the *sum of past price vectors* plus noise", and it guarantees the time average, not the
  current call.

### 4.4 The observed failure, explained; perturbations ranked

- **Per-arc log-normal noise (copies +22–80%).** (i) It is not (1+δ)-good: the sketch's own
  Lemma (noise) gives only e^{2σg}, about e^{3.5} at σ = 0.5. (ii) Min-max prices concentrate on
  bottleneck arcs; a detour over low-price arcs is nearly free, and both per-arc noise and
  entropy favour the far more numerous larger trees. (iii) The extra copies raise the mean load,
  which the max cannot go below.
- **Random congestion sensitivity (βu).** A common rescaling of the price vector leaves every
  argmin unchanged, so the response is still a discontinuous function of the loads. Nothing was
  smoothed. Any provable smoothing must change *rankings* differently across tokens.
- **Principled options, best first:**
  1. *Sample from the MWU's own trajectory* (B). Each sampled response is ρ-good at its own
     prices, so the mixture inherits Theorem 1 and total copies are those of best responses.
  2. *Relative-tolerance randomisation.* Generate candidates by any cheap means and choose
     (uniformly, or logit in p(T)/p_min) only among trees within (1+δ) of the cheapest at the
     current prices. The oracle is (1+δ)ρ-good by construction, so noise can cost at most (1+δ)
     in every MWU-type bound. It does not by itself make the response smooth.
  3. *Exact Gibbs* (§4.3) with temperature set per token relative to its own cheapest tree.
     Smooth and principled; bias and rate as in §4.2.
  4. *Per-(token, tree) infinitesimal noise* (AWY's general-position device): equivalent to 3 in
     the limit, with the sample requirement of §2.5.
  5. *Per-arc i.i.d. noise*: no guarantee beyond the loose Lemma; inflates copies. Drop.

## 5. Q4 — fully parallel sampling noise

### 5.1 The baseline and its lower bounds

- Independent choices: arc load = mean ± √(2 L ln m): 6–8% at L ≈ 4000 (§2.5).
- This is a barrier for more than parallel algorithms. AWY Thm 2: B ≥ log m/ε² is necessary for
  any online algorithm in random order **[V]**. DJSW Thm 2.3: the same trade-off is tight even
  with full knowledge of the distribution **[V]**. Los–Sauerwald Obs. 5.1 / Thm 5.2: any
  allocation rule frozen for a batch of b balls has gap Ω(√((b/n) log n)) **[V]**.
- Parallel balls-into-bins with communication: r non-adaptive symmetric rounds leave load
  Ω((log n/log log n)^{1/r}) (Adler et al. 1995); adaptive algorithms reach load 2 in
  log* n + O(1) rounds (Lenzen–Wattenhofer) **[V via search]**. Constant gaps need rounds of
  load feedback *within* the call, which is exactly what is excluded.

### 5.2 What index-only schemes can and cannot do

**Proposition 4 (derived here).** Let token i choose its tree as any function of its own type,
its index and shared tables (hence independently across tokens given the tables), with marginal
policy x. Then for every arc Var(L_a) ≥ Σ_s N_s Var_θ(x_θ(a)) + (rounding part ≥ 0), and

| Scheme | Var(L_a), small-probability regime |
|---|---|
| private random pool index | Σ_s N_s E_θ[x_θ(a)] = L_a |
| index hashed round-robin within source (current B) | L_a minus the between-vector part; still ≈ L_a |
| rank-stratified: the j-th token *of its class* at its source takes pool index by systematic sampling (classes with many tokens) | Σ_s N_s E_θ[x_θ(a)²] = κ_a L_a, κ_a = E[x²]/E[x] ≤ 1 |
| any type-only policy with the same x | ≥ κ_a L_a (law of total variance: type counts are multinomial) |

- So deterministic hashing of indices leaves "only the traffic's randomness", and that randomness
  is of full order √L. **No index-only scheme is within O(1) of the fractional loads.**
- The achievable gain is the factor √κ_a. κ_a = 1 if every type uses arc a under all pool vectors
  or none; κ_a ≈ 1/j if the types that use a do so under a fraction 1/j of the vectors.
- Stratification needs each token's rank among same-class tokens at its source: one parallel
  sort or prefix sum over *inputs* (no token sees another's decision). With all-distinct types use
  a coarser key (e.g. sort by the destination with the highest in-arc price, then assign pool
  indices round-robin in sorted order: systematic sampling with implicit stratification).
- The residual κ_a L_a is demand noise: only a routing that reacts to the realised call removes
  it (per-source counters do so for the source's own tokens, sequentially).

### 5.3 Dependent rounding and discrepancy

- **Proposition 5 (Beck–Fiala rounding; standard argument).** For any fractional routing with
  maximum load λ and trees of at most t arcs there is an integral routing with maximum load
  ≤ ⌈λ⌉ + 2t − 1. *Proof idea:* iterated relaxation. Keep the token equalities and the arc
  constraints that still contain more than 2t fractional variables; they number fewer than the
  fractional variables (tokens ≤ |F|/2 since a split token has ≥ 2; such arcs ≤ t|F|/(2t+1)), so
  one can move in the null space until a variable becomes integral; a dropped arc gains < 2t.
  Sources: Beck–Fiala 1981 **[V via search for the 2t−1 theorem]**; Karp et al. 1987 state a
  rounding theorem with error below the column sum **[M; statement not retrieved]**.
  Consequence: OPT_int − λ* ≤ 2t ≈ 0.5% of λ*. The "super-constant integrality gap" of the
  feasibility report is a sparse-regime statement; here the √ loss is purely obliviousness.
- **Dependent rounding.** Gandhi–Khuller–Parthasarathy–Srinivasan (JACM 2006): bipartite
  dependent rounding with exact marginals, degree preservation and negative correlation
  **[V via search for marginals and negative correlation; degree preservation M]**.
  Chekuri–Vondrák–Zenklusen (FOCS'10): swap rounding on matroid polytopes with Chernoff bounds for
  linear functions **[V abstract]**. Both keep one family of sums exact (here: per-source
  first-hop counts, or per-class pool counts) and give tails *no worse* than independent
  rounding for everything else. Neither is per-token parallel as stated; the per-class
  round-robin above is the parallel special case (partition matroid).
- Per-source counters are a sequential discrepancy rounding of the source's own contribution
  (error O(1) per counter). Summed over the S sources that share an arc the error is O(S) worst
  case, about √S typically, instead of √L.

### 5.4 Recommendation for Q4

Accept the √(2 κ L ln m) term, state it in the theorem, and reduce κ by rank-stratified pool
assignment (one parallel scan). Do not claim O(1) discrepancy. If the 5–8% matters, the only
provable remedies are adaptive: per-source apportionment of the source's own tokens, or one
in-call feedback round.

## 6. Q5 — theory stories, lower bounds, design changes

### 6.1 Story A (recommended): stochastic Dantzig–Wolfe with a certified pool

**Algorithm (B with the changes the proofs need).**
1. State: pool of H price vectors with weights w; per-column load estimates (H vectors);
   cumulative best-response loads Ĉ; W.
2. Call t: token i takes pool index h_i (rank-stratified or hashed, independent of its type, the
   newest vector getting weight ≥ w_min), builds the ρ-oracle tree at p_{h_i}, tags its packets.
3. After the call: per-index arc loads are known. ℓ̂_t = (loads of the newest group)/w_new,
   clipped at W; Ĉ += ℓ̂_t; p_{t+1} ∝ exp(εĈ/W), mixed with α/m uniform (Fixed Share).
4. Update the column estimates; insert p_{t+1} by reservoir sampling over the history (or evict
   the column of smallest master weight); re-solve the H-variable master for w.
5. Report the certificate: realised max load against D̂(p_t) = p_t·ℓ̂_t/ρ.

**Main theorem (for the full-history uniform mixture; §3.1).** Under i.i.d. tokens per source,
independent calls, a ρ-good oracle and unbiased gains bounded by W, with probability ≥ 1−2δ−δ'
the realised maximum load of call T+1 is at most μ + √(2 μ ln(m/δ')) + (2/3) ln(m/δ'), with
μ = (1+ε)² ρ λ*_P + 4W ln(m/δ)/(εT). Under drift, the window form of §3.3 adds
max_{t∈window} Δ(P_t, P_{T+1}). Corollary: for any pool and weights fixed before a call, the same
concentration holds with μ the master value plus estimation error (§3.4).

**Gaps between theorem and practice.**
- The theorem is for the full mixture (or H = Θ(ω ln m/εε')); H = 16 is covered only by the
  a posteriori corollary.
- Calls needed are in the thousands to tens of thousands for ε ≈ 10–20% by the bound; practice
  converges in tens. ε = 0.5 is outside the useful range of the bound.
- i.i.d. within a source is false for consecutive tokens of one sequence; the proof needs only
  independence across calls for steps 1–4, and independence of pool index from type for step 5.
- The fast KMB oracle is 4-good only; the exact oracle is not yet runtime-feasible. The dual
  certificate needs the exact oracle.
- Per-group load counts must be observable (one extra vector for the theorem, H for the master).
- W is learned in the code; the theorem needs a fixed or doubling W.
- Epoch warm starts, 0.9/0.1 prior mixing and offline uniform-traffic pools are outside the
  theorem (they change ln m into a KL term at best).

**Variant A′ (decoupled trainer).** One call already holds enough samples: DJSW Thm 2.5 needs
only Θ(γ·N·log(m/δ)/ε²) = Θ((N/λ*) log(m/δ)/ε²) sampled requests (γ = 1/λ* for us), of order
10⁴–10⁵ at ε = 0.1 with the constant unspecified, against N = 3·10⁵ per call at n = 64. A
background mini-batch MWU over a reservoir of recent token types (R rounds on disjoint slices,
R ≲ λ/ln m ≈ 500) produces a pool with the Theorem 1 guarantee after *one* call's worth of data
instead of T calls. It needs the reservoir (state) and background time; it removes the dependence
of convergence on the number of calls and helps most under drift.

### 6.2 Story B (secondary): regularised single-vector routing

**Algorithm.** One price vector, updated by small-step MWU on the observed loads (optionally
optimistic). Every token samples its tree from the Gibbs distribution over its candidate trees at
a temperature proportional to its own cheapest tree price, by the soft Dreyfus–Wagner DP.

**Theorem shape (Proposition 3; Cen–Wei–Chi / Sokota et al. for the two-sided versions).** In the
fluid limit the prices converge in the last iterate to the maximiser of the smoothed dual and the
deployed routing to the logit equilibrium, whose maximum load is at most λ*_P + τ N ln|T|.

**Gaps.** Bias forces relative temperature ≈ ε/ln|T|; rates in the bound are far worse than
Story A's; sampling noise gives only a noise ball for a constant step; the Gibbs sampler does not
exist yet and costs as much as the exact oracle; per-arc noise is not a substitute. It is the
right theory for "a principled MoX", but a weaker result than Story A.

### 6.3 Lower bounds and impossibility results to state

- **Single price vector:** factor d for type-determined responses; 4/3 with uniform tie-breaking
  (§2.7). Elementary, and it motivates the mixture.
- **Pool size and number of price vectors:** Klein–Young Thm 6.3 **[V]**: on random 0/1
  instances of width ρ any Dantzig–Wolfe-type method needs Ω(ρ ln m/ε²) oracle iterations, via a
  support-size bound on (1+ε)-optimal mixtures. Across calls with fresh i.i.d. tokens the fluid
  problem is the same LP and each call supplies at most H (noisy) best-response columns, so
  T·H = Ω(ω ln m/ε²) in that worst case. Across calls this is harmless (calls are plentiful) but
  it rules out a universal small H. Whether the random instances embed into multicast routing on
  our graphs is open; I would not claim it. Grigoriadis–Khachiyan's Ω(m) coordination bound for
  factor 2 is quoted from the in-call sketch **[not re-verified]** and carries over the same way.
- **Per-call noise:** Ω(√(λ ln m)) for any policy frozen within the call (§5.1); a variance
  floor κ_a L_a for type-only policies (Proposition 4).
- **Drift:** variation-budget lower bounds (Besbes–Gur–Zeevi Thm 2) give the shape; no bound
  specific to congestion is known to me.
- **Integral hardness** (Andrews et al., from the feasibility report) is irrelevant in the dense
  regime by Proposition 5.

### 6.4 Design changes the theory asks for (in order of importance)

1. Feed the MWU with unbiased *best-response* loads of the newest vector: tagged group (one extra
   load vector, no second pass). If only total loads are available, use ε ≤ 2ε'/(H−1).
2. Deploy a mixture over the *whole* trajectory (reservoir or master-weighted), never a late
   window of undiscounted prices. Under drift: Fixed Share floor plus recency-weighted reservoir.
3. Assign pool indices independently of token type and evenly within each source; prefer
   rank-stratified assignment (variance factor κ).
4. Keep every randomisation (1+δ)-good at the token's own prices; drop per-arc noise.
5. Fixed or doubling W, ε ≤ 0.1–0.2 if the theorem is to describe the run.
6. Report the certificate (realised max ÷ dual bound) every call; let a restricted master choose
   pool weights.
7. Sample-split whenever prices are fitted to stored tokens (variant A′): each MWU round on a
   fresh slice.

### 6.5 Ranking of the ideas in the brief

1. Mixture over MWU price vectors with best-response feedback (B): provable, matches experiments.
2. Decoupled sample-split trainer (A′): same theorem, faster adaptation, more engineering.
3. Restricted master / certificate: makes small H honest; cheap.
4. Rank-stratified assignment: small provable gain (√κ) on the noise term.
5. Logit / smooth fictitious play (C): provable only with bias and weak rates; needs a sampler.
6. Sample-then-apply dual prices with uniform convergence: vacuous in this regime.
7. One price vector with hard best response (H1), per-arc noise, random sensitivity: no guarantee;
   counter-examples.

## 7. References

Verified during this survey ([V]: statement or abstract read; "via search": secondary pages).

- Agrawal, Devanur. Fast algorithms for online stochastic convex programming. SODA 2015. https://arxiv.org/abs/1410.7596 [V]
- Agrawal, Wang, Ye. A dynamic near-optimal algorithm for online linear programming. Oper. Res. 62(4), 2014. https://arxiv.org/abs/0911.2974 [V]
- Adamskiy, Koolen, Chernov, Vovk. A closer look at adaptive regret. JMLR 17, 2016. https://jmlr.org/papers/v17/13-533.html [V abstract]
- Abernethy, Lee, Sinha, Tewari. Online linear optimization via smoothing. COLT 2014. https://arxiv.org/abs/1405.6076 [V abstract]
- Aspnes, Azar, Fiat, Plotkin, Waarts. On-line routing of virtual circuits with applications to load balancing and machine scheduling. JACM 44(3), 1997. https://cs.yale.edu/homes/aspnes/papers/stoc93-abstract.html [V abstract]
- Beck, Fiala. "Integer-making" theorems. Discrete Appl. Math. 3(1), 1981. doi:10.1016/0166-218X(81)90022-6 [V via search]
- Besbes, Gur, Zeevi. Non-stationary stochastic optimization. Oper. Res. 63(5), 2015. https://arxiv.org/abs/1307.5449 [V]
- Cen, Wei, Chi. Fast policy extragradient methods for competitive games with entropy regularization. NeurIPS 2021. https://arxiv.org/abs/2105.15186 [V]
- Chekuri, Vondrák, Zenklusen. Dependent randomized rounding via exchange properties of combinatorial structures. FOCS 2010. https://arxiv.org/abs/0909.4348 [V abstract]
- Daskalakis, Panageas. Last-iterate convergence: zero-sum games and constrained min-max optimization. ITCS 2019. https://arxiv.org/abs/1807.04252 [V]
- Devanur, Jain, Sivan, Wilkens. Near optimal online algorithms and fast approximation algorithms for resource allocation problems. EC 2011; JACM 66(1), 2019. https://arxiv.org/abs/1903.03944 [V]
- Fischer, Vöcking. Adaptive routing with stale information. PODC 2005. https://dblp.org/rec/conf/podc/FischerV05 [V abstract]
- Gandhi, Khuller, Parthasarathy, Srinivasan. Dependent rounding and its applications to approximation algorithms. JACM 53(3), 2006. https://dblp.org/rec/journals/jacm/GandhiKPS06.html [V via search]
- Gupta, Molinaro. How the experts algorithm can help solve LPs online. ESA 2014; Math. Oper. Res. 2016. https://arxiv.org/abs/1407.5298 [V]
- Hazan, Jaakkola. On the partition function and random maximum a-posteriori perturbations. ICML 2012. https://arxiv.org/abs/1206.6410 [V abstract]
- Hofbauer, Sandholm. On the global convergence of stochastic fictitious play. Econometrica 70(6), 2002. https://users.ssc.wisc.edu/~whs/research/sfp.pdf [V abstract]
- Hofbauer, Sandholm. Stable games and their dynamics. J. Econ. Theory 144(4), 2009. https://users.ssc.wisc.edu/~whs/research/sg.pdf [V abstract]
- Joulani, György, Szepesvári. Online learning under delayed feedback. ICML 2013. https://arxiv.org/abs/1306.0686 [V]
- Kalai, Vempala. Efficient algorithms for online decision problems. JCSS 71, 2005. https://www.microsoft.com/en-us/research/wp-content/uploads/2016/11/2005-Efficient_Algorithms_for_Online_Decision_Problems.pdf [V via search]
- Kesselheim, Radke, Tönnis, Vöcking. Primal beats dual on online packing LPs in the random-order model. STOC 2014. https://arxiv.org/abs/1311.2578 [V abstract]
- Klein, Young. On the number of iterations for Dantzig–Wolfe optimization and packing-covering approximation algorithms. SIAM J. Comput. 44(4), 2015. https://arxiv.org/abs/cs/0205046 [V]
- Lenzen, Wattenhofer. Tight bounds for parallel randomized load balancing. STOC 2011; Distrib. Comput. 2016. https://arxiv.org/abs/1102.5425 [V via search; also for Adler, Chakrabarti, Mitzenmacher, Rasmussen, STOC 1995]
- Los, Sauerwald. Balanced allocations in batches: simplified and generalized. SPAA 2022. https://arxiv.org/abs/2203.13902 [V abstract; also for Berenbrink, Czumaj, Englert, Friedetzky, Nagel 2012]
- Los, Sauerwald. Balanced allocations in batches: the tower of two choices. SPAA 2023. https://arxiv.org/abs/2302.04399 [V]
- Mertikopoulos, Papadimitriou, Piliouras. Cycles in adversarial regularized learning. SODA 2018. https://arxiv.org/abs/1709.02738 [V abstract]
- Mitzenmacher. How useful is old information? IEEE TPDS 11(1), 2000. https://www.eecs.harvard.edu/~michaelm/abstracts/tpds2000.html [V via search]; Dahlin. Interpreting stale load information. 1999. https://www.cs.utexas.edu/ftp/techreports/tr98-20.pdf [V via search]
- Molinaro, Ravi. Geometry of online packing linear programs. ICALP 2012; Math. Oper. Res. 2014. https://arxiv.org/abs/1204.5810 [V abstract]
- Quanrud, Khashabi. Online learning with adversarial delays. NeurIPS 2015. https://proceedings.neurips.cc/paper/2015/hash/72da7fd6d1302c0a159f6436d01e9eb0-Abstract.html [V]
- Sokota, D'Orazio, Kolter, Loizou, Lanctot, Mitliagkas, Brown, Kroer. A unified approach to reinforcement learning, quantal response equilibria, and two-player zero-sum games. ICLR 2023. https://arxiv.org/abs/2206.05825 [V; author list M]
- Takimoto, Warmuth. Path kernels and multiplicative updates. JMLR 4, 2003, 773–818. [V via search]
- Wei, Lee, Zhang, Luo. Linear last-iterate convergence in constrained saddle-point optimization. ICLR 2021. https://arxiv.org/abs/2006.09517 [V]
- Xu, Glynn, Ye. Online linear programming with batching. 2024. https://arxiv.org/abs/2408.00310 [V abstract]
- Zhang, Zhao, Luo, Zhou. No-regret learning in time-varying zero-sum games. ICML 2022. https://arxiv.org/abs/2201.12736 [V]
- Althöfer. On sparse approximations to randomized strategies and convex combinations. Linear Algebra Appl. 199, 1994; Lipton, Young. Simple strategies for large zero-sum games. STOC 1994. https://arxiv.org/abs/cs/0205035 [V via search]
- Sheffi, Powell. An algorithm for the equilibrium assignment problem with random link times. Networks 12(2), 1982; Fisk. Some developments in equilibrium traffic assignment. Transp. Res. B 14, 1980; Sheffi, Urban Transportation Networks, 1985, ch. 12. https://sheffi.mit.edu/sites/sheffi.mit.edu/files/sheffi_urban_trans_networks_0.pdf [V via search]

From memory or secondary sources ([M]); check before citing.

- Devanur, Hayes. The adwords problem: online keyword matching with budgeted bidders under random permutations. EC 2009. https://dblp.org/rec/conf/sigecom/DevenurH09.html (bound taken from AWY's Table 1)
- Arora, Hazan, Kale. The multiplicative weights update method. Theory of Computing 8, 2012. https://www.cs.princeton.edu/~arora/pubs/MWsurvey.pdf
- Freund, Schapire. Adaptive game playing using multiplicative weights. Games Econ. Behav. 29, 1999; Grigoriadis, Khachiyan. A sublinear-time randomized approximation algorithm for matrix games. Oper. Res. Lett. 18, 1995. (bibliographic data confirmed via search)
- Herbster, Warmuth. Tracking the best expert. Machine Learning 32, 1998; Cesa-Bianchi, Gaillard, Lugosi, Stoltz. Mirror descent meets fixed share (and feels no regret). NIPS 2012. https://arxiv.org/abs/1202.3323; Hazan, Seshadhri. Efficient learning algorithms for changing environments. ICML 2009.
- Bailey, Piliouras. Multiplicative weights update in zero-sum games. EC 2018.
- Nesterov. Smooth minimization of non-smooth functions. Math. Program. 103, 2005.
- Papandreou, Yuille. Perturb-and-MAP random fields. ICCV 2011.
- Dial. A probabilistic multipath traffic assignment model which obviates path enumeration. Transp. Res. 5, 1971; Akamatsu. Cyclic flows, Markov process and stochastic traffic assignment. Transp. Res. B 30, 1996.
- Karp, Leighton, Rivest, Thompson, Vazirani, Vazirani. Global wire routing in two-dimensional arrays. Algorithmica 2, 1987. doi:10.1007/BF01840353 (rounding theorem statement not retrieved)
- Li, Ye. Online linear programming: dual convergence, new algorithms, and regret bounds. Oper. Res. 70(5), 2022. https://arxiv.org/abs/1909.05499; Balseiro, Lu, Mirrokni. The best of many worlds: dual mirror descent for online allocation problems. https://arxiv.org/abs/2011.10124 (related; not used for a claim)
- Baltz–Srivastav 2004, Jansen–Zhang 2008, Grigoriadis–Khachiyan 1996, Raghavan 1988: as cited in `round_allreduce/docs/theory/ra_steiner_proof_sketch.tex`; not re-verified here.
