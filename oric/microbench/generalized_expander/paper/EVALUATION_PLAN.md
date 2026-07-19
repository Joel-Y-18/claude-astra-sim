# Evaluation Plan

The story in one line: **works at 16/32 → boundary at 64 and added degree
recovers it → beats MixNet's port splits → wins on Boardfly, asymmetric by
construction → nice-to-haves: aggregated scale, inference.**

| # | Question | Setup | Result | Status |
|---|----------|-------|--------|--------|
| 1 | Does token-aware routing erase the tax? | 16/32-GPU degree-8 expanders, DeepSeek-V3 file traffic, full MoE, K=8/10/12 | 16: +0.6% / +0.2% / +0.5%; 32: +3.0% / +1.0% / +0.6% versus Switch | **Done** |
| 2 | Where does fixed degree stop, and does degree fix it? | 64-node BATON, recorded traffic, full MoE at K=8/10/12; degrees 8 and 16 | Degree 8: +15.1% / +10.7% / +7.3%. Degree 16: +3.9% / +1.5% / +1.7%, using measured dispatch + exact reverse combine + matched compute. Supporting dispatch-only K=16 is +4.7% / +1.6%. | **Done** |
| 3 | How do we compare to MixNet? | MixNet fully direct-connect (traffic-specialized degree-8 graph, shortest paths) and MixNet hybrid ports (6×12.5 GB/s graph + 1×25 GB/s switch), 16/32 nodes, same trace convention | 16n K=8: MixNet direct 9.2 ms at 1.46× BW tax; hybrid 12.4 ms (gated by its switch share); ours 5.2 ms ≈ switch 5.1 ms | **Done** |
| 4 | Does it win on real asymmetric hierarchies? | TPU 8i Boardfly-parameter graph: 1,024 TPUs as 256 boards (32 groups × 8), doubled+randomized cables, 1,024 experts, K=8/10/12, dispatch, analytical model | Asymmetric **by construction** — no fault injection needed: trees cut bytes 33–39% (tax 2.58× → 1.59–1.73×); + balancing cuts the bottleneck cable 41–47% total at zero byte cost; bottleneck always inter-group. Faults = discussion-level applicability | **Done** |
| 5 | Does aggregation restore scale? | NVLink-8 server = one degree-64 endpoint; 128–2,048 endpoints (1K–16K GPUs), D²/N ≥ 2 | Byte tax 5–9% at 2,048 endpoints; missing: max-link load + DeepEP-inspired hierarchy-only baseline | Nice to have |
| 6 | Beyond training? | Decode on 16/32/64 degree-8 expanders, local batch 64–256 tokens/GPU, training weights reused unchanged | At 256 tokens/GPU BATON is within 2.1–3.6% (16), 3.1–6.4% (32), and 13.6–24.2% (64) of Switch across K=8/10/12. | **Done** |

**Tooling:** analytical/Monte Carlo verifier at every size; ASTRA-sim where
traces fit (validated against it at 16–64 nodes); analytical-only at ≥1K
endpoints.
