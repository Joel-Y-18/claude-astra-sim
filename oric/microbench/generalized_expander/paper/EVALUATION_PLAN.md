# Evaluation Plan

The story in one line: **works at 16/32 → boundary at 64 → aggregation
restores scale → survives faults on symmetric topologies → not
training-only.**

| # | Question | Setup | Result | Status |
|---|----------|-------|--------|--------|
| 1 | Does token-aware routing erase the tax? | 16/32-GPU degree-8 expanders, DeepSeek-V3 file traffic, dispatch+compute+combine, K=8/10/12 | 16: parity at every K; 32: +10.6% / +4.6% / +3.9% | **Done** |
| 2 | Where does fixed degree stop? | 64-node degree-8, file traffic, three seeds, decentralized edge-balance look-ahead, K=8/10/12/16/20 | Uniform one-seed reference: +34.0% / +27.2% / +20.3% / +10.5% / +5.3%; canonical file-distribution matrix is driven by `oric/microbench/paper_evaluation/` | Harness ready; file matrix to run |
| 3 | Does aggregation restore scale? | NVLink-8 server = one degree-64 endpoint; 128–2,048 endpoints (1K–16K GPUs), D²/N ≥ 2 | Byte tax 5–9% at 2,048 endpoints; to do: max-link load + DeepEP-inspired hierarchy-only baseline | Partial |
| 4 | Do symmetric topologies survive faults? | Boardfly-parameter hierarchy (1,152 connected / 1,024 active); symmetric vs random faults; frozen / recomputed / retrained routing | Expect: random faults create the asymmetry retrained weights recover; report tax, max-link, retraining time | To run |
| 5 | Beyond training? | Decode on 16/32 expanders, local batch 64–256 tokens/GPU (realistic with MTP) | Competitive in this range; low-batch decode out of scope | **Done** |
| — | E2E | Requires a setup that also carries DP — EP-only can't claim an iteration result | How/if to do it is the open question | Open |

**Tooling:** analytical/Monte Carlo verifier at every size; ASTRA-sim where
traces fit (validated against it at 16–64 nodes); analytical-only at ≥1K
endpoints.
