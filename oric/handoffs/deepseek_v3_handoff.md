# Handoff — Add DeepSeek-V3 to the MoE piggyback benchmark

You're picking up an ASTRA-sim + MLSynth setup that simulates MoE training on a
64-GPU expander-topology target. The previous agent instrumented and validated
two variants of a bandwidth-tax-reduction optimization called **piggyback**.
Your job is to port the whole flow to **DeepSeek-V3** (DSv3) and reproduce the
three-topology comparison (switch vs expander+piggyback vs expander without
piggyback) across 1x/2x/4x link bandwidth.

Everything below is what you need before touching code.

---

## 1. TL;DR — what to deliver

0. **Before writing any YAML, ask the user which parallelism shape to use.**
   See §5 for candidate shapes. Don't silently adopt Qwen2-parity; the user
   wants to pick this explicitly.
1. Three DSv3 YAML configs under `extern/MLSynth/configs/`:
   - `deepseek_v3_..._file_dist.yaml`                              → switch baseline (plain `direct`)
   - `deepseek_v3_..._expander_piggyback.yaml`                     → dispatch-only piggyback
   - `deepseek_v3_..._expander_piggyback_fwdreduce.yaml`           → dispatch + FWD-combine in-network reduce
2. Generate + preprocess all three traces.
3. Run the 1x/2x/4x bandwidth sweep for **switch**, **bp**, **bp+fr**, and
   (optionally) **no-piggyback**, using the Phase-3 recipes in
   `.cursor/skills/run-workload/SKILL.md`.
4. Append a `DeepSeek-V3` section to `run-workload/SKILL.md` using the
   Qwen2-57B section as the template, including the wall-time table.
5. Commit + push the MLSynth-submodule changes (configs) on a new branch and
   the outer-repo changes (skill update) on the `mlsynth` branch.

**Model approximation** — DSv3's 3 dense layers are dropped. All 58 MoE
layers are modeled via `TransformerMoe` (`num_layers = 58`). This is the
worst case for our piggyback measurement (every layer contributes MoE comm,
so piggyback gain is as large as possible relative to total step time). See
§6 for details.

**Piggyback applicability** — DSv3 has **`num_experts_per_tok = 8`** (top-K = 8,
verified from HuggingFace
`src/transformers/models/deepseek_v3/configuration_deepseek_v3.py`). Top-K > 1,
so both piggyback variants are meaningful. Had it been top-K = 1 every token
would go direct and piggyback would be a no-op; the user asked us to check
explicitly for that reason.

---

## 2. The relevant repo pieces

### Outer repo: `/Users/oric/assignments/astra-sim-pytorch`

- `.cursor/skills/run-workload/SKILL.md` — **read this first**. It is the
  source of truth for the full generate → preprocess → simulate pipeline, the
  bandwidth-sweep recipe, and every non-obvious flag (bidirectional DP ring,
  ring-halved fc bandwidth, `ep_direct_route`, routes-file choice, etc.).
- `oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh` — the preprocess
  script that materializes `stage4.1_numeric_pg/`, `stage8a_reconfig_after/`,
  `stage9_single_switch/` from an MLSynth output directory.
- `oric/trace_slicing/run_full_sims_bw_sweep.sh` — bandwidth sweep runner for
  `{switch, bp, nonpb}` × `{1x, 2x, 4x}`. **Does not yet include the
  `bp+fr` mode** — run that one manually per the SKILL.md Phase-3b' recipe.
- `oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json`
  — the min-hops routes file the expander configs reference. 1-hop for
  direct neighbors, 2-hop for non-neighbors. You should reuse this file
  verbatim; the expander topology is independent of the workload.
- `oric/trace_generation/extrapolate_expert_distribution.py` — use this to
  build a 256-expert traffic-matrix JSON from the existing
  `distribution_files/traffic_matrix_64experts_per_iteration.json` (see §5).
- `examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml` — 1x ring-halved
  bandwidth expander config (50 GB/s/dim). Use this, not the `_fc.yml`
  without the `_100gbps` suffix, which is silently a 2x run.
- `examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json`
  — 3D system config encoding `[TP=1, PP=4, EP=16]`. Already has the
  bidirectional-ring-enabling settings baked in
  (`active-chunks-per-dimension: 2`, `collective-optimization: baseline`).

### MLSynth submodule: `extern/MLSynth`

- `Layer/TransformerMoeLayer.py` — MoE layer trace generator. Holds the
  piggyback implementations. Relevant entry points:
  - `_generate_ep_p2p` — default direct (no piggyback) path.
  - `_generate_ep_p2p_direct_piggyback` — dispatch-direction piggyback
    (decomposes A→C into A→D direct + D→C forward). BWD grad_combine mirrors
    this; FWD combine / BWD grad_dispatch still emit plain multi-hop sends
    that the simulator resolves via the routes file.
  - `_generate_ep_p2p_combine_reduce` — FWD-combine in-network reduction
    (fuses leaf C's output into mid D's D→A send via a `data_deps` edge; no
    explicit reduce compute node). Only activates when both `ep_routing:
    direct_piggyback` **and** `ep_fwd_combine_reduce: true` are set.
- `Model/TransformerMoe.py` — wraps `TransformerMoeLayer`; forwards the
  `ep_fwd_combine_reduce` flag.
- `Model/InterleavedMoeModel.py` — dense+MoE interleaved model (used by
  Llama4 Maverick). **Important caveat for DSv3**: this model currently
  forces a strictly alternating pattern (`dense, moe, dense, moe, …`). DSv3
  wants the first 3 layers dense then 58 MoE (`first_k_dense_replace = 3`).
  See §6 for how to handle this.
- `synthesise_workload.py` — the driver that parses the YAML and invokes
  the model. Already reads `ep_fwd_combine_reduce` from `moe:`.
- `configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml`
  — **your reference config**. Copy this to DSv3 and edit hyperparameters.
- `configs/llama4_maverick_*.yaml` — reference for interleaved dense+MoE
  YAML shape (use this if you end up using `InterleavedMoeModel`).
- `distribution_files/traffic_matrix_{16,32,64,128}experts_per_iteration.json`
  — expert traffic distributions. There is no 256-expert file yet; generate
  one with `oric/trace_generation/extrapolate_expert_distribution.py`.

---

## 3. What "piggyback" actually buys us (short version)

Context: on an expander, each rank has direct 1-hop links to only some of its
EP peers (e.g. 7/15 on the 16-rank EP group). The other ~8/15 pairs cost 2
hops. Vanilla MLSynth emits EP dispatch as an A→C send for every (root, leaf)
pair; the simulator packet-sprays 2-hop paths through arbitrary mid ranks D,
causing extra bytes on the A–D and D–C links (the "bandwidth tax").

- **`direct_piggyback`** (dispatch-only): MLSynth *statically* picks a mid D
  for each non-neighbor pair (A,C), decomposes the A→C dispatch into A→D
  (`S_AD + (1 − f_pig) · D_share`) + D→C (`D_share`), and tags both with
  `ep_direct_route=true` so the simulator takes the 1-hop path straight from
  the routes file (no per-layer permutation, no packet-spray). `f_pig` is
  the fraction of leaf traffic that piggybacks on the already-scheduled A→D
  dispatch to D; residual `(1 − f_pig) · D_share` still has to be sent
  explicitly. Savings: `f_pig · D_share` bytes per non-neighbor pair on the
  A→D link. BWD grad_combine applies the same decomposition.
- **`+ ep_fwd_combine_reduce`** (FWD-combine in-network reduce): FWD combine
  is the transpose of FWD dispatch, so the *same* piggyback works in
  reverse. Leaf C sends its scaled expert output to mid D (1-hop), D fuses
  it into the existing D→A combine send as a scaled-vector-add. The fused
  send bills `S_DA + (1 − f_pig) · D_share` instead of two separate 2-hop
  traversals. Reduce is modeled as a pure `data_deps` edge from the
  matching C→D recv to the D→A send — **no explicit compute node** (the
  per-token scaled-add is a work transfer from A to D, not new work).
- BWD grad_dispatch is left multi-hop **in the current trace**, but this is
  an implementation gap, not a fundamental limit. The earlier rationale — "the
  gating root needs each `o_i` separately to compute `dL/dr_i = dL/dy · o_i`,
  so it cannot be fused" — is wrong: `dL/dr_i = ⟨dOut, o_i⟩` is a single scalar
  per `(token, expert)` that the **expert** can compute locally (it holds `o_i`
  and receives `dy_i = g_i · dOut` in BWD grad_combine, so
  `dL/dr_i = ⟨dy_i, o_i⟩ / g_i`) and return alongside its `dx_i`. The `dx_i`
  vectors then fuse at the mid exactly like FWD combine (gate weight already
  folded in by grad_combine), and the router-gradient scalars are gathered at
  `O(K_eff)` scalars/token (≈0.014% of vector bytes). So all four directions
  are symmetric once #4 fusion is implemented; piggyback is FWD-asymmetric only
  in the current code, not in principle. See the `moe-ep-optimizations` skill.

Validated: Qwen2-57B at 64 GPU, 1x BW — 3994 / 4621 / 4343 / 4978 ms for
switch / bp / bp+fr / no-piggyback. Ordering holds at 2x and 4x.

---

## 4. DeepSeek-V3 architecture (from HF config, fact-checked)

```
vocab_size              = 129280
hidden_size             = 7168
moe_intermediate_size   = 2048    # per expert FFN hidden
intermediate_size       = 18432   # dense FFN hidden (for first_k_dense_replace layers)
num_hidden_layers       = 61
first_k_dense_replace   = 3       # layers 0..2 are dense, 3..60 are MoE → 3 dense + 58 MoE
n_routed_experts        = 256
n_shared_experts        = 1
num_experts_per_tok     = 8       # TOP-K = 8 → piggyback applies
n_group                 = 8       # "node-limited routing": 8 groups of 32 experts each
topk_group              = 4       # token picks top-4 groups, then top-8 experts within those
routed_scaling_factor   = 2.5
num_attention_heads     = 128
num_key_value_heads     = 128     # MHA (no GQA). DSv3 actually uses MLA; see caveats below
max_position_embeddings = 4096
# Train-time seq len in paper is 4K for pretraining, then 32K/128K extension.
# Use 4096 for the sim; it matches everything in the simulation environment.
```

Source: `huggingface/transformers/src/transformers/models/deepseek_v3/configuration_deepseek_v3.py`
(confirmed against the tech report, arXiv:2412.19437).

### Caveats the simulator glosses over

- **MLA (Multi-head Latent Attention).** DSv3 uses low-rank projection to
  shrink the KV cache. MLSynth models only MHA/GQA; use
  `num_attention_heads = num_kv_heads = 128` (MHA). KV cache size isn't
  training-critical, and attention is not the bottleneck in MoE training,
  so the approximation is fine. Flag this when you write up results.
- **Group-limited routing (`n_group=8, topk_group=4`).** MLSynth's token
  distribution doesn't know about group-limited routing — it just uses a
  traffic matrix. The matrix you extrapolate from 64 → 256 experts implicitly
  assumes independent top-K over all 256 experts, not top-4-groups × top-8.
  In practice the real distribution is *more* concentrated (load per expert
  is lower-variance thanks to group limits), but piggyback gains are roughly
  linear in the multi-hop fraction, so use the extrapolated matrix as a
  reasonable first-order approximation. If the numbers look suspect, swap in
  a uniform distribution (`token_distribution: "uniform"`) as a sanity check.
- **`first_k_dense_replace=3`.** See §6 — decide per-stage parallelism
  carefully because dense and MoE layers use different parallelism. Leaving
  it as all-MoE (dropping the 3 dense layers) is an OK first pass; with 58
  MoE layers the dense layers contribute <5% of the training step.

---

## 5. 64-GPU parallelism plan — **ASK THE USER FIRST**

**Before writing any config, ask the user which parallelism shape to target.**
The user wants to pick this explicitly, not inherit it from Qwen2. Send a
short question listing the tradeoffs below and wait for the answer.

Candidate shapes (64 total GPUs, sequence_len = 4096, bf16):

| Shape | DP | PP | TP | EP | experts/rank | system config | notes |
|---|---:|---:|---:|---:|---:|---|---|
| A (Qwen2-parity) | 16 | 4 | 1 | 16 | 16 | `3D_ring_dims_1_4_16.json` | reuses existing system/network/routes verbatim; directly comparable to Qwen2 numbers |
| B (deeper EP)    |  1 | 1 | 1 | 64 | 4  | needs new `3D_ring_dims_1_1_64.json` + 64-node expander + routes | more communication-bound; no PP/DP scheduling effects |
| C (bigger PP)    |  8 | 8 | 1 | 8  | 32 | needs new `3D_ring_dims_1_8_8.json` + 8-node expander + routes | fewer layers per stage; much bigger per-rank expert compute |

Defaults that probably stay fixed regardless of the shape:
- `global batch = 256`, `num_microbatches = 16` (same as Qwen2; keeps the
  1F1B schedule balanced and per-rank batch = 1 for DP=16 shapes).
- `sequence_len = 4096`, `bytes_per_val = 2`.

Things the user should weigh in on explicitly, not just parallelism shape:
- Whether to add a `{nopb}` ablation run for DSv3 or skip it.
- Whether to sweep 1x/2x/4x BW as with Qwen2 or only a subset.

**Recommendation if the user defers**: go with shape A (Qwen2-parity). It's
the only shape that reuses the existing system/network/routes files with no
topology work, and "experts/rank = 16 on DSv3 vs 4 on Qwen2" already
produces a meaningfully more communication-bound workload at the same BW —
which is where piggyback is most interesting.

You will need a **256-expert traffic-matrix file** regardless of shape:

```bash
cd extern/MLSynth
python ../../oric/trace_generation/extrapolate_expert_distribution.py \
  distribution_files/traffic_matrix_64experts_per_iteration.json \
  distribution_files/traffic_matrix_256experts_per_iteration.json \
  --target-experts 256
```

Reference it in the config as
`token_distribution_file: "distribution_files/traffic_matrix_256experts_per_iteration.json"`.

---

## 6. The dense-layer question — **DECIDED: skip them**

DSv3 has 3 dense layers + 58 MoE layers. **Drop the 3 dense layers** and
model all 58 MoE layers via `Model/TransformerMoe.py` (the same model class
the Qwen2 configs use). Set `num_layers = 58` in the YAML.

Rationale:
- Only 3 dense out of 61 total — the dense contribution to total step time
  is small.
- Simplest path: no changes to `InterleavedMoeModel`, no new model-type
  handling in `synthesise_workload.py`.
- This is the **worst case for our piggyback measurement**: every layer
  contributes MoE comm, so the piggyback gain is as large as it can be
  relative to total step time. If piggyback still looks worthwhile in this
  setup it will look *even better* in any real configuration where some
  fraction of layers is dense.

Do **not** use `InterleavedMoeModel` for this workload — its current
alternating-dense pattern does not match DSv3's dense-first layout anyway,
and the count mismatch isn't worth the complexity given the decision above.
Note the simplification explicitly in the DSv3 section of
`run-workload/SKILL.md` so the approximation is visible in the results.

---

## 7. YAML skeleton for the three configs

Copy `qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml` three
times, rename to `deepseek_v3_...`, and swap model hyperparameters. Fields to
change (the rest stays):

```yaml
model:
  name: "deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16"  # or -switch / -piggyback
  num_layers: 58              # all-MoE approximation (drops DSv3's 3 dense layers — see §6)
  sequence_len: 4096
  vocab_size: 129280
  hidden_size: 7168
  batch_size: 256
  num_microbatches: 16
  bytes_per_val: 2
  scale: 1

  moe:
    num_experts: 256
    num_experts_per_tok: 8
    num_shared_experts: 1     # DSv3 has 1 shared expert (vs Qwen2's 8)
    moe_intermediate_size: 2048
    capacity_factor: 1.25
    ep_comm_type: "p2p"
    token_distribution: "file"
    token_distribution_file: "distribution_files/traffic_matrix_256experts_per_iteration.json"
    # switch config: ep_routing: "direct"; OMIT ep_routes_file and ep_fwd_combine_reduce
    # bp config:     ep_routing: "direct_piggyback"; ep_routes_file: "...routes_16n_8d_min_hops_seed315_b.json"
    # bp+fr config:  ep_routing: "direct_piggyback"; ep_fwd_combine_reduce: true; same routes file

  attention:
    num_attention_heads: 128
    num_kv_heads: 128         # MHA approximation of MLA

parallelism:
  dp_size: 16
  pp_size: 4
  tp_size: 1
  ep: 16

workload:
  trace_type: "moe"
```

Switch config uses
`extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_tp1_dp16_4x_batch.yaml`
as its template — same shape, `ep_routing: "direct"`, no routes file.

---

## 8. Run flow (same as Qwen2)

All commands are in `.cursor/skills/run-workload/SKILL.md`. Summary:

```bash
# 1. One-time: extrapolate 256-expert distribution
cd extern/MLSynth
python ../../oric/trace_generation/extrapolate_expert_distribution.py \
  distribution_files/traffic_matrix_64experts_per_iteration.json \
  distribution_files/traffic_matrix_256experts_per_iteration.json \
  --target-experts 256

# 2. Generate + preprocess each trace (SKILL Phase 1+2)
#    (three configs → three traces)
cd extern/MLSynth && mlsynth_venv/bin/python synthesise_workload.py -c configs/deepseek_v3_....yaml
cd - && bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh extern/MLSynth/output/<trace-name>

# 3a. Switch baseline                          → SKILL Phase 3a
# 3b. Expander + dispatch-only piggyback        → SKILL Phase 3b
# 3b'. Expander + piggyback + FWD-combine-reduce → SKILL Phase 3b'
# (3c. Expander without piggyback — optional ablation, SKILL Phase 3c)

# 4. Bandwidth sweep: re-run 3a / 3b / (3c) with {1x, 2x, 4x} via
#    oric/trace_slicing/run_full_sims_bw_sweep.sh (uncomment DSv3 paths).
#    Run 3b' manually per-BW because the sweep script doesn't cover it yet.

# 5. Collect wall times
python3 -c "
import re,sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)',l)] if m]
print(f'{len(walls)} ranks  min={min(walls)/1e6:.1f}ms  max={max(walls)/1e6:.1f}ms  mean={sum(walls)/len(walls)/1e6:.1f}ms')
" <log-file>
```

Expected trace dir names (per MLSynth's auto-naming rule
`<config-name>_<DP>dp_<PP>pp_<TP>tp_<EP>ep_<B>B_<S>S_<V>V_<H>d_<bpv>b_<scale>scale`):

```
DS_SWITCH_NAME=deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
DS_BP_NAME=deepseek-v3-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
DS_BPFR_NAME=deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
```

(The `100scale` suffix comes from `scale=1` × internal 100x — don't rename.)

---

## 9. Non-obvious flags / pitfalls (condensed — full list in SKILL.md)

- Use **`3D_dims_1_4_16_fc_100gbps.yml`** as the 1x expander network config.
  The unsuffixed `_fc.yml` is already 2x (per-direction bandwidth is half
  the nominal link rate on the ring).
- Pass **`--num-queues-per-dim=2`** on every expander run and ensure the
  ring JSON has `active-chunks-per-dimension: 2` and
  `collective-optimization: baseline`. Without all three, DP all-reduce
  runs clockwise-only and ~doubles in wall time.
- Piggyback configs need the **min-hops** routes file
  (`routes_16n_8d_min_hops_seed315_b.json`). Direct-connect routes make
  non-neighbor combine sends look 1-hop and under-count congestion.
- Switch runs must use the **plain-direct trace**, not the piggyback trace.
  Piggyback traces carry residual `(1 − f_pig)` bytes that only exist to
  compensate for expander multi-hop and would inflate switch wall time.
- `stage4.1_numeric_pg/` = no-reconfig, `stage8a_reconfig_after/` = with
  reconfig. Mixing them with the wrong `--enable-reconfiguration` flag
  either crashes or wastes work.
- Docker can't follow symlinks — if `extern/MLSynth/output` is symlinked,
  mount the target as a second `-v`.
- Stdout logging dominates wall-clock. Redirect logs to files once you trust
  the run.

---

## 10. Definition of done

- [ ] Three DSv3 YAMLs exist under `extern/MLSynth/configs/`, all commit-ready.
- [ ] `traffic_matrix_256experts_per_iteration.json` generated.
- [ ] Three traces generated and preprocessed.
- [ ] Wall times collected for `{switch, bp, bp+fr}` × `{1x, 2x, 4x}` (9
      numbers minimum). Optionally add `{nopb}` for the ablation.
- [ ] Ordering matches Qwen2:
      `switch < bp+fr < bp < nopb` at every BW. If it doesn't, investigate —
      likely a config mismatch (wrong routes file, wrong trace, missing
      `--num-queues-per-dim=2`).
- [ ] `run-workload/SKILL.md` has a DSv3 section mirroring the Qwen2 one
      (Phase 1+2 commands, three 3b/3c/3d docker invocations, indicative
      numbers table, any DSv3-specific pitfalls).
- [ ] Two commits pushed:
      - `extern/MLSynth` submodule — the three new YAMLs and (optionally)
        the 256-expert distribution file, on a branch based off `moe_fixes`.
      - Outer repo — skill update + submodule pointer bump + any sweep
        script edits, on the `mlsynth` branch.

---

## 11. Sanity-check hooks

- `oric/expander_switch_graph/smoke_test_piggyback_impl.py` already asserts
  `combine_saved == dispatch_saved` on aggregate link bytes for the expander
  (no workload-specific inputs). Re-run it after any change to
  `TransformerMoeLayer.py` to confirm the invariant holds.
- On a successful DSv3 run, expect DSv3 wall times to be roughly 2–3× the
  Qwen2 numbers at the same BW (hidden size 7168 vs 3584, experts-per-rank
  16 vs 4). Piggyback savings should be of similar *relative* magnitude
  (~5–10% wall-time reduction at 1x).

Good luck. Everything else is in `.cursor/skills/run-workload/SKILL.md`.
