# Qwen2-57B-A14B MoE — wall-time results

> **TLOS1/HISTORICAL — NOT TLOS2.** This predates the corrected TLOS2 batch
> semantics and packet methodology. Current values are indexed in
> `tlos+baton/RESULTS_INDEX.md`; do not copy this table into TLOS2.

## Summary (latest b=1024 sweep)

Setup: `switch=no-reconfig`, `bp+fr=reconfig8ms`, `ep-packet-size=40000`.

| seq | BW | Switch (ms) | BP+FR rc8 (ms) | Slowdown vs switch |
|-----|----|-------------|----------------|--------------------|
| 4k  | 1x | 14,304      | 16,994         | +2,690 (+18.8%)    |
| 4k  | 2x | 10,852      | 11,984         | +1,132 (+10.4%)    |
| 4k  | 4x | 9,436       | 10,210         | +774 (+8.2%)       |
| 8k  | 1x | 28,445      | 33,670         | +5,225 (+18.4%)    |
| 8k  | 2x | 22,202      | 24,190         | +1,987 (+9.0%)     |
| 8k  | 4x | 19,553      | 20,754         | +1,201 (+6.1%)     |
| 16k | 1x | 59,923      | 69,953         | +10,030 (+16.7%)   |
| 16k | 2x | 47,708      | 51,647         | +3,939 (+8.3%)     |
| 16k | 4x | 42,605      | 44,703         | +2,098 (+4.9%)     |

---

All numbers are wall time in **ms** (max across ranks). The bracketed value is
slowdown vs. the **switch** baseline at the same bandwidth in the same row
(positive = slower than switch, negative = faster).

Common setup
- 64 GPUs, parallelism `dp=16, pp=4, tp=1, ep=16`, top-k = 8, 1 routed expert.
- Sequence length `S=4096` unless noted; batch `B=256` (per-stage micro-batch
  size; 16 microbatches → global batch ≈ 4 k tokens) unless noted.
- Switch ⇒ 1D shared switch (no dim boundaries → no reconfig).
  Expander ⇒ 3D ring `1×4×16` (`3D_ring_dims_1_4_16.json`,
  `3D_dims_1_4_16_fc_*.yml`); ring BWs scaled per `BW` column.
- 4 modes:
  - **Switch**: 1D shared switch (`file_dist`).
  - **Non-PB**: 3D expander, no piggyback (`file_dist` on expander topology).
  - **BP**: 3D expander + dispatch piggyback (`expander_piggyback`).
  - **BP+FR**: BP + FWD-combine in-network reduction
    (`expander_piggyback_fwdreduce`, only applies to FWD combine; BWD
    grad-dispatch unchanged because A still needs per-expert values for `dL/dr`).

> Reconfig is reported separately because the switch (1D) topology has
> *no* parallelism-dim boundary to reconfigure between, so its column has
> no reconfig variant — it's the same number used in the corresponding base
> row, repeated for context.

---

## 1. b=256, S=4 k — main sweep (no reconfig, no pp-packetisation)

| BW  | Switch        | Non-PB                 | BP                      | BP+FR                  |
|-----|---------------|------------------------|-------------------------|------------------------|
| 1x  | 3 994 ms      | 5 514 ms (+38.1 %)     | 5 139 ms (+28.7 %)      | **4 342 ms (+8.7 %)**  |
| 2x  | 2 957 ms      | 3 588 ms (+21.3 %)     | 3 437 ms (+16.2 %)      | **3 041 ms (+2.8 %)**  |
| 4x  | 2 502 ms      | 2 808 ms (+12.2 %)     | 2 757 ms (+10.2 %)      | **2 547 ms (+1.8 %)**  |

Reads: BP+FR closes most of the expander gap vs switch. At 4x BW the
expander+BP+FR is within ~2 % of the switch baseline.

---

## 2. b=256, S=4 k — uniform 8 ms reconfig (expander modes only)

Switch column repeats §1 (1D has no dim boundary to reconfigure).

| BW  | Switch        | Non-PB rc8             | BP rc8                  | BP+FR rc8               |
|-----|---------------|------------------------|-------------------------|-------------------------|
| 1x  | 3 994 ms      | 5 505 ms (+37.8 %)     | 5 147 ms (+28.9 %)      | 5 110 ms (+27.9 %)      |
| 2x  | 2 957 ms      | 3 828 ms (+29.5 %)     | 3 658 ms (+23.7 %)      | 3 640 ms (+23.1 %)      |
| 4x  | 2 502 ms      | 3 134 ms (+25.3 %)     | 3 076 ms (+22.9 %)      | 3 069 ms (+22.7 %)      |

Reads: 8 ms reconfig stalls dominate at 2x/4x — adds ~470–570 ms of stage
barrier time per pipeline cycle, eroding most of the BP+FR advantage.

---

## 3. b=256, S=4 k — `pp_pipeline_packets=5`

Splits each PP send/recv into 5 chained packets.

| BW  | Switch        | Non-PB pp5              | BP pp5                  | BP+FR pp5               |
|-----|---------------|-------------------------|-------------------------|-------------------------|
| 1x  | 4 048 ms      | 4 978 ms (+23.0 %)      | 4 593 ms (+13.5 %)      | 4 557 ms (+12.6 %)      |
| 2x  | 2 947 ms      | 3 298 ms (+11.9 %)      | 3 150 ms (+6.9 %)       | 3 133 ms (+6.3 %)       |
| 4x  | 2 484 ms      | 2 653 ms (+6.8 %)       | 2 598 ms (+4.6 %)       | 2 591 ms (+4.3 %)       |

Reads: PP-packetisation **hurts** BP+FR — fine-grained PP packets re-impose
stage-by-stage serialization that dilutes BP+FR's fused-message advantage.
BP and BP+FR converge.

---

## 4. b=256, S=4 k — `ep-packet-size=1000 KB` (10× finer EP packets)

### 4a. Without reconfig

| BW  | Switch        | Non-PB pkt1k           | BP pkt1k                | BP+FR pkt1k             |
|-----|---------------|------------------------|-------------------------|-------------------------|
| 1x  | 3 945 ms      | 4 931 ms (+25.0 %)     | 4 529 ms (+14.8 %)      | 4 542 ms (+15.1 %)      |
| 2x  | 2 920 ms      | 3 297 ms (+12.9 %)     | 3 136 ms (+7.4 %)       | 3 138 ms (+7.5 %)       |
| 4x  | 2 468 ms      | 2 649 ms (+7.3 %)      | 2 594 ms (+5.1 %)       | 2 594 ms (+5.1 %)       |

### 4b. With 8 ms reconfig (expander modes only)

| BW  | Switch        | Non-PB pkt1k+rc8        | BP pkt1k+rc8            | BP+FR pkt1k+rc8         |
|-----|---------------|-------------------------|-------------------------|-------------------------|
| 1x  | 3 945 ms      | 5 486 ms (+39.1 %)      | 5 072 ms (+28.6 %)      | 5 093 ms (+29.1 %)      |
| 2x  | 2 920 ms      | 3 819 ms (+30.8 %)      | 3 646 ms (+24.9 %)      | 3 645 ms (+24.8 %)      |
| 4x  | 2 468 ms      | 3 128 ms (+26.7 %)      | 3 070 ms (+24.4 %)      | 3 069 ms (+24.4 %)      |

Reads: Smaller EP packets dilute BP+FR's fusion, BP and BP+FR converge to the
same wall time. Once reconfig is added, packet size is irrelevant — reconfig
stalls (~480–520 ms) dominate.

---

## 5. b=256, S=16 k — long-sequence sweep (no reconfig, no pp-pkt)

| BW  | Switch         | Non-PB                  | BP                      | BP+FR                   |
|-----|----------------|-------------------------|-------------------------|-------------------------|
| 1x  | 15 414 ms      | 19 349 ms (+25.5 %)     | 17 735 ms (+15.1 %)     | 17 786 ms (+15.4 %)     |
| 2x  | 12 145 ms      | 13 637 ms (+12.3 %)     | 12 994 ms (+7.0 %)      | 12 969 ms (+6.8 %)      |
| 4x  | 10 771 ms      | 11 425 ms (+6.1 %)      | 11 234 ms (+4.3 %)      | 11 223 ms (+4.2 %)      |

Reads: At 16 k, attention's `O(S²)` dominates → workload is more
compute-bound; comm advantages shrink. BP+FR no longer beats BP — the
extra residual bytes BP+FR exposes for multi-hop tokens become a larger
share of the (now smaller) comm fraction.

---

## 6. b=1024 sequence sweep — `ep-packet-size=40000 KB` (scaled with batch)

Switch = 1D shared switch (no reconfig). BP+FR = 3D expander + 8 ms
uniform reconfig (matches the Mixtral b=1024 setup). EP packet size scales
linearly with batch (b=256 → 10000 KB; b=1024 → 40000 KB) so the
packets-per-dispatch count stays comparable to the b=256 baseline.

### 6a. Full results (1x / 2x / 4x)

| seq | BW | Switch (ms) | BP+FR rc8 (ms) | Slowdown vs switch |
|-----|----|-------------|----------------|--------------------|
| 4k  | 1x | 14,304      | 16,994         | +2,690 (+18.8%)    |
| 4k  | 2x | 10,852      | 11,984         | +1,132 (+10.4%)    |
| 4k  | 4x | 9,436       | 10,210         | +774 (+8.2%)       |
| 8k  | 1x | 28,445      | 33,670         | +5,225 (+18.4%)    |
| 8k  | 2x | 22,202      | 24,190         | +1,987 (+9.0%)     |
| 8k  | 4x | 19,553      | 20,754         | +1,201 (+6.1%)     |
| 16k | 1x | 59,923      | 69,953         | +10,030 (+16.7%)   |
| 16k | 2x | 47,708      | 51,647         | +3,939 (+8.3%)     |
| 16k | 4x | 42,605      | 44,703         | +2,098 (+4.9%)     |

Reads: absolute gap grows with seq length, but percent gap shrinks with BW.
At b=1024/s4k/1x, detailed log decomposition attributes ~2.06 s to repeated
EP dispatch/combine exposure and ~0.63 s to reconfiguration stalls, summing to
the observed ~2.69 s gap.

---

## File layout

- Configs: `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_*.yaml`
- b=256 traces: `extern/MLSynth/output/qwen2-moe-ep16-p2p-{file-dist,expander-piggyback{,-fwdreduce}}-tp1-dp16{-4xbatch{,-s16k,-pp5pkts},}_…_256B_…_4096S_…/`
- b=1024 traces: `extern/MLSynth/output/qwen2-moe-ep16-p2p-{file-dist,expander-piggyback-fwdreduce}-b1024-s{4,8,16}k_16dp_4pp_1tp_16ep_1024B_…/`
- Run scripts:
  - `oric/trace_slicing/run_full_sims_bw_sweep.sh` — base b=256 sweep (§1)
  - `oric/trace_slicing/run_full_sims_bw_sweep_reconfig8ms.sh` — §2
  - `oric/trace_slicing/run_full_sims_bw_sweep_pp5pkts.sh` — §3
  - `oric/trace_slicing/run_full_sims_bw_sweep_eppkt1000.sh` — §4a
  - `oric/trace_slicing/run_full_sims_bw_sweep_eppkt1000_reconfig8ms.sh` — §4b
  - `oric/trace_slicing/run_full_sims_bw_sweep_s16k.sh` — §5
  - `april_scripts/run_qwen_b1024_seqsweep.sh` — §6

## Per-row log paths used

- §1 base:           `*/log/run_full_{switch,nonpb,bp}_{1,2,4}x.log`,
                     `*-fwdreduce*/log/run_bpfr_{1,2,4}x.log`
- §2 reconfig 8ms:   `*/log/run_full_{nonpb,bp,bpfr}_{1,2,4}x_reconfig8ms.log`
                     (switch col reused from §1)
- §3 pp5pkts:        `*-pp5pkts*/log/run_full_{switch,nonpb,bp,bpfr}_{1,2,4}x.log`
- §4a eppkt1000:     `*/log/run_full_{switch,nonpb,bp,bpfr}_{1,2,4}x_eppkt1000.log`
- §4b eppkt1000+rc8: `*/log/run_full_{nonpb,bp,bpfr}_{1,2,4}x_eppkt1000_reconfig8ms.log`
- §5 s16k:           `*-s16k*/log/run_full_{switch,nonpb,bp,bpfr}_{1,2,4}x.log`
- §6 b=1024:         `*-b1024-s{4,8,16}k_…/log/run_switch_{1,2,4}x.log`,
                     `…-fwdreduce-b1024-s{4,8,16}k_…/log/run_bpfr_{1,2,4}x_reconfig8ms.log`
