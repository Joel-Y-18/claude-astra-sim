# DGX reconfig-gate results (`dpl-dgx01`)

Recorded 7–8 Sep 2026. Node: 8× **NVIDIA A100-SXM4-40GB**, driver 535.183.01, NVLink **NV12** between every pair, P2P OK. Image `~/images/megatron-trace-v3.sqsh`. Patched NCCL **2.19.3** built for **sm_80**. `NCCL_ALGO=Ring`.

Step times are **max-rank medians** over 4 measured steps (2 warmup). Compare gated runs to **`alt_0ms`**, not vanilla: vanilla uses overlapping DDP allreduce; gated variants flatten DP after PP.

The 8 ms spin runs only on a **PP↔DP state change**. 2-rank TP allreduce is classified as DP, so TP=2 pays a delay on PP↔TP-AR flips. **TP=4 allreduce is skipped** (`nRanks != 2`); with DP=1 there is no DP AR, so 8 ms barely appears.

s3 shape unless noted: `d_model=2048`, 16 heads, `d_ff=8192`, 16 layers, `seq=1024`, `batch=8`, vocab 32k. Per-GPU param count drops with TP.

Logs live on the DGX under `~/oric/gpu2_reconfig_poc/` (`reconfig_*.log`). JSON summaries are in `results/` there (gitignored).

## Gate proofs (job 79114)

Mismatch, late peer, timeout (`err=2`, `magic_cleared=1`), and TRACE `alt_1ms` (requested 1.000000 ms, measured **~1.000047 ms**) all passed.

## 4 GPU, TP=1 PP=2 DP=2, 1 microbatch (job 79115)

Fused `TransformerEncoderLayer`. ~470M params, **15.11 GiB**.

| variant | median s | vs 0ms | delay med ms | trans/rank |
| --- | ---: | ---: | ---: | ---: |
| vanilla | 2.5817 | — | — | — |
| alt_0ms | 2.5830 | — | — | 2 |
| alt_8ms | 2.5952 | **+12 ms** | 8.000 | 2 |

Two PP↔DP flips per step × 8 ms ≈ 16 ms; measured +12 ms on a 2.58 s step.

## 4 GPU, TP=2 PP=2 DP=1, 8 microbatches (job 79117)

Custom TP encoder. ~269M params/rank, **10.11 GiB**. Sequential microbatches (not 1F1B).

| variant | median s | vs 0ms | delay med ms | trans/rank |
| --- | ---: | ---: | ---: | ---: |
| vanilla | 11.1358 | — | — | 0 |
| alt_0ms | 11.1594 | — | 0 | 16 |
| alt_8ms | 11.3625 | **+203 ms** | 8.000 | 16 |

16 transitions × 8 ms = 128 ms if fully additive; wall clock +203 ms (extra stream-sync / TP-AR gated as DP).

## 8 GPU, 1 microbatch (job 79116)

| mesh | vanilla | 0ms | 8ms | 8ms − 0ms | delay | trans | GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP=2 PP=2 DP=2 | 1.4130 | 1.4065 | 1.4308 | +24 ms | 8.000 | (gated) | 10.11 |
| TP=4 PP=2 DP=1 | 0.8128 | 0.8180 | 0.8285 | +11 ms | none | 0 | 7.24 |

TP=4: 4-rank AR skipped; 8 ms does not fire.

## 8 GPU, 8 and 16 microbatches (job 79118)

Same two meshes, vanilla / 0ms / 8ms. Job rc=0 in 24 min.

| run | median s | vs 0ms | delay med ms | trans/rank | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| tp2_pp2_dp2 mb=8 vanilla | 11.2813 | — | — | 0 | 10.11 |
| tp2_pp2_dp2 mb=8 0ms | 11.1925 | — | — | 17 | 11.10 |
| tp2_pp2_dp2 mb=8 8ms | 11.4015 | **+209 ms** | 8.000 | 17 | 11.10 |
| tp4_pp2_dp1 mb=8 vanilla | 6.4953 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=8 0ms | 6.5012 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=8 8ms | 6.5029 | **+2 ms** | none | 0 | 7.86 |
| tp2_pp2_dp2 mb=16 vanilla | 22.5802 | — | — | 0 | 10.11 |
| tp2_pp2_dp2 mb=16 0ms | 22.3833 | — | — | 33 | 11.10 |
| tp2_pp2_dp2 mb=16 8ms | 22.7758 | **+393 ms** | 8.000 | 33 | 11.10 |
| tp4_pp2_dp1 mb=16 vanilla | 12.9920 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=16 0ms | 13.0047 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=16 8ms | 13.0076 | **+3 ms** | none | 0 | 7.86 |

Step time scales ~linearly with microbatches (8 → 16 ≈ 2×). The 8 ms tax on TP=2 also roughly doubles (209 ms → 393 ms) with ~2× transitions. TP=4 stays flat.

Vanilla vs 0ms can go either way by tens of ms (different DP path). Use 0ms as the gate-off baseline.

## Reproduce

```bash
cd oric/gpu2_reconfig_poc
./ssh_dgx_sbatch.sh run_dgx_enroot.sbatch        # proofs
./ssh_dgx_sbatch.sh run_dgx_s3_timings.sbatch    # 4 GPU TP=1, 1 mb
./ssh_dgx_sbatch.sh run_dgx_tp2pp2.sbatch        # 4 GPU TP=2, 8 mb
./ssh_dgx_sbatch.sh run_dgx_s3_8gpu.sbatch       # 8 GPU both meshes, 8 and 16 mb
```
