# Shared-Switch Expert-Parallel Packet-Size Sweep

This study isolates ASTRA-sim's expert-parallel packet size on the shared
switch. All runs use top-k 8 dispatch, 5,120 tokens per GPU, hidden size 7,168,
BF16, seed `0xdeadbeef`, and 100 GB/s per GPU. Only
`--ep-packet-size` changes. Its unit is KiB.

| GPU count | 14 KiB | 50 KiB | 100 KiB | Best size |
|---:|---:|---:|---:|---:|
| 16 | **4.823156 ms** | 4.837416 ms | 4.845034 ms | 14 KiB |
| 32 | 5.980398 ms | **5.324611 ms** | 5.336283 ms | 50 KiB |
| 64 | 6.943507 ms | **5.631339 ms** | 5.668963 ms | 50 KiB |

Relative to 14 KiB, 50 KiB changes wall time by `+0.30%`, `-10.97%`, and
`-18.90%` at 16, 32, and 64 GPUs. Increasing from 50 to 100 KiB is slightly
worse at every scale: `+0.16%`, `+0.22%`, and `+0.67%`.

The result is therefore scale-dependent rather than monotonic. Token-sized
14 KiB packets are best at 16 GPUs, while 50 KiB packets provide the best
balance at 32 and 64 GPUs. This parameter changes packet scheduling in the
ASTRA model; it does not change transferred bytes.

The 16-GPU points and all 50/100 KiB points were run in this sweep. The 32- and
64-GPU 14 KiB entries reuse the existing exact-trace baseline runs, which use
the same network model and switch flags. Raw logs and machine-readable results
are in this directory. Reproduce with:

```bash
./oric/microbench/generalized_expander/run_switch_packet_size_sweep.sh
```
