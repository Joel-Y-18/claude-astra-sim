# Required DeepSeek-V3 B1024 Exact BATON Run

The current TLOS2 800-Gb/s full-packet value is blank. The earlier run used
global batch 256 and is excluded. The accepted replacement must use global
batch 1024 and should run on `acsl1`, not on the local Docker host.

## Matched routing granularity

The excluded trace used B256, S4080, and C12:

- 1 sequence/GPU/microbatch
- 5,100 capacity-adjusted tokens/rank
- 5,100 / 12 = 425 routing samples/rank

The corrected run uses B1024, S4080, and C48:

- 4 sequences/GPU/microbatch
- 20,400 capacity-adjusted tokens/rank
- 20,400 / 48 = 425 routing samples/rank

Thus the corrected run carries four times as many bytes per routing sample but
keeps the exact router's sample count and trace-graph size matched to the
tractable B256 trace. All other model, file-distribution, routing, packet, and
parallelism settings remain unchanged.

## Command

From the repository root:

```bash
TLOS_BATON_EXACT_SEQUENCE=4080 \
TLOS_BATON_EXACT_COALESCING=48 \
bash tlos+baton/run_deepseek_full_e2e.sh baton-exact 8 1000 100 1024
```

The expected trace directory is:

```text
tlos+baton/mlsynth/output/deepseek-v3-full-baton-exact-b1024-s4080-c48_16dp_4pp_1tp_16ep_1024B_4080S_129280V_7168d_2b_100scale/
```

The expected result log is:

```text
tlos+baton/deepseek/full_e2e/logs/deepseek_v3_full_baton-exact_b1024_s4080_c48_100gbps_8ms_pkt1000kib_e2e.log
```

Accept the result only if the log contains 64 `Wall time:` records. Report the
maximum of those values as the iteration time. The earlier C12 run peaked at
about 381 GiB, so the host should provide at least 450 GiB of usable memory.
