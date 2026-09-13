# Prompt for the corrected DeepSeek full-packet run

Copy the text below to the agent on the high-memory server.

---

Audit the previous DeepSeek-V3 exact BATON full-packet run before using any
result. The earlier run used global batch 256 and is invalid for current
TLOS2. Do not accept a value merely because the process exited successfully
or because its directory name looks correct.

The only required point is 800 Gb/s nominal bandwidth (the scripts call this
100 GB/s). The accepted configuration is:

- 64 ranks; global batch 1024; 16 microbatches.
- DP=16, PP=4, TP=1, EP=16. Therefore each GPU must process
  `1024 / (16 * 16) = 4` sequences per microbatch.
- Sequence length 4080, capacity factor 1.25, hence
  `4080 * 4 * 1.25 = 20,400` capacity-adjusted routing tokens per EP rank.
- Exact BATON coalescing C=48, hence exactly 425 routing samples per rank.
- DeepSeek file distribution
  `tlos+baton/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json`.
- 256 experts, top-k 8, one shared expert, hidden size 7168, 58-layer current
  DeepSeek approximation.
- Degree-8 seed-315 routes and the DeepSeek BATON V5.5 weight file already
  selected by `run_deepseek_full_e2e.sh`.
- 1,000-KiB EP packets; uniform 8-ms reconfiguration; exact packet-level
  Chakra EP dispatch/combine, not empirical wait nodes.

First pull the current branch and report `git rev-parse HEAD` and
`git status --short`. Then run exactly:

```bash
TLOS_BATON_EXACT_SEQUENCE=4080 \
TLOS_BATON_EXACT_COALESCING=48 \
bash tlos+baton/run_deepseek_full_e2e.sh baton-exact 8 1000 100 1024
```

Before launching the expensive simulation, inspect the rendered YAML and
paste the fields proving `batch_size: 1024`, `sequence_len: 4080`,
`num_microbatches: 16`, DP16/PP4/TP1/EP16, `capacity_factor: 1.25`,
`ep_routing: exact_baton`, and `baton_exact_token_coalescing: 48`. Also report
the actual trace directory and confirm its name contains both `b1024` and
`1024B`; reject any reused B256 trace or log.

Afterward, require simulator exit code 0 and exactly 64 `Wall time:` records.
Report the maximum wall time in milliseconds and seconds, the rank(s) that
attained it, and also min/mean for diagnosis. Use the maximum as the iteration
time—do not report the EP-wait median or the mean rank time. Return the exact
command, config path, result-log path, config/log SHA-256 checksums, peak RAM,
and wall-clock runtime. Commit/push the small config, result log (if reasonably
sized), and a result summary; do not commit generated multi-gigabyte traces.

If an existing run already satisfies every check, audit and report it instead
of rerunning. If any field differs, explicitly reject that result and run the
command above.
