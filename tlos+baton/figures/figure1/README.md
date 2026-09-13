# Figure 1 - training iteration time

> **Generated TLOS2 derivative — do not edit numbers here.** The authoritative
> inputs are listed in `../../RESULTS_INDEX.md`.

This directory is the Figure-1 revision set. Every PDF is title-free for
LaTex placement; its SVG counterpart retains a short export title. The palette
and typography follow the BATON-paper plotting code: Switch is white, Torus is
green, TLOS + Min Hop is orange, and TLOS + BATON is blue. No topology is
duplicated under a second legend entry.

| Artifact stem | Scope | What is compared |
|---|---|---|
| \`fig1_dense_tlos_topologies\` | Llama3-8B and Llama3-70B | packet E2E Switch, TLOS 3D ring (uniform 8-ms reconfiguration), and 3D torus |
| \`fig1_moe_common_topologies\` | DeepSeek-V3, Qwen2, Qwen3.6, and Mixtral-8x7B | Switch, Torus, TLOS + Min Hop, and TLOS + BATON. For the first three models the non-Torus bars are matched wait-E2E runs. Mixtral's historical FC expander occupies the TLOS + Min Hop slot and its BATON slot is empty. |
| \`fig1_deepseek_wait_vs_full_e2e\` | DeepSeek-V3 at 800 Gb/s | corrected-B1024 Switch and BATON wait E2E; full-packet result explicitly pending |
| \`fig1_llama4_baton_wait_e2e\` | Llama4 Maverick | supplied max-over-ranks TLOS+BATON iteration times at 800/1600/3200 Gb/s |

The canonical data file is
\`../../results/figure1_iteration_time_manifest.csv\`. Its \`abstraction\`
column is mandatory:

- \`packet_e2e\`: packet-level ASTRA simulation.
- \`wait_e2e\`: ASTRA E2E simulation in which EP dispatch/combine is a measured
  microbenchmark wait.

The common MoE figure follows the requested topology comparison. For
DeepSeek-V3, Qwen2, and Qwen3.6, Switch, TLOS + Min Hop, and TLOS + BATON are
microbenchmark-wait E2E results, while Torus is a packet-level E2E result. The
separate DeepSeek validation figure uses the corrected-B1024 800-Gb/s Switch
and BATON wait results. The full-packet value remains absent until the
B1024/S4080/C48 rerun completes. The earlier B256 exact result is excluded.

Known intentionally absent cells:

- Mixtral-8x7B has no BATON result; its historical fully connected expander is
  shown in the TLOS + Min Hop slot.
- Llama4 has BATON wait-E2E results only; no Switch/Torus/Min-Hop bars were
  supplied.
