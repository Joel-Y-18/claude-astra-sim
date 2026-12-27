# Public MoE routing traces: survey (2026-12-27)

Question: is there anything public that is better than the two trace sets we use
(CMU-FLAME/FLAME-MoE-Traces, core12345/MoE_expert_selection_trace) for token-level
expert co-selection?

Legend for every claim: **[V]** verified by reading the dataset card, a manifest or the
file bytes themselves; **[E]** my estimate computed from verified sizes or samples
(method stated); **[U]** unverified (search snippet, inference, or not checked).

About 13.5 MB of dataset content was read in total (range requests and a few small
files). Nothing large was downloaded.

## 1. Bottom line

- Nothing public beats the ISCA set (core12345) on "flagship model, peer-reviewed
  source": it is still the only token-level source for DeepSeek-R1, Kimi-K2 and
  Qwen3-235B. **[V]** for what was found, **[U]** as a claim of absence.
- No public token-level trace from the *training* of a large MoE model was found.
  FLAME stays the only real training trajectory; the one complement is
  allenai/analysis_olmoe (OLMoE at 5 pretraining checkpoints). **[U]** as absence.
- Better does exist on realism, context length and volume. The best new find is
  `hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces`:
  92.8M tokens of a Qwen3-30B-A3B fine-tune over 2,000 complete coding-agent
  trajectories of 19k to 61k tokens each. **[V]** It removes the need for artificial
  prefill batches: one trajectory is one real batch.
- Two cheap decode-only sets add newer flagship models: Qwen3.8-Flash-Next
  (512 experts, top-10, 2.2M tokens) and DeepSeek-V4-Flash (256 experts, top-6,
  2.05M tokens). **[V]**
- The ISCA "prefill" is much shorter than assumed: the median query has about 16
  prefill tokens, the longest about 930, and each model has only about 0.9M to 1.4M
  prefill tokens in total against about 3M decode steps. **[V]**/**[E]**, section 3.

## 2. Ranked table

Ranked for this project (token-level co-selection, realistic long batches, large models).
"E/k/L" = experts per layer / top-k / MoE layers.

| # | Repo (HF dataset) | Model, E/k/L | Text and phase | Tokens per layer | Format, size | Licence, gating | Source |
|---|---|---|---|---|---|---|---|
| 1 | `hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces` | `nebius/SWE-rebench-openhands-Qwen3-30B-A3B` (Qwen3-30B-A3B fine-tune, bf16), 128/8/48 **[V]** | 2,000 complete OpenHands coding-agent trajectories, 18,925 to 60,996 tokens each, one unchunked teacher-forced pass, batch 1: whole sequence **[V]** | 92,817,875 **[V]** (about 80.8M after dropping the shared 5,998-token system prompt **[E]**) | one `.pt` per trajectory (uncompressed zip), int16 ids + bf16 weights, 1,536 B/token; 143 GB; range-readable **[V]** | CC-BY-4.0, not gated **[V]** | individual uploader, no paper; full config, revisions and manifest published **[V]** |
| 2 | `core12345/MoE_expert_selection_trace` (have) | DeepSeek-R1-AWQ 256/8/58, Kimi-K2-Thinking 384/8/60, Qwen3-235B-FP8 128/8/94 **[V]**; also Llama-4-Maverick, top-1 **[V]** | MMLU, MMLU-ZH, LiveCodeBench, AIME, Chinese-SimpleQA; short prefill + up to 128 decode steps **[V]** | per model about 0.9M to 1.4M prefill + about 3M decode **[E]** | pretty-printed JSON, 11 to 20 kB per token; 48.5 / 58.1 / 78.0 GB **[V]** | no licence, gated (auto) **[V]** | arXiv 2510.05497, cited as ISCA'26 by our scripts **[U]** for venue |
| 3 | `aswinkumar99/qwen3.8-flash-next-expert-traces` (`compact/`) | `RadixArk/Qwen3.8-Flash-Next-NVFP4`, 512/10/48, routers bf16, experts NVFP4 **[V]** | the uploader's own agentic task bank (C++/CUDA/Python/web coding, document QA over RFCs and Gutenberg texts), model generating at T=0.2, 6 to 8 concurrent streams; decode rows **[V]** | 2,222,925 decode rows in 12 parts (two parts are the same 90,749 tokens) **[V]** | plain `.npy` int16 `[n,48,10]`; all `experts.npy` = 2.13 GB; range-readable **[V]** | CC-BY-4.0, not gated **[V]** | individual uploader, very detailed docs, no paper **[V]** |
| 4 | `pachi33/ExpertCacheBenchmark` | DeepSeek-V4-Flash (W8A8 build), 256/6/40 routed (layers 3..42; 0..2 are zero placeholders) **[V]** | 4,000 requests (1,000 each math, chat, agent, coding_swe), 512 generated tokens each, greedy, concurrency 4; decode only **[V]** | 2,048,000 **[V]** | 4,000 `.npy` uint8 `[512,43,6]`, 132 kB each, 0.53 GB **[V]** | no licence asserted, not gated **[V]** | individual uploader + GitHub benchmark `pachi-33/ExpertCacheBenchmark` **[V]** |
| 5 | `whitebadlabs/moe-routing-traces` | six models, section 4 **[V]** | GSM8K, WildChat-1M, GitHub code; prefill + up to 256 decode, greedy, batch 1 **[V]** | about 0.6M per model (0.34M to 0.40M prefill) **[V]** | `.npz` (uncompressed) uint16, 1.43 GB total **[V]** | CC-BY-4.0, not gated **[V]** | small independent lab, no paper **[V]** |
| 6 | `CMU-FLAME/FLAME-MoE-Traces` (have) | FLAME-MoE, 64 experts, top-6 (small) | real training checkpoints | (known) | (known) | (known) | CMU |
| 6b | `allenai/analysis_olmoe` | OLMoE-1B-7B, 64/8/16 **[V]** | C4 documents in 2,048-token sequences, run through 5 checkpoints (file names: steps 5000, 120000, 245000, 490000, and final) **[V]** names, **[U]** that the numbers are training steps | about 762k per checkpoint file **[E]** | 5 JSONL files of 397 MB, 1.99 GB **[V]** | no licence tag, no card; code repo Apache-2.0 **[V]** | Allen AI, routing data of the OLMoE paper, linked from the repo README **[V]** |
| 7 | `FungAI-api/moe-expert-traces` | DeepSeek-V4-Flash 256/6/43 (3 hash-routed) **[V]**; Qwen3.5-35B, Qwen3.5-122B, Nemotron-3 30B and 120B **[V]** names, **[U]** shapes | GSM8K, HumanEval, CNN-DailyMail, MT-Bench, ShareGPT, 50 prompts each, batches of 10, prefill + decode, token ids and prompt text included **[V]** | DeepSeek-V4-Flash: 285,365 **[V]**; others similar **[U]** | JSONL, one line per forward pass, about 24 kB per token; 50.8 GB **[V]** | "other" (source-dataset licences), not gated **[V]** | paper named on the card, arXiv link "tbd", not found on arXiv; EU-funded **[V]**/**[U]** |
| 8 | `werty1248/MoE-Router-Dataset-MMMLU-Qwen3-30B-A3B` | Qwen3-30B-A3B, 128/8/48 **[U]** shapes | MMLU + MMMLU (en/ko), prompt and up to 1,024 output tokens, think and no-think **[V]** | up to about 49M **[E]** from 150.9 GB uncompressed int64 | parquet 15.9 GB, 56,168 rows **[V]** | none, not gated **[V]** | individual |
| 9 | `ExpertFlowPredictor/all_datasets_Qwen3-30B-A3B_moe_patterns` | Qwen3-30B-A3B (also a deepseek-moe-16b twin) **[V]** names | XSum, WMT16, MMLU, GPQA, AIME, MATH-500; prompt (max 1,024) + decode **[V]** | not determined **[U]** | parquet 11.5 GB, 11,831 rows **[V]** | none **[V]** | ExpertFlow authors **[U]** |
| 10 | `RASMUS/commitmoe-qwen35-fp8-expert-routing-traces` | Qwen3.5-35B-A3B-FP8, top-8, 40 layers **[V]** | 3,000 code prompts, batch 32, 256 new tokens; decode only **[V]** | 765,405 **[V]** | 3,126 `.pt` of 152 MB with hidden states and logits, 473 GB **[V]** | none, no card **[V]** | individual |

Parquet sets (8, 9) cannot be read on this laptop without installing `pyarrow`, which
is not present. **[V]**

## 3. core12345/MoE_expert_selection_trace: where the long prompts are

### File format and bytes per token **[V]**

Files are `json.dump(..., indent=4)`: one expert id per line, about 193 to 198 bytes per
(token, layer) row. Re-dumping a parsed file with `indent=4` reproduces its size exactly.

| Model | layer keys | MoE layers | top-k | ids | bytes per prefill token | bytes per decode step |
|---|---|---|---|---|---|---|
| DeepSeek-R1-AWQ | 61 | 58 (keys "3".."60"; "0".."2" null) | 8 | 0..255 | 11,169 | 12,743 |
| Kimi-K2-Thinking | 61 | 60 (keys "1".."60"; "0" null) | 8 | 0..383 | 11,623 | 13,210 |
| Qwen3-235B-A22B-FP8 | 94 | 94 (keys "0".."93") | 8 | 0..127 | 17,767 | 20,230 |

File size is linear: `bytes = a + p*P + d*D` with P prefill tokens and D decode steps
(D <= 128). For DeepSeek this was fitted on the 3,287 files of
`ra_training/data/isca2/deepseek-r1/meta.json`: a = 921, p = 11,169.5, d = 12,742.8,
median relative error 0.02%, worst 0.4%. **[V]** Kimi and Qwen constants come from one
fully parsed file each plus a refit on sampled files. **[E]**

So a full 128-step decode costs 1.63 MB (DeepSeek), 1.69 MB (Kimi), 2.59 MB (Qwen), and
the prefill length of a file with 128 decode steps is `P = (size - a - 128*d) / p`.

Other details **[V]**: in DeepSeek and Kimi rows the first seven ids are ascending and
the eighth is out of order, so ids are not in router-rank order; Qwen rows are unsorted.
The repo also has `meta-llama/Llama-4-Maverick-17B-128E-Instruct` (not in
`isca_listing.json`); it routes to one expert per token on alternate layers, so it has
no within-token co-selection.

### Totals per model

| Model | files | GB | prefill tokens | decode steps | basis |
|---|---|---|---|---|---|
| DeepSeek-R1-AWQ | 24,062 | 48.5 | about 0.95M | about 2.8M | 568,416 exact in the 3,287 files >= 2.5 MB **[V]**; 401k +- 47k in the other 20,775 files from 67 sampled heads **[E]**; size formula gives 0.92M as a lower bound **[E]** |
| Kimi-K2-Thinking | 31,593 | 58.1 | 1.0M to 1.4M | about 3.1M | size formula 1.04M (lower bound, 26% of files stop before 128 steps); 109 sampled heads give 1.37M +- 0.22M **[E]** |
| Qwen3-235B-A22B-FP8 | 23,756 | 78.0 | about 0.9M | about 3.0M | size formula 0.93M (99.5% of files have 128 steps, so it is tight); 81 sampled heads give 0.88M +- 0.14M **[E]** |

"Sampled heads" means range-reading the first few kB of a random, family-stratified
sample of files and counting the rows of the first MoE layer.

The prefill is short. Sampled median P is 16 (DeepSeek), 14 to 16 (Kimi), 20 to 22
(Qwen) for MMLU, with values as low as 1; the longest prompt in each model is about 900
to 930 tokens. **[V]** on the samples. That is far less than a full MMLU prompt, so the
logged prefill is probably only the part of the prompt that was not served from a prefix
cache. **[U]** for the cause. Files with at least 100 prefill tokens: 2,565 (DeepSeek),
3,007 (Kimi), 2,291 (Qwen), holding 468k, 544k and 438k tokens; files with at least 400:
64, 65, 78. **[E]**

### Subsets with the longest prompts

Mean estimated prefill tokens per query from the size formula **[E]** (a lower bound
where decoding stopped early):

| Subset | DeepSeek-R1 | Kimi-K2 | Qwen3-235B | Note |
|---|---|---|---|---|
| `mmlu/high_school_european_history` | 226 | 138 | 112 | 145 to 165 files, max about 560 |
| `mmlu/professional_law` | 116 | 150 | 167 | 1,534 files: the largest pool (178k / 230k / 256k tokens) |
| `mmlu_ZH_CN/professional_law` | 129 | 103 | not in the top 12 | 1,406 to 1,534 files (181k / 158k tokens) |
| `livecodebench/execution` | 114 | 109 | 109 | 440 to 479 files, uniform (median about equal to mean) |
| `mmlu/professional_medicine` | 102 | 98 | 144 | 272 files |
| `mmlu/high_school_world_history` (+ ZH) | 81 | 135 | 102 | bimodal: median 20 to 90, max about 690 |
| `mmlu/high_school_us_history` (+ ZH) | 76 | 102 | 92 | bimodal, max about 420 |
| `HuggingFaceH4/aime_2024` | 72 | 99 | 106 | only 30 files |
| `mmlu/college_medicine` | 51 | below top 12 | below top 12 | holds the largest files of every model (P about 900 to 930) |
| everything else in MMLU | about 15 to 50 | same | same | |
| `Chinese-SimpleQA` | 14 | 7 | 15 | |

Exact check for DeepSeek on the files already fetched **[V]**: `mmlu/professional_law`
936 files with 186,902 prefill tokens (mean 200); `mmlu_ZH_CN/professional_law` 1,082
files, 171,751; `livecodebench/execution` 351 files, 44,788;
`mmlu/high_school_european_history` 121 files, 33,390 (mean 276).

Selecting by file size is the right filter (it is what `fetch_isca2.py` does). Yield
**[E]**:

| Model | size cut | files | GB | prefill tokens |
|---|---|---|---|---|
| DeepSeek-R1 | >= 2.5 MB | 3,287 | 11.3 | 568k (exact **[V]**) |
| DeepSeek-R1 | >= 2.0 MB | 6,489 | 18.3 | about 0.69M |
| Kimi-K2 | >= 2.5 MB | 4,250 | 14.7 | about 0.65M |
| Kimi-K2 | >= 3.0 MB | 2,624 | 10.3 | about 0.50M |
| Qwen3-235B | >= 4.0 MB | 2,909 | 16.3 | about 0.49M |
| Qwen3-235B | >= 3.0 MB | 9,473 | 38.0 | about 0.76M |

## 4. whitebadlabs/moe-routing-traces in detail

Read: the card, the per-request JSON of all five served subsets, the zip directory of
`gptoss_v1.npz` and three array headers. **[V]** throughout.

| Subset | Model | E/k/L | Requests | Prefill rows | Decode rows | Prompt tokens mean / median / p90 / max |
|---|---|---|---|---|---|---|
| `qwen3moe` | Qwen3-30B-A3B | 128/8/48 | 1,200 | 342,464 | about 257.5k | 285 / 97 / 879 / 2,090 |
| `qwen36` | Qwen3.6-35B-A3B-FP8 | 256/8/40 | 1,200 | 364,774 | about 226.6k | 304 / 97 / 952 / 2,137 |
| `gptoss` | gpt-oss-120b | 128/4/36 | 1,200 | 381,051 | about 282.0k | 318 / 142 / 888 / 1,999 |
| `dsv2lite` | DeepSeek-V2-Lite-Chat | 64/6/26 | 1,200 | 402,698 | about 193.1k | 336 / 94 / 1,081 / 2,311 |
| `glm53flash_m1` | GLM-5.3-Flash (Q4_K experts) | 288/8/42 | 364 | 202,910 | 72,120 | 557 / 84 / 214 / 41,386 |
| `dsv4pro_calib` | DeepSeek-V4-Pro-0813 | 384/6/58 | 32 chunks of 512 | 16,384 | 0 | teacher-forced, ids + weights |

- Prompts of the four 1,200-request subsets: 400 GSM8K (mean about 70 to 125 tokens),
  400 WildChat-1M (mean about 190 to 230, max about 2,000 to 2,300), 400 GitHub code
  (mean about 560 to 800, max about 1,300 to 1,800). Decode is capped at 256 tokens.
- `glm53flash_m1` has four long-context requests of about 41k prompt tokens each; they
  hold 163k of its 203k prefill rows.
- Format: `<subset>/<name>.npz`, stored uncompressed, members `ids_<req>_prefill.npy`
  and `ids_<req>_decode.npy`, `uint16`, shape `[rows, n_moe_layers, top_k]`. The JSON
  has `moe_layers`, `num_experts`, `top_k` and `requests[]` with `req`, `prompt_id`,
  `domain`, `split`, `source`, `prompt_tokens`, `completion_tokens`, `routed_rows`,
  `finish_reason` (GLM: `prefill_rows`, `decode_rows`).
- Size 186 to 461 MB per model, 1.43 GB in all. A single request can be range-read.
- Verdict: clean and correctly documented, good as a multi-model cross-check, but small
  and with prompts of a few hundred tokens. It ranks below the three sets above it.

## 5. Fetch recipes

All repos below are public; the saved token is only needed for core12345. Download
speed seen on this machine: 11.3 GB in 368 s with 6 threads (`fetch_deepseek.log`). **[V]**

### 5.1 Qwen3-30B-A3B SWE-rebench trajectories (rank 1)

- Files: `outputs/full_length/{train,eval}/trajectory_<id>.pt`, 1,815 + 185 files,
  29 to 94 MB, T = 18,925 to 61,105 tokens (median 47k). **[V]**
- Each `.pt` is an uncompressed zip of a TensorDict. Members (checked on three files)
  **[V]**: `data/0` = `input_ids` int32 `[1,T]`; `data/7` = `topk_indices` int16
  little-endian, C-order `[1,T,48,8]`, 768 B per token, ids 0..127 in descending weight
  order; `data/8` = `topk_probs` bfloat16, same shape, each row sums to 1. No unpickling
  is needed, and `tensordict` is not installed here anyway.
- Every trajectory starts with the same 5,998 tokens (system prompt and tool
  definitions), checked on three files. **[V]** Skip positions below 6,000, or the same
  rows are counted once per trajectory.
- Cost: indices only are 768 B per token, so 1M tokens = 768 MB of transfer; kept as
  uint8 with 8 of 48 layers that is 64 MB on disk. One whole trajectory is 14 to 47 MB.
- Suggested draw: one 4,096-token window per trajectory at a random offset >= 6,000 from
  250 trajectories = 1.02M tokens, 786 MB transferred. For real-batch experiments take
  whole trajectories instead.

Tested on one 2,048-token window (ids 0..127, every row 8 distinct ids):

```python
import struct, urllib.parse, urllib.request
import numpy as np
from huggingface_hub import HfApi, get_token

REPO = "hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces"
AUTH = {"Authorization": "Bearer " + (get_token() or "")}
SKIP = 6000  # every trajectory starts with the same 5,998-token system prompt

def rget(url, a, b):
    req = urllib.request.Request(url, headers={**AUTH, "Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def topk_window(path, size, start, n):
    """Expert ids of tokens [start, start+n) of one trajectory -> (uint8 [n, 48, 8], T)."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{urllib.parse.quote(path)}"
    tail = rget(url, size - 4096, size - 1)  # zip central directory (15 members) is < 2 kB
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    cd = tail[cd_off - (size - 4096):][:cd_size]
    p, ent = 0, {}
    while cd[p:p + 4] == b"PK\x01\x02":
        usize, nlen, elen, clen = struct.unpack("<IHHH", cd[p + 24:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        ent[cd[p + 46:p + 46 + nlen].decode().split("/", 1)[1]] = (lho, usize)
        p += 46 + nlen + elen + clen
    lho, usize = ent["data/7"]  # topk_indices
    nlen, elen = struct.unpack("<HH", rget(url, lho + 26, lho + 29))
    off = lho + 30 + nlen + elen
    T = usize // 768
    n = max(0, min(n, T - start))
    raw = rget(url, off + start * 768, off + (start + n) * 768 - 1)
    return np.frombuffer(raw, "<i2").reshape(n, 48, 8).astype(np.uint8), T

files = [(f.path, f.size) for f in HfApi().list_repo_tree(REPO, "outputs/full_length/train", repo_type="dataset")
         if f.path.endswith(".pt")]
ids, T = topk_window(*files[0], start=SKIP, n=4096)
```

### 5.2 Qwen3.8-Flash-Next compact arrays (rank 3)

- `compact/<part>/experts.npy`: int16 `[n,48,10]`, 128-byte header, row r at byte
  `128 + 960*r`, ids 0..511 in descending weight order (needs uint16). **[V]**
- Beside it, all int32 `[n]` with 128-byte headers: `req_index.npy`, `req_pos.npy`
  (decode position inside the request), `session_index.npy`, `token_id.npy`;
  `sessions.json` names the sessions; `manifest.json` has shapes and sha256. **[V]**
- Parts and rows **[V]**: batch-001 474,452 (455 MB); batch-002a 103,109; batch-002b
  83,784; batch-002b-p2 220,117; batch-002b-p3 214,564; batch-003-p1 206,954;
  batch-003-p2 210,863; batch-003-p3 106,968; batch-003-p4 210,596; batch-003-p5
  210,020; sep5_s01 and sep5_s01_mtp 90,749 each (same tokens, take one).
- Fetch: `hf download aswinkumar99/qwen3.8-flash-next-expert-traces --repo-type dataset
  --include "compact/*/experts.npy" "compact/*/req_*.npy" "compact/*/session_index.npy"
  "compact/*/sessions.json"` (about 2.15 GB), or range-read rows. Do not fetch
  `taps.npy`, `logit_*.npy`, `labels_*.npy` or anything under `corpus/` and
  `diagnostic/` (1.1 TB).
- These are decode rows. Prefill rows (3.84M over the 18 runs **[V]**) exist only in the
  raw `corpus/*/trace.bin` files of 2 to 245 GB with fixed-size token blocks; not worth
  it on this disk.

### 5.3 DeepSeek-V4-Flash decode routes (rank 4)

- `cascade_balanced_4k/router_results_uint8/routes/*.npy`: 4,000 files of 132,224
  bytes, uint8 `[512,43,6]` (token, layer, pick), ids 0..255. Layers 0..2 are all zero;
  use `[:, 3:, :]`. **[V]** on one file.
- `.../router_results_uint8/mapping.jsonl` (2.8 MB): one line per request with
  `route_file`, `task_type` (math, chat, agent, coding_swe), `prompt_tokens`,
  `completion_tokens`. **[V]**
- Fetch: `hf download pachi33/ExpertCacheBenchmark --repo-type dataset --include
  "cascade_balanced_4k/router_results_uint8/routes/*"
  "cascade_balanced_4k/router_results_uint8/mapping.jsonl"` (0.53 GB). Skip
  `final_prompt.jsonl` (195 MB of prompt text).
- No licence is asserted, so cite and do not redistribute.

### 5.4 whitebadlabs (rank 5)

`np.load(hf_hub_download("whitebadlabs/moe-routing-traces",
"qwen36/qwen36_v1.npz", repo_type="dataset"))` then `ids[f"ids_{r}_prefill"]` and
`ids[f"ids_{r}_decode"]`, with `r` and the row counts from the matching `.json`. Whole
files only make sense here (186 to 461 MB per model).

### 5.5 OLMoE checkpoints (rank 6b, the only complement to FLAME)

- `allenai/analysis_olmoe`: `c4_results_5000.jsonl`, `c4_results_120000.jsonl`,
  `c4_results_245000.jsonl`, `c4_results_490000.jsonl`, `c4_results.jsonl`, 397 MB
  each. **[V]**
- One JSON object per line, about 1.07 MB: `input_ids` (2,048 ints),
  `predicted_token_ids` (2,048 ints), `exp_ids` with shape `[2048 tokens][8 picks][16
  layers]`, ids 0..63. For every token each of the 16 layer columns holds 8 distinct
  experts (checked on 739 tokens). **[V]** About 372 lines per file. **[E]**
- Parse a line with `np.asarray(d["exp_ids"], np.uint8).transpose(0, 2, 1)` to get
  `[token, layer, pick]`. Stream the file line by line; a line needs a few tens of MB.
- This is inference over C4 at saved checkpoints, not a log of training batches.

### 5.6 FungAI (rank 7, only if batched flagship prefill with token ids is wanted)

- `data/<model>/<dataset>_p<NN>.jsonl`, plus `data/<model>/index.json` (3 to 5 MB)
  with `file`, `dataset`, `batch`, `batch_id`, `batch_size`, `prompt`, `completion`,
  `completion_tokens`, `n_forwards`, `n_traced_tokens`. **[V]**
- Each line is one forward pass: `forward`, `time`, `tokens` = `{batch_id[], position[],
  token_id[], phase[]}` with phase `prefill` or `decode`, and `layers[]` = `{layer,
  moe_idx, router ("hash" or "topk"), experts [[k ids] per token], weights, spec}`.
  Drop `spec` (look-ahead guesses, about 85% of the bytes) and the `hash` layers. **[V]**
- DeepSeek-V4-Flash: 230 prompts, 285,365 traced tokens, 6.8 GB; a few CNN and ShareGPT
  completions run to 20,000 tokens and dominate the count. **[V]**

## 6. Looked at and set aside

- Aggregate counts only, no token-level ids: `GindaChen/moe-routing-profiling-b200`
  (Qwen3-235B, prefill is a per-layer count vector **[V]**, decode part **[U]**),
  `whitebadlabs/moe-expert-hotmaps`, `unity4ar/glm-5.3-flash-arc-agi-3-expert-usage`,
  `tcclaviger/Qwen3.8-Flash-Next-expert-activation-map`, `core12345/MoE_top_experts`,
  `core12345/MoE_trace_analysis`. **[V]** from cards or listings.
- Too small: `carlosfelipe/moe-anywhere-routing-traces` (19k tokens, Qwen3.6-35B
  fine-tune), `mistrjirka/Predicting-Experts-for-MOE-Suite` (98k tokens, GLM-5.2 at
  2-bit), `kaushik-harsh-99/Qwen3.6-moe-routing-data-v1` (about 150k tokens **[E]**, no
  card), `tkj000/*` and `chaik3/*` pattern sets (Qwen1.5-MoE, deepseek-moe-16b). **[V]**
- Small model: `hanspeterlyngsoeraaschoujensen/phi-tiny-moe-fineweb-edu-topk-router-traces`
  (10M tokens of FineWeb-Edu, Phi-tiny-MoE, top-2, 32 layers, 12.5 GB). **[V]**
- Superseded: `hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-router-traces`
  (1.0M tokens with full logits, 26.6 GB). **[V]**
- Awkward to fetch: `satsder/qwen3.8-flash-next-routing-traces` (one 49 GB `.7z`, no
  licence), `AmanPriyanshu/GPT-OSS-20B-MoE-expert-activations` (11.6 GB of zips, decode
  only, gpt-oss-20b). **[V]**
- Not routing ids: `masterpieceexternal/*` (GPU power traces), `woongkk/s26-moe-expert-io-trace`
  (flash I/O of Qwen1.5-MoE on a phone), `DaizeDong/moe-routing-predictor-prompts`
  (prompts only; the routes of arXiv 2612.13265 are not released). **[V]**
- Papers with no trace release found **[U]**: SpecMD (arXiv 2602.03921), "Not All Models
  Suit Expert Offloading" (2505.16056, code only), "Reproducible Evaluation of MoE Expert
  Caching" (2608.07911, the repo states raw routing traces are excluded), 2511.05814
  (Mixtral, one prompt), LAER-MoE, Pro-Prophet, SmartMoE, "Prediction Is All MoE Needs"
  (per-expert loads, not token-level). No hit for SwiftMoE, MoE-Beyond, EdgeMoE,
  MoE-Infinity, HOBBIT or Fate trace data.

## 7. How the search was done

- Hugging Face dataset search API with about 70 terms (routing trace, expert selection,
  moe trace, expert activation, router logits, expert usage, moe routing, expert traces,
  topk router, moe_patterns, expert cache, and variants); file trees and cards of about
  45 repos.
- Web search and page fetches for the papers named above.
- Model repos checked to exist on the Hub: `Qwen/Qwen3.8-Flash-Next`,
  `deepseek-ai/DeepSeek-V4-Pro`, `deepseek-ai/DeepSeek-V4.1-Flash-1214`,
  `zai-org/GLM-5.3-Flash`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.5-35B-A3B`,
  `nebius/SWE-rebench-openhands-Qwen3-30B-A3B`. **[V]** An exact `DeepSeek-V4-Flash`
  repo name was not confirmed. **[U]**
- Not checked: GitHub release assets and Zenodo records beyond the ones named, and the
  internal structure of the RASMUS, werty1248 and ExpertFlowPredictor files.
- Helper scripts and listings are in
  `/tmp/claude-1000/s/012222478717/scratchpad/traces_survey/` (temporary).
