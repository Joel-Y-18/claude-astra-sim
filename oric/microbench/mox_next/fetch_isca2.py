#!/usr/bin/env python3
"""Stream the gated ISCA'26 routing traces (core12345/MoE_expert_selection_trace) and keep the
expert ids of a few MoE layers. Fork of ra_training/fetch_isca.py for a local machine:
  - sends the Hugging Face token saved by `hf auth login` (never printed);
  - takes only the largest files (longest prompts = most real prefill tokens per byte);
  - keeps a subset of layers, so the arrays stay small in memory and on disk.

Output: ra_training/data/isca2/<model>/{prefill,decode}.npy (tokens, layers, top-k) + meta.json.

Usage: fetch_isca2.py <deepseek-r1|kimi-k2|qwen3-235b> [--min-mb 2.5] [--max-gb 12] [--threads 6]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import get_token

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "ra_training" / "data"
RES = "https://huggingface.co/datasets/core12345/MoE_expert_selection_trace/resolve/main/"
MODELS = {"deepseek-r1": "cognitivecomputations/DeepSeek-R1-AWQ",
          "kimi-k2": "moonshotai/Kimi-K2-Thinking",
          "qwen3-235b": "Qwen/Qwen3-235B-A22B-FP8"}
AUTH = {"Authorization": "Bearer " + (get_token() or "")}
KEEP = 8  # layers kept, evenly spaced over the model's MoE layers


def fetch(path):
    for attempt in range(4):
        try:
            req = urllib.request.Request(RES + urllib.parse.quote(path), headers=AUTH)
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            pre = d[0]
            layers = sorted(int(k) for k, v in pre.items() if v is not None)
            if not layers:
                return path, None, None
            sel = [layers[i] for i in np.linspace(0, len(layers) - 1, KEEP).round().astype(int)]
            mats = [np.asarray(pre[str(l)], dtype=np.uint16) for l in sel]
            if mats[0].ndim != 2 or mats[0].shape[0] == 0:
                return path, None, None
            arr = np.stack(mats, axis=1)  # (prompt tokens, layers, top-k)
            dec = [np.stack([np.asarray(step[str(l)], dtype=np.uint16)[0] for l in sel], axis=0)
                   for step in d[1:] if all(step.get(str(l)) is not None for l in sel)]
            dec = np.stack(dec, axis=0) if dec else np.zeros((0,) + arr.shape[1:], dtype=np.uint16)
            return path, sel, (arr, dec)
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 ** attempt)
    return path, "error", repr(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--min-mb", type=float, default=2.5)
    ap.add_argument("--max-gb", type=float, default=12.0)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    listing = json.load(open(DATA / "isca_listing.json"))[MODELS[a.model]]
    files = sorted((x for x in listing if x[1] >= a.min_mb * 1e6), key=lambda x: -x[1])
    paths, tot = [], 0
    for p, s in files:
        if tot + s > a.max_gb * 1e9:
            break
        paths.append(p)
        tot += s
    print(f"{a.model}: {len(paths)} files, {tot / 1e9:.1f} GB to stream", flush=True)
    out = DATA / "isca2" / a.model
    out.mkdir(parents=True, exist_ok=True)
    chunks, dchunks, meta, errors, ref, t0, done = [], [], [], 0, None, time.time(), 0
    with ThreadPoolExecutor(a.threads) as pool:
        for path, layers, arr in pool.map(fetch, paths):
            done += 1
            if layers == "error":
                errors += 1
            elif layers is not None:
                ref = ref or layers
                if layers == ref:
                    meta.append({"path": path, "tokens": int(len(arr[0])), "decode_tokens": int(len(arr[1]))})
                    chunks.append(arr[0])
                    dchunks.append(arr[1])
            if done % 250 == 0 or done == len(paths):
                print(f"{done}/{len(paths)} queries, {sum(len(c) for c in chunks)} prefill + "
                      f"{sum(len(c) for c in dchunks)} decode tokens, {errors} errors, {time.time() - t0:.0f}s",
                      flush=True)
    data, ddata = np.concatenate(chunks, axis=0), np.concatenate(dchunks, axis=0)
    if data.max() < 256:
        data, ddata = data.astype(np.uint8), ddata.astype(np.uint8)
    off = np.cumsum([0] + [len(c) for c in chunks])
    doff = np.cumsum([0] + [len(c) for c in dchunks])
    for i, m in enumerate(meta):
        m["start"], m["decode_start"] = int(off[i]), int(doff[i])
    np.save(out / "prefill.npy", data)
    np.save(out / "decode.npy", ddata)
    (out / "meta.json").write_text(json.dumps({"model": MODELS[a.model], "moe_layers": ref,
                                               "top_k": int(data.shape[2]), "num_experts_seen": int(data.max()) + 1,
                                               "queries": meta, "errors": errors}))
    print(f"saved prefill {data.shape} and decode {ddata.shape} to {out}; ISCA_FETCH_DONE", flush=True)


if __name__ == "__main__":
    main()
