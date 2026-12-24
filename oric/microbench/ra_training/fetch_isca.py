#!/usr/bin/env python3
"""Stream the gated ISCA'26 routing traces (core12345/MoE_expert_selection_trace) and keep the expert ids
of every MoE layer: data/isca/<model>/{prefill,decode}.npy with shape (tokens, layers, top-k), uint8,
plus per-query offsets. The proxy injects the Hugging Face token."""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = "https://huggingface.co/datasets/core12345/MoE_expert_selection_trace/resolve/main/"
MODELS = {"deepseek-r1": "cognitivecomputations/DeepSeek-R1-AWQ"}


def fetch(path):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(RES + urllib.parse.quote(path), timeout=120) as r:
                d = json.loads(r.read())
            pre = d[0]
            layers = sorted((int(k) for k, v in pre.items() if v is not None))
            mats = [np.asarray(pre[str(l)], dtype=np.uint8) for l in layers]
            if not mats or mats[0].ndim != 2 or mats[0].shape[0] == 0:
                return path, None, None
            arr = np.stack(mats, axis=1)  # (prompt tokens, layers, top-k)
            dec = [np.stack([np.asarray(step[str(l)], dtype=np.uint8)[0] for l in layers], axis=0)
                   for step in d[1:] if all(step.get(str(l)) is not None for l in layers)]
            dec = np.stack(dec, axis=0) if dec else np.zeros((0,) + arr.shape[1:], dtype=np.uint8)
            return path, layers, (arr, dec)
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 ** attempt)
    return path, "error", repr(err)


def main(model_key):
    listing = json.load(open(HERE / "data" / "isca_listing.json"))[MODELS[model_key]]
    out = HERE / "data" / "isca" / model_key
    out.mkdir(parents=True, exist_ok=True)
    paths = [p for p, _ in listing]
    chunks, dchunks, meta, errors, layers_ref, t0, done = [], [], [], 0, None, time.time(), 0
    with ThreadPoolExecutor(6) as pool:
        for path, layers, arr in pool.map(fetch, paths):
            done += 1
            if layers == "error":
                errors += 1
            elif layers is not None:
                if layers_ref is None:
                    layers_ref = layers
                if layers == layers_ref:
                    pre_arr, dec_arr = arr
                    meta.append({"path": path, "tokens": int(len(pre_arr)), "decode_tokens": int(len(dec_arr))})
                    chunks.append(pre_arr)
                    dchunks.append(dec_arr)
            if done % 1000 == 0 or done == len(paths):
                ntok = sum(len(c) for c in chunks)
                ndec = sum(len(c) for c in dchunks)
                print(f"{done}/{len(paths)} queries, {ntok} prefill + {ndec} decode tokens, {errors} errors, "
                      f"{time.time() - t0:.0f}s",
                      flush=True)
    data = np.concatenate(chunks, axis=0)
    ddata = np.concatenate(dchunks, axis=0)
    offsets = np.cumsum([0] + [len(c) for c in chunks])
    doffsets = np.cumsum([0] + [len(c) for c in dchunks])
    for i, m in enumerate(meta):
        m["start"] = int(offsets[i])
        m["decode_start"] = int(doffsets[i])
    np.save(out / "prefill.npy", data)
    np.save(out / "decode.npy", ddata)
    (out / "meta.json").write_text(json.dumps({"model": MODELS[model_key], "moe_layers": layers_ref,
                                               "top_k": int(data.shape[2]), "queries": meta, "errors": errors}))
    print(f"saved prefill {data.shape} and decode {ddata.shape} to {out}; ISCA_FETCH_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "deepseek-r1")
