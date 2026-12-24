#!/usr/bin/env python3
"""Fetch FLAME-MoE routing traces (expert ids only) for selected row groups as int8 .npy."""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hfrange import HF, RangeFile

DATA = Path(__file__).resolve().parent / "data"
API = "https://huggingface.co/api/datasets/CMU-FLAME/FLAME-MoE-Traces/tree/main/"


def listdir(path):
    with urllib.request.urlopen(API + path) as r:
        return json.load(r)


def jobs():
    out = []
    for model, rgs_all, rg_extra, iters_keep in (
            ("flame-moe-1.7b", [0], {"layer_02": [1], "layer_10": [1]}, None),
            ("flame-moe-721m", [0], {}, {"iter_8800", "iter_8815"})):
        iters = sorted((e["path"].split("/")[-1] for e in listdir(f"{model}/actives") if e["type"] == "directory"),
                       key=lambda s: int(s.split("_")[1]))
        for it in iters:
            if iters_keep and it not in iters_keep:
                continue
            for f in listdir(f"{model}/actives/{it}"):
                layer = f["path"].split("/")[-1].removesuffix(".parquet")
                for rg in rgs_all + rg_extra.get(layer, []):
                    out.append((model, it, layer, rg))
    return out


def fetch(job):
    model, it, layer, rg = job
    dst = DATA / model / it / f"{layer}_rg{rg}.npy"
    if dst.exists():
        return 0, 0.0
    t0 = time.time()
    for attempt in range(4):
        try:
            f = RangeFile(HF + f"{model}/actives/{it}/{layer}.parquet")
            tab = pq.ParquetFile(f).read_row_group(rg, columns=["indices"])
            arr = np.asarray(tab.column("indices").combine_chunks().flatten().to_numpy(), dtype=np.int8).reshape(-1, 6)
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.save(dst.with_suffix(".tmp.npy"), arr)
            dst.with_suffix(".tmp.npy").rename(dst)
            return f.fetched, time.time() - t0
        except Exception as exc:  # noqa: BLE001
            err = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{job}: {err}")


def main():
    todo = jobs()
    print(f"{len(todo)} files", flush=True)
    t0, done, mb = time.time(), 0, 0.0
    with ThreadPoolExecutor(8) as pool:
        for fetched, _ in pool.map(fetch, todo):
            done += 1
            mb += fetched / 1e6
            if done % 25 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} files, {mb:.0f} MB, {time.time() - t0:.0f}s", flush=True)
    print("FETCH_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
