#!/usr/bin/env python3
"""Fetch a sample of real coding-agent routing traces of Qwen3-30B-A3B (128 experts, top-8,
48 MoE layers) with HTTP range requests, and store it in the isca2 layout.

Source (public, CC-BY-4.0):
  hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces
  outputs/full_length/{train,eval}/trajectory_<id>.pt : one OpenHands trajectory each
  (model nebius/SWE-rebench-openhands-Qwen3-30B-A3B, one teacher-forced pass, 19k-61k tokens).
Each .pt is an UNCOMPRESSED zip of a TensorDict. Member `data/7` is `topk_indices`: int16
little-endian, C-order [1, T, 48, 8], i.e. 768 bytes per token, ids 0..127 in descending router
weight order (`data/8` = the matching bfloat16 weights, `data/0` = input_ids int32 [1, T]).
Nothing is unpickled: the zip directory is parsed by hand and only the needed bytes are read.

Sample: the first --trajectories (768) entries of default_rng(SEED).permutation over the sorted
train+eval file list; from each, --windows (2) non-overlapping windows of --window (2,048)
consecutive tokens at random starts >= 6,000 (every trajectory starts with the same
5,998-token system prompt). A trajectory that is too short, or fails after retries, is replaced
by the next one of the permutation. 8 of the 48 layers are kept (np.linspace(0, 47, 8)).

Output, in ra_training/data/isca2/qwen3-30b-swe/ :
  prefill.npy  uint8 (tokens, 8 kept layers, top-8), windows concatenated in permutation order,
               the windows of one trajectory in ascending position
  decode.npy   uint8 (0, 8, 8)   (the dataset has no decode steps)
  meta.json    model, moe_layers, top_k, num_experts_seen, queries[], errors, note

Resumable: every finished trajectory is saved to --cache (default: the system temp dir), so a
re-run only fetches what is missing. The cache is deleted after a successful run unless
--keep-cache is given. Expected transfer: 1,536 windows * 2,048 * 768 B = 2.42 GB.

Usage:
  fetch_qwen30b.py --test          # format check on a few 256-token windows (about 1 MB)
  fetch_qwen30b.py                 # the bulk run, then the verification
  fetch_qwen30b.py --verify-only   # re-check the files already on disk
"""
import argparse
import json
import os
import shutil
import struct
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import HfApi, get_token

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "ra_training" / "data" / "isca2" / "qwen3-30b-swe"
REPO = "hanspeterlyngsoeraaschoujensen/qwen3-30b-a3b-swe-rebench-topk-router-traces"
MODEL = "nebius/SWE-rebench-openhands-Qwen3-30B-A3B"  # the traced model
SEED = 20261227
SKIP = 6000            # tokens [0, 5998) are the shared system prompt + tool definitions
N_LAYERS, TOP_K, N_EXPERTS = 48, 8, 128
ROW = N_LAYERS * TOP_K * 2                                    # 768 bytes per token (int16)
LAYERS = np.linspace(0, N_LAYERS - 1, 8).round().astype(int)  # [0 7 13 20 27 34 40 47]
AUTH = {"Authorization": "Bearer " + (get_token() or "")}     # sent to huggingface.co only


class BudgetExceeded(RuntimeError):
    pass


class TooShort(RuntimeError):
    pass


class Budget:
    """Counts body bytes received; aborts the run past a byte or a wall-time limit."""

    def __init__(self, max_bytes, max_seconds):
        self.max_bytes, self.max_seconds = max_bytes, max_seconds
        self.bytes, self.requests, self.t0 = 0, 0, time.time()
        self.lock = threading.Lock()

    def add(self, n):
        with self.lock:
            self.bytes += n
            self.requests += 1

    def check(self):
        if self.bytes > self.max_bytes:
            raise BudgetExceeded(f"transfer limit reached ({self.bytes / 1e9:.2f} GB)")
        if time.time() - self.t0 > self.max_seconds:
            raise BudgetExceeded(f"time limit reached ({(time.time() - self.t0) / 60:.1f} min)")


_tls = threading.local()


def session():
    """One keep-alive HTTP session per thread."""
    if getattr(_tls, "s", None) is None:
        _tls.s = requests.Session()
    return _tls.s


def resolve(path, rev, budget):
    """Hub URL of a file -> (URL to range-read, headers). The Hub answers with a redirect to a
    signed CDN URL; it is resolved once per file and the token is not sent to the CDN host."""
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{urllib.parse.quote(path)}"
    for _ in range(5):
        budget.check()
        with session().get(url, headers={**AUTH, "Range": "bytes=0-0"}, allow_redirects=False,
                           timeout=(15, 60), stream=True) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                budget.add(0)
                url = urllib.parse.urljoin(url, r.headers["Location"])
                if urllib.parse.urlparse(url).netloc == "huggingface.co":
                    continue                      # same host (e.g. a renamed repo): keep the token
                return url, {}
            if r.status_code == 206:              # served by the Hub itself
                budget.add(len(r.content))
                return url, AUTH
            raise IOError(f"HTTP {r.status_code} on resolve")
    raise IOError("too many redirects")


def rget(url, hdr, a, b, budget):
    """Bytes [a, b] of a URL. The body is only read if the server honours the range."""
    budget.check()
    with session().get(url, headers={**hdr, "Range": f"bytes={a}-{b}"}, timeout=(15, 120),
                       stream=True) as r:
        if r.status_code != 206:
            raise IOError(f"HTTP {r.status_code} on range read")
        data = r.content
    budget.add(len(data))
    if len(data) != b - a + 1:
        raise IOError(f"short read: {len(data)} of {b - a + 1} bytes")
    return data


def zip_members(url, hdr, size, budget):
    """Central directory of the (stored, non-zip64) archive -> {member: (local header offset, size)}."""
    n = min(size, 4096)                           # the directory of the 15 members is < 2 kB
    tail = rget(url, hdr, size - n, size - 1, budget)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise IOError("no zip end-of-central-directory record")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off < size - n or cd_off == 0xFFFFFFFF:
        raise IOError("central directory outside the tail read (or zip64)")
    cd = tail[cd_off - (size - n):][:cd_size]
    p, ent = 0, {}
    while cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csize, usize, nlen, elen, clen = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode().split("/", 1)[1]   # drop the archive prefix
        if method != 0 or csize != usize:
            raise IOError(f"member {name} is compressed")
        ent[name] = (lho, usize)
        p += 46 + nlen + elen + clen
    return ent


def data_offset(url, hdr, lho, budget):
    """Offset of a member's bytes: after its 30-byte local header, name and (alignment) extra."""
    nlen, elen = struct.unpack("<HH", rget(url, hdr, lho + 26, lho + 29, budget))
    return lho + 30 + nlen + elen


def open_traj(path, size, rev, budget):
    """-> (url, headers, members, T, byte offset of topk_indices)."""
    url, hdr = resolve(path, rev, budget)
    ent = zip_members(url, hdr, size, budget)
    usize = ent["data/7"][1]
    T = ent["data/0"][1] // 4                     # input_ids int32 [1, T]
    # data/7 must be the int16 [1, T, 48, 8] index tensor and data/8 its bf16 weights
    if usize != T * ROW or ent["data/8"][1] != usize:
        raise IOError(f"unexpected member sizes (T={T}, data/7={usize})")
    return url, hdr, ent, T, data_offset(url, hdr, ent["data/7"][0], budget)


def read_ids(url, hdr, off, start, n, budget):
    """Expert ids of tokens [start, start+n) -> uint8 [n, kept layers, 8], validated."""
    raw = rget(url, hdr, off + start * ROW, off + (start + n) * ROW - 1, budget)
    ids = np.frombuffer(raw, "<i2").reshape(n, N_LAYERS, TOP_K)[:, LAYERS, :]
    if ids.min() < 0 or ids.max() >= N_EXPERTS:
        raise IOError(f"expert id out of range [{ids.min()}, {ids.max()}]")
    if (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
        raise IOError("repeated expert id within one top-8")
    return ids.astype(np.uint8)


def window_starts(T, u, n_win, win):
    """n_win non-overlapping windows in [SKIP, T): uniform over all ordered placements."""
    free = T - SKIP - n_win * win                 # tokens left over once the windows are placed
    if free < 0:
        raise TooShort(str(T))
    gaps = np.sort(np.floor(u * (free + 1)).astype(np.int64))
    return [int(SKIP + g + i * win) for i, g in enumerate(gaps)]


def fetch_traj(path, size, u, args, rev, budget):
    """One trajectory -> ('ok' | 'short' | 'error', info). Result cached in args.cache."""
    cf = Path(args.cache) / (Path(path).parent.name + "_" + Path(path).stem + ".npz")
    if cf.exists():
        return "ok", str(cf)
    err = None
    for attempt in range(4):
        try:
            url, hdr, _, T, off = open_traj(path, size, rev, budget)
            starts = window_starts(T, u, args.windows, args.window)
            ids = np.stack([read_ids(url, hdr, off, s, args.window, budget) for s in starts])
            tmp = cf.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                np.savez(f, ids=ids, starts=np.asarray(starts, dtype=np.int64), T=T)
            os.replace(tmp, cf)
            return "ok", str(cf)
        except BudgetExceeded:
            raise
        except TooShort as exc:
            return "short", str(exc)
        except Exception as exc:  # noqa: BLE001  (network errors, bad sizes, bad ids)
            err = exc
            time.sleep(2 ** attempt)
    # the exception text can hold a signed URL, so only its type is reported
    return "error", type(err).__name__ + (": " + str(err) if isinstance(err, IOError) and
                                           not isinstance(err, requests.RequestException) else "")


def list_files(cache):
    """Pinned revision and the sorted (path, size) list of all trajectories (train + eval)."""
    api = HfApi()
    rev = api.dataset_info(REPO).sha
    lf = Path(cache) / f"files_{rev}.json"
    if lf.exists():
        return rev, [tuple(x) for x in json.loads(lf.read_text())]
    files = sorted((f.path, f.size) for split in ("train", "eval")
                   for f in api.list_repo_tree(REPO, f"outputs/full_length/{split}",
                                               repo_type="dataset", revision=rev)
                   if f.path.endswith(".pt"))
    lf.write_text(json.dumps(files))
    return rev, files


def test(args, rev, files, perm, budget):
    """Format check on a few small windows: id range, distinct ids, order = descending weight."""
    for pos in range(3):
        path, size = files[perm[pos]]
        url, hdr, ent, T, off = open_traj(path, size, rev, budget)
        n, start = 256, SKIP + 1000 * pos
        ids = read_ids(url, hdr, off, start, n, budget)
        poff = data_offset(url, hdr, ent["data/8"][0], budget)
        raw = rget(url, hdr, poff + start * ROW, poff + (start + n) * ROW - 1, budget)
        # bfloat16 = the upper 16 bits of a float32
        w = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        w = w.reshape(n, N_LAYERS, TOP_K)
        print(f"{path}: size={size} T={T} members={len(ent)} ids{ids.shape} {ids.dtype} "
              f"range=[{ids.min()},{ids.max()}] weights non-increasing="
              f"{bool((np.diff(w, axis=-1) <= 0).all())} strictly={float((np.diff(w, axis=-1) < 0).mean()):.3f} "
              f"row sum=[{w.sum(-1).min():.3f},{w.sum(-1).max():.3f}]")
        print("  first token, layer 0: ids", ids[0, 0].tolist(), "weights", np.round(w[0, 0], 3).tolist())
    print(f"test transfer: {budget.bytes} bytes in {budget.requests} requests")


def verify(out):
    """Shape, dtype, id range, distinctness, per-layer popularity skew, set repeat rate."""
    meta = json.loads((out / "meta.json").read_text())
    a = np.load(out / "prefill.npy", mmap_mode="r")
    d = np.load(out / "decode.npy")
    q = meta["queries"]
    print(f"prefill.npy shape={a.shape} dtype={a.dtype}  decode.npy shape={d.shape} dtype={d.dtype}")
    print(f"queries={len(q)} trajectories={len({x['path'] for x in q})} "
          f"tokens={sum(x['tokens'] for x in q)} rows contiguous="
          f"{all(x['start'] == i * x['tokens'] for i, x in enumerate(q))} "
          f"min window_start={min(x['window_start'] for x in q)}")
    lo, hi, distinct = 255, 0, True
    counts = np.zeros((a.shape[1], 256), dtype=np.int64)
    same = total = 0
    win = q[0]["tokens"]                          # all windows have the same length
    for s in range(0, a.shape[0], 64 * win):      # 64 windows (8 MB) at a time
        c = np.asarray(a[s:s + 64 * win])
        lo, hi = min(lo, int(c.min())), max(hi, int(c.max()))
        cs = np.sort(c, axis=-1)
        distinct &= bool((np.diff(cs, axis=-1) > 0).all())
        for l in range(c.shape[1]):
            counts[l] += np.bincount(c[:, l].ravel(), minlength=256)
        w = cs[:, 3].reshape(-1, win, c.shape[2])  # kept layer 3, compared inside a window only
        same += int((w[:, 1:] == w[:, :-1]).all(-1).sum())
        total += w.shape[0] * (win - 1)
    counts = counts[:, :N_EXPERTS]
    skew = counts.max(1) / counts.mean(1)
    print(f"id range=[{lo},{hi}]  num_experts_seen(meta)={meta['num_experts_seen']}  "
          f"8 distinct ids per (token, layer)={distinct}")
    print("per-layer popularity skew max/mean:",
          " ".join(f"L{l}={s:.2f}" for l, s in zip(meta["moe_layers"], skew)),
          f" (experts never chosen: {int((counts == 0).sum())})")
    print(f"kept layer 3 (L{meta['moe_layers'][3]}): top-8 set identical to the previous "
          f"token's = {same / total:.4f} ({same}/{total})")
    return a.shape == (len(q) * win, len(LAYERS), TOP_K) and a.dtype == np.uint8 and hi < N_EXPERTS and distinct


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trajectories", type=int, default=768)
    ap.add_argument("--windows", type=int, default=2, help="windows per trajectory")
    ap.add_argument("--window", type=int, default=2048, help="tokens per window")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-gb", type=float, default=4.0, help="abort past this transfer")
    ap.add_argument("--max-min", type=float, default=40.0, help="abort past this wall time")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "fetch_qwen30b_cache"))
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        raise SystemExit(0 if verify(OUT) else 1)

    Path(args.cache).mkdir(parents=True, exist_ok=True)
    budget = Budget(args.max_gb * 1e9, args.max_min * 60)
    rev, files = list_files(args.cache)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(files))            # trajectory order
    u = rng.random((len(files), args.windows))    # window placement of the i-th of that order
    print(f"{REPO}@{rev[:12]}: {len(files)} trajectories, {sum(s for _, s in files) / 1e9:.1f} GB; "
          f"kept layers {LAYERS.tolist()}", flush=True)
    if args.test:
        return test(args, rev, files, perm, budget)

    # Rounds: the first N of the permutation, then as many more as were skipped or failed.
    res, nxt, errors, short = {}, 0, 0, 0
    try:
        with ThreadPoolExecutor(args.threads) as ex:
            while nxt < len(files):
                need = args.trajectories - sum(r[0] == "ok" for r in res.values())
                if need <= 0:
                    break
                batch = range(nxt, min(nxt + need, len(files)))
                nxt = batch.stop
                futs = {ex.submit(fetch_traj, *files[perm[i]], u[i], args, rev, budget): i for i in batch}
                try:
                    for k, f in enumerate(as_completed(futs), 1):
                        i = futs[f]
                        res[i] = f.result()
                        if res[i][0] != "ok":
                            errors += res[i][0] == "error"
                            short += res[i][0] == "short"
                            print(f"  {res[i][0]}: {files[perm[i]][0]} ({res[i][1]})", flush=True)
                        if k % 32 == 0 or k == len(futs):
                            el = time.time() - budget.t0
                            print(f"{len(res)} trajectories, {budget.bytes / 1e6:.0f} MB, {el:.0f} s, "
                                  f"{budget.bytes / 1e6 / max(el, 1e-9):.1f} MB/s", flush=True)
                except BudgetExceeded:
                    for f in futs:
                        f.cancel()
                    raise
    except BudgetExceeded as exc:
        print(f"STOPPED: {exc}; {sum(r[0] == 'ok' for r in res.values())} trajectories are cached in "
              f"{args.cache}, re-run to resume. Nothing was written to {OUT}.", flush=True)
        raise SystemExit(3)
    sel = [i for i in sorted(res) if res[i][0] == "ok"][:args.trajectories]
    wall = time.time() - budget.t0
    print(f"fetched {len(sel)} trajectories: {budget.bytes} bytes in {budget.requests} requests, "
          f"{wall:.0f} s, errors={errors}, too short={short}", flush=True)
    if len(sel) < args.trajectories:
        print("NOT ENOUGH trajectories; nothing written.")
        raise SystemExit(2)

    # Assemble in permutation order through a memory map (peak memory stays small).
    OUT.mkdir(parents=True, exist_ok=True)
    total = len(sel) * args.windows * args.window
    tmp = OUT / "prefill.tmp.npy"
    pre = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total, len(LAYERS), TOP_K))
    queries, row, top = [], 0, 0
    for i in sel:
        with np.load(res[i][1]) as z:
            ids, starts = z["ids"], z["starts"]
        for w in range(args.windows):
            pre[row:row + args.window] = ids[w]
            queries.append({"path": files[perm[i]][0], "window_start": int(starts[w]), "start": row,
                            "tokens": args.window, "decode_start": 0, "decode_tokens": 0})
            row += args.window
        top = max(top, int(ids.max()))
    pre.flush()
    del pre
    os.replace(tmp, OUT / "prefill.npy")
    np.save(OUT / "decode.npy", np.zeros((0, len(LAYERS), TOP_K), dtype=np.uint8))
    note = (f"top-8 ids are in dataset order = descending router weight; {args.windows} non-overlapping "
            f"{args.window}-token windows per trajectory at random starts >= {SKIP} (shared 5,998-token "
            f"system prompt excluded), trajectories = first {len(sel)} usable of default_rng({SEED})"
            f".permutation over the sorted train+eval file list, windows stored in that order; all rows "
            f"are one teacher-forced full-sequence pass (no decode steps); source dataset {REPO}@{rev}")
    meta = {"model": MODEL, "moe_layers": LAYERS.tolist(), "top_k": TOP_K, "num_experts_seen": top + 1,
            "queries": queries, "errors": int(errors), "note": note}
    (OUT / "meta.json").write_text(json.dumps(meta))
    print(f"wrote {OUT}: prefill {total} tokens, {len(queries)} windows", flush=True)
    ok = verify(OUT)
    if ok and not args.keep_cache:
        shutil.rmtree(args.cache, ignore_errors=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
