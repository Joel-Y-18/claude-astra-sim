#!/usr/bin/env python3
"""Summarise RA-Steiner-across-iterations results against MoX (same batches, from train_rounds.py).

Usage: ra_summary.py [results subdirectory, default ra_across] [--skip N warm-up rounds, default 4]
Prints per (layer, G): median RA/MoX-fixed for each H, win rate, RA/MoX-eta1, MoX/floor, RA copies/MoX copies.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subdir", nargs="?", default="ra_across")
    ap.add_argument("--skip", type=int, default=4)
    args = ap.parse_args()
    for f in sorted(glob.glob(str(HERE / "results" / args.subdir / "*.json"))):
        a = json.load(open(f))
        base = HERE / "results" / Path(f).name
        b = {(r["ckpt"], r["batch"]): r for r in json.load(open(base))["rows"]}
        rows = a["rows"][args.skip:]
        st = np.array([b[(r["ckpt"], r["batch"])]["static_max"] for r in rows])
        e1 = np.array([b[(r["ckpt"], r["batch"])]["round_1.0_max"] for r in rows])
        fl = np.array([b[(r["ckpt"], r["batch"])]["floor"] for r in rows])
        cs = np.array([b[(r["ckpt"], r["batch"])]["static_copies"] for r in rows])
        parts = [f"{a['layer']} G{a['G']}"]
        for H in a["H"]:
            m = np.array([r[f"rs_H{H}_max"] for r in rows])
            c = np.array([r[f"rs_H{H}_copies"] for r in rows])
            parts.append(f"H{H}: /MoX {np.median(m / st):.3f} win {np.mean(m < st):.0%} /MoX-eta1 {np.median(m / e1):.3f}"
                         f" copies {np.median(c / cs):.3f}")
        parts.append(f"MoX/floor {np.median(st / fl):.2f}")
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
