#!/usr/bin/env python3
"""Summarise results/bc: per (dataset, layer, G), medians over calls 1.. of each method's max load
relative to MoX-fixed and to the certified lower bound LB = max(floor, B's shadow dual bound); win
rates vs MoX with per-call updates; and ratios to the dedicated LP-optimum brackets where available."""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
M = ["mox_fixed_max", "mox_0.25_max", "mox_1.0_max", "B_max", "C_max"]
NAMES = ["MoX", "MoX.25", "MoX1", "B", "C"]


def calib_rows():
    out = {}
    f = HERE / "results" / "calib_flame17b_11029_b3.json"
    if f.exists():
        for k, r in json.loads(f.read_text()).items():
            layer, G = k.rsplit("_G", 1)
            out[("flame", layer, int(G), "11029/3")] = (r["lb"], r["frac_ub"])
    for f in glob.glob(str(HERE / "results" / "isca" / "calib_deepseek-r1_context_G*_T2048.json")):
        G = int(f.split("_G")[1].split("_")[0])
        for layer, r in json.loads(Path(f).read_text()).items():
            out[("isca", layer, G, str(r["batch"]))] = (r["lb"], r["frac_ub"])
    return out


def main():
    cal = calib_rows()
    for f in sorted(glob.glob(str(HERE / "results" / "bc" / "*.json"))):
        d = json.loads(Path(f).read_text())
        rows = d["rows"][1:]
        a = {k: np.array([r[k] for r in rows]) for k in M if k in rows[0]}
        lb = np.maximum(np.array([r["floor"] for r in rows]), np.array([r.get("lb_dual", 0.0) for r in rows]))
        fx = a["mox_fixed_max"]
        best_round = np.minimum(a["mox_0.25_max"], a["mox_1.0_max"])
        parts = [f"{d['dataset']} {d['layer']} G{d['G']} n={len(rows)}"]
        parts.append("vsMoX " + " ".join(f"{n} {np.median(a[k] / fx):.3f}" for k, n in zip(M, NAMES) if k in a and k != "mox_fixed_max"))
        parts.append("vsLB " + " ".join(f"{n} {np.median(a[k] / lb):.2f}" for k, n in zip(M, NAMES) if k in a))
        parts.append("win(B<bestMoX) " + (f"{np.mean(a['B_max'] < best_round):.0%}" if "B_max" in a else "-"))
        for r in d["rows"]:
            key = (d["dataset"], str(d["layer"]), d["G"], r["label"])
            if key in cal:
                lo, hi = cal[key]
                parts.append(f"OPT[{lo:.0f},{hi:.0f}] " + " ".join(f"{n} {r[k] / hi:.2f}-{r[k] / lo:.2f}" for k, n in zip(M, NAMES) if k in r))
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
