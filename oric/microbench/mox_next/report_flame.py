#!/usr/bin/env python3
"""FLAME suite table: MoX vs MoX-T vs the earlier B (exact oracle), relative to certified bounds.
Medians over calls 4..43 of load / LB (LB = max(in-degree floor, LP dual of the committed B study)),
and the last call (checkpoint 11029, batch 3) relative to its dedicated optimum bracket."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "ra_training" / "results"
calib = json.loads((REF / "calib_flame17b_11029_b3.json").read_text())
print("| GPUs | Layer | MoX fixed | MoX η=0.25 | MoX η=1 | B exact (earlier) | **MoX-T** | MoX-T, HL planner | MoX-T ÷ MoX fixed | last call ÷ optimum: MoX fixed | MoX-T |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
agg = {}
for G in (32, 64):
    for layer in ("layer_02", "layer_06", "layer_10", "layer_12", "layer_14", "layer_18"):
        f = HERE / "results" / f"flame_{layer}_G{G}_T4096_expander{G}_suite.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())["rows"]
        ref = {r["call"]: r for r in json.loads((REF / "bc" / f"flame_{layer}_G{G}_T4096.json").read_text())["rows"]}
        lb = [max(r["floor"], ref[r["call"]]["lb_dual"]) for r in rows]
        med = lambda key, src=None: float(np.median([(src[r["call"]] if src else r)[key] / l for r, l in list(zip(rows, lb))[4:]]))
        c = calib[f"{layer}_G{G}"]
        last = rows[-1]
        cells = [med("mox_max"), med("moxu0.25_max"), med("moxu1_max"), med("B_max", ref), med("MT_max")]
        hl = med("MThl_max") if "MThl_max" in rows[-1] else float("nan")
        ratio = float(np.median([r["MT_max"] / r["mox_max"] for r in rows[4:]]))
        for k, v in zip(("mox", "moxu0.25", "moxu1", "B", "MT", "ratio", "hl"), cells + [ratio, hl]):
            agg.setdefault((G, k), []).append(v)
        print(f"| {G} | {layer[-2:]} | " + " | ".join(f"{x:.2f}" for x in cells[:4]) + f" | **{cells[4]:.2f}** | {hl:.2f} | {ratio:.2f} | "
              f"{last['mox_max'] / c['frac_ub']:.2f}–{last['mox_max'] / c['lb']:.2f} | {last['MT_max'] / c['frac_ub']:.2f}–{last['MT_max'] / c['lb']:.2f} |")
for G in (32, 64):
    if (G, "MT") in agg:
        print(f"| {G} | mean | " + " | ".join(f"{np.mean(agg[(G, k)]):.2f}" for k in ("mox", "moxu0.25", "moxu1", "B")) +
              f" | **{np.mean(agg[(G, 'MT')]):.2f}** | {np.mean(agg[(G, 'hl')]):.2f} | {np.mean(agg[(G, 'ratio')]):.2f} | | |")
