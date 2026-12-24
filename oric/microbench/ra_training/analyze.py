#!/usr/bin/env python3
"""Summarise the across-iteration MoX study (results/*.json) and diagnose the bottleneck."""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_rounds as tr  # noqa: E402

RES = HERE / "results"
ETAS = ("0.05", "0.25", "1.0")
COLLAPSE = {3300, 4400}           # FLAME-1.7B checkpoint with collapsed routing, and the one after
SHORT = {11029, 8815}             # checkpoints 29 / 15 iterations after the previous one


def load(model):
    out = defaultdict(dict)
    for f in sorted(glob.glob(str(RES / f"{model}_layer_*_G*_T4096.json"))):
        d = json.load(open(f))
        out[d["G"]][d["layer"]] = d["rows"]
    return out


def category(rows, i):
    r = rows[i]
    if i == 0:
        return None                # first round: round-based == static by construction
    if r["ckpt"] in COLLAPSE:
        return "collapse"
    if r["ckpt"] in SHORT:
        return "short gap"
    return "jump" if r["batch"] == 0 else "within"


def summarise(model):
    data = load(model)
    print(f"\n### {model}: ratio of max link load to fixed-weight MoX (median over rounds; mean; "
          f"share of rounds better than fixed)")
    for G, layers in sorted(data.items()):
        cats = defaultdict(lambda: defaultdict(list))
        static_floor = []
        for layer, rows in layers.items():
            for i, r in enumerate(rows):
                static_floor.append(r["static_max"] / r["floor"])
                c = category(rows, i)
                if c is None:
                    continue
                for key in ["round_" + e + "_max" for e in ETAS] + ["incall4_static_max", "incall4_round_max"]:
                    for cc in (c, "all"):
                        cats[cc][key].append(r[key] / r["static_max"])
        print(f"G={G}: {len(layers)} layers, {sum(len(v) for v in layers.values())} rounds; fixed MoX / floor "
              f"median {np.median(static_floor):.3f}")
        head = ["eta 0.05", "eta 0.25", "eta 1.0", "4 in-call (fixed)", "4 in-call (eta .05)"]
        print("  " + f"{'category':10s} {'n':>4s} | " + " | ".join(f"{h:>22s}" for h in head))
        for c in ("within", "jump", "short gap", "collapse", "all"):
            if c not in cats:
                continue
            cells = []
            for key in ["round_" + e + "_max" for e in ETAS] + ["incall4_static_max", "incall4_round_max"]:
                v = np.array(cats[c][key])
                cells.append(f"{np.median(v):.3f} {v.mean():.3f} {100 * (v < 1).mean():3.0f}%")
            print("  " + f"{c:10s} {len(cats[c][key]):4d} | " + " | ".join(f"{x:>22s}" for x in cells))
    return data


def forced_direct_diagnosis(model="flame-moe-1.7b", ckpt=11029, batch=3, layers=("layer_02", "layer_10", "layer_18")):
    """Share of the busiest link that is forced: a destination adjacent to the source is always sent over
    the direct link by V5.5, whatever the weights. max_a forced_a is a floor no weight table can beat."""
    print(f"\n### Forced direct traffic ({model}, checkpoint {ckpt}, batch {batch})")
    for G in (32, 64):
        net = tr.Net(G, 4)
        prior = tr.uniform_prior(net)
        for layer in layers:
            ids = np.load(tr.DATA / model / f"iter_{ckpt:04d}" / f"{layer}_rg0.npy")
            picks = ids[batch * G * 4096:(batch + 1) * G * 4096].astype(np.int32).reshape(G, 4096, tr.K)
            gpus = picks // net.epg
            forced = np.zeros((G, G))
            nb = np.zeros((G, G), dtype=bool)
            nb[net.us, net.vs] = True
            for s in range(G):
                dest = np.zeros((4096, G), dtype=bool)
                dest[np.arange(4096)[:, None], gpus[s]] = True
                dest[:, s] = False
                forced[s] += (dest & nb[s][None, :]).sum(axis=0)
            L = net.mox_loads(picks, prior)
            a = int(np.argmax(L))
            u, v = net.us[a], net.vs[a]
            print(f"G={G} {layer}: busiest link {u}->{v} carries {L[a]:.0f} copies, of which forced direct "
                  f"{forced[u, v]:.0f} ({100 * forced[u, v] / L[a]:.0f}%); max forced over all links "
                  f"{forced.max():.0f}; mean link load {L.mean():.0f}")


if __name__ == "__main__":
    summarise("flame-moe-1.7b")
    summarise("flame-moe-721m")
    calib = RES / "calib_721m_layer06.json"
    if calib.exists():
        print("\n### LP optimum brackets (dedicated 48-round exact MWU on one batch)")
        for r in json.loads(calib.read_text()):
            print(f"G={r['G']} {r['model']} {r['layer']} ckpt {r['ckpt']}/{r['batch']}: optimum in "
                  f"[{r['lb']:.0f}, {r['frac_ub']:.0f}]; fixed MoX {r['static']:.0f} = {r['static'] / r['frac_ub']:.2f}-"
                  f"{r['static'] / r['lb']:.2f}x optimum")
    forced_direct_diagnosis()
