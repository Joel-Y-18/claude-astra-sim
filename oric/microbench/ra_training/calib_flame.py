#!/usr/bin/env python3
"""LP-optimum brackets for FLAME-1.7B at the last checkpoint (11029, batch 3), via calib.calibrate
(dedicated 48-round exact-oracle MWU: certified dual lower bound and fractional upper bound)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib  # noqa: E402

out = HERE / "results" / "calib_flame17b_11029_b3.json"
done = json.loads(out.read_text()) if out.exists() else {}
for G, layers in ((32, ["layer_02", "layer_06", "layer_10", "layer_12", "layer_14", "layer_18"]),
                  (64, ["layer_02", "layer_06", "layer_10", "layer_14"])):
    for layer in layers:
        key = f"{layer}_G{G}"
        if key in done:
            continue
        r = calib.calibrate("flame-moe-1.7b", layer, G, 11029, 3)
        done[key] = r
        out.write_text(json.dumps(done, indent=1))
        print(f"{key}: optimum in [{r['lb']:.0f}, {r['frac_ub']:.0f}], MoX fixed {r['static']:.0f}", flush=True)
print("CALIB_FLAME_DONE", flush=True)
