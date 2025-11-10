#!/usr/bin/env python3
import argparse
import re
from collections import defaultdict


def parse_bw_lines(log_path: str):
    # Patterns emitted by Statistics::dump_parallelism_bw_timeseries()
    # Example (with logger prefix): [ts] [statistics] [info] DP_BW,sys[0] bins(ns->bytes/ns): 0:123.45 10000:67.89 ...
    pat = re.compile(r"(DP_BW|PP_BW|TP_BW),sys\[(\d+)\] bins\(ns->bytes/ns\):\s*(.*)$")
    series = {"DP_BW": defaultdict(float), "PP_BW": defaultdict(float), "TP_BW": defaultdict(float)}
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = pat.search(line)
            if not m:
                continue
            label, sys_id, rest = m.groups()
            for token in rest.split():
                if ":" not in token:
                    continue
                t_str, v_str = token.split(":", 1)
                try:
                    t = int(t_str)
                    v = float(v_str)
                except ValueError:
                    continue
                series[label][t] += v  # sum across systems
    return series


def to_vectors(series):
    # Get all unique timestamps
    all_ticks = set()
    for s in series.values():
        all_ticks.update(s.keys())
    
    if not all_ticks:
        return [], [], [], []
    
    # Fill in missing 10us intervals to avoid false interpolation
    min_tick = min(all_ticks)
    max_tick = max(all_ticks)
    bin_size = 10000  # 10 microseconds
    
    # Create complete timeline with all 10us intervals
    complete_ticks = []
    t = min_tick
    while t <= max_tick:
        complete_ticks.append(t)
        t += bin_size
    
    # Fill in values, defaulting to 0 for missing timestamps
    dp = [series["DP_BW"].get(t, 0.0) for t in complete_ticks]
    pp = [series["PP_BW"].get(t, 0.0) for t in complete_ticks]
    tp = [series["TP_BW"].get(t, 0.0) for t in complete_ticks]
    
    return complete_ticks, dp, pp, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_path", help="Path to simulation log file")
    ap.add_argument("--out", help="Optional CSV output path")
    ap.add_argument("--png", help="Optional path to save a PNG plot")
    ap.add_argument("--svg", help="Optional path to save an SVG plot (vector format)")
    args = ap.parse_args()

    series = parse_bw_lines(args.log_path)
    ticks, dp, pp, tp = to_vectors(series)

    if args.out:
        with open(args.out, "w") as f:
            f.write("time_ns,dp_bytes_per_ns,pp_bytes_per_ns,tp_bytes_per_ns\n")
            for i, t in enumerate(ticks):
                f.write(f"{t},{dp[i]},{pp[i]},{tp[i]}\n")
        print(f"Wrote CSV: {args.out}")
    else:
        # Print Python-like vectors for quick copy/paste
        print("time_ns = [" + ", ".join(str(t) for t in ticks) + "]")
        print("dp_bw = [" + ", ".join(f"{v}" for v in dp) + "]")
        print("pp_bw = [" + ", ".join(f"{v}" for v in pp) + "]")
        print("tp_bw = [" + ", ".join(f"{v}" for v in tp) + "]")

    # Generate plot if any format is requested
    if args.png or args.svg:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"Matplotlib not available: {e}")
            return

        # Convert x to ms, y to GB/s (1 byte/ns == 1 GB/s)
        # Start at 0 ms (absolute timeline from t=0)
        x_ms = [t / 1e6 for t in ticks]
        dp_gbs = dp
        pp_gbs = pp
        tp_gbs = tp

        plt.figure(figsize=(12, 5))  
        # Plot in specific z-order: TP in back, PP in middle, DP in front
        # Use alpha for slight transparency to see overlaps
        plt.plot(x_ms, tp_gbs, label="TP", linewidth=0.3, alpha=0.7, zorder=1, color='green')
        plt.plot(x_ms, pp_gbs, label="PP", linewidth=0.3, alpha=0.8, zorder=2, color='orange')
        plt.plot(x_ms, dp_gbs, label="DP", linewidth=0.3, alpha=0.9, zorder=3, color='blue')
        plt.xlabel("Time (ms)")
        plt.ylabel("Bandwidth (GB/s)")
        plt.title("3D Parallelism Bandwidth over Time")
        # Force x-axis to start at 0 ms
        plt.xlim(left=0)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save in requested formats
        if args.png:
            plt.savefig(args.png, dpi=300, bbox_inches='tight')  # Higher DPI for PNG
            print(f"Wrote PNG: {args.png}")
        
        if args.svg:
            plt.savefig(args.svg, format='svg', bbox_inches='tight')
            print(f"Wrote SVG: {args.svg} (vector format - no quality loss on zoom)")
        
        plt.close()  # Clean up the figure


if __name__ == "__main__":
    main()


