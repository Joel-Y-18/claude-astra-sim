#!/usr/bin/env python3
"""4D parallelism bandwidth extraction (DP, PP, TP, EP) for MoE traces."""
import argparse, csv
from collections import defaultdict

def parse_bw_csv(csv_path, target_sys_id=0):
    """Parse bandwidth CSV and return aggregate + per-system data."""
    labels = ["DP_SEND", "DP_RECV", "PP_SEND", "PP_RECV", 
              "TP_SEND", "TP_RECV", "EP_SEND", "EP_RECV"]
    agg = {l: defaultdict(float) for l in labels}
    sys_data = {l: defaultdict(float) for l in labels}
    
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        has_ep = 'es' in reader.fieldnames
        if not has_ep: print("WARNING: No EP columns in CSV")
        
        for row in reader:
            if row["ds"] == "R": continue  # Skip reconfig rows
            
            t_ns = int(row["t"]) * 1000
            sid = int(row["s"])
            
            ds, dr = float(row["ds"]), float(row["dr"])
            ps, pr = float(row["ps"]), float(row["pr"])
            ts, tr = float(row["ts"]), float(row["tr"])
            es = float(row["es"]) if has_ep else 0.0
            er = float(row["er"]) if has_ep else 0.0
            
            # Aggregate (sum across all systems)
            agg["DP_SEND"][t_ns] += ds
            agg["PP_SEND"][t_ns] += ps
            agg["TP_SEND"][t_ns] += ts
            agg["EP_SEND"][t_ns] += es
            
            # Per-system
            if sid == target_sys_id:
                sys_data["DP_SEND"][t_ns] += ds
                sys_data["DP_RECV"][t_ns] += dr
                sys_data["PP_SEND"][t_ns] += ps
                sys_data["PP_RECV"][t_ns] += pr
                sys_data["TP_SEND"][t_ns] += ts
                sys_data["TP_RECV"][t_ns] += tr
                sys_data["EP_SEND"][t_ns] += es
                sys_data["EP_RECV"][t_ns] += er
    
    # Print summary
    for l in ["DP_SEND", "PP_SEND", "TP_SEND", "EP_SEND"]:
        nz = sum(1 for v in agg[l].values() if v > 0)
        print(f"[Agg] {l}: {nz} non-zero bins")
    
    return agg, sys_data

def to_sorted_arrays(data_dict):
    """Convert dict of {tick: value} to sorted (ticks, values) arrays."""
    all_ticks = sorted(set().union(*[set(d.keys()) for d in data_dict.values()]))
    result = {"ticks": all_ticks}
    for key, d in data_dict.items():
        result[key] = [d.get(t, 0.0) for t in all_ticks]
    return result

def plot_4panel(path, data, title="", include_recv=False):
    """Create 4-panel plot (DP, PP, TP, EP) with SEND and optionally RECV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    ticks = data["ticks"]
    x_ms = [t / 1e6 for t in ticks]
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    for i, (dim, color) in enumerate([("DP", "blue"), ("PP", "orange"), 
                                       ("TP", "green"), ("EP", "purple")]):
        y_send = data[f"{dim}_SEND"]
        mx_s = max(y_send) if y_send else 0
        
        axes[i].step(x_ms, y_send, where='post', lw=0.5, color=color, label=f'SEND')
        
        # RECV on same graph if requested and has data
        if include_recv and f"{dim}_RECV" in data:
            y_recv = data[f"{dim}_RECV"]
            if any(v > 0 for v in y_recv):
                mx_r = max(y_recv)
                axes[i].step(x_ms, y_recv, where='post', lw=0.5, color=color, 
                           linestyle='--', label=f'RECV')
        
        axes[i].set_ylabel(f"{dim} (GB/s)")
        axes[i].set_title(f"{dim} (max={mx_s:.1f} GB/s)")
        axes[i].legend(loc='upper right')
        axes[i].grid(True, alpha=0.5)
    
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle(f"4D Bandwidth{title}", fontsize=14)
    plt.tight_layout()
    plt.savefig(path, format='svg' if path.endswith('.svg') else 'png', bbox_inches='tight')
    print(f"Wrote: {path}")
    plt.close()

def plot_combined(path, data, title=""):
    """Create single combined plot with all dimensions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    ticks = data["ticks"]
    x_ms = [t / 1e6 for t in ticks]
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    colors = {'DP': '#1f77b4', 'PP': '#ff7f0e', 'TP': '#2ca02c', 'EP': '#9467bd'}
    
    for dim in ['DP', 'PP', 'TP', 'EP']:
        y_send = data[f"{dim}_SEND"]
        ax.step(x_ms, y_send, where='post', lw=0.5, color=colors[dim], label=f'{dim}_SEND')
        
        # Also plot RECV if present and has data
        if f"{dim}_RECV" in data:
            y_recv = data[f"{dim}_RECV"]
            if any(v > 0 for v in y_recv):
                ax.step(x_ms, y_recv, where='post', lw=0.5, color=colors[dim], 
                       linestyle='--', label=f'{dim}_RECV')
    
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('BW (GB/s)')
    ax.set_title(f'4D Bandwidth{title}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path, format='svg' if path.endswith('.svg') else 'png', bbox_inches='tight')
    print(f"Wrote: {path}")
    plt.close()

def main():
    ap = argparse.ArgumentParser(description="Plot 4D parallelism bandwidth from ASTRA-sim CSV")
    ap.add_argument("csv_path", help="Path to bandwidth CSV file")
    ap.add_argument("--plot-agg", help="Output path for aggregate plot")
    ap.add_argument("--plot-sys0", help="Output path for per-system plot")
    ap.add_argument("--combined", action="store_true", help="Use combined single-plot view")
    ap.add_argument("--sys-id", type=int, default=0, help="System ID to plot (default: 0)")
    args = ap.parse_args()
    
    print("Reading 4D bandwidth CSV...")
    agg, sys_data = parse_bw_csv(args.csv_path, args.sys_id)
    
    if args.plot_agg:
        agg_arrays = to_sorted_arrays(agg)
        if args.combined:
            plot_combined(args.plot_agg, agg_arrays, " (Aggregate)")
        else:
            plot_4panel(args.plot_agg, agg_arrays, " (Aggregate)")
    
    if args.plot_sys0:
        sys_arrays = to_sorted_arrays(sys_data)
        if args.combined:
            plot_combined(args.plot_sys0, sys_arrays, f" (Sys {args.sys_id})")
        else:
            plot_4panel(args.plot_sys0, sys_arrays, f" (Sys {args.sys_id})", include_recv=True)
    
    print("Done!")

if __name__ == "__main__":
    main()
