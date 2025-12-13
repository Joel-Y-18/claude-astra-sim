#!/usr/bin/env python3
"""
Extract parallelism bandwidth from AstraSim CSV output with dual output:
  • Aggregated data (sum across all systems)
  • System-specific data

Reads bandwidth CSV directly (no log parsing required).

USAGE:
    ./oric/extract_parallelism_bw.py BW_CSV_FILE \\
        --out-agg AGG.csv --out-sys0 SYS0.csv \\
        --plot-agg AGG.svg --plot-sys0 SYS0.svg \\
        [--downsample N] [--sparse] [--start-time-s T]

EXAMPLE:
    ./oric/extract_parallelism_bw.py log/bw_timeseries.csv \\
        --out-agg log/bw_agg.csv --out-sys0 log/bw_sys0.csv \\
        --plot-agg log/bw_agg.svg --plot-sys0 log/bw_sys0.svg \\
        --downsample 10 --start-time-s 400

INPUT CSV FORMAT (from ASTRA-sim --bw-output-file):
    time_ns,sys_id,parallelism,direction,bytes_per_ns
    428200000,0,TP,SEND,55.82
    428300000,0,PP,RECV,12.34

OPTIONS:
    --downsample N      Reduce data points by factor N (preserves transitions)
    --sparse            Only output non-zero rows in CSV
    --start-time-s T    Filter data to start from time T seconds
    --combined          Plot all parallelisms on same figure (not separate subplots)
    --auto-xlim         Auto-detect first non-zero point for x-axis start

OUTPUT:
    CSV: time_ns, dp_bytes_per_ns, pp_bytes_per_ns, tp_bytes_per_ns
    Plots: 3 subplots (DP, PP, TP) or combined (with --combined flag)
    Note: bytes/ns = GB/s
"""
import argparse
import csv
from collections import defaultdict


def parse_bw_csv(csv_path: str, target_sys_id: int = 0):
    """
    Parse compact bandwidth CSV file and return both aggregated and specific system data,
    plus reconfiguration events.
    
    NEW compact CSV format: t,s,ds,dr,ps,pr,ts,tr
    - t = time in microseconds
    - s = sys_id
    - ds,dr,ps,pr,ts,tr = dp_send,dp_recv,pp_send,pp_recv,tp_send,tp_recv (2 decimal precision)
    
    For RECONFIG rows: t,s,R,event,from_to,delay_us,0,0
    - ds column = "R" marker
    - dr = event (S=START, C=COMPLETE)
    - ps = from_to dims (e.g., "2_3")
    - pr = delay in microseconds
    
    Args:
        csv_path: Path to the bandwidth CSV file (from ASTRA-sim --bw-output-file)
        target_sys_id: System ID to extract (default: 0)
    
    Returns:
        tuple: (aggregated_series, sys_series, all_reconfigs, sys_reconfigs)
    """
    labels = ["DP_SEND_BW", "DP_RECV_BW", "PP_SEND_BW", "PP_RECV_BW", "TP_SEND_BW", "TP_RECV_BW"]
    agg_data = {label: defaultdict(float) for label in labels}
    sys_data = {label: defaultdict(float) for label in labels}
    
    # Track reconfig events: (start_time_ns, end_time_ns, from_dim, to_dim)
    all_reconfigs = []
    sys_reconfigs = []
    pending_reconfigs = {}  # sys_id -> (start_time_ns, from_dim, to_dim)
    
    bw_count = 0
    reconfig_count = 0
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            time_us = int(row["t"])
            time_ns = time_us * 1000  # Convert back to ns for internal consistency
            sys_id = int(row["s"])
            ds_val = row["ds"]
            
            # Check if this is a RECONFIG row (ds column = "R")
            if ds_val == "R":
                reconfig_count += 1
                event_type = row["dr"]  # S=START, C=COMPLETE
                dims = row["ps"]        # from_to like "2_3"
                delay_us = int(float(row["pr"]))
                delay_ns = delay_us * 1000
                
                # Parse dims
                from_dim, to_dim = map(int, dims.split("_"))
                
                if event_type == "S":  # START
                    pending_reconfigs[sys_id] = (time_ns, from_dim, to_dim)
                elif event_type == "C":  # COMPLETE
                    if sys_id in pending_reconfigs:
                        start_time, _, _ = pending_reconfigs[sys_id]
                        del pending_reconfigs[sys_id]
                    else:
                        start_time = time_ns - 10000000  # Estimate 10ms
                    
                    reconfig = (start_time, time_ns, from_dim, to_dim)
                    all_reconfigs.append(reconfig)
                    if sys_id == target_sys_id:
                        sys_reconfigs.append(reconfig)
            else:
                # BW row - parse all 6 values
                bw_count += 1
                ds = float(ds_val)
                dr = float(row["dr"])
                ps = float(row["ps"])
                pr = float(row["pr"])
                ts = float(row["ts"])
                tr = float(row["tr"])
                
                # Update aggregated series (sum all systems, SEND only)
                if ds > 0: agg_data["DP_SEND_BW"][time_ns] += ds
                if ps > 0: agg_data["PP_SEND_BW"][time_ns] += ps
                if ts > 0: agg_data["TP_SEND_BW"][time_ns] += ts
                
                # Update target system series (all 6 values)
                if sys_id == target_sys_id:
                    if ds > 0: sys_data["DP_SEND_BW"][time_ns] += ds
                    if dr > 0: sys_data["DP_RECV_BW"][time_ns] += dr
                    if ps > 0: sys_data["PP_SEND_BW"][time_ns] += ps
                    if pr > 0: sys_data["PP_RECV_BW"][time_ns] += pr
                    if ts > 0: sys_data["TP_SEND_BW"][time_ns] += ts
                    if tr > 0: sys_data["TP_RECV_BW"][time_ns] += tr
    
    print(f"Parsed {bw_count} BW rows and {reconfig_count} RECONFIG rows from CSV")
    
    # Report what we found
    for label in ["DP_SEND_BW", "PP_SEND_BW", "TP_SEND_BW"]:
        if agg_data[label]:
            print(f"[Aggregated] {label}: {len(agg_data[label])} bins")
    
    for label in labels:
        if sys_data[label]:
            print(f"[System {target_sys_id}] {label}: {len(sys_data[label])} bins")
    
    if all_reconfigs:
        print(f"Found {len(all_reconfigs)} total reconfiguration events")
    if sys_reconfigs:
        print(f"Found {len(sys_reconfigs)} reconfiguration events for system {target_sys_id}")
    
    return agg_data, sys_data, all_reconfigs, sys_reconfigs


def downsample_vectors(ticks, *arrays, factor=1):
    """Downsample by preserving all transition points (value changes) for step plots.
    
    Args:
        ticks: Time array
        *arrays: Variable number of bandwidth arrays (3 or 6)
        factor: Downsample factor
    
    Returns:
        Tuple of (down_ticks, *down_arrays)
    """
    if factor <= 1:
        return (ticks, *arrays)
    
    down_ticks = []
    down_arrays = [[] for _ in arrays]
    
    for i in range(0, len(ticks), factor):
        end_idx = min(i + factor, len(ticks))
        window_ticks = ticks[i:end_idx]
        window_arrays = [arr[i:end_idx] for arr in arrays]
        
        if len(window_ticks) == 0:
            continue
        
        # Keep all points where ANY dimension changes value
        for j in range(len(window_ticks)):
            if j == 0:
                # Always keep first point of window
                down_ticks.append(window_ticks[j])
                for k, arr in enumerate(down_arrays):
                    arr.append(window_arrays[k][j])
            else:
                # Keep point if any dimension changed from previous
                changed = any(window_arrays[k][j] != window_arrays[k][j-1] for k in range(len(arrays)))
                if changed:
                    down_ticks.append(window_ticks[j])
                    for k, arr in enumerate(down_arrays):
                        arr.append(window_arrays[k][j])
    
    return (down_ticks, *down_arrays)


def to_vectors(series, include_recv=False):
    """Convert series dict to time-series vectors with sparse gap handling.
    
    Args:
        series: Dict with bandwidth data (e.g., DP_SEND_BW, DP_RECV_BW, etc.)
        include_recv: If True, return 6 values (send+recv), otherwise 3 (send only)
    
    Returns:
        If include_recv: (ticks, dp_send, dp_recv, pp_send, pp_recv, tp_send, tp_recv)
        Otherwise: (ticks, dp, pp, tp) where each is SEND bandwidth
    """
    # Get all unique timestamps where ANY dimension has non-zero bandwidth
    all_ticks = set()
    for s in series.values():
        all_ticks.update(s.keys())
    
    if not all_ticks:
        if include_recv:
            return [], [], [], [], [], [], []
        else:
            return [], [], [], []
    
    # Sort all ticks
    sorted_ticks = sorted(all_ticks)
    bin_size = 10000  # 10 microseconds
    
    # Track which points should be forced to zero (gap boundaries)
    force_zero = set()
    
    # Add zero points at gap boundaries (not filling the entire gap)
    # This prevents false interpolation while keeping data sparse
    sparse_ticks = []
    for i, tick in enumerate(sorted_ticks):
        # Add the actual data point
        sparse_ticks.append(tick)
        
        # Check if there's a gap to the next point
        if i < len(sorted_ticks) - 1:
            next_tick = sorted_ticks[i + 1]
            gap = next_tick - tick
            # If gap is larger than 2 bins, add zero boundaries
            if gap > 2 * bin_size:
                # Add zero point right after current (end of activity)
                zero_after = tick + bin_size
                sparse_ticks.append(zero_after)
                force_zero.add(zero_after)
                # Add zero point right before next (start of next activity)
                zero_before = next_tick - bin_size
                sparse_ticks.append(zero_before)
                force_zero.add(zero_before)
    
    # Remove duplicates and sort
    sparse_ticks = sorted(set(sparse_ticks))
    
    # Fill in values, forcing zero for boundary points
    if include_recv:
        dp_send, dp_recv = [], []
        pp_send, pp_recv = [], []
        tp_send, tp_recv = [], []
        for t in sparse_ticks:
            if t in force_zero:
                dp_send.append(0.0); dp_recv.append(0.0)
                pp_send.append(0.0); pp_recv.append(0.0)
                tp_send.append(0.0); tp_recv.append(0.0)
            else:
                dp_send.append(series.get("DP_SEND_BW", {}).get(t, 0.0))
                dp_recv.append(series.get("DP_RECV_BW", {}).get(t, 0.0))
                pp_send.append(series.get("PP_SEND_BW", {}).get(t, 0.0))
                pp_recv.append(series.get("PP_RECV_BW", {}).get(t, 0.0))
                tp_send.append(series.get("TP_SEND_BW", {}).get(t, 0.0))
                tp_recv.append(series.get("TP_RECV_BW", {}).get(t, 0.0))
        return sparse_ticks, dp_send, dp_recv, pp_send, pp_recv, tp_send, tp_recv
    else:
        dp, pp, tp = [], [], []
        for t in sparse_ticks:
            if t in force_zero:
                dp.append(0.0)
                pp.append(0.0)
                tp.append(0.0)
            else:
                # For aggregated, only use SEND to avoid duplicates
                dp.append(series.get("DP_SEND_BW", {}).get(t, 0.0))
                pp.append(series.get("PP_SEND_BW", {}).get(t, 0.0))
                tp.append(series.get("TP_SEND_BW", {}).get(t, 0.0))
        return sparse_ticks, dp, pp, tp


def write_csv(output_path, ticks, *bw_arrays, sparse=False):
    """Write bandwidth data to CSV.
    
    Args:
        output_path: Output CSV file path
        ticks: Time array
        *bw_arrays: Variable number of bandwidth arrays (3 for aggregated, 6 for per-system)
        sparse: Only write non-zero rows
    """
    with open(output_path, "w") as f:
        if len(bw_arrays) == 3:
            # Aggregated: only SEND bandwidth
            f.write("time_ns,dp_send_bytes_per_ns,pp_send_bytes_per_ns,tp_send_bytes_per_ns\n")
        elif len(bw_arrays) == 6:
            # Per-system: SEND and RECV bandwidth
            f.write("time_ns,dp_send_bytes_per_ns,dp_recv_bytes_per_ns,pp_send_bytes_per_ns,pp_recv_bytes_per_ns,tp_send_bytes_per_ns,tp_recv_bytes_per_ns\n")
        else:
            raise ValueError(f"Expected 3 or 6 bandwidth arrays, got {len(bw_arrays)}")
        
        if sparse:
            # Only write non-zero rows
            written = 0
            for i, t in enumerate(ticks):
                values = [arr[i] for arr in bw_arrays]
                if any(v > 0 for v in values):
                    f.write(f"{t},{','.join(map(str, values))}\n")
                    written += 1
            print(f"Wrote CSV: {output_path} (sparse: {written}/{len(ticks)} rows)")
        else:
            # Write all rows
            for i, t in enumerate(ticks):
                values = [arr[i] for arr in bw_arrays]
                f.write(f"{t},{','.join(map(str, values))}\n")
            print(f"Wrote CSV: {output_path} ({len(ticks)} rows)")


def create_plot(output_path, ticks, *bw_arrays, title_suffix="", combined=False, auto_xlim=False, reconfig_events=None):
    """Create a plot with 3 subplots (one per dimension) or combined on same axes.
    
    Args:
        output_path: Output plot file path
        ticks: Time array
        *bw_arrays: Variable number of bandwidth arrays (3 for aggregated, 6 for per-system)
        title_suffix: Title suffix string
        combined: Plot all on same axes
        auto_xlim: Auto-detect x-axis start
        reconfig_events: List of (start_ns, end_ns, from_dim, to_dim) tuples
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception as e:
        print(f"Matplotlib not available: {e}")
        return
    
    # Convert x to ms, y to GB/s (1 byte/ns == 1 GB/s)
    x_ms = [t / 1e6 for t in ticks]
    
    # Parse bandwidth arrays
    has_recv = len(bw_arrays) == 6
    if has_recv:
        dp_send, dp_recv, pp_send, pp_recv, tp_send, tp_recv = bw_arrays
    else:
        dp_send, pp_send, tp_send = bw_arrays
        dp_recv, pp_recv, tp_recv = None, None, None
    
    # Determine x-axis start
    x_start = x_ms[0] if len(x_ms) > 0 else 0
    
    if auto_xlim and len(x_ms) > 0:
        for i in range(len(x_ms)):
            has_data = dp_send[i] > 0 or pp_send[i] > 0 or tp_send[i] > 0
            if has_recv:
                has_data = has_data or dp_recv[i] > 0 or pp_recv[i] > 0 or tp_recv[i] > 0
            if has_data:
                x_start = x_ms[i]
                print(f"  Auto xlim: Starting x-axis at {x_start:.2f} ms")
                break
    elif len(x_ms) > 0 and x_ms[0] > 0:
        print(f"  X-axis starting at {x_start:.2f} ms (first data point)")
    
    # Color mapping for different dimension transitions
    reconfig_colors = {
        (1, 2): '#FF5555',  # DP→PP
        (2, 1): '#FF8888',  # PP→DP
        (1, 3): '#5555FF',  # DP→TP
        (3, 1): '#8888FF',  # TP→DP
        (2, 3): '#55FF55',  # PP→TP
        (3, 2): '#FFAA00',  # TP→PP
    }
    reconfig_alpha = 0.4
    
    # Filter reconfig events to visible range
    visible_reconfigs = []
    if reconfig_events and len(ticks) > 0:
        x_min_ns, x_max_ns = min(ticks), max(ticks)
        for start_ns, end_ns, from_dim, to_dim in reconfig_events:
            if end_ns >= x_min_ns and start_ns <= x_max_ns:
                visible_reconfigs.append((start_ns, end_ns, from_dim, to_dim))
    
    if combined:
        # Create combined plot (all dimensions on same axes)
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Draw reconfig spans
        drawn_transitions = set()
        for start_ns, end_ns, from_dim, to_dim in visible_reconfigs:
            start_ms, end_ms = start_ns / 1e6, end_ns / 1e6
            color = reconfig_colors.get((from_dim, to_dim), '#CCCCCC')
            ax.axvspan(start_ms, end_ms, alpha=reconfig_alpha, color=color, zorder=0)
            drawn_transitions.add((from_dim, to_dim))
        
        ax.step(x_ms, dp_send, where='post', linewidth=1.0, color='#1f77b4', label='DP', alpha=0.9)
        ax.step(x_ms, pp_send, where='post', linewidth=1.0, color='#ff7f0e', label='PP Send', alpha=0.9)
        ax.step(x_ms, tp_send, where='post', linewidth=1.0, color='#2ca02c', label='TP', alpha=0.9)
        
        if has_recv:
            ax.step(x_ms, pp_recv, where='post', linewidth=1.0, color='#c994c7', label='PP Recv', alpha=0.7, linestyle='--')
        
        # Add reconfig legend
        legend_handles, legend_labels = [], []
        transition_labels = {
            (1, 2): 'DP→PP', (2, 1): 'PP→DP', (1, 3): 'DP→TP',
            (3, 1): 'TP→DP', (2, 3): 'PP→TP', (3, 2): 'TP→PP',
        }
        for trans in sorted(drawn_transitions):
            if trans in transition_labels:
                legend_handles.append(mpatches.Patch(facecolor=reconfig_colors.get(trans, '#CCCCCC'), alpha=reconfig_alpha))
                legend_labels.append(f'Reconfig {transition_labels[trans]}')
        
        ax.set_xlabel('Time (ms)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Bandwidth (GB/s)', fontsize=12, fontweight='bold')
        ax.set_title(f'Parallelism Bandwidth over Time{title_suffix}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_xlim(left=x_start)
        ax.set_ylim(bottom=0)
        
        if legend_handles:
            handles, labels = ax.get_legend_handles_labels()
            handles.extend(legend_handles)
            labels.extend(legend_labels)
            ax.legend(handles, labels, loc='upper left', fontsize=11, framealpha=0.9, ncol=2)
        else:
            ax.legend(loc='upper left', fontsize=11, framealpha=0.9, ncol=2)
        ax.tick_params(labelsize=10)
    else:
        # Create figure with 3 subplots (one per dimension)
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        
        line_width = 0.2
        
        # Draw reconfig spans on all subplots
        drawn_transitions = set()
        for start_ns, end_ns, from_dim, to_dim in visible_reconfigs:
            start_ms, end_ms = start_ns / 1e6, end_ns / 1e6
            color = reconfig_colors.get((from_dim, to_dim), '#CCCCCC')
            for ax_sub in axes:
                ax_sub.axvspan(start_ms, end_ms, alpha=reconfig_alpha, color=color, zorder=0)
            drawn_transitions.add((from_dim, to_dim))
        
        # DP subplot
        axes[0].step(x_ms, dp_send, where='post', linewidth=line_width, color='darkblue', label='DP')
        axes[0].set_ylabel("DP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[0].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[0].set_xlim(left=x_start)
        axes[0].legend(loc='upper right', fontsize=9)
        
        # PP subplot
        axes[1].step(x_ms, pp_send, where='post', linewidth=line_width, color='darkorange', label='PP Send')
        if has_recv:
            axes[1].step(x_ms, pp_recv, where='post', linewidth=line_width*0.8, color='#7a3d7a', linestyle='--', label='PP Recv')
        axes[1].set_ylabel("PP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[1].set_xlim(left=x_start)
        axes[1].legend(loc='upper right', fontsize=9)
        
        # TP subplot
        axes[2].step(x_ms, tp_send, where='post', linewidth=line_width, color='darkgreen', label='TP')
        axes[2].set_ylabel("TP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[2].set_xlabel("Time (ms)", fontsize=10, fontweight='bold')
        axes[2].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[2].set_xlim(left=x_start)
        axes[2].legend(loc='upper right', fontsize=9)
        
        title = f"Parallelism Bandwidth over Time{title_suffix}"
        if visible_reconfigs:
            title += f" ({len(visible_reconfigs)} reconfigs)"
        fig.suptitle(title, fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path.endswith('.svg'):
        plt.savefig(output_path, format='svg', bbox_inches='tight')
        print(f"Wrote SVG: {output_path}")
    elif output_path.endswith('.png'):
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Wrote PNG: {output_path}")
    else:
        plt.savefig(output_path, bbox_inches='tight')
        print(f"Wrote plot: {output_path}")
    
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_path", help="Path to bandwidth CSV file (from ASTRA-sim --bw-output-file)")
    ap.add_argument("--out-agg", required=False, help="CSV output path for aggregated data")
    ap.add_argument("--out-sys0", required=False, help="CSV output path for specific system data")
    ap.add_argument("--plot-agg", required=False, help="Plot output path for aggregated data (PNG or SVG)")
    ap.add_argument("--plot-sys0", required=False, help="Plot output path for specific system data (PNG or SVG)")
    ap.add_argument("--downsample", type=int, default=1, help="Downsample factor (default=1)")
    ap.add_argument("--sparse", action="store_true", help="Only output non-zero data points (sparse CSV)")
    ap.add_argument("--start-time-s", type=float, default=0, help="Start time in seconds (filter data before this time)")
    ap.add_argument("--combined", action="store_true", help="Plot all parallelisms on same figure (no separate subplots)")
    ap.add_argument("--auto-xlim", action="store_true", help="Auto-detect first non-zero point for x-axis start")
    ap.add_argument("--sys-id", type=int, default=0, help="System ID to extract (default=0)")
    args = ap.parse_args()
    
    print("=" * 70)
    print("Reading bandwidth CSV file...")
    print("=" * 70)
    agg_series, sys_series, all_reconfigs, sys_reconfigs = parse_bw_csv(args.csv_path, args.sys_id)
    
    print("\n" + "=" * 70)
    print("Processing AGGREGATED data (SEND bandwidth only)...")
    print("=" * 70)
    agg_ticks, agg_dp, agg_pp, agg_tp = to_vectors(agg_series, include_recv=False)
    
    # Filter by start time if specified
    if args.start_time_s > 0:
        start_time_ns = int(args.start_time_s * 1e9)
        print(f"Filtering data to start from {args.start_time_s}s ({start_time_ns} ns)...")
        filtered_indices = [i for i, t in enumerate(agg_ticks) if t >= start_time_ns]
        if filtered_indices:
            agg_ticks = [agg_ticks[i] for i in filtered_indices]
            agg_dp = [agg_dp[i] for i in filtered_indices]
            agg_pp = [agg_pp[i] for i in filtered_indices]
            agg_tp = [agg_tp[i] for i in filtered_indices]
            print(f"  Kept {len(agg_ticks)} data points after filtering")
        else:
            print(f"  WARNING: No data found after {args.start_time_s}s")
    
    if args.downsample > 1:
        print(f"Downsampling by factor {args.downsample}...")
        orig_count = len(agg_ticks)
        agg_ticks, agg_dp, agg_pp, agg_tp = downsample_vectors(
            agg_ticks, agg_dp, agg_pp, agg_tp, factor=args.downsample)
        print(f"  Reduced from {orig_count} to {len(agg_ticks)} data points")
    
    if args.out_agg:
        write_csv(args.out_agg, agg_ticks, agg_dp, agg_pp, agg_tp, sparse=args.sparse)
    if args.plot_agg:
        create_plot(args.plot_agg, agg_ticks, agg_dp, agg_pp, agg_tp, title_suffix=" (Aggregated - SEND BW Only)", 
                    combined=args.combined, auto_xlim=args.auto_xlim, reconfig_events=all_reconfigs)
    
    print("\n" + "=" * 70)
    print(f"Processing SYSTEM {args.sys_id} data (SEND + RECV bandwidth)...")
    print("=" * 70)
    sys_ticks, sys_dp_send, sys_dp_recv, sys_pp_send, sys_pp_recv, sys_tp_send, sys_tp_recv = to_vectors(sys_series, include_recv=True)
    
    # Filter by start time if specified
    if args.start_time_s > 0:
        start_time_ns = int(args.start_time_s * 1e9)
        print(f"Filtering data to start from {args.start_time_s}s ({start_time_ns} ns)...")
        filtered_indices = [i for i, t in enumerate(sys_ticks) if t >= start_time_ns]
        if filtered_indices:
            sys_ticks = [sys_ticks[i] for i in filtered_indices]
            sys_dp_send = [sys_dp_send[i] for i in filtered_indices]
            sys_dp_recv = [sys_dp_recv[i] for i in filtered_indices]
            sys_pp_send = [sys_pp_send[i] for i in filtered_indices]
            sys_pp_recv = [sys_pp_recv[i] for i in filtered_indices]
            sys_tp_send = [sys_tp_send[i] for i in filtered_indices]
            sys_tp_recv = [sys_tp_recv[i] for i in filtered_indices]
            print(f"  Kept {len(sys_ticks)} data points after filtering")
        else:
            print(f"  WARNING: No data found after {args.start_time_s}s")
    
    if args.downsample > 1:
        print(f"Downsampling by factor {args.downsample}...")
        orig_count = len(sys_ticks)
        sys_ticks, sys_dp_send, sys_dp_recv, sys_pp_send, sys_pp_recv, sys_tp_send, sys_tp_recv = downsample_vectors(
            sys_ticks, sys_dp_send, sys_dp_recv, sys_pp_send, sys_pp_recv, sys_tp_send, sys_tp_recv, factor=args.downsample)
        print(f"  Reduced from {orig_count} to {len(sys_ticks)} data points")
    
    if args.out_sys0:
        write_csv(args.out_sys0, sys_ticks, sys_dp_send, sys_dp_recv, sys_pp_send, sys_pp_recv, sys_tp_send, sys_tp_recv, sparse=args.sparse)
    if args.plot_sys0:
        create_plot(args.plot_sys0, sys_ticks, sys_dp_send, sys_dp_recv, sys_pp_send, sys_pp_recv, sys_tp_send, sys_tp_recv, 
                    title_suffix=f" (System {args.sys_id} - SEND + RECV)", 
                    combined=args.combined, auto_xlim=args.auto_xlim, reconfig_events=sys_reconfigs)
    
    # Summary of what was generated
    outputs = []
    if args.out_agg:
        outputs.append("aggregated CSV")
    if args.out_sys0:
        outputs.append(f"system {args.sys_id} CSV")
    if args.plot_agg:
        outputs.append("aggregated plot")
    if args.plot_sys0:
        outputs.append(f"system {args.sys_id} plot")
    
    print("\n" + "=" * 70)
    if outputs:
        print(f"DONE! Generated: {', '.join(outputs)}")
    else:
        print("DONE! (No outputs requested)")
    print("=" * 70)


if __name__ == "__main__":
    main()


