#!/usr/bin/env python3
"""
Extract parallelism bandwidth from AstraSim logs with dual output:
  • Aggregated data (sum across all systems)
  • System 0 specific data

Outputs 2 CSVs and 2 plots (SVG or PNG).

USAGE:
    ./oric/extract_parallelism_bw2.py LOG_FILE \\
        --out-agg AGG.csv --out-sys0 SYS0.csv \\
        --plot-agg AGG.svg --plot-sys0 SYS0.svg \\
        [--downsample N] [--sparse] [--start-time-s T]

EXAMPLE:
    ./oric/extract_parallelism_bw2.py log/analytical_32gpu.txt \\
        --out-agg log/bw_agg.csv --out-sys0 log/bw_sys0.csv \\
        --plot-agg log/bw_agg.svg --plot-sys0 log/bw_sys0.svg \\
        --downsample 10 --start-time-s 400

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
import re
from collections import defaultdict


def parse_bw_lines_dual(log_path: str, target_sys_id: int = 0):
    """
    Parse bandwidth lines and return both aggregated and specific system data.
    
    Args:
        log_path: Path to the log file
        target_sys_id: System ID to extract (default: 0)
    
    Returns:
        tuple: (aggregated_series, sys_series) where each is a dict with DP_BW, PP_BW, TP_BW
    """
    # Pattern: (DP_BW|PP_BW|TP_BW)(_PARTIAL)?,sys[X] bins(ns->bytes/ns): ...
    pat = re.compile(r"(DP_BW|PP_BW|TP_BW)(_PARTIAL)?,sys\[(\d+)\] bins\(ns->bytes/ns\):\s*(.*)$")
    
    # Store final and partial data separately for both aggregated and target system
    agg_final = {"DP_BW": defaultdict(float), "PP_BW": defaultdict(float), "TP_BW": defaultdict(float)}
    agg_partial = {"DP_BW": defaultdict(float), "PP_BW": defaultdict(float), "TP_BW": defaultdict(float)}
    sys_final = {"DP_BW": defaultdict(float), "PP_BW": defaultdict(float), "TP_BW": defaultdict(float)}
    sys_partial = {"DP_BW": defaultdict(float), "PP_BW": defaultdict(float), "TP_BW": defaultdict(float)}
    
    has_agg_final = {label: False for label in ["DP_BW", "PP_BW", "TP_BW"]}
    has_sys_final = {label: False for label in ["DP_BW", "PP_BW", "TP_BW"]}
    
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = pat.search(line)
            if not m:
                continue
            label, is_partial, sys_id_str, rest = m.groups()
            sys_id = int(sys_id_str)
            
            # Parse data points
            data_points = {}
            for token in rest.split():
                if ":" not in token:
                    continue
                t_str, v_str = token.split(":", 1)
                try:
                    t = int(t_str)
                    v = float(v_str)
                    data_points[t] = v
                except ValueError:
                    continue
            
            # Update aggregated series (sum all systems)
            if is_partial == "_PARTIAL":
                for t, v in data_points.items():
                    agg_partial[label][t] += v
            else:
                for t, v in data_points.items():
                    agg_final[label][t] += v
                has_agg_final[label] = True
            
            # Update target system series
            if sys_id == target_sys_id:
                if is_partial == "_PARTIAL":
                    for t, v in data_points.items():
                        sys_partial[label][t] += v
                else:
                    for t, v in data_points.items():
                        sys_final[label][t] += v
                    has_sys_final[label] = True
    
    # Choose final vs partial for aggregated
    agg_series = {}
    for label in ["DP_BW", "PP_BW", "TP_BW"]:
        if has_agg_final[label]:
            agg_series[label] = agg_final[label]
            print(f"[Aggregated] Using FINAL data for {label} ({len(agg_final[label])} bins)")
        elif agg_partial[label]:
            agg_series[label] = agg_partial[label]
            print(f"[Aggregated] WARNING: Using PARTIAL data for {label} ({len(agg_partial[label])} bins)")
        else:
            agg_series[label] = defaultdict(float)
    
    # Choose final vs partial for target system
    sys_series = {}
    for label in ["DP_BW", "PP_BW", "TP_BW"]:
        if has_sys_final[label]:
            sys_series[label] = sys_final[label]
            print(f"[System {target_sys_id}] Using FINAL data for {label} ({len(sys_final[label])} bins)")
        elif sys_partial[label]:
            sys_series[label] = sys_partial[label]
            print(f"[System {target_sys_id}] WARNING: Using PARTIAL data for {label} ({len(sys_partial[label])} bins)")
        else:
            sys_series[label] = defaultdict(float)
    
    return agg_series, sys_series


def parse_reconfig_events(log_path: str, target_sys_id: int = 0):
    """
    Parse reconfiguration events from log.
    
    Format: RECONFIG_EVENT,sys[X],timestamp,from_dim,to_dim,delay_ticks
    
    Args:
        log_path: Path to the log file
        target_sys_id: System ID to extract (default: 0)
    
    Returns:
        tuple: (all_reconfigs, sys_reconfigs) where each is a list of 
               (start_time_ns, end_time_ns, from_dim, to_dim) tuples
    """
    # Pattern: RECONFIG_EVENT,sys[X],timestamp,from_dim,to_dim,delay_ticks
    pat = re.compile(r"RECONFIG_EVENT,sys\[(\d+)\],(\d+),(\d+),(\d+),(\d+)")
    
    all_reconfigs = []
    sys_reconfigs = []
    
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            sys_id, timestamp, from_dim, to_dim, delay = map(int, m.groups())
            
            start_time = timestamp
            end_time = timestamp + delay
            reconfig = (start_time, end_time, from_dim, to_dim)
            
            all_reconfigs.append(reconfig)
            if sys_id == target_sys_id:
                sys_reconfigs.append(reconfig)
    
    print(f"Found {len(all_reconfigs)} total reconfiguration events")
    print(f"Found {len(sys_reconfigs)} reconfiguration events for system {target_sys_id}")
    
    return all_reconfigs, sys_reconfigs


def downsample_vectors(ticks, dp, pp, tp, factor):
    """Downsample by preserving all transition points (value changes) for step plots."""
    if factor <= 1:
        return ticks, dp, pp, tp
    
    down_ticks = []
    down_dp = []
    down_pp = []
    down_tp = []
    
    for i in range(0, len(ticks), factor):
        end_idx = min(i + factor, len(ticks))
        window_ticks = ticks[i:end_idx]
        window_dp = dp[i:end_idx]
        window_pp = pp[i:end_idx]
        window_tp = tp[i:end_idx]
        
        if len(window_ticks) == 0:
            continue
        
        # Keep all points where ANY dimension changes value
        for j in range(len(window_ticks)):
            if j == 0:
                # Always keep first point of window
                down_ticks.append(window_ticks[j])
                down_dp.append(window_dp[j])
                down_pp.append(window_pp[j])
                down_tp.append(window_tp[j])
            else:
                # Keep point if any dimension changed from previous
                if (window_dp[j] != window_dp[j-1] or 
                    window_pp[j] != window_pp[j-1] or 
                    window_tp[j] != window_tp[j-1]):
                    down_ticks.append(window_ticks[j])
                    down_dp.append(window_dp[j])
                    down_pp.append(window_pp[j])
                    down_tp.append(window_tp[j])
    
    return down_ticks, down_dp, down_pp, down_tp


def to_vectors(series):
    """Convert series dict to time-series vectors with sparse gap handling."""
    # Get all unique timestamps where ANY dimension has non-zero bandwidth
    all_ticks = set()
    for s in series.values():
        all_ticks.update(s.keys())
    
    if not all_ticks:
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
    dp = []
    pp = []
    tp = []
    for t in sparse_ticks:
        if t in force_zero:
            dp.append(0.0)
            pp.append(0.0)
            tp.append(0.0)
        else:
            dp.append(series["DP_BW"].get(t, 0.0))
            pp.append(series["PP_BW"].get(t, 0.0))
            tp.append(series["TP_BW"].get(t, 0.0))
    
    return sparse_ticks, dp, pp, tp


def write_csv(output_path, ticks, dp, pp, tp, sparse=False):
    """Write bandwidth data to CSV."""
    with open(output_path, "w") as f:
        f.write("time_ns,dp_bytes_per_ns,pp_bytes_per_ns,tp_bytes_per_ns\n")
        
        if sparse:
            # Only write non-zero rows
            written = 0
            for i, t in enumerate(ticks):
                if dp[i] > 0 or pp[i] > 0 or tp[i] > 0:
                    f.write(f"{t},{dp[i]},{pp[i]},{tp[i]}\n")
                    written += 1
            print(f"Wrote CSV: {output_path} (sparse: {written}/{len(ticks)} rows)")
        else:
            # Write all rows
            for i, t in enumerate(ticks):
                f.write(f"{t},{dp[i]},{pp[i]},{tp[i]}\n")
            print(f"Wrote CSV: {output_path} ({len(ticks)} rows)")


def create_plot(output_path, ticks, dp, pp, tp, title_suffix="", combined=False, auto_xlim=False, reconfig_events=None):
    """Create a plot with 3 subplots (one per dimension) or combined on same axes."""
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
    dp_gbs = dp
    pp_gbs = pp
    tp_gbs = tp
    
    # Determine x-axis start
    # If data exists, start from first data point (respects --start-time-s filtering)
    # If auto_xlim is set, additionally find first non-zero point
    x_start = x_ms[0] if len(x_ms) > 0 else 0
    
    if auto_xlim and len(x_ms) > 0:
        for i in range(len(x_ms)):
            if dp_gbs[i] > 0 or pp_gbs[i] > 0 or tp_gbs[i] > 0:
                x_start = x_ms[i]
                print(f"  Auto xlim: Starting x-axis at {x_start:.2f} ms")
                break
    elif len(x_ms) > 0 and x_ms[0] > 0:
        print(f"  X-axis starting at {x_start:.2f} ms (first data point)")
    
    # Color mapping for different dimension transitions (distinct colors for each)
    reconfig_colors = {
        (1, 2): '#FF5555',  # DP→PP (bright red)
        (2, 1): '#FF8888',  # PP→DP (lighter red)
        (1, 3): '#5555FF',  # DP→TP (bright blue)
        (3, 1): '#8888FF',  # TP→DP (lighter blue)
        (2, 3): '#55FF55',  # PP→TP (bright green)
        (3, 2): '#FFAA00',  # TP→PP (orange)
    }
    reconfig_alpha = 0.6  # Less transparent, more visible
    
    if combined:
        # Create combined plot (all dimensions on same axes)
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Draw reconfiguration spans first (behind the data)
        # Filter to only show reconfigs in the visible time range
        visible_reconfigs = []
        if reconfig_events and len(x_ms) > 0:
            x_min_ns = min(ticks)
            x_max_ns = max(ticks)
            for start_ns, end_ns, from_dim, to_dim in reconfig_events:
                # Check if reconfig overlaps with visible range
                if end_ns >= x_min_ns and start_ns <= x_max_ns:
                    visible_reconfigs.append((start_ns, end_ns, from_dim, to_dim))
        
        drawn_transitions = set()
        for start_ns, end_ns, from_dim, to_dim in visible_reconfigs:
            start_ms = start_ns / 1e6
            end_ms = end_ns / 1e6
            color = reconfig_colors.get((from_dim, to_dim), '#CCCCCC')
            ax.axvspan(start_ms, end_ms, alpha=reconfig_alpha, color=color, zorder=0)
            drawn_transitions.add((from_dim, to_dim))
        
        # Plot all three dimensions as step plots (no fill)
        ax.step(x_ms, dp_gbs, where='post', linewidth=1.0, color='#1f77b4', label='DP (Data Parallel)', alpha=0.9)
        ax.step(x_ms, pp_gbs, where='post', linewidth=1.0, color='#ff7f0e', label='PP (Pipeline Parallel)', alpha=0.9)
        ax.step(x_ms, tp_gbs, where='post', linewidth=1.0, color='#2ca02c', label='TP (Tensor Parallel)', alpha=0.9)
        
        # Add reconfiguration legend entries for each transition type
        legend_handles = []
        legend_labels = []
        if drawn_transitions:
            transition_labels = {
                (1, 2): 'Reconfig DP→PP', (2, 1): 'Reconfig PP→DP',
                (1, 3): 'Reconfig DP→TP', (3, 1): 'Reconfig TP→DP',
                (2, 3): 'Reconfig PP→TP', (3, 2): 'Reconfig TP→PP',
            }
            for trans in sorted(drawn_transitions):
                if trans in transition_labels:
                    color = reconfig_colors.get(trans, '#CCCCCC')
                    legend_handles.append(mpatches.Patch(facecolor=color, alpha=reconfig_alpha))
                    legend_labels.append(transition_labels[trans])
        
        # Styling
        ax.set_xlabel('Time (ms)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Bandwidth (GB/s)', fontsize=12, fontweight='bold')
        ax.set_title(f'Parallelism Bandwidth over Time{title_suffix}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_xlim(left=x_start)
        ax.set_ylim(bottom=0)
        
        # Create legend with both bandwidth lines and reconfiguration patches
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
        
        # Use very thin lines for better zoom experience
        line_width = 0.2  # Ultra-thin for SVG zoom
        
        # Draw reconfiguration spans on all subplots
        # Filter to only show reconfigs in the visible time range
        visible_reconfigs = []
        if reconfig_events and len(x_ms) > 0:
            x_min_ns = min(ticks)
            x_max_ns = max(ticks)
            for start_ns, end_ns, from_dim, to_dim in reconfig_events:
                # Check if reconfig overlaps with visible range
                if end_ns >= x_min_ns and start_ns <= x_max_ns:
                    visible_reconfigs.append((start_ns, end_ns, from_dim, to_dim))
        
        for start_ns, end_ns, from_dim, to_dim in visible_reconfigs:
            start_ms = start_ns / 1e6
            end_ms = end_ns / 1e6
            color = reconfig_colors.get((from_dim, to_dim), '#CCCCCC')
            for ax_subplot in axes:
                ax_subplot.axvspan(start_ms, end_ms, alpha=reconfig_alpha, color=color, zorder=0)
        
        # DP subplot
        axes[0].fill_between(x_ms, dp_gbs, step='post', alpha=0.4, color='blue', label='DP')
        axes[0].step(x_ms, dp_gbs, where='post', linewidth=line_width, color='darkblue')
        axes[0].set_ylabel("DP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[0].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[0].set_xlim(left=x_start)
        axes[0].legend(loc='upper right', fontsize=9)
        
        # PP subplot
        axes[1].fill_between(x_ms, pp_gbs, step='post', alpha=0.4, color='orange', label='PP')
        axes[1].step(x_ms, pp_gbs, where='post', linewidth=line_width, color='darkorange')
        axes[1].set_ylabel("PP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[1].set_xlim(left=x_start)
        axes[1].legend(loc='upper right', fontsize=9)
        
        # TP subplot
        axes[2].fill_between(x_ms, tp_gbs, step='post', alpha=0.4, color='green', label='TP')
        axes[2].step(x_ms, tp_gbs, where='post', linewidth=line_width, color='darkgreen')
        axes[2].set_ylabel("TP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[2].set_xlabel("Time (ms)", fontsize=10, fontweight='bold')
        axes[2].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[2].set_xlim(left=x_start)
        axes[2].legend(loc='upper right', fontsize=9)
        
        # Overall title
        title = f"Parallelism Bandwidth over Time{title_suffix}"
        if visible_reconfigs:
            title += f" (with {len(visible_reconfigs)} reconfigurations)"
        fig.suptitle(title, fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    # Determine format from extension
    if output_path.endswith('.svg'):
        plt.savefig(output_path, format='svg', bbox_inches='tight')
        print(f"Wrote SVG: {output_path} (vector format - no quality loss on zoom)")
    elif output_path.endswith('.png'):
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Wrote PNG: {output_path}")
    else:
        plt.savefig(output_path, bbox_inches='tight')
        print(f"Wrote plot: {output_path}")
    
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_path", help="Path to simulation log file")
    ap.add_argument("--out-agg", required=True, help="CSV output path for aggregated data")
    ap.add_argument("--out-sys0", required=True, help="CSV output path for specific system data")
    ap.add_argument("--plot-agg", required=True, help="Plot output path for aggregated data (PNG or SVG)")
    ap.add_argument("--plot-sys0", required=True, help="Plot output path for specific system data (PNG or SVG)")
    ap.add_argument("--downsample", type=int, default=1, help="Downsample factor (default=1)")
    ap.add_argument("--sparse", action="store_true", help="Only output non-zero data points (sparse CSV)")
    ap.add_argument("--start-time-s", type=float, default=0, help="Start time in seconds (filter data before this time)")
    ap.add_argument("--combined", action="store_true", help="Plot all parallelisms on same figure (no separate subplots)")
    ap.add_argument("--auto-xlim", action="store_true", help="Auto-detect first non-zero point for x-axis start")
    ap.add_argument("--sys-id", type=int, default=0, help="System ID to extract (default=0)")
    ap.add_argument("--show-reconfig", action="store_true", help="Show reconfiguration events on the plot")
    args = ap.parse_args()
    
    print("=" * 70)
    print("Parsing log file...")
    print("=" * 70)
    agg_series, sys_series = parse_bw_lines_dual(args.log_path, args.sys_id)
    
    # Only parse reconfiguration events if requested
    all_reconfigs, sys_reconfigs = [], []
    if args.show_reconfig:
        print("\n" + "=" * 70)
        print("Parsing reconfiguration events...")
        print("=" * 70)
        all_reconfigs, sys_reconfigs = parse_reconfig_events(args.log_path, args.sys_id)
    
    print("\n" + "=" * 70)
    print("Processing AGGREGATED data...")
    print("=" * 70)
    agg_ticks, agg_dp, agg_pp, agg_tp = to_vectors(agg_series)
    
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
            agg_ticks, agg_dp, agg_pp, agg_tp, args.downsample)
        print(f"  Reduced from {orig_count} to {len(agg_ticks)} data points")
    
    write_csv(args.out_agg, agg_ticks, agg_dp, agg_pp, agg_tp, sparse=args.sparse)
    create_plot(args.plot_agg, agg_ticks, agg_dp, agg_pp, agg_tp, " (Aggregated - All Systems)", 
                combined=args.combined, auto_xlim=args.auto_xlim, reconfig_events=all_reconfigs)
    
    print("\n" + "=" * 70)
    print(f"Processing SYSTEM {args.sys_id} data...")
    print("=" * 70)
    sys_ticks, sys_dp, sys_pp, sys_tp = to_vectors(sys_series)
    
    # Filter by start time if specified
    if args.start_time_s > 0:
        start_time_ns = int(args.start_time_s * 1e9)
        print(f"Filtering data to start from {args.start_time_s}s ({start_time_ns} ns)...")
        filtered_indices = [i for i, t in enumerate(sys_ticks) if t >= start_time_ns]
        if filtered_indices:
            sys_ticks = [sys_ticks[i] for i in filtered_indices]
            sys_dp = [sys_dp[i] for i in filtered_indices]
            sys_pp = [sys_pp[i] for i in filtered_indices]
            sys_tp = [sys_tp[i] for i in filtered_indices]
            print(f"  Kept {len(sys_ticks)} data points after filtering")
        else:
            print(f"  WARNING: No data found after {args.start_time_s}s")
    
    if args.downsample > 1:
        print(f"Downsampling by factor {args.downsample}...")
        orig_count = len(sys_ticks)
        sys_ticks, sys_dp, sys_pp, sys_tp = downsample_vectors(
            sys_ticks, sys_dp, sys_pp, sys_tp, args.downsample)
        print(f"  Reduced from {orig_count} to {len(sys_ticks)} data points")
    
    write_csv(args.out_sys0, sys_ticks, sys_dp, sys_pp, sys_tp, sparse=args.sparse)
    create_plot(args.plot_sys0, sys_ticks, sys_dp, sys_pp, sys_tp, f" (System {args.sys_id} Only)", 
                combined=args.combined, auto_xlim=args.auto_xlim, reconfig_events=sys_reconfigs)
    
    print("\n" + "=" * 70)
    print("DONE! Generated 2 CSVs and 2 plots")
    print("=" * 70)


if __name__ == "__main__":
    main()


