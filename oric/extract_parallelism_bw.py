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
        tuple: (aggregated_series, sys_series) where each is a dict with separate send/recv BW
    """
    # Pattern: (DP|PP|TP)_(SEND|RECV)_BW(_PARTIAL)?,sys[X] bins(ns->bytes/ns): ...
    pat = re.compile(r"(DP|PP|TP)_(SEND|RECV)_BW(_PARTIAL)?,sys\[(\d+)\] bins\(ns->bytes/ns\):\s*(.*)$")
    
    # Store final and partial data separately for both aggregated and target system
    labels = ["DP_SEND_BW", "DP_RECV_BW", "PP_SEND_BW", "PP_RECV_BW", "TP_SEND_BW", "TP_RECV_BW"]
    agg_final = {label: defaultdict(float) for label in labels}
    agg_partial = {label: defaultdict(float) for label in labels}
    sys_final = {label: defaultdict(float) for label in labels}
    sys_partial = {label: defaultdict(float) for label in labels}
    
    has_agg_final = {label: False for label in labels}
    has_sys_final = {label: False for label in labels}
    
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.rstrip("\n")
            m = pat.search(line)
            if not m:
                continue
            parallelism, direction, is_partial, sys_id_str, rest = m.groups()
            label = f"{parallelism}_{direction}_BW"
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
    # NOTE: For aggregated, only use SEND bandwidth to avoid duplicates
    # (sys0 SEND to sys4 == sys4 RECV from sys0, so summing both would double-count)
    agg_series = {}
    agg_labels = ["DP_SEND_BW", "PP_SEND_BW", "TP_SEND_BW"]
    for label in agg_labels:
        if has_agg_final[label]:
            agg_series[label] = agg_final[label]
            print(f"[Aggregated] Using FINAL data for {label} ({len(agg_final[label])} bins)")
        elif agg_partial[label]:
            agg_series[label] = agg_partial[label]
            print(f"[Aggregated] WARNING: Using PARTIAL data for {label} ({len(agg_partial[label])} bins)")
        else:
            agg_series[label] = defaultdict(float)
    
    # Choose final vs partial for target system
    # For per-system view, include both SEND and RECV to see complete picture
    sys_series = {}
    for label in labels:  # All 6: DP_SEND_BW, DP_RECV_BW, PP_SEND_BW, PP_RECV_BW, TP_SEND_BW, TP_RECV_BW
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
    
    Supports three formats:
    1. Old format (single event): RECONFIG_EVENT,sys[X],timestamp,from_dim,to_dim,delay_ticks
    2. Phase 2 format (per-sys start/complete): 
       - RECONFIG_START,sys[X],timestamp,from_dim,to_dim,delay_ns
       - RECONFIG_COMPLETE,sys[X],timestamp,from_dim,to_dim
    3. Phase 3 format (per-stage start, per-sys complete):
       - RECONFIG_START,stage[X],timestamp,from_dim,to_dim,delay_ns
       - RECONFIG_COMPLETE,sys[X],timestamp,from_dim,to_dim
    
    For Phase 3, each sys shows the reconfigurations of its stage group.
    
    Args:
        log_path: Path to the log file
        target_sys_id: System ID to extract (default: 0)
    
    Returns:
        tuple: (all_reconfigs, sys_reconfigs) where each is a list of 
               (start_time_ns, end_time_ns, from_dim, to_dim) tuples
    """
    # Old format: RECONFIG_EVENT,sys[X],timestamp,from_dim,to_dim,delay_ticks
    pat_old = re.compile(r"RECONFIG_EVENT,sys\[(\d+)\],(\d+),(\d+),(\d+),(\d+)")
    # Phase 2: RECONFIG_START/COMPLETE with sys[X]
    pat_start_sys = re.compile(r"RECONFIG_START,sys\[(\d+)\],(\d+),(\d+),(\d+),(\d+)")
    # Phase 3: RECONFIG_START with stage[X]
    pat_start_stage = re.compile(r"RECONFIG_START,stage\[(\d+)\],(\d+),(\d+),(\d+),(\d+)")
    # RECONFIG_COMPLETE (same for Phase 2 and 3)
    pat_complete = re.compile(r"RECONFIG_COMPLETE,sys\[(\d+)\],(\d+),(\d+),(\d+)")
    # Parse pipeline stage info: Stage X: {sys_ids} (with or without [PHASE3] prefix)
    pat_stage_info = re.compile(r"Stage (\d+): \{([^}]+)\}")
    
    all_reconfigs = []
    sys_reconfigs = []
    
    # For Phase 2: track pending reconfigurations per sys
    pending_reconfigs_sys = {}
    
    # For Phase 3: track pending reconfigurations per stage, and sys->stage mapping
    pending_reconfigs_stage = {}  # stage_id -> (start_time, from_dim, to_dim)
    sys_to_stage = {}  # sys_id -> stage_id
    
    # Default delay for reconfiguration (10ms in ns)
    RECONFIG_DELAY_NS = 10000000
    
    # First pass: parse stage info
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pat_stage_info.search(line)
            if m:
                stage_id = int(m.group(1))
                sys_ids_str = m.group(2)
                for sys_id_str in sys_ids_str.split(','):
                    sys_id_str = sys_id_str.strip()
                    if sys_id_str.isdigit():
                        sys_to_stage[int(sys_id_str)] = stage_id
    
    # Track which stage reconfigs we've seen at which end_time to avoid duplicates
    seen_stage_reconfigs = {}  # (stage_id, end_time) -> True
    
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Try old format first
            m = pat_old.search(line)
            if m:
                sys_id, timestamp, from_dim, to_dim, delay = map(int, m.groups())
                start_time = timestamp
                end_time = timestamp + delay
                reconfig = (start_time, end_time, from_dim, to_dim)
                all_reconfigs.append(reconfig)
                if sys_id == target_sys_id:
                    sys_reconfigs.append(reconfig)
                continue
            
            # Try Phase 3: RECONFIG_START,stage[X]
            m = pat_start_stage.search(line)
            if m:
                stage_id, timestamp, from_dim, to_dim, delay = map(int, m.groups())
                pending_reconfigs_stage[stage_id] = (timestamp, from_dim, to_dim)
                continue
            
            # Try Phase 2: RECONFIG_START,sys[X]
            m = pat_start_sys.search(line)
            if m:
                sys_id, timestamp, from_dim, to_dim, delay = map(int, m.groups())
                pending_reconfigs_sys[sys_id] = (timestamp, from_dim, to_dim)
                continue
            
            # Try RECONFIG_COMPLETE
            m = pat_complete.search(line)
            if m:
                sys_id, timestamp, from_dim, to_dim = map(int, m.groups())
                end_time = timestamp
                
                # Check Phase 2 pending first
                if sys_id in pending_reconfigs_sys:
                    start_time, _, _ = pending_reconfigs_sys[sys_id]
                    reconfig = (start_time, end_time, from_dim, to_dim)
                    all_reconfigs.append(reconfig)
                    if sys_id == target_sys_id:
                        sys_reconfigs.append(reconfig)
                    del pending_reconfigs_sys[sys_id]
                    continue
                
                # Check Phase 3: use stage's pending reconfig if available
                stage_id = sys_to_stage.get(sys_id)
                if stage_id is not None:
                    # Check if we have a pending start for this stage
                    if stage_id in pending_reconfigs_stage:
                        start_time, _, _ = pending_reconfigs_stage[stage_id]
                        del pending_reconfigs_stage[stage_id]
                    else:
                        # Infer start time from complete time minus delay
                        start_time = end_time - RECONFIG_DELAY_NS
                    
                    # Only add once per (stage, end_time) to avoid duplicates
                    key = (stage_id, end_time)
                    if key not in seen_stage_reconfigs:
                        seen_stage_reconfigs[key] = True
                        reconfig = (start_time, end_time, from_dim, to_dim)
                        all_reconfigs.append(reconfig)
                        
                        # For target sys, add if it's in this stage
                        target_stage = sys_to_stage.get(target_sys_id)
                        if target_stage == stage_id:
                            sys_reconfigs.append(reconfig)
                continue
    
    print(f"Found {len(all_reconfigs)} total reconfiguration events")
    print(f"Found {len(sys_reconfigs)} reconfiguration events for system {target_sys_id} (stage {sys_to_stage.get(target_sys_id, 'unknown')})")
    
    return all_reconfigs, sys_reconfigs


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
        reconfig_events: List of reconfiguration events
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
    # If data exists, start from first data point (respects --start-time-s filtering)
    # If auto_xlim is set, additionally find first non-zero point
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
        # DP and TP are collective (just show as "DP" and "TP")
        # PP is point-to-point (show "PP Send" and "PP Recv")
        ax.step(x_ms, dp_send, where='post', linewidth=1.0, color='#1f77b4', label='DP', alpha=0.9)
        ax.step(x_ms, pp_send, where='post', linewidth=1.0, color='#ff7f0e', label='PP Send', alpha=0.9)
        ax.step(x_ms, tp_send, where='post', linewidth=1.0, color='#2ca02c', label='TP', alpha=0.9)
        
        # Only PP has recv (point-to-point communication) - add markers to distinguish when overlapping
        if has_recv:
            ax.step(x_ms, pp_recv, where='post', linewidth=1.0, color='#c994c7', label='PP Recv', alpha=0.7, linestyle='--')
            # Add markers only where recv is non-zero to highlight sparse bursts
            nonzero_indices = [i for i, v in enumerate(pp_recv) if v > 0]
            if nonzero_indices:
                marker_stride = max(1, len(nonzero_indices) // 100)  # max 100 markers
                marker_indices = nonzero_indices[::marker_stride]
                ax.plot([x_ms[i] for i in marker_indices], [pp_recv[i] for i in marker_indices], 
                       'o', color='#c994c7', markersize=4, markerfacecolor='white', 
                       markeredgewidth=1.5, zorder=5)
        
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
        
        drawn_transitions = set()
        for start_ns, end_ns, from_dim, to_dim in visible_reconfigs:
            start_ms = start_ns / 1e6
            end_ms = end_ns / 1e6
            color = reconfig_colors.get((from_dim, to_dim), '#CCCCCC')
            for ax_subplot in axes:
                ax_subplot.axvspan(start_ms, end_ms, alpha=reconfig_alpha, color=color, zorder=0)
            drawn_transitions.add((from_dim, to_dim))
        
        # Build reconfiguration legend entries
        reconfig_legend_handles = []
        reconfig_legend_labels = []
        if drawn_transitions:
            transition_labels = {
                (1, 2): 'Reconfig DP→PP', (2, 1): 'Reconfig PP→DP',
                (1, 3): 'Reconfig DP→TP', (3, 1): 'Reconfig TP→DP',
                (2, 3): 'Reconfig PP→TP', (3, 2): 'Reconfig TP→PP',
            }
            for trans in sorted(drawn_transitions):
                if trans in transition_labels:
                    color = reconfig_colors.get(trans, '#CCCCCC')
                    reconfig_legend_handles.append(mpatches.Patch(facecolor=color, alpha=reconfig_alpha))
                    reconfig_legend_labels.append(transition_labels[trans])
        
        # DP subplot (collective - no recv legend, just "DP")
        axes[0].step(x_ms, dp_send, where='post', linewidth=line_width, color='darkblue', label='DP')
        axes[0].set_ylabel("DP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[0].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[0].set_xlim(left=x_start)
        # Add reconfiguration legend to DP subplot
        if reconfig_legend_handles:
            handles, labels = axes[0].get_legend_handles_labels()
            handles.extend(reconfig_legend_handles)
            labels.extend(reconfig_legend_labels)
            axes[0].legend(handles, labels, loc='upper right', fontsize=8, ncol=2)
        else:
            axes[0].legend(loc='upper right', fontsize=9)
        
        # PP subplot (point-to-point - show both send and recv in legend)
        axes[1].step(x_ms, pp_send, where='post', linewidth=line_width, color='darkorange', label='PP Send')
        if has_recv:
            # Plot recv with markers to distinguish from send when they overlap
            axes[1].step(x_ms, pp_recv, where='post', linewidth=line_width*0.8, color='#7a3d7a', linestyle='--', label='PP Recv')
            # Add markers only where recv is non-zero to highlight sparse bursts
            nonzero_indices = [i for i, v in enumerate(pp_recv) if v > 0]
            if nonzero_indices:
                # Downsample markers if there are too many (keep every Nth)
                marker_stride = max(1, len(nonzero_indices) // 100)  # max 100 markers
                marker_indices = nonzero_indices[::marker_stride]
                axes[1].plot([x_ms[i] for i in marker_indices], [pp_recv[i] for i in marker_indices], 
                            'o', color='#7a3d7a', markersize=4, markerfacecolor='white', 
                            markeredgewidth=1.5, zorder=5)
        axes[1].set_ylabel("PP BW (GB/s)", fontsize=10, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--', linewidth=0.3)
        axes[1].set_xlim(left=x_start)
        axes[1].legend(loc='upper right', fontsize=9)
        
        # TP subplot (collective - no recv legend, just "TP")
        axes[2].step(x_ms, tp_send, where='post', linewidth=line_width, color='darkgreen', label='TP')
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


