#!/usr/bin/env python3
"""
Stage 8b: Mark Reconfiguration Points Before Communication Nodes

This script analyzes Chakra traces and marks reconfiguration points where
there is NO latency hiding - reconfiguration happens as a blocking delay
before the communication nodes of the new dimension.

Strategy: Mark ALL communication nodes of a new dimension with reconfig_before.
This way, regardless of which node arrives first (e.g., SEND or RECV in coalesced
operations), any of them can trigger/wait for reconfiguration correctly.

The runtime will:
1. If already in correct dimension → proceed
2. If reconfig in progress → wait
3. If no comms in flight → start reconfig, wait
4. Else → wait for ongoing comms

Input: Stage 4 traces (stage4_involved_dim/)
Output: Stage 8b traces (stage8b_reconfig_before/)

Usage:
    ./mark_reconfig_before_next.py INPUT_DIR OUTPUT_DIR
"""

import sys
import shutil
from pathlib import Path
from multiprocessing import Pool, cpu_count

from chakra_utils import (
    read_chakra_trace, write_chakra_trace, get_node_dimension,
    topological_sort_comm_nodes, get_node_type_name, NodeType
)


def find_all_nodes_needing_reconfig(nodes):
    """Find ALL nodes of each dimension sequence that need reconfig_before.
    
    Uses topological sort to determine execution order, then marks ALL
    comm nodes of each dimension sequence after a transition.
    
    Returns:
        dict: node_id -> (from_dim, to_dim) for nodes that should trigger
              reconfiguration before they execute
    """
    reconfig_markers = {}
    
    # Get ALL comm nodes in execution order (topological sort)
    comm_nodes = topological_sort_comm_nodes(nodes)
    
    if not comm_nodes:
        return reconfig_markers
    
    # Track dimension sequences
    current_from_dim = None  # The dimension we're transitioning FROM
    current_to_dim = None    # The dimension we're currently in
    
    for node_id, node_dim, node in comm_nodes:
        if current_to_dim is None:
            # First node - no reconfig needed
            current_to_dim = node_dim
            continue
        
        if node_dim != current_to_dim:
            # Dimension changed - start new sequence
            current_from_dim = current_to_dim
            current_to_dim = node_dim
        
        # If we have a valid transition recorded, mark this node
        if current_from_dim is not None and current_from_dim != node_dim:
            reconfig_markers[node_id] = (current_from_dim, node_dim)
    
    return reconfig_markers


def add_reconfig_attributes(nodes, reconfig_markers):
    """Add reconfiguration attributes to marked nodes.
    
    Adds a 'reconfig_before' attribute to nodes that should trigger
    reconfiguration before they execute.
    """
    node_map = {node.id: node for node in nodes}
    
    # Group by transition for logging
    transitions = {}
    for node_id, (from_dim, to_dim) in reconfig_markers.items():
        key = (from_dim, to_dim)
        if key not in transitions:
            transitions[key] = []
        transitions[key].append(node_id)
    
    for (from_dim, to_dim), node_ids in transitions.items():
        dim_names = {1: 'DP', 2: 'PP', 3: 'TP'}
        print(f"  Transition {dim_names.get(from_dim, '?')}->{dim_names.get(to_dim, '?')}: {len(node_ids)} nodes")
    
    for node_id, (from_dim, to_dim) in reconfig_markers.items():
        node = node_map[node_id]
        
        # Add reconfig_before attribute
        attr = node.attr.add()
        attr.name = "reconfig_before"
        attr.int64_val = from_dim * 10 + to_dim  # Encode as: from_dim*10 + to_dim


def process_trace_file(args):
    """Process a single trace file (for multiprocessing)."""
    input_file, output_file = args
    
    # Read nodes
    nodes = read_chakra_trace(input_file)
    
    # Find reconfiguration points
    reconfig_markers = find_all_nodes_needing_reconfig(nodes)
    
    # Add attributes (silently for parallel)
    node_map = {node.id: node for node in nodes}
    for node_id, (from_dim, to_dim) in reconfig_markers.items():
        node = node_map[node_id]
        attr = node.attr.add()
        attr.name = "reconfig_before"
        attr.int64_val = from_dim * 10 + to_dim
    
    # Write modified trace
    write_chakra_trace(output_file, nodes, input_file)
    
    return (Path(input_file).name, len(nodes), len(reconfig_markers))


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    
    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_workers = cpu_count()
    print(f"Stage 8b: Marking ALL nodes with reconfig_before")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Using {num_workers} parallel workers")
    
    # Copy comm_groups.json if it exists
    comm_groups_src = input_dir / "comm_groups.json"
    if comm_groups_src.exists():
        shutil.copy(comm_groups_src, output_dir / "comm_groups.json")
        print(f"\nCopied comm_groups.json")
    
    # Process all .et files
    et_files = sorted(input_dir.glob("*.et"))
    if not et_files:
        print(f"Error: No .et files found in {input_dir}")
        sys.exit(1)
    
    # Prepare work items
    work_items = [(str(f), str(output_dir / f.name)) for f in et_files]
    
    # Process in parallel
    print(f"\nProcessing {len(et_files)} trace files...")
    with Pool(num_workers) as pool:
        results = pool.map(process_trace_file, work_items)
    
    # Print results
    total_nodes = 0
    total_markers = 0
    for name, num_nodes, num_markers in results:
        print(f"  {name}: {num_nodes} nodes, {num_markers} reconfig markers")
        total_nodes += num_nodes
        total_markers += num_markers
    
    print(f"\n✓ Stage 8b complete! Processed {len(et_files)} trace files")
    print(f"  Total: {total_nodes} nodes, {total_markers} reconfig markers")
    print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()


