#!/usr/bin/env python3
"""
Stage 8a: Mark Reconfiguration Points After Communication Nodes

This script analyzes Chakra traces and marks optimal reconfiguration points
where the reconfiguration delay can be hidden by overlapping with computation.

Strategy: Mark ALL communication nodes of a dimension sequence with reconfig_after
AND a count of how many nodes are in the sequence. The runtime only triggers
reconfiguration when ALL nodes of the sequence have completed.

Example for 5 TP COLLs before PP:
  COLL 1 [reconfig_after TP→PP, count=5]
  COLL 2 [reconfig_after TP→PP, count=5]
  ...
  COLL 5 [reconfig_after TP→PP, count=5]

The runtime tracks completed count and only starts reconfig when count reaches expected.

Input: Stage 4 traces (stage4_involved_dim/)
Output: Stage 8a traces (stage8a_reconfig_after/)

Usage:
    ./mark_reconfig_after_last.py INPUT_DIR OUTPUT_DIR
"""

import sys
import shutil
import os
from pathlib import Path
from multiprocessing import Pool, cpu_count

from chakra_utils import (
    read_chakra_trace, write_chakra_trace, get_node_dimension,
    topological_sort_comm_nodes, get_node_type_name, NodeType
)


def find_all_nodes_with_reconfig_after(nodes):
    """Find ALL nodes of each dimension sequence that need reconfig_after.
    
    Uses topological sort to determine execution order, groups nodes into
    dimension sequences, and marks ALL nodes in sequences that end with
    a transition.
    
    Returns:
        dict: node_id -> (from_dim, to_dim, count) for nodes that should trigger
              reconfiguration after they complete (when all count nodes done)
    """
    reconfig_markers = {}
    
    # Get ALL comm nodes in execution order (topological sort)
    comm_nodes = topological_sort_comm_nodes(nodes)
    
    if not comm_nodes:
        return reconfig_markers
    
    # First pass: identify dimension sequences and their boundaries
    # A sequence is a run of consecutive nodes with the same dimension
    sequences = []
    current_seq = []
    current_dim = None
    
    for node_id, node_dim, node in comm_nodes:
        if current_dim is None:
            current_dim = node_dim
            current_seq = [(node_id, node_dim, node)]
        elif node_dim == current_dim:
            current_seq.append((node_id, node_dim, node))
        else:
            # Dimension changed - close current sequence, start new one
            if current_seq:
                sequences.append((current_dim, current_seq.copy()))
            current_dim = node_dim
            current_seq = [(node_id, node_dim, node)]
    
    # Don't forget the last sequence
    if current_seq:
        sequences.append((current_dim, current_seq.copy()))
    
    # Second pass: mark all nodes in sequences that precede a different dimension
    for i in range(len(sequences) - 1):
        from_dim, nodes_in_seq = sequences[i]
        to_dim, _ = sequences[i + 1]
        
        # Mark all nodes in this sequence
        count = len(nodes_in_seq)
        for node_id, node_dim, node in nodes_in_seq:
            reconfig_markers[node_id] = (from_dim, to_dim, count)
    
    return reconfig_markers


def add_reconfig_attributes(nodes, reconfig_markers):
    """Add reconfiguration attributes to marked nodes.
    
    Adds 'reconfig_after' and 'reconfig_after_count' attributes to nodes.
    """
    node_map = {node.id: node for node in nodes}
    
    # Group by transition for logging
    transitions = {}
    for node_id, (from_dim, to_dim, count) in reconfig_markers.items():
        key = (from_dim, to_dim, count)
        if key not in transitions:
            transitions[key] = []
        transitions[key].append(node_id)
    
    dim_names = {1: 'DP', 2: 'PP', 3: 'TP', 4: 'EP'}
    for (from_dim, to_dim, count), node_ids in transitions.items():
        print(f"  Transition {dim_names.get(from_dim, '?')}->{dim_names.get(to_dim, '?')}: "
              f"{len(node_ids)} nodes (count={count})")
    
    for node_id, (from_dim, to_dim, count) in reconfig_markers.items():
        node = node_map[node_id]
        
        # Add reconfig_after attribute
        attr = node.attr.add()
        attr.name = "reconfig_after"
        attr.int64_val = from_dim * 10 + to_dim  # Encode as: from_dim*10 + to_dim
        
        # Add count attribute
        attr_count = node.attr.add()
        attr_count.name = "reconfig_after_count"
        attr_count.int64_val = count


def process_trace_file(args):
    """Process a single trace file (for multiprocessing)."""
    input_file, output_file = args
    
    # Read nodes
    nodes = read_chakra_trace(input_file)
    
    # Find reconfiguration points
    reconfig_markers = find_all_nodes_with_reconfig_after(nodes)

    # The compact in-place path may be resumed after interruption.  Remove
    # any markers written by a partial prior pass so rerunning is idempotent.
    for node in nodes:
        for index in range(len(node.attr) - 1, -1, -1):
            if node.attr[index].name in {"reconfig_after", "reconfig_after_count"}:
                del node.attr[index]

    # Add attributes (silently for parallel)
    node_map = {node.id: node for node in nodes}
    for node_id, (from_dim, to_dim, count) in reconfig_markers.items():
        node = node_map[node_id]
        attr = node.attr.add()
        attr.name = "reconfig_after"
        attr.int64_val = from_dim * 10 + to_dim
        attr_count = node.attr.add()
        attr_count.name = "reconfig_after_count"
        attr_count.int64_val = count
    
    # Write modified trace
    write_chakra_trace(output_file, nodes, input_file)
    
    return (Path(input_file).name, len(nodes), len(reconfig_markers))


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    
    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])
    in_place = input_dir.resolve() == output_dir.resolve()
    
    if not input_dir.exists():
        print(f"Error: Input directory does not exist: {input_dir}")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Mega traces are several GiB per rank once decoded.  Let callers bound
    # parallelism so the in-place final pass does not exhaust host memory.
    num_workers = int(os.environ.get("TLOS_PREPROCESS_WORKERS", cpu_count()))
    if num_workers < 1:
        raise ValueError("TLOS_PREPROCESS_WORKERS must be at least 1")
    print(f"Stage 8a: Marking ALL nodes with reconfig_after + count")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Using {num_workers} parallel workers")
    
    # Copy comm_groups.json if it exists.  Compact mega-trace processing runs
    # this stage in place, where copying a file onto itself is unnecessary.
    comm_groups_src = input_dir / "comm_groups.json"
    if comm_groups_src.exists() and not in_place:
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
    
    print(f"\n✓ Stage 8a complete! Processed {len(et_files)} trace files")
    print(f"  Total: {total_nodes} nodes, {total_markers} reconfig markers")
    print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()
