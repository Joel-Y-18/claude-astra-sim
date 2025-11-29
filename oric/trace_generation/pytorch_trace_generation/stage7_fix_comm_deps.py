#!/usr/bin/env python3
"""
Stage 7: Fix Communication Node Dependencies

This script fixes the "fire-and-forget" pattern in Chakra traces where COMM nodes
(COLL, SEND, RECV) are dead ends - nothing depends on them. The dependency chain
flows through sibling COMP nodes instead.

This script adds COMM nodes as dependencies to their sibling COMP nodes, ensuring
the dependency chain flows THROUGH the COMM nodes, not around them.

Pattern Before:
    101 [COMP] record_param_comms
         ├── 102 [COLL] ncclDevKernel...  <-- dead end
         └── 103 [COMP] record_param_comms  <-- chain continues, only depends on 101

Pattern After:
    101 [COMP] record_param_comms
         ├── 102 [COLL] ncclDevKernel...
         └── 103 [COMP] record_param_comms  <-- now ALSO depends on 102!

For coalesced SEND/RECV, the COMP sibling will depend on BOTH SEND and RECV.

Input: Stage 6 traces (stage6_final_analytical/)
Output: Stage 7 traces (stage7_fixed_deps/)

Usage:
    ./stage7_fix_comm_deps.py INPUT_DIR OUTPUT_DIR
"""

import sys
import shutil
from pathlib import Path
from collections import defaultdict

from chakra_utils import (
    read_chakra_trace, write_chakra_trace, NodeType
)


def fix_comm_dependencies(nodes):
    """Fix COMM node dependencies by adding them to sibling COMP nodes.
    
    Algorithm:
    1. For each COMM node, find its parent(s) in data_deps
    2. Find sibling nodes that share a parent with this COMM node
    3. For sibling COMP nodes, add the COMM node as a dependency
    
    Returns:
        int: Number of dependencies added
    """
    node_map = {node.id: node for node in nodes}
    
    # Build parent -> children map
    parent_to_children = defaultdict(list)
    for node in nodes:
        for parent_id in node.data_deps:
            parent_to_children[parent_id].append(node.id)
    
    # Find all COMM nodes
    comm_node_ids = set()
    for node in nodes:
        if node.type in [NodeType.COMM_COLL_NODE, NodeType.COMM_SEND_NODE, NodeType.COMM_RECV_NODE]:
            comm_node_ids.add(node.id)
    
    deps_added = 0
    
    # For each COMM node, find and update sibling COMP nodes
    for comm_id in comm_node_ids:
        comm_node = node_map[comm_id]
        comm_parents = set(comm_node.data_deps)
        
        if not comm_parents:
            continue
        
        # Find all siblings (nodes that share a parent with this COMM)
        siblings = set()
        for parent_id in comm_parents:
            for child_id in parent_to_children[parent_id]:
                if child_id != comm_id:
                    siblings.add(child_id)
        
        # Add COMM as dependency to sibling COMP nodes
        for sibling_id in siblings:
            sibling = node_map[sibling_id]
            
            # Only add to COMP nodes (not to other COMM nodes)
            if sibling.type not in [NodeType.COMM_COLL_NODE, NodeType.COMM_SEND_NODE, NodeType.COMM_RECV_NODE]:
                # Check if COMM is not already a dependency
                if comm_id not in sibling.data_deps:
                    sibling.data_deps.append(comm_id)
                    deps_added += 1
    
    return deps_added


def process_trace_file(input_file, output_file):
    """Process a single trace file."""
    print(f"\nProcessing: {input_file}")
    
    # Read nodes
    nodes = read_chakra_trace(input_file)
    print(f"  Read {len(nodes)} nodes")
    
    # Count COMM nodes
    comm_count = sum(1 for n in nodes if n.type in [
        NodeType.COMM_COLL_NODE, NodeType.COMM_SEND_NODE, NodeType.COMM_RECV_NODE
    ])
    print(f"  Found {comm_count} COMM nodes")
    
    # Fix dependencies
    deps_added = fix_comm_dependencies(nodes)
    print(f"  Added {deps_added} new dependencies")
    
    # Write modified trace
    write_chakra_trace(output_file, nodes, input_file)
    print(f"  Wrote: {output_file}")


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
    
    print(f"Stage 7: Fixing COMM node dependencies")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    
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
    
    total_deps_added = 0
    for input_file in et_files:
        output_file = output_dir / input_file.name
        process_trace_file(str(input_file), str(output_file))
    
    print(f"\n✓ Stage 7 complete! Processed {len(et_files)} trace files")
    print(f"  Output directory: {output_dir}")


if __name__ == "__main__":
    main()

