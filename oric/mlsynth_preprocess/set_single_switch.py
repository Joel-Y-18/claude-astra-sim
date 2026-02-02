#!/usr/bin/env python3
"""
Stage 9: Set all involved_dim to use only dimension 0 (single switch mode).

This makes ALL traffic (TP, PP, DP, EP) go through a single network dimension,
enabling proper testing of a shared switch configuration where all 64 GPUs
connect to one switch.

Before:
  - TP nodes:    involved_dim = [False, False, True]  (dimension 2)
  - PP nodes:    involved_dim = [False, True, False]  (dimension 1)
  - DP nodes:    involved_dim = [True, False, False]  (dimension 0)

After:
  - ALL nodes:   involved_dim = [True]                (dimension 0 only)

Usage:
  python set_single_switch.py <trace_directory>

The trace directory should contain .et files that already have involved_dim set.
This script modifies them in place to use only dimension 0.
"""

import sys
import os
from pathlib import Path

# Add Chakra protobuf paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import GlobalMetadata, Node, NodeType, AttributeProto
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def set_single_switch_dim(et_file):
    """Set all involved_dim attributes to [True] (dimension 0 only)."""
    temp_file = et_file + '.tmp'
    nodes_updated = 0
    
    with open(et_file, 'rb') as f_in, open(temp_file, 'wb') as f_out:
        # Copy metadata
        metadata = GlobalMetadata()
        decode_msg(f_in, metadata)
        encode_msg(f_out, metadata)
        
        # Process nodes
        while True:
            node = Node()
            if not decode_msg(f_in, node):
                break
            
            # Find and modify involved_dim attribute
            for attr in node.attr:
                if attr.name == 'involved_dim':
                    # Clear existing values
                    attr.bool_list.values[:] = []
                    # Set to [True] - only dimension 0
                    attr.bool_list.values.append(True)
                    nodes_updated += 1
                    break
            
            # Write node
            encode_msg(f_out, node)
    
    # Replace original
    os.replace(temp_file, et_file)
    return nodes_updated


def process_directory(trace_dir):
    """Process all .et files in a directory."""
    trace_dir = Path(trace_dir)
    
    if not trace_dir.is_dir():
        print(f"Error: {trace_dir} is not a directory")
        sys.exit(1)
    
    et_files = sorted(trace_dir.glob("*.et"))
    
    if not et_files:
        print(f"No .et files found in {trace_dir}")
        sys.exit(1)
    
    print(f"Stage 9: Setting single switch mode (all traffic -> dimension 0)")
    print(f"Processing {len(et_files)} trace files in {trace_dir}")
    print("=" * 80)
    
    total_updated = 0
    for et_file in et_files:
        updated = set_single_switch_dim(str(et_file))
        print(f"  {et_file.name}: modified {updated} nodes to use dimension 0")
        total_updated += updated
    
    print("=" * 80)
    print(f"✓ Total: {total_updated} nodes now use dimension 0 only")
    print()
    print("Use with network config: 1D_64npus_shared_switch.yml")
    print("Use with system config:  1D_64npus.json")
    return total_updated


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    
    trace_dir = sys.argv[1]
    process_directory(trace_dir)


if __name__ == '__main__':
    main()
