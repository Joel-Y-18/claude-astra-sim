#!/usr/bin/env python3
"""
Add metadata node (ID 0) to Chakra traces for ASTRA-sim compatibility.
ASTRA-sim expects a metadata node with ID 0 at the beginning of each trace.
"""

import sys
import os

# Add paths for Chakra imports
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/src/third_party/utils')

from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def fix_trace(input_file, output_file=None, overwrite=True):
    """Add metadata node with ID 0 to the beginning of the trace by replicating first node."""
    
    if output_file is None:
        # Always use temp file and replace
        output_file = input_file + '.tmp'
        overwrite = True
    
    print(f"Processing: {input_file}")
    if not overwrite and output_file != input_file + '.tmp':
        print(f"  Output:    {output_file}")
    
    with open(input_file, 'rb') as f_in, open(output_file, 'wb') as f_out:
        # Read global metadata
        global_metadata = GlobalMetadata()
        if not decode_msg(f_in, global_metadata):
            print(f"ERROR: Could not read global metadata from {input_file}")
            return False
        
        # Write global metadata
        encode_msg(f_out, global_metadata)
        
        # Read the first node to use as template
        first_node = Node()
        if not decode_msg(f_in, first_node):
            print(f"ERROR: Could not read first node from {input_file}")
            return False
        
        # Create a copy of the first node with ID 0 (no dependencies)
        metadata_node = Node()
        metadata_node.CopyFrom(first_node)
        metadata_node.id = 0
        metadata_node.name = f"{first_node.name}_metadata"
        # Clear all dependencies for the metadata node
        del metadata_node.data_deps[:]
        del metadata_node.ctrl_deps[:]
        
        encode_msg(f_out, metadata_node)
        print(f"  ✓ Added metadata node (ID 0, replicated from first node: {first_node.name})")
        
        # Reset to read all nodes from the beginning (after metadata)
        f_in.seek(0)
        decode_msg(f_in, GlobalMetadata())  # Skip metadata
        
        # First pass: collect all node IDs from original trace
        original_node_ids = set()
        while True:
            node = Node()
            if not decode_msg(f_in, node):
                break
            original_node_ids.add(node.id)
        
        # Reset to copy nodes
        f_in.seek(0)
        decode_msg(f_in, GlobalMetadata())  # Skip metadata again
        
        # Copy all nodes, incrementing their IDs by 1
        node_count = 0
        while True:
            node = Node()
            if not decode_msg(f_in, node):
                break
            
            # Increment node ID
            old_id = node.id
            node.id = old_id + 1
            
            # Increment dependency IDs, but filter out invalid references
            node.data_deps[:] = [dep + 1 for dep in node.data_deps if dep in original_node_ids]
            node.ctrl_deps[:] = [dep + 1 for dep in node.ctrl_deps if dep in original_node_ids]
            
            encode_msg(f_out, node)
            node_count += 1
        
        print(f"  ✓ Processed {node_count} nodes (IDs shifted by +1)")
    
    # Replace original file if output_file was temp
    if overwrite and output_file == input_file + '.tmp':
        os.replace(output_file, input_file)
        print(f"  ✓ Updated: {input_file}")
    else:
        print(f"  ✓ Saved:   {output_file}")
    
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: fix_chakra_traces.py <trace_file> [trace_file2 ...]")
        print("   or: fix_chakra_traces.py <directory>")
        print("   or: fix_chakra_traces.py --separate <directory>  (write to separate files)")
        sys.exit(1)
    
    # Check for --separate flag
    overwrite = True
    paths = sys.argv[1:]
    if '--separate' in paths:
        overwrite = False
        paths.remove('--separate')
    
    if not paths:
        print("Error: No paths specified")
        sys.exit(1)
    
    for path in paths:
        if os.path.isdir(path):
            # Process all .et files in directory
            et_files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.et')]
            if not et_files:
                print(f"No .et files found in {path}")
                continue
            
            print(f"\nProcessing directory: {path}")
            print(f"Found {len(et_files)} trace files")
            print("=" * 80)
            
            for et_file in sorted(et_files):
                fix_trace(et_file, overwrite=overwrite)
                print()
        
        elif os.path.isfile(path) and path.endswith('.et'):
            # Process single file
            fix_trace(path, overwrite=overwrite)
            print()
        
        else:
            print(f"Skipping {path} (not a .et file or directory)")
    
    print("=" * 80)
    print("✓ All traces fixed!")


if __name__ == '__main__':
    main()

