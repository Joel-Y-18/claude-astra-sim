#!/usr/bin/env python3
"""
Add metadata node (ID 0) and convert METADATA_NODEs to COMP_NODEs for analytical backend.
This is an alternative to fix_chakra_traces.py for analytical backend compatibility.
Extracts process group info from METADATA_NODEs before conversion.
"""

import sys
import os
import json

# Add paths for Chakra imports
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/src/third_party/utils')

from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def extract_process_groups_from_trace(trace_file):
    """Extract process group information from METADATA_NODEs."""
    process_groups = {}
    
    with open(trace_file, 'rb') as f:
        # Skip global metadata
        global_metadata = GlobalMetadata()
        if not decode_msg(f, global_metadata):
            return process_groups
        
        # Read all nodes and look for METADATA_NODEs with process group info
        while True:
            node = Node()
            if not decode_msg(f, node):
                break
            
            if node.type == NodeType.METADATA_NODE:
                # Check if inputs field has process group info
                if node.HasField('inputs') and node.inputs.values:
                    # The inputs.values is a repeated string field
                    pg_info_str = ''.join(node.inputs.values)
                    
                    if pg_info_str.startswith('[') and pg_info_str.endswith(']'):
                        try:
                            pg_list = json.loads(pg_info_str)
                            for pg in pg_list:
                                if 'pg_name' in pg and 'ranks' in pg:
                                    pg_name = int(pg['pg_name'])
                                    ranks = pg['ranks']
                                    
                                    # Store the process group
                                    if pg_name not in process_groups:
                                        process_groups[pg_name] = ranks
                        except json.JSONDecodeError:
                            pass
    
    return process_groups


def create_analytical_comm_groups(trace_dir, output_file):
    """Extract process groups from all traces and create comm_groups.json with IDs > 0."""
    
    # Find all .et files
    et_files = [f for f in os.listdir(trace_dir) if f.endswith('.et')]
    if not et_files:
        print(f"  Warning: No .et files found in {trace_dir}")
        return
    
    # Extract process groups from all traces
    all_pg = {}
    for et_file in et_files:
        trace_path = os.path.join(trace_dir, et_file)
        pg_dict = extract_process_groups_from_trace(trace_path)
        all_pg.update(pg_dict)
    
    if not all_pg:
        print(f"  Warning: No process groups found in traces")
        return
    
    print(f"  Found {len(all_pg)} unique process groups")
    
    # Find max pg_name
    max_pg_name = max(all_pg.keys())
    
    # Create new comm_groups with shifted IDs
    # Move pg_name 0 to max_pg_name + 1, keep others
    new_comm_groups = {}
    
    for pg_name, ranks in sorted(all_pg.items()):
        if pg_name == 0:
            new_id = max_pg_name + 1
            new_comm_groups[str(new_id)] = ranks if ranks else list(range(4))  # Assume 4 GPUs if empty
            print(f"  Moved pg_name 0 -> {new_id}")
        else:
            new_comm_groups[str(pg_name)] = ranks
    
    # Write to output file
    with open(output_file, 'w') as f:
        json.dump(new_comm_groups, f, indent=2)
    
    print(f"  Created comm_groups.json with {len(new_comm_groups)} groups")


def fix_trace_for_analytical(input_file, output_file=None, overwrite=True):
    """Add metadata node with ID 0 and convert all METADATA_NODEs to COMP_NODEs."""
    
    if output_file is None:
        # Always use temp file and replace
        output_file = input_file + '.tmp'
        overwrite = True
    
    print(f"Processing: {input_file}")
    if not overwrite and output_file != input_file + '.tmp':
        print(f"  Output:    {output_file}")
    
    converted_count = 0
    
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
        # Force it to be a COMP_NODE with zero duration
        metadata_node.type = NodeType.COMP_NODE
        # Clear all dependencies for the metadata node
        del metadata_node.data_deps[:]
        del metadata_node.ctrl_deps[:]
        # Ensure it has duration attribute with value 0
        has_duration = False
        for attr in metadata_node.attr:
            if attr.name == "duration":
                attr.uint64_val = 0
                has_duration = True
                break
        if not has_duration:
            dur_attr = metadata_node.attr.add()
            dur_attr.name = "duration"
            dur_attr.uint64_val = 0
        
        encode_msg(f_out, metadata_node)
        print(f"  ✓ Added metadata node (ID 0, COMP_NODE, replicated from first node)")
        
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
        
        # Copy all nodes, incrementing their IDs by 1 and converting METADATA_NODEs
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
            
            # Convert METADATA_NODE to COMP_NODE
            if node.type == NodeType.METADATA_NODE:
                node.type = NodeType.COMP_NODE
                # Add duration attribute with value 0
                has_duration = False
                for attr in node.attr:
                    if attr.name == "duration":
                        attr.uint64_val = 0
                        has_duration = True
                        break
                
                if not has_duration:
                    dur_attr = node.attr.add()
                    dur_attr.name = "duration"
                    dur_attr.uint64_val = 0
                
                converted_count += 1
            
            encode_msg(f_out, node)
            node_count += 1
        
        print(f"  ✓ Processed {node_count} nodes (IDs shifted by +1)")
        print(f"  ✓ Converted {converted_count} METADATA_NODE → COMP_NODE")
    
    # Replace original file if output_file was temp
    if overwrite and output_file == input_file + '.tmp':
        os.replace(output_file, input_file)
        print(f"  ✓ Updated: {input_file}")
    else:
        print(f"  ✓ Saved:   {output_file}")
    
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: fix_chakra_traces_analytical.py <trace_file> [trace_file2 ...]")
        print("   or: fix_chakra_traces_analytical.py <directory>")
        print("   or: fix_chakra_traces_analytical.py --separate <directory>  (write to separate files)")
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
            
            # Process all trace files (convert METADATA_NODEs to COMP_NODEs)
            for et_file in sorted(et_files):
                fix_trace_for_analytical(et_file, overwrite=overwrite)
                print()
        
        elif os.path.isfile(path) and path.endswith('.et'):
            # Process single file
            fix_trace_for_analytical(path, overwrite=overwrite)
            print()
        
        else:
            print(f"Skipping {path} (not a .et file or directory)")
    
    print("=" * 80)
    print("✓ All traces fixed for analytical backend!")


if __name__ == '__main__':
    main()

