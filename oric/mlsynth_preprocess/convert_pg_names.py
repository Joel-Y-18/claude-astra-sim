#!/usr/bin/env python3
"""
Stage 4.1: Convert string pg_names to numeric IDs for ASTRA-sim compatibility.

ASTRA-sim expects pg_name attributes and comm_groups.json keys to be numeric strings
(e.g., "1", "2", "3") that can be parsed with std::stoi().

MLSynth generates descriptive string names (e.g., "tp_0", "pp_0_tp_1").

This script:
1. Builds a mapping from string pg_names to numeric IDs
2. Updates pg_name attributes in all .et files
3. Updates comm_groups.json keys to be numeric
"""

import sys
import os
import json
from pathlib import Path
from multiprocessing import Pool, cpu_count

# Add Chakra protobuf paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def build_pg_name_mapping(comm_groups_file):
    """Build a mapping from string pg_names to numeric IDs.
    
    Returns:
        dict: string_pg_name -> numeric_id (as string)
    """
    if not os.path.exists(comm_groups_file):
        return {}
    
    with open(comm_groups_file, 'r') as f:
        comm_groups = json.load(f)
    
    # Check if already numeric
    all_numeric = all(key.isdigit() for key in comm_groups.keys())
    if all_numeric:
        print("  comm_groups.json already has numeric keys, no conversion needed")
        return {}
    
    # Create mapping: original_name -> numeric_id
    # Start from 1 (ASTRA-sim uses pgNameInt + 1 internally in some places)
    mapping = {}
    for idx, pg_name in enumerate(sorted(comm_groups.keys()), start=1):
        mapping[pg_name] = str(idx)
    
    return mapping


def convert_comm_groups(comm_groups_file, pg_name_mapping):
    """Convert comm_groups.json to use numeric keys."""
    if not os.path.exists(comm_groups_file):
        return
    
    with open(comm_groups_file, 'r') as f:
        comm_groups = json.load(f)
    
    # Create new comm_groups with numeric keys
    new_comm_groups = {}
    for pg_name, ranks in comm_groups.items():
        new_id = pg_name_mapping.get(pg_name, pg_name)
        new_comm_groups[new_id] = ranks
    
    # Write back
    with open(comm_groups_file, 'w') as f:
        json.dump(new_comm_groups, f, indent=2, sort_keys=lambda x: int(x) if x.isdigit() else x)
    
    print(f"  Converted comm_groups.json: {len(new_comm_groups)} groups with numeric keys")


def convert_pg_names_in_et(et_file, pg_name_mapping):
    """Convert pg_name attributes in ET file to numeric IDs."""
    if not pg_name_mapping:
        return 0
    
    temp_file = et_file + '.tmp'
    pg_names_converted = 0
    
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
            
            # Convert pg_name if present
            for attr in node.attr:
                if attr.name == 'pg_name' and attr.string_val in pg_name_mapping:
                    attr.string_val = pg_name_mapping[attr.string_val]
                    pg_names_converted += 1
            
            # Write node
            encode_msg(f_out, node)
    
    # Replace original
    os.replace(temp_file, et_file)
    return pg_names_converted


def process_single_file(args):
    """Process a single .et file (for multiprocessing)."""
    et_file_path, pg_name_mapping = args
    et_file = Path(et_file_path)
    converted = convert_pg_names_in_et(str(et_file), pg_name_mapping)
    return (et_file.name, converted)


def process_directory(trace_dir, num_workers=None):
    """Process all .et files in a directory using multiprocessing."""
    trace_dir = Path(trace_dir)
    
    if not trace_dir.is_dir():
        print(f"Error: {trace_dir} is not a directory")
        sys.exit(1)
    
    et_files = sorted(trace_dir.glob("*.et"))
    
    if not et_files:
        print(f"No .et files found in {trace_dir}")
        sys.exit(1)
    
    # Build pg_name mapping from comm_groups.json
    comm_groups_file = trace_dir / "comm_groups.json"
    pg_name_mapping = build_pg_name_mapping(str(comm_groups_file))
    
    if not pg_name_mapping:
        print("No pg_name conversion needed")
        return 0
    
    print(f"Built pg_name mapping: {len(pg_name_mapping)} groups")
    for old_name, new_id in sorted(pg_name_mapping.items(), key=lambda x: int(x[1])):
        print(f"    {old_name} -> {new_id}")
    
    # Use all CPUs by default
    if num_workers is None:
        num_workers = cpu_count()
    
    print(f"\nProcessing {len(et_files)} trace files in {trace_dir}")
    print(f"Using {num_workers} parallel workers")
    print("=" * 80)
    
    # Process files in parallel
    work_items = [(str(f), pg_name_mapping) for f in et_files]
    with Pool(num_workers) as pool:
        results = pool.map(process_single_file, work_items)
    
    total_converted = 0
    for name, converted in results:
        print(f"  {name}: converted {converted} pg_names")
        total_converted += converted
    
    # Convert comm_groups.json
    convert_comm_groups(str(comm_groups_file), pg_name_mapping)
    
    print("=" * 80)
    print(f"✓ Total: converted {total_converted} pg_names in ET files")
    return total_converted


def main():
    if len(sys.argv) != 2:
        print("Usage: python convert_pg_names.py <trace_directory>")
        print()
        print("Converts string pg_names to numeric IDs for ASTRA-sim compatibility.")
        print()
        print("Example:")
        print("  Before: pg_name='tp_0', comm_groups={'tp_0': [0,1,2,3]}")
        print("  After:  pg_name='1',    comm_groups={'1': [0,1,2,3]}")
        sys.exit(1)
    
    trace_dir = sys.argv[1]
    process_directory(trace_dir)


if __name__ == '__main__':
    main()

