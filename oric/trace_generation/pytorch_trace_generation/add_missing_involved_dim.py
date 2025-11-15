#!/usr/bin/env python3
"""
Add missing involved_dim attributes to COMM_COLL nodes in stage5 ET files.
Uses METADATA node to map pg_name -> pg_desc, treating 'undefined' as DATA_PARALLEL_GROUP.
"""
import sys
import os
import json

sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/src/third_party/utils')
from et_def_pb2 import GlobalMetadata, Node, COMM_COLL_NODE, METADATA_NODE
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def pg_desc_to_involved_dim(pg_desc):
    """Map pg_desc string to involved_dim [DP, PP, TP] boolean array."""
    if not pg_desc:
        return None
    
    # Treat 'undefined' as DATA_PARALLEL_GROUP
    if pg_desc == 'undefined':
        pg_desc = 'DATA_PARALLEL_GROUP'
    
    pg_desc_lower = pg_desc.lower()
    
    # DP patterns
    if 'data_parallel' in pg_desc_lower:
        return [True, False, False]  # DP
    
    # PP patterns
    elif 'pipeline' in pg_desc_lower:
        return [False, True, False]  # PP
    
    # TP patterns
    elif 'tensor' in pg_desc_lower or 'model_parallel' in pg_desc_lower:
        return [False, False, True]  # TP
    
    return None


def extract_pg_mapping(et_file):
    """Extract pg_name -> pg_desc mapping from METADATA node"""
    pg_mapping = {}
    
    with open(et_file, 'rb') as fp:
        decode_msg(fp, GlobalMetadata())
        
        while True:
            node = Node()
            if not decode_msg(fp, node):
                break
            
            if node.type == METADATA_NODE and 'process_group' in node.name:
                if node.HasField('inputs') and node.inputs.values:
                    pg_str = node.inputs.values
                    
                    # Strip Python list wrapper if present
                    if pg_str.startswith("['") and pg_str.endswith("']"):
                        pg_str = pg_str[2:-2]
                    
                    try:
                        pg_data = json.loads(pg_str)
                        for pg in pg_data:
                            pg_name = pg.get('pg_name')
                            pg_desc = pg.get('pg_desc', 'undefined')
                            if pg_name:
                                pg_mapping[pg_name] = pg_desc
                    except json.JSONDecodeError:
                        pass
                break  # Only process first METADATA node
    
    return pg_mapping


def add_involved_dim_to_et(et_file, pg_mapping):
    """Add involved_dim attribute to COMM_COLL nodes that are missing it"""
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
            
            # Check if this is a COMM_COLL node
            if node.type == COMM_COLL_NODE:
                # Check if it already has involved_dim
                has_involved_dim = False
                pg_name = None
                
                for attr in node.attr:
                    if attr.name == 'involved_dim':
                        has_involved_dim = True
                    elif attr.name == 'pg_name':
                        pg_name = attr.string_val
                
                # If missing involved_dim and has pg_name, add it
                if not has_involved_dim and pg_name and pg_name in pg_mapping:
                    pg_desc = pg_mapping[pg_name]
                    involved_dim = pg_desc_to_involved_dim(pg_desc)
                    
                    if involved_dim:
                        # Add involved_dim attribute
                        attr = node.attr.add()
                        attr.name = 'involved_dim'
                        for val in involved_dim:
                            attr.bool_list.values.append(val)
                        nodes_updated += 1
            
            # Write node
            encode_msg(f_out, node)
    
    # Replace original
    os.replace(temp_file, et_file)
    return nodes_updated


def main():
    if len(sys.argv) != 2:
        print("Usage: python add_missing_involved_dim.py <stage5_directory>")
        print()
        print("Example: python add_missing_involved_dim.py dgx/traces/.../tp2_pp2_dp2/stage5_et")
        sys.exit(1)
    
    stage5_dir = sys.argv[1]
    
    if not os.path.isdir(stage5_dir):
        print(f"Error: Directory {stage5_dir} does not exist")
        sys.exit(1)
    
    print(f"Adding missing involved_dim attributes in {stage5_dir}")
    print()
    
    # Find all .et files
    et_files = [f for f in os.listdir(stage5_dir) if f.endswith('.et')]
    
    if not et_files:
        print(f"No .et files found in {stage5_dir}")
        sys.exit(1)
    
    total_updated = 0
    for et_file in sorted(et_files):
        file_path = os.path.join(stage5_dir, et_file)
        
        # Extract pg_name -> pg_desc mapping
        pg_mapping = extract_pg_mapping(file_path)
        
        # Add missing involved_dim
        updated = add_involved_dim_to_et(file_path, pg_mapping)
        total_updated += updated
        
        if updated > 0:
            print(f"  ✓ {et_file}: added involved_dim to {updated} nodes")
        else:
            print(f"  - {et_file}: all nodes already have involved_dim")
    
    print()
    print(f"✓ Total updated: {total_updated} nodes")
    print()


if __name__ == '__main__':
    main()






