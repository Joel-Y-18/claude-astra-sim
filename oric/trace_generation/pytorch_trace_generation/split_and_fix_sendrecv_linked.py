#!/usr/bin/env python3
"""
Split coalesced ncclDevKernel_SendRecv nodes in linked JSON based on preceding c10d operations.

This script:
1. Finds each ncclDevKernel_SendRecv node
2. Looks at the c10d::send / c10d::recv_ operations that precede it
3. Splits the kernel node if multiple c10d ops were coalesced
4. Updates the metadata (inputs) to match each c10d operation
5. Updates all dependencies to point to the correct split nodes

This must run BEFORE chakra_converter to preserve correct dependencies.
"""

import json
import sys
import os


def split_coalesced_in_linked_json(linked_json_path):
    """Split coalesced SendRecv kernels based on preceding c10d operations."""
    
    with open(linked_json_path, 'r') as f:
        data = json.load(f)
    
    nodes = data.get('nodes', [])
    
    # Pass 1: Match c10d operations to kernel nodes based on position in trace
    print(f"  Analyzing {len(nodes)} nodes...")
    
    # Track c10d operations and kernels as we scan
    pending_c10d_ops = []  # c10d ops waiting to be matched to a kernel
    kernel_to_c10d = {}  # {kernel_id: [list of c10d ops]}
    all_c10d_ops = []  # All c10d ops in order (for indexing later)
    
    for node in nodes:
        name = node.get('name', '')
        
        if name in ['c10d::send', 'c10d::recv_']:
            # Add to pending c10d operations
            direction = 'send' if 'send' in name else 'recv'
            vals = node.get('inputs', {}).get('values', [])
            peer = vals[2] if len(vals) > 2 else None
            
            c10d_op = {
                'id': node['id'],
                'direction': direction,
                'peer': peer,
                'inputs': node.get('inputs'),
            }
            all_c10d_ops.append(c10d_op)
            pending_c10d_ops.append(len(all_c10d_ops) - 1)  # Store index
        
        elif 'ncclDevKernel_SendRecv' in name:
            # This kernel corresponds to all pending c10d ops
            if pending_c10d_ops:
                kernel_to_c10d[node['id']] = pending_c10d_ops.copy()
                pending_c10d_ops = []  # Reset for next kernel
    
    print(f"  Found {len(all_c10d_ops)} c10d ops and {len(kernel_to_c10d)} kernel nodes")
    
    
    # Pass 2: Split kernels and update nodes
    new_nodes = []
    next_id = max(node['id'] for node in nodes) + 1
    split_map = {}  # {original_id: [new_id1, new_id2, ...]}
    nodes_added = 0
    
    for node in nodes:
        node_id = node['id']
        
        if node_id in kernel_to_c10d:
            # This kernel needs metadata update (and possibly splitting)
            c10d_indices = kernel_to_c10d[node_id]
            num_splits = len(c10d_indices)
            
            if num_splits > 1:
                print(f"  Splitting kernel {node_id} into {num_splits} operations")
            
            # Save original ctrl_deps to preserve for all splits
            original_ctrl_deps = node.get('ctrl_deps')
            original_node_copy = json.loads(json.dumps(node))  # Save clean copy for duplicates
            
            split_ids = []
            for i, c10d_idx in enumerate(c10d_indices):
                if i == 0:
                    # Use original node for first operation
                    new_node = node
                else:
                    # Create duplicate from ORIGINAL (not from modified)
                    new_node = json.loads(json.dumps(original_node_copy))
                    new_node['id'] = next_id
                    next_id += 1
                    nodes_added += 1
                
                # Ensure ctrl_deps is preserved from original
                new_node['ctrl_deps'] = original_ctrl_deps
                
                # ALWAYS update metadata from corresponding c10d operation
                # This fixes both coalesced nodes AND incorrectly-marked kernels (like "init")
                c10d_op = all_c10d_ops[c10d_idx]
                
                # Update the inputs with c10d metadata
                # Layout: [Tensor, [pg_id,is_p2p], [pg_name,pg_desc], peer, direction, ...]
                vals = list(new_node.get('inputs', {}).get('values', []))
                if len(vals) >= 5:
                    # Update peer (vals[3]) and direction (vals[4]) from c10d
                    vals[3] = c10d_op['peer']
                    vals[4] = c10d_op['direction']
                    new_node['inputs']['values'] = vals
                    
                    # Update tensor shapes from c10d
                    if c10d_op.get('inputs') and 'shapes' in c10d_op['inputs']:
                        new_node['inputs']['shapes'] = c10d_op['inputs']['shapes']
                
                # Split duration evenly if multiple ops
                if num_splits > 1:
                    if 'inclusive_dur' in new_node:
                        new_node['inclusive_dur'] = original_node_copy.get('inclusive_dur', 0) / num_splits
                    if 'exclusive_dur' in new_node:
                        new_node['exclusive_dur'] = original_node_copy.get('exclusive_dur', 0) / num_splits
                
                split_ids.append(new_node['id'])
                new_nodes.append(new_node)
            
            split_map[node_id] = split_ids
        else:
            new_nodes.append(node)
    
    print(f"  Added {nodes_added} new nodes")
    
    # Pass 3: Update dependencies
    print(f"  Updating dependencies...")
    for node in new_nodes:
        node_id = node['id']
        
        # Don't update ctrl_deps of the split nodes themselves
        # (they keep their original parent)
        is_split_node = any(node_id in splits for splits in split_map.values())
        
        if not is_split_node:
            # Update ctrl_deps for OTHER nodes that depend on split nodes
            if 'ctrl_deps' in node and isinstance(node['ctrl_deps'], int):
                if node['ctrl_deps'] in split_map:
                    # Point to LAST split (the recv operation completes last)
                    node['ctrl_deps'] = split_map[node['ctrl_deps']][-1]
            
            # Update inter_thread_dep
            if node.get('inter_thread_dep') is not None:
                if node['inter_thread_dep'] in split_map:
                    # Point to LAST split
                    node['inter_thread_dep'] = split_map[node['inter_thread_dep']][-1]
    
    # Save modified JSON
    data['nodes'] = new_nodes
    with open(linked_json_path, 'w') as f:
        json.dump(data, f, indent=4)
    
    print(f"  ✓ Saved modified linked JSON")
    return nodes_added


def main():
    if len(sys.argv) < 2:
        print("Usage: python split_and_fix_sendrecv_linked.py <linked_rank*.json> ...")
        print("  Splits coalesced ncclDevKernel_SendRecv nodes based on c10d operations")
        sys.exit(1)
    
    total_added = 0
    for linked_json_path in sys.argv[1:]:
        if not os.path.exists(linked_json_path):
            print(f"Warning: {linked_json_path} not found")
            continue
        
        print(f"\nProcessing {linked_json_path}...")
        added = split_coalesced_in_linked_json(linked_json_path)
        total_added += added
    
    print(f"\n✓ Total nodes added: {total_added}")


if __name__ == "__main__":
    main()

