#!/usr/bin/env python3
"""
Patch megatron-core 0.8.0 parallel_state.py to add group_desc parameter to torch.distributed.new_group() calls.
"""

import re
import sys

def patch_parallel_state(file_path):
    with open(file_path, 'r') as f:
        content = f.read()
    
    # First pass: Fix multi-line new_group calls with pg_options
    # These are patterns like: for ranks in rank_generator.get_ranks('X'):
    #                              group = torch.distributed.new_group(
    #                                  ranks, timeout=timeout, pg_options=get_nccl_options('X', nccl_comm_cfgs)
    #                              )
    multiline_patches = [
        # DATA_PARALLEL_GROUP (main NCCL group)
        (r"(for ranks in rank_generator\.get_ranks\('dp'\):\s+group = torch\.distributed\.new_group\(\s+ranks, timeout=timeout, pg_options=get_nccl_options\('dp', nccl_comm_cfgs\)\s+)\)",
         r'\1, group_desc="DATA_PARALLEL_GROUP"\n        )'),
        
        # TENSOR_MODEL_PARALLEL_GROUP
        (r"(for ranks in rank_generator\.get_ranks\('tp'\):\s+group = torch\.distributed\.new_group\(\s+ranks, timeout=timeout, pg_options=get_nccl_options\('tp', nccl_comm_cfgs\)\s+)\)",
         r'\1, group_desc="TENSOR_MODEL_PARALLEL_GROUP"\n        )'),
        
        # PIPELINE_MODEL_PARALLEL_GROUP  
        (r"(for ranks in rank_generator\.get_ranks\('pp'\):\s+group = torch\.distributed\.new_group\(\s+ranks, timeout=timeout, pg_options=get_nccl_options\('pp', nccl_comm_cfgs\)\s+)\)",
         r'\1, group_desc="PIPELINE_MODEL_PARALLEL_GROUP"\n        )'),
        
        # CONTEXT_PARALLEL_GROUP
        (r"(for ranks in rank_generator\.get_ranks\('cp'\):\s+group = torch\.distributed\.new_group\(\s+ranks, timeout=timeout, pg_options=get_nccl_options\('cp', nccl_comm_cfgs\)\s+)\)",
         r'\1, group_desc="CONTEXT_PARALLEL_GROUP"\n        )'),
        
        # EXPERT_MODEL_PARALLEL_GROUP (if exists in megatron 0.8.0)
        (r"(for ranks in rank_generator\.get_ranks\('ep'\):\s+group = torch\.distributed\.new_group\(\s+ranks, timeout=timeout, pg_options=get_nccl_options\('ep', nccl_comm_cfgs\)\s+)\)",
         r'\1, group_desc="EXPERT_MODEL_PARALLEL_GROUP"\n        )'),
    ]
    
    for pattern, replacement in multiline_patches:
        content = re.sub(pattern, replacement, content, flags=re.MULTILINE | re.DOTALL)
    
    # Second pass: Fix single-line and remaining patterns
    lines = content.split('\n')
    patched_lines = []
    
    for i, line in enumerate(lines):
        patched_line = line
        
        # Check if this line contains torch.distributed.new_group
        if 'torch.distributed.new_group(' in line and 'group_desc=' not in line:
            # Look ahead to find the group assignment (could be multiple lines)
            context = '\n'.join(lines[max(0, i-5):min(len(lines), i+10)])
            
            # Only patch single-line calls (multi-line already done)
            if line.rstrip().endswith(')'):
                if '_EMBEDDING_GROUP' in context and 'POSITION_EMBEDDING' not in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="EMBEDDING_GROUP")'
                elif '_POSITION_EMBEDDING_GROUP' in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="POSITION_EMBEDDING_GROUP")'
                elif '_DATA_PARALLEL_GROUP_WITH_CP = ' in context and 'gloo' not in line:
                    patched_line = line.rstrip()[:-1] + ', group_desc="DATA_PARALLEL_GROUP_WITH_CP")'
                elif '_DATA_PARALLEL_GROUP = ' in context and 'gloo' not in line and 'WITH_CP' not in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="DATA_PARALLEL_GROUP")'
                elif 'backend="gloo"' in line and 'DATA_PARALLEL' in context:
                    if 'group_desc=' not in line:
                        patched_line = line.replace('backend="gloo")', 'backend="gloo", group_desc="DATA_PARALLEL_GROUP_GLOO")')
                elif '_MODEL_AND_EXPERT_PARALLEL_GROUP' in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="MODEL_AND_EXPERT_PARALLEL_GROUP")'
                elif '_TENSOR_AND_DATA_PARALLEL_GROUP' in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="TENSOR_AND_DATA_PARALLEL_GROUP")'
                elif '_TENSOR_AND_CONTEXT_PARALLEL_GROUP' in context:
                    patched_line = line.rstrip()[:-1] + ', group_desc="TENSOR_AND_CONTEXT_PARALLEL_GROUP")'
                
        patched_lines.append(patched_line)
    
    patched_content = '\n'.join(patched_lines)
    
    # Write patched content
    with open(file_path, 'w') as f:
        f.write(patched_content)
    
    print(f"✓ Patched {file_path}")
    print(f"  Added group_desc to torch.distributed.new_group() calls")

if __name__ == '__main__':
    import os
    
    # Try to find parallel_state.py in common locations
    possible_paths = [
        # Local venv (relative to script)
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '../.venv_megatron/lib/python3.10/site-packages/megatron/core/parallel_state.py'),
        # System-wide installation (Docker)
        '/usr/local/lib/python3.10/dist-packages/megatron/core/parallel_state.py',
        # Alternative system path
        '/usr/lib/python3.10/site-packages/megatron/core/parallel_state.py',
    ]
    
    parallel_state_path = None
    for path in possible_paths:
        if os.path.exists(path):
            parallel_state_path = path
            break
    
    if not parallel_state_path:
        print(f"Error: parallel_state.py not found in any of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
        sys.exit(1)
    
    patch_parallel_state(parallel_state_path)


