#!/usr/bin/env python3
"""
Patch megatron/training/initialize.py to fix race condition in fused kernels loading.

This adds a barrier around fused kernels loading to ensure all ranks synchronize
properly, preventing race conditions during initialization.
"""

import os
import sys
import re

def find_megatron_training():
    """Find the megatron training module path (from Megatron-LM, not megatron-core)."""
    # Try common locations
    possible_paths = [
        os.path.expanduser("~/Megatron-LM/megatron/training"),
        "/opt/megatron/megatron/training",
        os.environ.get("MEGATRON_PATH", "") + "/megatron/training",
    ]
    
    for path in possible_paths:
        if os.path.exists(os.path.join(path, "initialize.py")):
            return path
    
    # Try to find via import (if Megatron-LM is in PYTHONPATH)
    try:
        import megatron.training
        return os.path.dirname(megatron.training.__file__)
    except ImportError:
        pass
    
    print("WARNING: Could not find megatron/training/initialize.py")
    print("Please specify --path or set MEGATRON_PATH environment variable")
    return None

def patch_initialize(megatron_training_path: str, dry_run: bool = False):
    """
    Patch initialize.py to add barrier around fused kernels loading.
    
    Changes:
    1. Add torch.distributed.barrier() before fused_kernels.load()
    2. Add barrier in the else branch as well
    """
    if not megatron_training_path:
        return False
        
    init_path = os.path.join(megatron_training_path, "initialize.py")
    
    if not os.path.exists(init_path):
        print(f"WARNING: {init_path} not found")
        return False
    
    with open(init_path, 'r') as f:
        content = f.read()
    
    # Check if already patched
    if "# PATCH: barrier for fused kernels" in content:
        print(f"[initialize.py] Already patched, skipping")
        return True
    
    # Pattern to find fused_kernels.load(args) call
    # Original might look like:
    #     fused_kernels.load(args)
    # Or it might be in an if/else block
    
    patch_applied = False
    new_content = content
    
    # Pattern 1: Simple fused_kernels.load(args) call
    pattern1 = r'(\s+)(fused_kernels\.load\(args\))'
    if re.search(pattern1, content):
        replacement1 = r'''\1# PATCH: barrier for fused kernels
\1torch.distributed.barrier()
\1\2
\1torch.distributed.barrier()'''
        new_content = re.sub(pattern1, replacement1, new_content, count=1)
        patch_applied = True
    
    # Pattern 2: Commented out fused_kernels.load(args)
    pattern2 = r'(\s+)(#\s*fused_kernels\.load\(args\))'
    if re.search(pattern2, new_content) and not patch_applied:
        replacement2 = r'''\1# PATCH: barrier for fused kernels (load is disabled)
\1torch.distributed.barrier()
\1\2
\1torch.distributed.barrier()'''
        new_content = re.sub(pattern2, replacement2, new_content, count=1)
        patch_applied = True
    
    if not patch_applied:
        print("WARNING: Could not find fused_kernels.load pattern")
        print("         Manual patching may be required")
        return False
    
    if dry_run:
        print(f"[initialize.py] Would apply patch (dry run)")
        return True
    
    # Backup original
    backup_path = init_path + ".orig"
    if not os.path.exists(backup_path):
        with open(backup_path, 'w') as f:
            f.write(content)
        print(f"[initialize.py] Backed up to {backup_path}")
    
    # Write patched file
    with open(init_path, 'w') as f:
        f.write(new_content)
    
    print(f"[initialize.py] Patched successfully")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Patch initialize.py for fused kernels barrier")
    parser.add_argument('--dry-run', action='store_true', help="Show what would be changed")
    parser.add_argument('--path', type=str, help="Path to megatron/training directory")
    args = parser.parse_args()
    
    if args.path:
        megatron_training_path = args.path
    else:
        megatron_training_path = find_megatron_training()
    
    if megatron_training_path:
        print(f"Megatron training path: {megatron_training_path}")
        patch_initialize(megatron_training_path, dry_run=args.dry_run)
    else:
        print("ERROR: Could not find megatron training directory")
        sys.exit(1)


if __name__ == '__main__':
    main()
