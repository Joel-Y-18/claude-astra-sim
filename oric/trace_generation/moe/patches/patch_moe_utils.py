#!/usr/bin/env python3
"""
Patch megatron/core/transformer/moe/moe_utils.py to disable Transformer Engine.

This ensures clean All-to-All operations without TE optimizations that might
hide communication patterns during profiling.
"""

import os
import sys
import re

def find_megatron_core():
    """Find the megatron-core installation path."""
    try:
        import megatron.core
        return os.path.dirname(megatron.core.__file__)
    except ImportError:
        print("ERROR: megatron-core not found. Install it first:")
        print("  pip install megatron-core")
        sys.exit(1)

def patch_moe_utils(megatron_core_path: str, dry_run: bool = False):
    """
    Patch moe_utils.py to disable Transformer Engine.
    
    Changes:
    1. Force HAVE_TE = False after the try/except import block
    2. Set te_general_gemm = None
    """
    moe_utils_path = os.path.join(
        megatron_core_path, "transformer", "moe", "moe_utils.py"
    )
    
    if not os.path.exists(moe_utils_path):
        print(f"WARNING: {moe_utils_path} not found")
        return False
    
    with open(moe_utils_path, 'r') as f:
        content = f.read()
    
    # Check if already patched
    if "# PATCH: Force disable TE" in content:
        print(f"[moe_utils.py] Already patched, skipping")
        return True
    
    # Pattern to find the TE import block and add our patch after it
    # Look for: except ImportError: ... HAVE_TE = False
    patch_marker = "# PATCH: Force disable TE for clean profiling\n"
    patch_code = """HAVE_TE = False
te_general_gemm = None
"""
    
    # Find where HAVE_TE is set to False in the except block
    pattern = r'(except ImportError:\s*\n\s*HAVE_TE = False)'
    
    if re.search(pattern, content):
        # Add our patch after the existing HAVE_TE = False line
        new_content = re.sub(
            pattern,
            r'\1\n\n' + patch_marker + patch_code,
            content
        )
    else:
        # Alternative: look for HAVE_TE assignment and override after imports
        # Find the end of imports section
        import_end_pattern = r'(HAVE_TE\s*=\s*(?:True|False))'
        match = re.search(import_end_pattern, content)
        if match:
            # Insert our patch after all HAVE_TE assignments
            insert_pos = content.rfind('HAVE_TE')
            line_end = content.find('\n', insert_pos)
            new_content = (
                content[:line_end+1] + 
                '\n' + patch_marker + patch_code + '\n' +
                content[line_end+1:]
            )
        else:
            print(f"WARNING: Could not find HAVE_TE pattern in {moe_utils_path}")
            return False
    
    if dry_run:
        print(f"[moe_utils.py] Would apply patch (dry run)")
        print(f"--- Patch preview ---")
        print(patch_marker + patch_code)
        return True
    
    # Backup original
    backup_path = moe_utils_path + ".orig"
    if not os.path.exists(backup_path):
        with open(backup_path, 'w') as f:
            f.write(content)
        print(f"[moe_utils.py] Backed up to {backup_path}")
    
    # Write patched file
    with open(moe_utils_path, 'w') as f:
        f.write(new_content)
    
    print(f"[moe_utils.py] Patched successfully")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Patch moe_utils.py to disable TE")
    parser.add_argument('--dry-run', action='store_true', help="Show what would be changed")
    parser.add_argument('--path', type=str, help="Path to megatron-core (auto-detect if not specified)")
    args = parser.parse_args()
    
    if args.path:
        megatron_core_path = args.path
    else:
        megatron_core_path = find_megatron_core()
    
    print(f"Megatron-Core path: {megatron_core_path}")
    patch_moe_utils(megatron_core_path, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
