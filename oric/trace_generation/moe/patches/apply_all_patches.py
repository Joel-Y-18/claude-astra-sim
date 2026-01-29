#!/usr/bin/env python3
"""
Apply all MoE profiling patches to Megatron-Core and Megatron-LM.

Patches applied:
1. moe_utils.py - Disable Transformer Engine for clean profiling
2. router.py - Add traffic matrix logging to capture routing decisions
3. initialize.py - Add barrier around fused kernels loading (Megatron-LM only)

Usage:
    python apply_all_patches.py --dry-run           # Preview changes
    python apply_all_patches.py                     # Apply patches
    python apply_all_patches.py --megatron-lm-path ~/Megatron-LM  # Specify Megatron-LM path
"""

import os
import sys
import argparse

# Import patch modules
from patch_moe_utils import patch_moe_utils, find_megatron_core
from patch_router_traffic import patch_router
from patch_initialize import patch_initialize, find_megatron_training


def main():
    parser = argparse.ArgumentParser(
        description="Apply all MoE profiling patches to Megatron"
    )
    parser.add_argument(
        '--dry-run', 
        action='store_true', 
        help="Show what would be changed without modifying files"
    )
    parser.add_argument(
        '--megatron-core-path', 
        type=str, 
        help="Path to megatron-core (auto-detect if not specified)"
    )
    parser.add_argument(
        '--megatron-lm-path', 
        type=str, 
        help="Path to Megatron-LM repo (for initialize.py patch)"
    )
    parser.add_argument(
        '--skip-initialize', 
        action='store_true',
        help="Skip patching initialize.py (if not using Megatron-LM)"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("MoE Profiling Patches")
    print("=" * 60)
    
    # Find megatron-core
    if args.megatron_core_path:
        megatron_core_path = args.megatron_core_path
    else:
        megatron_core_path = find_megatron_core()
    
    print(f"\nMegatron-Core path: {megatron_core_path}")
    
    results = {}
    
    # Patch 1: moe_utils.py
    print("\n" + "-" * 40)
    print("Patch 1: moe_utils.py (disable TE)")
    print("-" * 40)
    results['moe_utils'] = patch_moe_utils(megatron_core_path, dry_run=args.dry_run)
    
    # Patch 2: router.py
    print("\n" + "-" * 40)
    print("Patch 2: router.py (traffic logging)")
    print("-" * 40)
    results['router'] = patch_router(megatron_core_path, dry_run=args.dry_run)
    
    # Patch 3: initialize.py (Megatron-LM only)
    if not args.skip_initialize:
        print("\n" + "-" * 40)
        print("Patch 3: initialize.py (fused kernels barrier)")
        print("-" * 40)
        
        if args.megatron_lm_path:
            megatron_training_path = os.path.join(args.megatron_lm_path, "megatron", "training")
        else:
            megatron_training_path = find_megatron_training()
        
        if megatron_training_path:
            print(f"Megatron-LM training path: {megatron_training_path}")
            results['initialize'] = patch_initialize(megatron_training_path, dry_run=args.dry_run)
        else:
            print("WARNING: Megatron-LM not found, skipping initialize.py patch")
            print("         Use --megatron-lm-path to specify or --skip-initialize to skip")
            results['initialize'] = None
    else:
        print("\n[Skipping initialize.py patch as requested]")
        results['initialize'] = None
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    for patch_name, result in results.items():
        if result is True:
            status = "✓ Applied" if not args.dry_run else "✓ Would apply"
        elif result is False:
            status = "✗ Failed"
        else:
            status = "- Skipped"
        print(f"  {patch_name}: {status}")
    
    if args.dry_run:
        print("\n[Dry run - no files were modified]")
        print("Run without --dry-run to apply patches")
    else:
        print("\nPatches applied! Backups saved as *.orig files")
    
    return all(r in (True, None) for r in results.values())


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
