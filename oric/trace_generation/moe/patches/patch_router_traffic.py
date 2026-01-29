#!/usr/bin/env python3
"""
Patch megatron/core/transformer/moe/router.py to capture traffic matrix.

This captures the routing decisions (which tokens go to which experts) for
traffic analysis. The routing_map tensor shows the expert assignments and
can be used to understand the All-to-All communication pattern.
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

TRAFFIC_LOGGING_CODE = '''
# --- START OF TRAFFIC MATRIX LOGGING (PATCH) ---
try:
    import torch.distributed as dist
    
    ss_routing_step_count += 1
    iteration = ss_routing_step_count
    
    # routing_map is [tokens, num_experts]
    # Summing along the token dimension gives tokens per expert for this rank
    local_counts = routing_map.sum(dim=0).detach().cpu()
    
    # Use a path accessible to your Nautilus Jupyter environment
    rank = dist.get_rank()
    save_path = os.environ.get(
        'MOE_TRAFFIC_SAVE_PATH',
        f'/tmp/moe_traffic/traffic_raw_{rank}_step_{iteration}.pt'
    )
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(local_counts, save_path)
    
except Exception as e:
    print(f"Traffic logging failed on rank {rank}: {e}")
# --- END OF TRAFFIC MATRIX LOGGING ---
'''

def patch_router(megatron_core_path: str, dry_run: bool = False, output_path: str = None):
    """
    Patch router.py to capture traffic matrix.
    
    Changes:
    1. Add global routing step counter at module level
    2. Add traffic logging code after routing decisions are made
    """
    router_path = os.path.join(
        megatron_core_path, "transformer", "moe", "router.py"
    )
    
    if not os.path.exists(router_path):
        print(f"WARNING: {router_path} not found")
        return False
    
    with open(router_path, 'r') as f:
        content = f.read()
    
    # Check if already patched
    if "# --- START OF TRAFFIC MATRIX LOGGING" in content:
        print(f"[router.py] Already patched, skipping")
        return True
    
    new_content = content
    
    # 1. Add global counter and imports at the top of the file (after existing imports)
    import_section = '''
# PATCH: Traffic matrix logging globals
import os
ss_routing_step_count = 0
'''
    
    # Find the end of imports (look for first class or function definition)
    import_end = re.search(r'\n(class |def )', content)
    if import_end:
        insert_pos = import_end.start()
        new_content = (
            new_content[:insert_pos] +
            import_section +
            new_content[insert_pos:]
        )
    else:
        print("WARNING: Could not find import section end")
        return False
    
    # 2. Add traffic logging after routing computation
    # Look for patterns like: routing_map = ... or scores = ... in the routing functions
    # The exact location depends on the Megatron version
    
    # Common patterns to find the routing computation:
    # - TopKRouter: look for "scores" or "routing_weights"
    # - after the softmax/routing decision
    
    # We'll add a global flag so the logging code can reference routing_map
    traffic_logging_with_global = '''
# PATCH: Capture traffic matrix
global ss_routing_step_count
''' + TRAFFIC_LOGGING_CODE

    # Try to find a good insertion point - after routing_weights computation
    # Pattern: look for return statement in the forward method of router
    patterns_to_try = [
        # Pattern 1: After "return" in router forward
        (r'(return\s+(?:routing_weights|scores|probs)[^\n]*\n)', 
         lambda m: traffic_logging_with_global + '\n' + m.group(1)),
        # Pattern 2: Before return statement  
        (r'(\n\s+return\s+)', 
         lambda m: traffic_logging_with_global + m.group(1)),
    ]
    
    patched = False
    for pattern, replacement in patterns_to_try:
        if re.search(pattern, new_content):
            # Only patch once
            match = re.search(pattern, new_content)
            if match and "TRAFFIC MATRIX LOGGING" not in new_content[max(0,match.start()-200):match.end()]:
                new_content = re.sub(pattern, replacement, new_content, count=1)
                patched = True
                break
    
    if not patched:
        print("WARNING: Could not find suitable insertion point for traffic logging")
        print("         Manual patching may be required")
        # Still add the imports at least
    
    if dry_run:
        print(f"[router.py] Would apply patch (dry run)")
        print(f"--- Patch preview ---")
        print(import_section)
        print(traffic_logging_with_global[:500] + "...")
        return True
    
    # Backup original
    backup_path = router_path + ".orig"
    if not os.path.exists(backup_path):
        with open(backup_path, 'w') as f:
            f.write(content)
        print(f"[router.py] Backed up to {backup_path}")
    
    # Write patched file
    write_path = output_path or router_path
    with open(write_path, 'w') as f:
        f.write(new_content)
    
    print(f"[router.py] Patched successfully")
    if output_path:
        print(f"         Written to: {output_path}")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Patch router.py for traffic logging")
    parser.add_argument('--dry-run', action='store_true', help="Show what would be changed")
    parser.add_argument('--path', type=str, help="Path to megatron-core (auto-detect if not specified)")
    parser.add_argument('--output', type=str, help="Write patched file to this path instead of in-place")
    args = parser.parse_args()
    
    if args.path:
        megatron_core_path = args.path
    else:
        megatron_core_path = find_megatron_core()
    
    print(f"Megatron-Core path: {megatron_core_path}")
    patch_router(megatron_core_path, dry_run=args.dry_run, output_path=args.output)


if __name__ == '__main__':
    main()
