#!/bin/bash
#SBATCH --job-name=check-ib
#SBATCH --nodes=14
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH -p ISR1-PRE
#SBATCH --output=check_ib_%j.log

# Check which nodes have /sys/class/infiniband_mad

echo "Checking InfiniBand paths on all nodes..."
echo "==========================================="

srun bash -c '
    hostname=$(hostname)
    
    echo ""
    echo "=== Node: $hostname ==="
    
    # Check various InfiniBand paths
    paths=(
        "/sys/class/infiniband_mad"
        "/sys/class/infiniband"
        "/sys/class/infiniband_verbs"
        "/dev/infiniband"
    )
    
    for path in "${paths[@]}"; do
        if [ -e "$path" ]; then
            echo "  [OK]    $path exists"
            if [ -d "$path" ]; then
                echo "          Contents: $(ls $path 2>/dev/null | head -5 | tr "\n" " ")"
            fi
        else
            echo "  [MISS]  $path NOT FOUND"
        fi
    done
    
    # Check if mlx modules are loaded
    echo ""
    echo "  Mellanox modules:"
    lsmod 2>/dev/null | grep -E "^mlx|^ib_" | head -10 || echo "    No mlx/ib modules found or lsmod not available"
    
    # Check network interfaces
    echo ""
    echo "  Network interfaces:"
    ip link show 2>/dev/null | grep -E "^[0-9]+:" | head -10 || echo "    ip command not available"
'

echo ""
echo "==========================================="
echo "Check complete"
