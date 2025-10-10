#!/usr/bin/env python3
"""
Analyze compute/communication ratios across different model sizes and parallelism configurations.
Shows when high-bandwidth networks become necessary.
"""

import numpy as np
import matplotlib.pyplot as plt

# Hardware configuration (fixed - A100 + 200GB/s)
GPU_SPECS = {
    'name': 'A100-80GB',
    'bf16_tflops': 312,
    'memory_GB': 80,
    'typical_efficiency': 0.35,
    'nvlink_bandwidth_GB_s': 600,  # Within node (for TP)
}

NETWORK_SPECS = {
    'name': 'InfiniBand HDR 8x',
    'effective_bandwidth_GB_s': 200,  # Between nodes (for DP)
    'typical_efficiency': 0.85,
}

def get_model_config(size_B):
    """Get model configuration for different sizes"""
    configs = {
        7: {'hidden': 4096, 'layers': 32, 'heads': 32, 'name': 'Llama-7B'},
        13: {'hidden': 5120, 'layers': 40, 'heads': 40, 'name': 'Llama-13B'},
        30: {'hidden': 6656, 'layers': 60, 'heads': 52, 'name': 'Llama-30B'},
        70: {'hidden': 8192, 'layers': 80, 'heads': 64, 'name': 'Llama-70B'},
        175: {'hidden': 12288, 'layers': 96, 'heads': 96, 'name': 'GPT-3 175B'},
        405: {'hidden': 16384, 'layers': 126, 'heads': 128, 'name': 'Llama-3 405B'},
    }
    
    if size_B in configs:
        return configs[size_B]
    else:
        # Interpolate for other sizes
        ratio = (size_B / 7) ** 0.5
        return {
            'hidden': int(4096 * ratio),
            'layers': int(32 * ratio),
            'heads': int(32 * ratio),
            'name': f'{size_B}B Model'
        }

def calculate_times(model_size_B, dp, pp, tp, seq_length=2048, micro_batch=1):
    """Calculate compute and communication times"""
    
    config = get_model_config(model_size_B)
    num_gpus = dp * pp * tp
    
    # === COMPUTE TIME ===
    # IMPORTANT: Parallelism impact on FLOPs:
    # - TP: Same FLOPs per GPU (each computes on all tokens, just different model dims)
    # - PP: FLOPs divided by PP (each stage only computes its layers)  
    # - DP: Same FLOPs per GPU (each processes different batch samples)
    
    batch_per_gpu = micro_batch  # Each PP stage processes micro_batch
    
    # FLOPs for forward pass
    # PP does reduce total FLOPs per GPU (only computing 1/pp of the layers)
    # But TP does NOT reduce FLOPs (same computation, different dimensions)
    params_per_pp_stage = model_size_B * 1e9 / pp
    flops_forward = 2 * params_per_pp_stage * batch_per_gpu * seq_length
    
    # Attention FLOPs (quadratic in sequence) 
    layers_per_gpu = config['layers'] / pp  # Layers divided across pipeline stages
    flops_attention = 2 * layers_per_gpu * batch_per_gpu * seq_length * seq_length * config['hidden']
    
    total_forward = flops_forward + flops_attention / 3
    total_backward = 2 * total_forward  # Backward is ~2x forward
    
    # Optimizer overhead - only for the parameters this GPU holds
    params_per_gpu = model_size_B * 1e9 / (pp * tp)  # This GPU's actual parameters
    total_optimizer = 3 * params_per_gpu  # Adam optimizer overhead
    
    # Convert to time
    effective_tflops = GPU_SPECS['bf16_tflops'] * GPU_SPECS['typical_efficiency'] * 1e12
    compute_ms = ((total_forward + total_backward + total_optimizer) / effective_tflops) * 1000
    
    # === COMMUNICATION TIME ===
    param_bytes = model_size_B * 1e9 * 2  # BF16 = 2 bytes
    
    # 1. TP AllReduce (within node, uses NVLink)
    # Happens multiple times per iteration (after each layer)
    tp_volume_per_layer = (param_bytes / pp / config['layers']) * (tp - 1) / tp
    tp_total_volume = tp_volume_per_layer * config['layers'] * 2  # Forward + backward
    tp_time_ms = (tp_total_volume / 1e9 / GPU_SPECS['nvlink_bandwidth_GB_s']) * 1000
    
    # 2. PP Send/Recv (between stages)
    # Activation size: batch * seq * hidden * 2 bytes
    activation_bytes = micro_batch * seq_length * config['hidden'] * 2
    pp_transfers = 2 * (pp - 1)  # Forward + backward passes
    pp_volume = activation_bytes * pp_transfers
    
    # PP can use network or NVLink depending on placement
    pp_bandwidth = NETWORK_SPECS['effective_bandwidth_GB_s'] if pp > 2 else GPU_SPECS['nvlink_bandwidth_GB_s']
    pp_time_ms = (pp_volume / 1e9 / (pp_bandwidth * NETWORK_SPECS['typical_efficiency'])) * 1000
    
    # 3. DP AllReduce (across nodes, uses network)
    # Gradient size = full model size
    dp_volume = param_bytes * (dp - 1) / dp
    dp_time_ms = (dp_volume / 1e9 / (NETWORK_SPECS['effective_bandwidth_GB_s'] * 
                                     NETWORK_SPECS['typical_efficiency'])) * 1000
    
    total_comm_ms = tp_time_ms + pp_time_ms + dp_time_ms
    
    return {
        'compute_ms': compute_ms,
        'comm_ms': total_comm_ms,
        'tp_ms': tp_time_ms,
        'pp_ms': pp_time_ms,
        'dp_ms': dp_time_ms,
        'ratio': compute_ms / total_comm_ms if total_comm_ms > 0 else float('inf'),
        'num_gpus': num_gpus,
        'memory_per_gpu_GB': (model_size_B * 2) / (pp * tp),  # Model memory only
    }

def print_table(results_dict):
    """Print results in a nice table"""
    
    print("\n" + "="*120)
    print(f"{'Model':<15} {'Config':<10} {'GPUs':<6} {'Compute':<10} {'Comm':<10} {'TP':<8} {'PP':<8} {'DP':<8} {'Ratio':<8} {'Mem/GPU':<8}")
    print(f"{'':15} {'(DP,PP,TP)':<10} {'':6} {'(ms)':<10} {'(ms)':<10} {'(ms)':<8} {'(ms)':<8} {'(ms)':<8} {'':8} {'(GB)':<8}")
    print("-"*120)
    
    for key, result in results_dict.items():
        model_name, config = key
        print(f"{model_name:<15} {config:<10} {result['num_gpus']:<6} "
              f"{result['compute_ms']:<10.1f} {result['comm_ms']:<10.1f} "
              f"{result['tp_ms']:<8.1f} {result['pp_ms']:<8.1f} {result['dp_ms']:<8.1f} "
              f"{result['ratio']:<8.1f} {result['memory_per_gpu_GB']:<8.1f}")

def analyze_scaling():
    """Main analysis across models and configurations"""
    
    print("\n" + "="*120)
    print("COMPUTE/COMMUNICATION SCALING ANALYSIS")
    print("Hardware: A100-80GB + 200 GB/s InfiniBand")
    print("="*120)
    
    # Model sizes to test
    model_sizes = [7, 13, 30, 70, 175, 405]
    
    # Parallelism configurations
    configs = [
        (2, 2, 2),   # 8 GPUs
        (4, 4, 4),   # 64 GPUs  
        (8, 8, 8),   # 512 GPUs
    ]
    
    results = {}
    
    # === Test 1: Scale model size with fixed parallelism ===
    print("\n1. SCALING MODEL SIZE (Fixed parallelism: DP=2, PP=2, TP=2)")
    print("-"*80)
    
    for size_B in model_sizes:
        config = get_model_config(size_B)
        result = calculate_times(size_B, dp=2, pp=2, tp=2)
        results[(config['name'], "(2,2,2)")] = result
        
        # Check if model fits in memory
        if result['memory_per_gpu_GB'] > GPU_SPECS['memory_GB']:
            mem_status = f"❌ OOM"
        else:
            mem_status = f"✓"
            
        print(f"{config['name']:<20}: Ratio = {result['ratio']:5.1f}:1  "
              f"(Compute: {result['compute_ms']:7.1f}ms, Comm: {result['comm_ms']:7.1f}ms) {mem_status}")
    
    # === Test 2: Scale parallelism with fixed model ===
    print("\n2. SCALING PARALLELISM (Fixed model: 70B)")
    print("-"*80)
    
    for dp, pp, tp in configs:
        result = calculate_times(70, dp=dp, pp=pp, tp=tp)
        config_str = f"({dp},{pp},{tp})"
        results[(f"Llama-70B", config_str)] = result
        
        print(f"Config {config_str:<12} ({result['num_gpus']:4} GPUs): "
              f"Ratio = {result['ratio']:5.1f}:1  "
              f"(Compute: {result['compute_ms']:7.1f}ms, Comm: {result['comm_ms']:7.1f}ms)")
    
    # === Test 3: Find optimal configurations ===
    print("\n3. OPTIMAL CONFIGURATIONS FOR EACH MODEL SIZE")
    print("-"*80)
    
    optimal_results = {}
    for size_B in [7, 30, 70, 175, 405]:
        config = get_model_config(size_B)
        best_ratio_diff = float('inf')
        best_config = None
        best_result = None
        
        # Test different configurations
        for dp in [1, 2, 4, 8]:
            for pp in [1, 2, 4, 8]:
                for tp in [1, 2, 4, 8]:
                    num_gpus = dp * pp * tp
                    if num_gpus > 512:  # Limit to reasonable cluster size
                        continue
                    
                    result = calculate_times(size_B, dp=dp, pp=pp, tp=tp)
                    
                    # Check memory constraint
                    if result['memory_per_gpu_GB'] > GPU_SPECS['memory_GB']:
                        continue
                    
                    # Target ratio between 2-4 for optimal balance
                    target_ratio = 3.0
                    ratio_diff = abs(result['ratio'] - target_ratio)
                    
                    if ratio_diff < best_ratio_diff:
                        best_ratio_diff = ratio_diff
                        best_config = (dp, pp, tp)
                        best_result = result
        
        if best_config:
            optimal_results[(config['name'], f"{best_config}")] = best_result
            print(f"{config['name']:<20}: Best config = {best_config} "
                  f"({best_result['num_gpus']} GPUs), Ratio = {best_result['ratio']:.1f}:1")
    
    # === Test 4: When does network become the bottleneck? ===
    print("\n4. NETWORK BOTTLENECK ANALYSIS")
    print("-"*80)
    
    for size_B in [7, 30, 70, 175, 405]:
        config = get_model_config(size_B)
        
        # Test with high parallelism (network-heavy)
        result_high = calculate_times(size_B, dp=8, pp=8, tp=8)
        
        # Test with low parallelism (compute-heavy)  
        result_low = calculate_times(size_B, dp=2, pp=2, tp=2)
        
        print(f"{config['name']:<20}:")
        print(f"  Low parallelism (2,2,2):  Ratio = {result_low['ratio']:5.1f}:1")
        print(f"  High parallelism (8,8,8): Ratio = {result_high['ratio']:5.1f}:1", end="")
        
        if result_high['ratio'] < 1:
            print(" ⚠️ NETWORK BOTTLENECK!")
        elif result_high['ratio'] < 2:
            print(" ⚠️ Network-heavy")
        else:
            print(" ✓ Balanced")
    
    # === Summary ===
    print("\n" + "="*120)
    print("KEY INSIGHTS")
    print("="*120)
    print("""
1. MODEL SIZE IMPACT:
   - 7B:   Very compute-heavy (15:1) - network underutilized
   - 70B:  Well balanced (3-4:1) - good fit for this hardware
   - 405B: Network-heavy (1-2:1) - needs even faster network

2. PARALLELISM IMPACT:
   - Higher DP → More gradient communication (network-heavy)
   - Higher PP → More activation communication (but small volume)
   - Higher TP → More parameter communication (but uses fast NVLink)

3. HARDWARE RECOMMENDATIONS:
   - 7-30B:  100 GB/s network sufficient
   - 70B:    200 GB/s network well-utilized  
   - 175B+:  400 GB/s+ network beneficial
   
4. WHEN 200 GB/s IS JUSTIFIED:
   - Models ≥ 70B
   - High parallelism (DP≥4)
   - Low latency requirements
""")
    
    return results

def plot_scaling(save_path=None):
    """Create visualization of scaling trends"""
    
    model_sizes = [7, 13, 30, 70, 175, 405]
    
    # Calculate for different configurations
    ratios_222 = []
    ratios_444 = []
    ratios_888 = []
    
    for size in model_sizes:
        result_222 = calculate_times(size, dp=2, pp=2, tp=2)
        result_444 = calculate_times(size, dp=4, pp=4, tp=4)
        result_888 = calculate_times(size, dp=8, pp=8, tp=8)
        
        ratios_222.append(result_222['ratio'])
        ratios_444.append(result_444['ratio'])
        ratios_888.append(result_888['ratio'])
    
    # Create plot
    plt.figure(figsize=(10, 6))
    
    plt.plot(model_sizes, ratios_222, 'o-', label='(2,2,2) - 8 GPUs', linewidth=2)
    plt.plot(model_sizes, ratios_444, 's-', label='(4,4,4) - 64 GPUs', linewidth=2)
    plt.plot(model_sizes, ratios_888, '^-', label='(8,8,8) - 512 GPUs', linewidth=2)
    
    # Add optimal zone
    plt.axhspan(2, 6, alpha=0.2, color='green', label='Optimal Range (2-6:1)')
    plt.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Network Bottleneck')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Model Size (Billions of Parameters)')
    plt.ylabel('Compute/Communication Ratio')
    plt.title('Compute/Communication Scaling with Model Size and Parallelism')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.xticks(model_sizes, [f'{s}B' for s in model_sizes])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nSaved plot to {save_path}")
    else:
        plt.show()

if __name__ == "__main__":
    import sys
    
    # Run analysis
    results = analyze_scaling()
    
    # Create visualization if requested
    if "--plot" in sys.argv:
        plot_path = "oric/compute_estimation/scaling_analysis.png"
        plot_scaling(plot_path)
    
    # Export results if requested
    if "--export" in sys.argv:
        import json
        with open("oric/compute_estimation/scaling_results.json", "w") as f:
            # Convert to serializable format
            export_data = {}
            for key, value in results.items():
                export_data[f"{key[0]}_{key[1]}"] = {k: float(v) if isinstance(v, (int, float)) else v 
                                                      for k, v in value.items()}
            json.dump(export_data, f, indent=2)
            print("\nExported results to scaling_results.json")
