#!/usr/bin/env python3
"""
Validate compute time estimations for 3D parallel training.
Compare different estimation approaches and verify realistic compute/network ratios.
"""

import numpy as np

# System configuration (8 GPUs with DP=2, PP=2, TP=2)
SYSTEM_CONFIG = {
    'num_gpus': 8,
    'dp_size': 2,
    'pp_size': 2,
    'tp_size': 2,
}

# Model parameters (7B parameter model - "medium" size)
MODEL_CONFIG = {
    'params_B': 7.0,           # 7 billion parameters
    'hidden_dim': 4096,        # Typical for 7B models
    'num_layers': 32,          # Typical for 7B models
    'num_heads': 32,
    'seq_length': 2048,
    'vocab_size': 50257,
    'micro_batch_size': 1,     # Per pipeline stage
    'global_batch_size': 8,    # Total across all GPUs
}

# Hardware specs - NVIDIA AI data center configuration
# DGX A100 SuperPOD / Internal NVIDIA clusters
GPU_SPECS = {
    'name': 'A100-80GB SXM',
    'bf16_tflops': 312,        # Peak BF16 tensor core TFLOPS
    'memory_bandwidth_GB_s': 2039,  # HBM bandwidth
    'typical_efficiency': 0.35,  # 35% efficiency in optimized data centers
}

# Network specs - NVIDIA AI data center configuration
# DGX SuperPOD uses 8× HDR200 = 200 GB/s per node
NETWORK_SPECS = {
    'name': 'InfiniBand HDR (8× links)',  # DGX SuperPOD configuration
    'bandwidth_Gbps': 200,     # Per link
    'bandwidth_GB_s': 25,      # = 200/8
    'num_links': 8,            # NVIDIA data centers use 8× HDR = 1600 Gbps total
    'effective_bandwidth_GB_s': 200,  # 8 * 25 = 200 GB/s aggregate
    'typical_efficiency': 0.85,  # 85% efficiency in optimized environment
}

print("="*80)
print("System Configuration - NVIDIA AI Data Center (DGX SuperPOD)")
print("="*80)
print(f"GPUs: {SYSTEM_CONFIG['num_gpus']} x {GPU_SPECS['name']}")
print(f"Network: {NETWORK_SPECS['name']} ({NETWORK_SPECS['num_links']}× links = {NETWORK_SPECS['effective_bandwidth_GB_s']} GB/s)")
print(f"3D Parallelism: DP={SYSTEM_CONFIG['dp_size']}, PP={SYSTEM_CONFIG['pp_size']}, TP={SYSTEM_CONFIG['tp_size']}")
print(f"Model: {MODEL_CONFIG['params_B']}B parameters")
print()

# ==============================================================================
# Approach 1: FLOP-based estimation (theoretical)
# ==============================================================================
def approach1_flop_based():
    """Estimate based on FLOPs calculation for transformer models"""
    
    # Per-GPU batch size (for pipeline parallel, each stage processes micro_batch)
    batch_per_gpu = MODEL_CONFIG['micro_batch_size']
    seq_len = MODEL_CONFIG['seq_length']
    
    # IMPORTANT: With Pipeline Parallelism, each GPU only computes 1/PP of the model
    pp_size = SYSTEM_CONFIG['pp_size']
    
    # FLOPs formula for transformer (Kaplan et al., Narayanan et al.)
    # Forward pass: ~2 * params * batch * seq_length
    # BUT with PP, each GPU only handles 1/PP of the parameters
    params_per_gpu = MODEL_CONFIG['params_B'] * 1e9 / pp_size
    flops_forward = 2 * params_per_gpu * batch_per_gpu * seq_len
    
    # Backward pass: ~2x forward (gradients + weight gradients)
    flops_backward = 2 * flops_forward
    
    # Optimizer step (Adam): only for the parameters this GPU holds
    params_owned = MODEL_CONFIG['params_B'] * 1e9 / (pp_size * SYSTEM_CONFIG['tp_size'])
    flops_optimizer = 3 * params_owned
    
    # Attention is quadratic in sequence length (adds to above)
    # With PP, each GPU only computes 1/PP of the layers
    layers_per_gpu = MODEL_CONFIG['num_layers'] / pp_size
    flops_attention = (2 * layers_per_gpu * batch_per_gpu * 
                      seq_len * seq_len * MODEL_CONFIG['hidden_dim'])
    
    total_forward = flops_forward + flops_attention / 3  # attention split across fwd/bwd
    total_backward = flops_backward + 2 * flops_attention / 3
    
    # Convert to time
    effective_tflops = GPU_SPECS['bf16_tflops'] * GPU_SPECS['typical_efficiency'] * 1e12
    
    forward_time_ms = (total_forward / effective_tflops) * 1000
    backward_time_ms = (total_backward / effective_tflops) * 1000
    optimizer_time_ms = (flops_optimizer / effective_tflops) * 1000
    
    return {
        'forward_ms': forward_time_ms,
        'backward_ms': backward_time_ms,
        'optimizer_ms': optimizer_time_ms,
        'total_compute_ms': forward_time_ms + backward_time_ms + optimizer_time_ms
    }

# ==============================================================================
# Approach 2: Roofline model (memory vs compute bound)
# ==============================================================================
def approach2_roofline():
    """Use roofline model to account for memory-bound operations"""
    
    batch_per_gpu = MODEL_CONFIG['micro_batch_size']
    seq_len = MODEL_CONFIG['seq_length']
    pp_size = SYSTEM_CONFIG['pp_size']
    tp_size = SYSTEM_CONFIG['tp_size']
    
    # Arithmetic intensity (FLOPs/byte) for different operations
    # Lower AI = more memory bound
    
    # Forward pass - mix of compute and memory bound
    # Model weights read: 2 bytes per param (BF16)
    # With PP and TP, each GPU only holds 1/(PP*TP) of weights
    weights_per_gpu = MODEL_CONFIG['params_B'] * 1e9 / (pp_size * tp_size)
    weights_bytes = weights_per_gpu * 2
    
    # Activations: ~12 * layers * batch * seq * hidden (rough estimate)
    # With PP, only 1/PP of layers
    layers_per_gpu = MODEL_CONFIG['num_layers'] / pp_size
    activation_bytes = (12 * layers_per_gpu * batch_per_gpu * 
                       seq_len * MODEL_CONFIG['hidden_dim'] * 2)
    
    # Total memory traffic
    forward_memory_bytes = weights_bytes + activation_bytes
    backward_memory_bytes = 2 * forward_memory_bytes  # gradients too
    
    # Time limited by memory bandwidth
    forward_time_memory_ms = (forward_memory_bytes / 1e9 / 
                              GPU_SPECS['memory_bandwidth_GB_s']) * 1000
    backward_time_memory_ms = (backward_memory_bytes / 1e9 / 
                               GPU_SPECS['memory_bandwidth_GB_s']) * 1000
    
    # Time limited by compute (with PP division)
    params_per_pp = MODEL_CONFIG['params_B'] * 1e9 / pp_size
    flops_forward = 2 * params_per_pp * batch_per_gpu * seq_len
    flops_backward = 2 * flops_forward
    
    effective_tflops = GPU_SPECS['bf16_tflops'] * GPU_SPECS['typical_efficiency'] * 1e12
    forward_time_compute_ms = (flops_forward / effective_tflops) * 1000
    backward_time_compute_ms = (flops_backward / effective_tflops) * 1000
    
    # Actual time is max of memory-bound and compute-bound
    forward_time_ms = max(forward_time_memory_ms, forward_time_compute_ms)
    backward_time_ms = max(backward_time_memory_ms, backward_time_compute_ms)
    
    return {
        'forward_ms': forward_time_ms,
        'backward_ms': backward_time_ms,
        'optimizer_ms': forward_time_ms * 0.1,  # Rough estimate
        'total_compute_ms': forward_time_ms + backward_time_ms + forward_time_ms * 0.1,
        'memory_bound': forward_time_memory_ms > forward_time_compute_ms
    }

# ==============================================================================
# Approach 3: Empirical scaling from published benchmarks
# ==============================================================================
def approach3_empirical():
    """Use published benchmark data and scale"""
    
    # From Megatron-LM, DeepSpeed, FairScale papers
    # These are measured times for similar configurations
    
    # Reference points (model_size_B, gpus, time_per_iteration_ms)
    benchmarks = [
        # From Megatron-LM paper (V100 GPUs, older but we can scale)
        (1.3, 8, 450),   # GPT 1.3B on 8 GPUs
        (8.3, 64, 580),  # GPT 8.3B on 64 GPUs
        
        # From recent benchmarks (A100 GPUs)
        (6.7, 8, 1200),  # GPT 6.7B on 8 A100s, batch=8
        (13, 16, 1600),  # GPT 13B on 16 A100s
    ]
    
    # Find closest benchmark
    closest = min(benchmarks, 
                  key=lambda x: abs(x[0] - MODEL_CONFIG['params_B']) + abs(x[1] - 8))
    
    ref_model_B, ref_gpus, ref_time_ms = closest
    
    # Scale based on model size and GPU count
    # Time ~= O(model_size / num_gpus) for perfect scaling
    # But also account for pipeline parallelism reducing work per GPU
    scaled_time = ref_time_ms * (MODEL_CONFIG['params_B'] / ref_model_B)
    scaled_time *= (ref_gpus / SYSTEM_CONFIG['num_gpus'])
    scaled_time /= SYSTEM_CONFIG['pp_size']  # PP divides the work
    
    # Adjust for batch size difference (assuming ref used batch=8)
    scaled_time *= (MODEL_CONFIG['global_batch_size'] / 8)
    
    # Breakdown (typical ratios from profiling)
    forward_ratio = 0.33
    backward_ratio = 0.60
    optimizer_ratio = 0.07
    
    return {
        'forward_ms': scaled_time * forward_ratio,
        'backward_ms': scaled_time * backward_ratio,
        'optimizer_ms': scaled_time * optimizer_ratio,
        'total_compute_ms': scaled_time,
        'reference': f"{ref_model_B}B on {ref_gpus} GPUs: {ref_time_ms}ms"
    }

# ==============================================================================
# Communication time estimation
# ==============================================================================
def estimate_communication_times():
    """Estimate communication times for 3D parallelism"""
    
    # Model parameters in bytes (BF16 = 2 bytes)
    param_bytes = MODEL_CONFIG['params_B'] * 1e9 * 2
    
    # Gradient size same as parameters
    gradient_bytes = param_bytes
    
    # TP AllReduce (within node, over NVLink/PCIe)
    # Only tensor-parallel portion of model
    tp_data_bytes = gradient_bytes / SYSTEM_CONFIG['pp_size']  # Each stage's params
    tp_allreduce_bytes = tp_data_bytes * (SYSTEM_CONFIG['tp_size'] - 1) / SYSTEM_CONFIG['tp_size']
    
    # Assuming NVLink for TP (600 GB/s on A100)
    tp_bandwidth_GB_s = 600 * 0.5  # 50% efficiency for AllReduce
    tp_time_ms = (tp_allreduce_bytes / 1e9 / tp_bandwidth_GB_s) * 1000
    
    # PP Send/Recv (point-to-point, likely over network)
    # Activation size: batch * seq * hidden * 2 (bytes)
    pp_activation_bytes = (MODEL_CONFIG['micro_batch_size'] * 
                          MODEL_CONFIG['seq_length'] * 
                          MODEL_CONFIG['hidden_dim'] * 2)
    
    pp_bandwidth_GB_s = NETWORK_SPECS['effective_bandwidth_GB_s'] * NETWORK_SPECS['typical_efficiency']
    pp_time_ms = (pp_activation_bytes / 1e9 / pp_bandwidth_GB_s) * 1000
    
    # DP AllReduce (across nodes, over network)
    # Full gradient, but only after all PP stages
    dp_data_bytes = gradient_bytes
    dp_allreduce_bytes = dp_data_bytes * (SYSTEM_CONFIG['dp_size'] - 1) / SYSTEM_CONFIG['dp_size']
    
    dp_bandwidth_GB_s = NETWORK_SPECS['effective_bandwidth_GB_s'] * NETWORK_SPECS['typical_efficiency']
    dp_time_ms = (dp_allreduce_bytes / 1e9 / dp_bandwidth_GB_s) * 1000
    
    return {
        'tp_allreduce_ms': tp_time_ms,
        'pp_send_recv_ms': pp_time_ms,
        'dp_allreduce_ms': dp_time_ms,
        'total_comm_ms': tp_time_ms * 2 + pp_time_ms * 2 + dp_time_ms,  # per iteration
        'tp_data_GB': tp_allreduce_bytes / 1e9,
        'pp_data_GB': pp_activation_bytes / 1e9,
        'dp_data_GB': dp_allreduce_bytes / 1e9,
    }

# ==============================================================================
# Main validation
# ==============================================================================
def main():
    print("="*80)
    print("Approach 1: FLOP-based Estimation")
    print("="*80)
    result1 = approach1_flop_based()
    for key, val in result1.items():
        print(f"{key:20s}: {val:8.2f}")
    print()
    
    print("="*80)
    print("Approach 2: Roofline Model")
    print("="*80)
    result2 = approach2_roofline()
    for key, val in result2.items():
        if isinstance(val, bool):
            print(f"{key:20s}: {val}")
        else:
            print(f"{key:20s}: {val:8.2f}")
    print()
    
    print("="*80)
    print("Approach 3: Empirical Scaling")
    print("="*80)
    result3 = approach3_empirical()
    for key, val in result3.items():
        if isinstance(val, str):
            print(f"{key:20s}: {val}")
        else:
            print(f"{key:20s}: {val:8.2f}")
    print()
    
    print("="*80)
    print("Communication Time Estimation")
    print("="*80)
    comm_times = estimate_communication_times()
    for key, val in comm_times.items():
        if 'GB' in key:
            print(f"{key:20s}: {val:8.2f} GB")
        else:
            print(f"{key:20s}: {val:8.2f} ms")
    print()
    
    print("="*80)
    print("Validation & Comparison")
    print("="*80)
    
    # Compare compute times across approaches
    compute_times = [
        result1['total_compute_ms'],
        result2['total_compute_ms'],
        result3['total_compute_ms']
    ]
    
    mean_compute = np.mean(compute_times)
    std_compute = np.std(compute_times)
    
    print(f"Compute time estimates:")
    print(f"  Approach 1 (FLOP):     {result1['total_compute_ms']:8.2f} ms")
    print(f"  Approach 2 (Roofline): {result2['total_compute_ms']:8.2f} ms")
    print(f"  Approach 3 (Empirical):{result3['total_compute_ms']:8.2f} ms")
    print(f"  Mean ± Std:            {mean_compute:8.2f} ± {std_compute:.2f} ms")
    print()
    
    # Compute/Communication ratio
    total_comm = comm_times['total_comm_ms']
    avg_compute = mean_compute
    
    print(f"Compute vs Communication:")
    print(f"  Total compute:  {avg_compute:8.2f} ms ({avg_compute/(avg_compute+total_comm)*100:.1f}%)")
    print(f"  Total comm:     {total_comm:8.2f} ms ({total_comm/(avg_compute+total_comm)*100:.1f}%)")
    print(f"  Compute/Comm ratio: {avg_compute/total_comm:.2f}:1")
    print()
    
    # Iteration time
    iteration_time = avg_compute + total_comm
    print(f"Per-iteration time: {iteration_time:.2f} ms")
    print(f"Throughput: {1000/iteration_time:.2f} iterations/sec")
    print()
    
    # Reality check against known systems
    print("Reality Check:")
    print("-" * 40)
    
    # Check if compute/comm ratio is realistic
    if 2 <= avg_compute/total_comm <= 10:
        print("✓ Compute/Comm ratio is realistic (2-10x is typical)")
    else:
        print(f"⚠ Compute/Comm ratio {avg_compute/total_comm:.2f} may be unrealistic")
    
    # Check if times match known benchmarks
    if 500 <= iteration_time <= 3000:
        print(f"✓ Iteration time {iteration_time:.0f}ms is realistic for 7B model on 8 GPUs")
    else:
        print(f"⚠ Iteration time {iteration_time:.0f}ms seems off (expected 500-3000ms)")
    
    # Check hardware pairing
    print(f"✓ {GPU_SPECS['name']} + {NETWORK_SPECS['name']} is NVIDIA's data center standard")
    print(f"  (DGX A100 SuperPOD, Selene, Eos, internal clusters)")
    
    print()
    print("="*80)
    print("Recommendations for Trace Generation")
    print("="*80)
    print(f"Based on the validation, use these values:")
    print(f"  Forward compute:  {int(mean_compute * 0.33 * 1000):,} µs")
    print(f"  Backward compute: {int(mean_compute * 0.60 * 1000):,} µs")
    print(f"  Optimizer step:   {int(mean_compute * 0.07 * 1000):,} µs")
    print(f"  TP AllReduce:     {int(comm_times['tp_allreduce_ms'] * 1000):,} µs")
    print(f"  PP Send/Recv:     {int(comm_times['pp_send_recv_ms'] * 1000):,} µs")
    print(f"  DP AllReduce:     {int(comm_times['dp_allreduce_ms'] * 1000):,} µs")

if __name__ == "__main__":
    main()
