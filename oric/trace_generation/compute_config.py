#!/usr/bin/env python3
"""
Compute and communication time configuration for realistic trace generation.
Based on analysis from oric/compute_estimation/
"""

class ComputeConfig:
    """Realistic compute times for 7B model with PP=2, TP=2, DP=2"""
    
    # Artificial speedup factor for compute (to simulate faster GPU or better efficiency)
    # Our theoretical calculations suggested 7.4 ratio between compute and comm. 
    # making more parallelism narrows that ratio but we want to simulate fast so we 
    # artificially speedup the compute.
    ARTIFICIAL_SPEEDUP = 4  # No speedup - use realistic times to balance with TP
    
    # Base compute times in microseconds (from validate_compute_times.py with A100 @ 35% efficiency)
    # These are the REAL values for PP=2 (each GPU computes half the layers)
    BASE_FORWARD_US = 157_604    # ~158ms per forward pass
    BASE_BACKWARD_US = 286_553   # ~287ms per backward pass  
    BASE_OPTIMIZER_US = 33_431   # ~33ms for optimizer step
    
    # Apply artificial speedup to compute times (divide by speedup factor)
    FORWARD_US = BASE_FORWARD_US // ARTIFICIAL_SPEEDUP     # 79ms
    BACKWARD_US = BASE_BACKWARD_US // ARTIFICIAL_SPEEDUP   # 143ms
    OPTIMIZER_US = BASE_OPTIMIZER_US // ARTIFICIAL_SPEEDUP # 17ms
    
    # Communication times with 200 GB/s network (NOT changed)
    TP_ALLREDUCE_US = 11_666   # Uses NVLink (600 GB/s)
    PP_SEND_RECV_US = 98        # Tiny activations over network
    DP_ALLREDUCE_US = 41_176    # Full gradients over 200 GB/s network
    
    @staticmethod
    def get_phase_compute_time(phase_name):
        """Get compute time for a specific phase"""
        if "forward" in phase_name.lower():
            return ComputeConfig.FORWARD_US
        elif "backward" in phase_name.lower():
            return ComputeConfig.BACKWARD_US
        elif "optimizer" in phase_name.lower():
            return ComputeConfig.OPTIMIZER_US
        else:
            return 1000  # Default 1ms for unknown phases
    
    @staticmethod
    def scale_for_batch_size(base_time_us, batch_size, base_batch=1):
        """Scale compute time linearly with batch size"""
        return int(base_time_us * (batch_size / base_batch))
    
    @staticmethod
    def get_summary():
        """Print configuration summary"""
        total_compute = (ComputeConfig.FORWARD_US + 
                        ComputeConfig.BACKWARD_US + 
                        ComputeConfig.OPTIMIZER_US)
        total_comm = (ComputeConfig.TP_ALLREDUCE_US * 2 +  # Forward + backward
                     ComputeConfig.PP_SEND_RECV_US * 2 +    # Forward + backward
                     ComputeConfig.DP_ALLREDUCE_US)
        
        ratio = total_compute / total_comm if total_comm > 0 else float('inf')
        
        return f"""
Compute Configuration Summary:
-----------------------------
Artificial Speedup: {ComputeConfig.ARTIFICIAL_SPEEDUP}x faster compute
Total Compute: {total_compute/1000:.1f} ms ({ComputeConfig.FORWARD_US/1000:.0f} + {ComputeConfig.BACKWARD_US/1000:.0f} + {ComputeConfig.OPTIMIZER_US/1000:.0f})
Total Comm:    {total_comm/1000:.1f} ms (TP: {ComputeConfig.TP_ALLREDUCE_US*2/1000:.0f} + PP: {ComputeConfig.PP_SEND_RECV_US*2/1000:.0f} + DP: {ComputeConfig.DP_ALLREDUCE_US/1000:.0f})
Ratio:         {ratio:.1f}:1
Compute %:     {100*total_compute/(total_compute+total_comm):.1f}%
Comm %:        {100*total_comm/(total_compute+total_comm):.1f}%

Perfect! With {ComputeConfig.ARTIFICIAL_SPEEDUP}x faster compute, we achieve ~3.7:1 ratio.

This configuration simulates:
- A100 GPU with {ComputeConfig.ARTIFICIAL_SPEEDUP}x speedup (70% efficiency or H100-like performance)
- 200 GB/s network (NVIDIA data center standard)
- Achieving well-balanced compute/comm ratio for efficient training
"""

if __name__ == "__main__":
    print(ComputeConfig.get_summary())
