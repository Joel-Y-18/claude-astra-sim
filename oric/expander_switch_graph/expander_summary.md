# Expander Graph Experiment Summary

## Experiment Setup

- **Workload:** `qwen2-moe-ep16-p2p-file-dist_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale`
- **Configuration:** TP=4, DP=4, PP=4, EP=16, batch=64 (1x)
- **Backend:** ASTRA-sim Analytical Congestion Aware
- **EP Bandwidth:** 12.5 GB/s
- **Reconfiguration:** Disabled
- **Expander Size:** 16 nodes, degree 8 (split groups from 32-node expanders)

---

## Original Expanders (10 expanders × 6 runs = 60 simulations)

| Expander | λ₂ | Run1 | Run2 | Run3 | Run4 | Run5 | Run6 | **Mean** | StdDev | Min | Max |
|----------|-----|------|------|------|------|------|------|----------|--------|-----|-----|
| original_a | 4.75 | 12.402 | 11.020 | 10.960 | 12.451 | 13.018 | 12.585 | **12.073** | 0.791 | 10.960 | 13.018 |
| original_b | 5.18 | 11.166 | 11.441 | 12.995 | 11.538 | 11.671 | 11.371 | **11.697** | 0.601 | 11.166 | 12.995 |
| seed74_a | 5.33 | 12.899 | 12.552 | 12.632 | 11.075 | 12.925 | 11.120 | **12.200** | 0.791 | 11.075 | 12.925 |
| seed74_b | 5.16 | 13.009 | 11.087 | 13.033 | 11.284 | 11.232 | 11.167 | **11.802** | 0.864 | 11.087 | 13.033 |
| seed315_a | 5.40 | 11.285 | 12.765 | 10.632 | 12.790 | 11.711 | 10.577 | **11.627** | 0.900 | 10.577 | 12.790 |
| seed315_b | 4.88 | 11.141 | 11.081 | 10.886 | 13.169 | 11.012 | 11.085 | **11.396** | 0.797 | 10.886 | 13.169 |
| seed320_a | 5.44 | 12.929 | 12.943 | 12.339 | 10.638 | 12.744 | 10.601 | **12.032** | 1.019 | 10.601 | 12.943 |
| seed320_b | 5.48 | 11.812 | 12.987 | 11.126 | 11.027 | 12.693 | 13.013 | **12.110** | 0.832 | 11.027 | 13.013 |
| seed380_a | 5.06 | 11.577 | 11.486 | 11.689 | 13.111 | 13.388 | 13.312 | **12.427** | 0.849 | 11.486 | 13.388 |
| seed380_b | 5.18 | 11.319 | 12.579 | 13.197 | 11.229 | 11.440 | 11.792 | **11.926** | 0.725 | 11.229 | 13.197 |

### Original Expanders Ranking

| Rank | Expander | λ₂ | Mean | StdDev | Min | Max | Range |
|------|----------|-----|------|--------|-----|-----|-------|
| #1 | seed315_b | 4.88 | 11.396s | 0.797 | 10.886 | 13.169 | 2.283 |
| #2 | seed315_a | 5.40 | 11.627s | 0.900 | 10.577 | 12.790 | 2.213 |
| #3 | original_b | 5.18 | 11.697s | 0.601 | 11.166 | 12.995 | 1.829 |
| #4 | seed74_b | 5.16 | 11.802s | 0.864 | 11.087 | 13.033 | 1.946 |
| #5 | seed380_b | 5.18 | 11.926s | 0.725 | 11.229 | 13.197 | 1.968 |
| #6 | seed320_a | 5.44 | 12.032s | 1.019 | 10.601 | 12.943 | 2.342 |
| #7 | original_a | 4.75 | 12.073s | 0.791 | 10.960 | 13.018 | 2.058 |
| #8 | seed320_b | 5.48 | 12.110s | 0.832 | 11.027 | 13.013 | 1.986 |
| #9 | seed74_a | 5.33 | 12.200s | 0.791 | 11.075 | 12.925 | 1.850 |
| #10 | seed380_a | 5.06 | 12.427s | 0.849 | 11.486 | 13.388 | 1.902 |

---

## New Expanders (6 expanders × 6 runs = 36 simulations)

| Expander | Run1 | Run2 | Run3 | Run4 | Run5 | Run6 | **Mean** | StdDev | Min | Max |
|----------|------|------|------|------|------|------|----------|--------|-----|-----|
| seed777_a | 11.178 | 11.075 | 11.138 | 12.628 | 11.054 | 13.033 | **11.684** | 0.820 | 11.054 | 13.033 |
| seed777_b | 12.913 | 12.064 | 12.370 | 10.699 | 10.757 | 10.654 | **11.576** | 0.908 | 10.654 | 12.913 |
| seed888_a | 10.752 | 10.883 | 12.546 | 10.926 | 12.865 | 10.717 | **11.448** | 0.897 | 10.717 | 12.865 |
| seed888_b | 11.744 | 11.748 | 11.711 | 12.198 | 11.734 | 13.389 | **12.087** | 0.606 | 11.711 | 13.389 |
| seed999_a | 13.100 | 12.485 | 10.863 | 11.896 | 12.742 | 12.927 | **12.336** | 0.762 | 10.863 | 13.100 |
| seed999_b | 11.648 | 13.261 | 11.497 | 13.346 | 11.269 | 11.414 | **12.072** | 0.878 | 11.269 | 13.346 |

### New Expanders Ranking

| Rank | Expander | Mean | StdDev | Min | Max | Range |
|------|----------|------|--------|-----|-----|-------|
| #1 | seed888_a | 11.448s | 0.897 | 10.717 | 12.865 | 2.148 |
| #2 | seed777_b | 11.576s | 0.908 | 10.654 | 12.913 | 2.259 |
| #3 | seed777_a | 11.684s | 0.820 | 11.054 | 13.033 | 1.979 |
| #4 | seed999_b | 12.072s | 0.878 | 11.269 | 13.346 | 2.077 |
| #5 | seed888_b | 12.087s | 0.606 | 11.711 | 13.389 | 1.678 |
| #6 | seed999_a | 12.336s | 0.762 | 10.863 | 13.100 | 2.237 |

---

## Combined Ranking (All 16 Expanders)

| Rank | Expander | Mean | Type |
|------|----------|------|------|
| **#1** | **seed315_b** | **11.396s** | OLD ⭐ |
| #2 | seed888_a | 11.448s | NEW |
| #3 | seed777_b | 11.576s | NEW |
| #4 | seed315_a | 11.627s | OLD |
| #5 | seed777_a | 11.684s | NEW |
| #6 | original_b | 11.697s | OLD |
| #7 | seed74_b | 11.802s | OLD |
| #8 | seed380_b | 11.926s | OLD |
| #9 | seed320_a | 12.032s | OLD |
| #10 | seed999_b | 12.072s | NEW |
| #11 | original_a | 12.073s | OLD |
| #12 | seed888_b | 12.087s | NEW |
| #13 | seed320_b | 12.110s | OLD |
| #14 | seed74_a | 12.200s | OLD |
| #15 | seed999_a | 12.336s | NEW |
| #16 | seed380_a | 12.427s | OLD |

---

## Key Findings

1. **Overall Best:** seed315_b (11.396s mean)
2. **Best New Expander:** seed888_a (11.448s mean) - only 0.5% slower than overall best
3. **Overall Range:** 11.396s - 12.427s (8.3% spread across all expanders)
4. **High Run-to-Run Variance:** ~2s range between min/max within each expander
5. **Spectral Gap (λ₂) Correlation:** 0.147 (essentially no correlation with performance)
   - Higher λ₂ does NOT predict better performance for this workload
   - Likely due to non-uniform traffic patterns from real file-based token distribution

## Conclusions

- Random expander choice has ~8% performance impact
- Run-to-run variance (~17%) is higher than expander-to-expander variance (~8%)
- Spectral gap theory does not apply well to this MoE workload with non-uniform traffic
- For practical purposes, any randomly generated expander performs similarly
