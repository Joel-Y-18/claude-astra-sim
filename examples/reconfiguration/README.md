# Reconfiguration Times Configuration

This directory contains example JSON configuration files for specifying per-dimension-pair reconfiguration times.

## Overview

When running ASTRA-sim with reconfiguration enabled (`--enable-reconfiguration=true`), you can optionally specify a JSON configuration file to customize the reconfiguration delay for each dimension pair transition.

By default, all transitions use 10ms (10,000,000 ns). With this configuration, you can specify different times for each pair of dimensions.

## Usage

```bash
./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --enable-reconfiguration=true \
    --reconfiguration-config=examples/reconfiguration/4D_reconfig_times.json \
    ... other options ...
```

## JSON Format

```json
{
    "description": "Optional description of this configuration",
    "default_time_ns": 10000000,
    "reconfig_times_ns": {
        "1_2": 10000000,
        "1_3": 8000000,
        "1_4": 12000000,
        "2_3": 5000000,
        "2_4": 9000000,
        "3_4": 7000000
    }
}
```

### Fields

- **description** (optional): A human-readable description of the configuration.
- **default_time_ns** (optional): Default reconfiguration time in nanoseconds. Used for any dimension pair not explicitly listed. Default: 10,000,000 ns (10ms).
- **reconfig_times_ns** (required): A map of dimension pair keys to reconfiguration times in nanoseconds.

### Dimension Pair Keys

Keys are in the format `"X_Y"` where X and Y are dimension indices (1-indexed):
- **1** = DP (Data Parallel)
- **2** = PP (Pipeline Parallel)
- **3** = TP (Tensor Parallel)
- **4** = EP (Expert Parallel)

The order doesn't matter (`"1_2"` is the same as `"2_1"`), as transitions are symmetric.

### Number of Combinations

For N dimensions, there are N*(N-1)/2 possible dimension pairs:
- 2D: 1 pair (1_2)
- 3D: 3 pairs (1_2, 1_3, 2_3)
- 4D: 6 pairs (1_2, 1_3, 1_4, 2_3, 2_4, 3_4)

## Example Files

- **3D_reconfig_times.json**: Configuration for 3D parallelism (DP, PP, TP)
- **4D_reconfig_times.json**: Configuration for 4D parallelism (DP, PP, TP, EP)

## Notes

- If no configuration file is specified, all transitions default to 10ms.
- If a dimension pair is not listed in the configuration, it uses the `default_time_ns` value.
- The configuration file is only loaded when reconfiguration is enabled (`--enable-reconfiguration=true`).
