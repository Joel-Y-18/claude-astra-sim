# Build ASTRA-sim Analytical Backend

Build the analytical (congestion unaware) simulator.

## Quick Build (Incremental)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm -t \
  --name astra-sim-build \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace/astra-sim" \
  -w /workspace/astra-sim \
  astra-sim:latest \
  bash -c "cd build/astra_analytical/build && make -j8"
```

## Full Build (From Scratch)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm -t \
  --name astra-sim-build-analytical \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace/astra-sim" \
  -w /workspace/astra-sim \
  astra-sim:latest \
  bash -lc 'cd /workspace/astra-sim/build/astra_analytical && ./build.sh -t congestion_unaware'
```

## Output Binary

```
build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware
```

## Build Times

- **Incremental**: ~30-60 seconds
- **Full rebuild**: ~2-3 minutes
