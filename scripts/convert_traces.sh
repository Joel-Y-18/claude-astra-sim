docker run --rm -t --name astra-sim-convert --shm-size=8g \
      -v /Users/oric/assignments/astra-sim:/workspace/astra-sim \
        -w /workspace/astra-sim astra-sim:latest bash -lc '
python3 oric/convert_chakra_to_v3.py \
      examples/workload/eth/MoE8x13B_TP4_PP4_DP8 \
        examples/workload/eth/MoE8x13B_TP4_PP4_DP8_v3'
