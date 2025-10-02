OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    HOST_PATH="/Users/$USER/assignments/astra-sim"
else
    HOST_PATH="/home/ori.cohen/astra-sim"
fi

docker run --rm -t --name astra-sim-convert --shm-size=8g \
      -v "$HOST_PATH:/workspace/astra-sim" \
      -v /mnt/bigdisk/ori.cohen:/mnt/bigdisk/ori.cohen \
        -w /workspace/astra-sim astra-sim:latest bash -lc '
# Check if et_def_pb2.py exists, if not generate it
if [ ! -f "extern/graph_frontend/chakra/schema/protobuf/et_def_pb2.py" ]; then
    echo "et_def_pb2.py not found. Generating it using build script..."
    ./build/astra_analytical/build.sh || true
    cd /workspace/astra-sim
    # Verify it was created
    if [ ! -f "extern/graph_frontend/chakra/schema/protobuf/et_def_pb2.py" ]; then
        echo "Failed to generate et_def_pb2.py"
        exit 1
    fi
    echo "Successfully generated et_def_pb2.py"
fi

# Now run the conversion
python3 oric/convert_chakra_to_v3.py \
      examples/workload/eth/MoE8x13B_TP4_PP4_DP8 \
        examples/workload/eth/MoE8x13B_TP4_PP4_DP8_v3'
