OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    HOST_PATH="/Users/$USER/assignments/astra-sim"
else
    HOST_PATH="/home/ori.cohen/astra-sim"
fi

EXTRA_MOUNT=""
if [ -d "/mnt/bigdisk/ori.cohen" ]; then
  EXTRA_MOUNT="-v /mnt/bigdisk/ori.cohen:/mnt/bigdisk/ori.cohen"
fi

docker run --rm -t --name astra-sim-run-3d  --shm-size=8g -v "$HOST_PATH:/workspace/astra-sim" $EXTRA_MOUNT -w /workspace/astra-sim astra-sim:viz bash -lc 'python3 /workspace/astra-sim/oric/extract_parallelism_bw.py /workspace/astra-sim/log/3d_parallelism_DP2_PP2_TP4.log --out /workspace/astra-sim/log/parallelism_bw_DP2_PP2_TP4.csv --png /workspace/astra-sim/log/parallelism_bw_DP2_PP2_TP4.png'
