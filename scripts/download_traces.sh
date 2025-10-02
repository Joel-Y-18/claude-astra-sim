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

docker run --rm -t --name astra-sim-download --shm-size=8g \
      -v "$HOST_PATH:/workspace/astra-sim" $EXTRA_MOUNT \
        -w /workspace/astra-sim astra-sim:latest bash -lc 'set -e
DEST=/workspace/astra-sim/examples/workload/eth/MoE8x13B_TP4_PP4_DP8
mkdir -p "$DEST" && cd "$DEST"
wget -e robots=off -r -np -nd -R "index.html*" \
      "http://storage2.spcl.ethz.ch/traces/astra-sim-traces/MoE8x13B%5FN32%5FGPU128%5FTP4%5FPP4%5FDP8%5FEP4%5F13B%5FBS128/"
echo "Downloaded files:"; ls -lh'
