OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    HOST_PATH="/Users/$USER/assignments/astra-sim"
    USE_COLIMA=1
else
    HOST_PATH="/home/ori.cohen/astra-sim"
    USE_COLIMA=0
fi

if [ "$USE_COLIMA" = "1" ]; then
    colima status >/dev/null 2>&1 || colima start
fi

docker run --rm -it --name astra-sim-latest --shm-size=8g \
  -v "$HOST_PATH:/workspace/astra-sim" \
  -v /mnt/bigdisk/ori.cohen:/mnt/bigdisk/ori.cohen \
  -w /workspace/astra-sim astra-sim:latest bash
