OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    HOST_ROOT="/Users/$USER/assignments/astra-sim"
else
    HOST_ROOT="/home/ori.cohen/astra-sim"
fi

if [ "$OS_NAME" = "Darwin" ]; then
    if ! colima status > /dev/null 2>&1; then
        colima start --memory 40 || true
    fi
fi

docker build -t astra-sim:latest -f "$HOST_ROOT/oric/Dockerfile" "$HOST_ROOT"
docker build -t astra-sim:viz -f "$HOST_ROOT/oric/Dockerfile.viz" "$HOST_ROOT/oric"
