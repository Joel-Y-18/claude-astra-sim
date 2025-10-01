# If colima is not running, start it
if ! colima status > /dev/null 2>&1; then
    colima start --memory 40
fi
docker build -t astra-sim:latest -f /Users/oric/assignments/astra-sim/oric/Dockerfile /Users/oric/assignments/astra-sim
docker build -t astra-sim:viz -f /Users/oric/assignments/astra-sim/oric/Dockerfile.viz /Users/oric/assignments/astra-sim/oric
