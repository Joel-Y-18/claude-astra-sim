# build nanalytical network backend
./build/astra_analytical/build.sh

# build ns3 network backend
./build/astra_ns3/build.sh -c

ASTRA_SIM=/workspace/astra-sim
ASTRA_SIM_BIN=${ASTRA_SIM}/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware
