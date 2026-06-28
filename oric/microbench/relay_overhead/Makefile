# Build the NVSHMEM relay microbench.
#
# Requires: CUDA toolkit, an MPI (OpenMPI/MPICH), and NVSHMEM.
# Override paths/arch on the command line, e.g.:
#   make NVSHMEM_HOME=/opt/nvshmem MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi SM=90
#
# SM: target GPU arch (90=H100, 80=A100, 86=A10/3090, 70=V100).

CUDA_HOME    ?= /usr/local/cuda
NVSHMEM_HOME ?= $(CUDA_HOME)
MPI_HOME     ?= /usr/lib/x86_64-linux-gnu/openmpi
SM           ?= 90

NVCC := $(CUDA_HOME)/bin/nvcc

INCLUDES := -I$(NVSHMEM_HOME)/include -I$(MPI_HOME)/include -I$(CUDA_HOME)/include
LIBS     := -L$(NVSHMEM_HOME)/lib -lnvshmem_host -lnvshmem_device \
            -L$(MPI_HOME)/lib -lmpi

# NVSHMEM device calls require relocatable device code (-rdc=true).
NVCCFLAGS := -O3 -std=c++17 -rdc=true \
             -gencode arch=compute_$(SM),code=sm_$(SM) \
             $(INCLUDES)

TARGET := exp1_relay_nvshmem

all: $(TARGET)

$(TARGET): exp1_relay_nvshmem.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LIBS)

profile-ncu: $(TARGET)
	mkdir -p profiles
	mpirun -np 3 ./profile_ncu.sh ./$(TARGET) --tokens 5120 --hidden 7168 --iters 1 --warmup 0

clean:
	rm -f $(TARGET)

.PHONY: all clean profile-ncu
