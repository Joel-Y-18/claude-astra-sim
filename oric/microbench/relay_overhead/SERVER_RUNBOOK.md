# GPU Server Runbook

This is the operational handoff for running the three-GPU relay-overhead
experiment on a new server. Read `README.md` for benchmark semantics and
`GPU_OVERHEAD_STUDY.md` for the paper methodology.

## Current Scope

The checked-in harness measures E1-A through E1-D:

- direct send;
- plain two-hop forwarding;
- coalesced forwarding with a contiguous relay view;
- metadata-indexed gather plus forwarding.

The NVSHMEM path is stream ordered but still has a host-known destination. It
does not yet implement E1-E, where a GPU computes relay metadata and the relay
GPU reads that metadata to invoke a device-side RMA operation.

## 1. Confirm The Files Reached The Server

These files must exist in the server checkout:

```bash
test -f oric/microbench/relay_overhead/GPU_OVERHEAD_STUDY.md
test -f oric/microbench/relay_overhead/SERVER_RUNBOOK.md
test -f oric/microbench/relay_overhead/exp1_relay_nvshmem.cu
test -x oric/microbench/relay_overhead/profile_ncu.sh
git status --short --branch
git rev-parse --short HEAD
```

If any file is missing, stop. The source machine's changes were not committed
or transferred; running an older checkout would measure a different program.

## 2. Record The Server Environment

Run these commands before changing the environment and save their output:

```bash
nvidia-smi
nvidia-smi topo -m
nvidia-smi --query-gpu=index,name,uuid,compute_cap,memory.total,driver_version --format=csv
command -v nvcc || true
nvcc --version || true
command -v ncu || true
ncu --version || true
command -v mpirun || true
mpirun --version || true
command -v mpicxx || true
python3 --version
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())' || true
command -v nvshmem-info || true
nvshmem-info -a 2>/dev/null || true
```

Required for the NCCL path:

- three visible NVIDIA GPUs in one server;
- a CUDA-enabled PyTorch build;
- `torchrun` and NCCL support.

Required for the NVSHMEM path:

- CUDA toolkit and `nvcc`;
- MPI compiler/runtime from the same MPI installation;
- NVSHMEM headers plus host and device libraries;
- three GPUs with a working NVSHMEM transport between them.

Nsight Compute is optional for latency, but required for measured warp,
occupancy, instruction, and HBM metrics. Counter collection can be disabled by
server policy; record the exact profiler error instead of silently omitting it.

## 3. Resolve Build Parameters

Determine, do not guess:

```bash
readlink -f "$(command -v nvcc)"
mpicxx --showme:incdirs 2>/dev/null || mpicxx -show
mpicxx --showme:libdirs 2>/dev/null || true
find /opt /usr/local -path '*/include/nvshmem.h' -print 2>/dev/null
find /opt /usr/local -name 'libnvshmem_host.so*' -print 2>/dev/null
```

Set:

- `CUDA_HOME`: directory containing `bin/nvcc`;
- `NVSHMEM_HOME`: directory containing `include/nvshmem.h` and `lib/` or
  `lib64/` NVSHMEM libraries;
- `MPI_HOME`: MPI prefix containing compatible headers and libraries;
- `SM`: compute capability without punctuation, for example H100 `9.0 -> 90`
  or A100 `8.0 -> 80`.

The Makefile defaults are examples, not portable facts. If the server uses
`lib64`, non-prefix MPI paths, environment modules, or a vendor wrapper,
minimally adapt the Makefile and record the change.

## 4. Create A Result Directory

From the repository root:

```bash
repo_root=$(pwd -P)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
result_dir="${repo_root}/oric/microbench/relay_overhead/results/${stamp}"
mkdir -p "$result_dir"
```

Save the environment inventory as `environment.txt`, the NCCL output as
`nccl_*.log`, the NVSHMEM output as `nvshmem_*.log`, and profiler reports under
the same result directory. Do not commit large `.ncu-rep` files.

## 5. Run The NCCL Smoke Test First

The NCCL version has fewer dependencies and verifies rank/GPU mapping and the
four-ablation control flow:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 \
  oric/microbench/relay_overhead/exp1_isolated_relay.py \
  --hidden 7168 --tokens 32 --iters 5 --warmup 2
```

Then run the primary point:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 \
  oric/microbench/relay_overhead/exp1_isolated_relay.py \
  --hidden 7168 --tokens 5120 --iters 200 --warmup 30
```

Expected output contains positive timings for `direct`, `two_hop`,
`coalesced`, `metadata`, and `relay GPU-kernel time`. A negative derived delta
can occur from noise; repeat runs before interpreting it.

## 6. Build And Smoke-Test NVSHMEM

```bash
cd oric/microbench/relay_overhead
make \
  CUDA_HOME="$CUDA_HOME" \
  NVSHMEM_HOME="$NVSHMEM_HOME" \
  MPI_HOME="$MPI_HOME" \
  SM="$SM"
```

Make the runtime libraries visible if the installation does not use the
system linker path:

```bash
export LD_LIBRARY_PATH="$NVSHMEM_HOME/lib:$NVSHMEM_HOME/lib64:$MPI_HOME/lib:$MPI_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Smoke test:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 mpirun --bind-to none -np 3 \
  ./exp1_relay_nvshmem --hidden 7168 --tokens 32 --iters 5 --warmup 2
```

Primary run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 mpirun --bind-to none -np 3 \
  ./exp1_relay_nvshmem --hidden 7168 --tokens 5120 --iters 200 --warmup 30
```

If the server launches MPI through Slurm, use the site's supported `srun` or
MPI bootstrap instead of forcing `mpirun`. Preserve one process per GPU and
verify local-rank environment variables before trusting the result.

## 7. Correctness Gate

The current harness validates completion and reports timings, but it does not
yet compare destination payload contents. Before treating numbers as paper
data, add or enable a low-overhead validation mode that checks, outside the
timed region:

- direct and two-hop destinations contain the expected `Nf` rows;
- coalesced and metadata paths produce identical forwarded payloads;
- every rank reports success collectively, so one failed rank cannot hang the
  others during shutdown.

Run validation with a small non-identity forwarding index as well as the
identity index. The identity gather is adequate for performance isolation but
cannot expose all indexing mistakes.

## 8. Collect Warp And SM Metrics

From `oric/microbench/relay_overhead`:

```bash
PROFILE_DIR="$result_dir/ncu" make profile-ncu \
  CUDA_HOME="$CUDA_HOME" \
  NVSHMEM_HOME="$NVSHMEM_HOME" \
  MPI_HOME="$MPI_HOME" \
  SM="$SM"
```

`profile_ncu.sh` profiles only relay rank 1 and only `gather_rows`. Preserve the
generated `.ncu-rep` and export a CSV or text summary containing the metrics in
`GPU_OVERHEAD_STUDY.md`.

Do not call theoretical launch coverage "SMs reserved." Report:

- blocks, threads, and warps launched;
- theoretical blocks per SM and SM coverage upper bound;
- measured active-warp/occupancy percentage;
- HBM and issue throughput;
- later, expert-GEMM slowdown under overlap.

## 9. Minimum Sweep

After smoke tests and validation pass, run both NCCL and NVSHMEM for:

```text
tokens = 1, 8, 32, 128, 512, 2048, 5120
hidden = 7168
dtype  = bf16
forward_fraction = 7/15
warmup = 30
measured iterations = at least 200
repetitions = at least 5
```

The current programs report means. Add per-iteration p50, p95, and p99 before
collecting final paper data, as required by `GPU_OVERHEAD_STUDY.md`.

## 10. Handoff Report

Return:

1. GPU model, topology, driver, CUDA, PyTorch/NCCL, MPI, NVSHMEM, and Nsight
   Compute versions.
2. Exact build and launch commands.
3. Any source or Makefile changes, with reasons.
4. NCCL and NVSHMEM smoke/full outputs.
5. A table of direct, two-hop, coalesced, metadata, and gather-kernel latency.
6. Nsight launch, occupancy, active-warp, issue, and HBM metrics.
7. Correctness status and profiler limitations.
8. A clear distinction between measured results and unimplemented E1-E work.

Do not estimate missing measurements. Keep raw logs and report blockers
verbatim.
