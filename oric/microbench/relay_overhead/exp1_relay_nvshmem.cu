// Experiment 1 (NVSHMEM): isolated cost of a store-and-forward EP relay A -> D -> C.
//
// Stream-ordered NVSHMEM version of exp1_isolated_relay.py. The relay's forward
// put is enqueued on D's CUDA stream after the gather kernel and gated by an
// on-stream signal wait, so there is no host synchronization between receive
// and forward. The destination is still fixed and the stream operation is
// host-enqueued; this is not yet a metadata-decoded device API implementation.
//
// Topology (minimal isolating case, 3 PEs):
//   PE 0 = A (source)   PE 1 = D (relay)   PE 2 = C (final destination)
//
// Measures:
//   1. relay GPU-kernel time on D (the metadata-driven gather = the forward
//      copy). Reported as wall time + achieved HBM bandwidth. The relay is
//      memory-bound, not FLOP-bound (the routing decision is a few int ops per
//      token), so bandwidth is the honest "GPU stolen" metric.
//   2. end-to-end latency split into direct, plain two-hop, coalesced-layout,
//      and metadata-gather paths. This separates the unavoidable second hop
//      from the metadata-driven relay software tax.
//
// Build:  see Makefile in this directory.
// Run:    mpirun -np 3 ./exp1_relay_nvshmem --tokens 5120 --hidden 7168 --iters 200
//
// Defaults are one DeepSeek-V3 microbatch token: hidden=7168, bf16 (2 B/elem),
// tokens=5120, forward-fraction = 7/15 (non-direct destination share on the
// 16-node degree-8 expander).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include <cuda_runtime.h>
#include <mpi.h>
#include <nvshmem.h>
#include <nvshmemx.h>

#define CUDA_CHECK(stmt)                                                     \
  do {                                                                      \
    cudaError_t err__ = (stmt);                                            \
    if (err__ != cudaSuccess) {                                            \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
              cudaGetErrorString(err__));                                  \
      MPI_Abort(MPI_COMM_WORLD, 1);                                        \
    }                                                                     \
  } while (0)

static const int A_PE = 0;  // source
static const int D_PE = 1;  // relay
static const int C_PE = 2;  // destination

// Row-gather: dst[row] = src[idx[row]]. Treats each token as H bf16 (=uint16)
// elements; the copy is identical regardless of numeric type. This is the
// representative relay forward-copy ("metadata-driven gather").
__global__ void gather_rows(uint16_t *__restrict__ dst,
                            const uint16_t *__restrict__ src,
                            const int *__restrict__ idx, int nrows, int H) {
  int row = blockIdx.x;
  if (row >= nrows) return;
  const uint16_t *s = src + (size_t)idx[row] * H;
  uint16_t *d = dst + (size_t)row * H;
  for (int j = threadIdx.x; j < H; j += blockDim.x) d[j] = s[j];
}

struct Args {
  int tokens = 5120;        // DSv3 microbatch (seq 4096 * capacity 1.25)
  int hidden = 7168;        // DSv3 hidden
  double forward_fraction = 7.0 / 15.0;
  int iters = 200;
  int warmup = 30;
};

static Args parse_args(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--tokens") && i + 1 < argc) a.tokens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--hidden") && i + 1 < argc) a.hidden = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--forward-fraction") && i + 1 < argc) a.forward_fraction = atof(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) a.iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) a.warmup = atoi(argv[++i]);
  }
  return a;
}

int main(int argc, char **argv) {
  Args args = parse_args(argc, argv);

  MPI_Init(&argc, &argv);
  int world_rank = 0, world_size = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);

  // Set the CUDA device BEFORE nvshmem init (required). Single node: use the
  // local rank if the launcher exports it, else the global rank.
  const char *lr = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
  if (!lr) lr = getenv("MV2_COMM_WORLD_LOCAL_RANK");
  if (!lr) lr = getenv("SLURM_LOCALID");
  int local_rank = lr ? atoi(lr) : world_rank;
  CUDA_CHECK(cudaSetDevice(local_rank));

  // Bootstrap NVSHMEM off MPI_COMM_WORLD.
  nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
  MPI_Comm comm = MPI_COMM_WORLD;
  attr.mpi_comm = &comm;
  nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);

  int mype = nvshmem_my_pe();
  int npes = nvshmem_n_pes();
  if (npes != 3) {
    if (mype == 0)
      fprintf(stderr,
              "ERROR: this experiment needs exactly 3 PEs (got %d). "
              "Run: mpirun -np 3 ./exp1_relay_nvshmem\n",
              npes);
    nvshmem_finalize();
    MPI_Finalize();
    return 1;
  }

  const int N = args.tokens;
  const int H = args.hidden;
  int Nf = (int)(args.forward_fraction * N + 0.5);
  if (Nf < 1) Nf = 1;
  if (Nf > N) Nf = N;

  const size_t elem = sizeof(uint16_t);  // bf16
  const size_t bytes_AD = (size_t)N * H * elem;
  const size_t bytes_DC = (size_t)Nf * H * elem;

  // Symmetric (remote-writable) buffers: the put destinations + signal flags.
  uint16_t *data_recv = (uint16_t *)nvshmem_malloc(bytes_AD);  // D's A->D inbox
  uint16_t *fwd_recv = (uint16_t *)nvshmem_malloc(bytes_DC);   // C's D->C inbox (relay)
  uint64_t *flag = (uint64_t *)nvshmem_malloc(sizeof(uint64_t) * 4);
  CUDA_CHECK(cudaMemset(flag, 0, sizeof(uint64_t) * 4));
  uint64_t *flag_ad = &flag[0];  // A->D done   (signalled on D)
  uint64_t *flag_dc = &flag[1];  // D->C done   (signalled on C)
  uint64_t *flag_ac = &flag[2];  // A->C done   (signalled on C, baseline)

  // Local (source / staging) buffers -- NVSHMEM put SOURCE can be local memory.
  uint16_t *payload = nullptr;  // A's send buffer
  uint16_t *fwd_buf = nullptr;  // D's forward staging buffer
  int *idx = nullptr;           // gather indices on D
  CUDA_CHECK(cudaMalloc(&payload, bytes_AD));
  CUDA_CHECK(cudaMemset(payload, 1, bytes_AD));
  CUDA_CHECK(cudaMalloc(&fwd_buf, bytes_DC));
  CUDA_CHECK(cudaMalloc(&idx, sizeof(int) * Nf));
  {
    int *h_idx = (int *)malloc(sizeof(int) * Nf);
    for (int i = 0; i < Nf; ++i) h_idx[i] = i;  // forward the first Nf received rows
    CUDA_CHECK(cudaMemcpy(idx, h_idx, sizeof(int) * Nf, cudaMemcpyHostToDevice));
    free(h_idx);
  }

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  const int blk = 256;

  // One monotonic signal counter per flag so GE-waits work without resets.
  uint64_t c_ad = 0, c_dc = 0, c_ac = 0;

  auto baseline_iter = [&]() {
    // Idealized single hop A -> C. Send only C's Nf rows so the destination
    // payload matches every other ablation.
    if (mype == A_PE) {
      ++c_ac;
      nvshmemx_putmem_signal_on_stream(fwd_recv, payload, bytes_DC, flag_ac,
                                       c_ac, NVSHMEM_SIGNAL_SET, C_PE, stream);
    } else if (mype == C_PE) {
      ++c_ac;
      nvshmemx_signal_wait_until_on_stream(flag_ac, NVSHMEM_CMP_GE, c_ac, stream);
    }
  };

  auto two_hop_iter = [&]() {
    // Plain store-and-forward: Nf contiguous rows on both hops.
    if (mype == A_PE) {
      ++c_ad;
      nvshmemx_putmem_signal_on_stream(data_recv, payload, bytes_DC, flag_ad,
                                       c_ad, NVSHMEM_SIGNAL_SET, D_PE, stream);
    } else if (mype == D_PE) {
      ++c_ad;
      nvshmemx_signal_wait_until_on_stream(flag_ad, NVSHMEM_CMP_GE, c_ad, stream);
      ++c_dc;
      nvshmemx_putmem_signal_on_stream(fwd_recv, data_recv, bytes_DC, flag_dc,
                                       c_dc, NVSHMEM_SIGNAL_SET, C_PE, stream);
    } else if (mype == C_PE) {
      ++c_dc;
      nvshmemx_signal_wait_until_on_stream(flag_dc, NVSHMEM_CMP_GE, c_dc, stream);
    }
  };

  auto coalesced_iter = [&]() {
    // Same wire volume as relay_iter, but C's rows are already contiguous.
    if (mype == A_PE) {
      ++c_ad;
      nvshmemx_putmem_signal_on_stream(data_recv, payload, bytes_AD, flag_ad,
                                       c_ad, NVSHMEM_SIGNAL_SET, D_PE, stream);
    } else if (mype == D_PE) {
      ++c_ad;
      nvshmemx_signal_wait_until_on_stream(flag_ad, NVSHMEM_CMP_GE, c_ad, stream);
      ++c_dc;
      nvshmemx_putmem_signal_on_stream(fwd_recv, data_recv, bytes_DC, flag_dc,
                                       c_dc, NVSHMEM_SIGNAL_SET, C_PE, stream);
    } else if (mype == C_PE) {
      ++c_dc;
      nvshmemx_signal_wait_until_on_stream(flag_dc, NVSHMEM_CMP_GE, c_dc, stream);
    }
  };

  auto relay_iter = [&]() {
    // A -> D, then D gathers forward rows and pushes D -> C, all on-stream.
    if (mype == A_PE) {
      ++c_ad;
      nvshmemx_putmem_signal_on_stream(data_recv, payload, bytes_AD, flag_ad,
                                       c_ad, NVSHMEM_SIGNAL_SET, D_PE, stream);
    } else if (mype == D_PE) {
      ++c_ad;
      nvshmemx_signal_wait_until_on_stream(flag_ad, NVSHMEM_CMP_GE, c_ad, stream);
      gather_rows<<<Nf, blk, 0, stream>>>(fwd_buf, data_recv, idx, Nf, H);
      ++c_dc;
      nvshmemx_putmem_signal_on_stream(fwd_recv, fwd_buf, bytes_DC, flag_dc,
                                       c_dc, NVSHMEM_SIGNAL_SET, C_PE, stream);
    } else if (mype == C_PE) {
      ++c_dc;
      nvshmemx_signal_wait_until_on_stream(flag_dc, NVSHMEM_CMP_GE, c_dc, stream);
    }
  };

  auto kernel_only_iter = [&]() {
    if (mype == D_PE)
      gather_rows<<<Nf, blk, 0, stream>>>(fwd_buf, data_recv, idx, Nf, H);
  };

  auto time_loop = [&](void (*noop)(), auto &&fn, int iters, int warmup) -> float {
    (void)noop;
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    nvshmem_barrier_all();
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    nvshmem_barrier_all();
    return ms / iters;
  };

  float direct_ms = time_loop(nullptr, baseline_iter, args.iters, args.warmup);
  float two_hop_ms = time_loop(nullptr, two_hop_iter, args.iters, args.warmup);
  float coalesced_ms = time_loop(nullptr, coalesced_iter, args.iters, args.warmup);
  float metadata_ms = time_loop(nullptr, relay_iter, args.iters, args.warmup);
  // Every PE must enter time_loop because it contains nvshmem_barrier_all().
  // kernel_only_iter is a no-op outside D, and the max reduction keeps D's time.
  float kernel_ms = time_loop(nullptr, kernel_only_iter, args.iters, args.warmup);

  // Critical path = max across PEs.
  float direct_max = 0, two_hop_max = 0, coalesced_max = 0;
  float metadata_max = 0, kernel_max = 0;
  MPI_Allreduce(&direct_ms, &direct_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&two_hop_ms, &two_hop_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&coalesced_ms, &coalesced_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&metadata_ms, &metadata_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&kernel_ms, &kernel_max, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);

  cudaDeviceProp device_prop{};
  cudaFuncAttributes gather_attr{};
  int max_blocks_per_sm = 0;
  CUDA_CHECK(cudaGetDeviceProperties(&device_prop, local_rank));
  CUDA_CHECK(cudaFuncGetAttributes(&gather_attr, gather_rows));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks_per_sm, gather_rows, blk, 0));

  if (mype == 0) {
    double hop_tax = two_hop_max - direct_max;
    double coalescing_tax = coalesced_max - two_hop_max;
    double software_tax = metadata_max - coalesced_max;
    // gather reads bytes_DC and writes bytes_DC => 2x moved.
    double kernel_gbps = kernel_max > 0 ? (2.0 * bytes_DC) / (kernel_max * 1e-3) / 1e9 : 0.0;
    auto MB = [](size_t x) { return x / 1e6; };
    printf("========================================================================\n");
    printf("Experiment 1 (NVSHMEM): isolated relay overhead (A -> D -> C)\n");
    printf("========================================================================\n");
    printf("  tokens=%d  hidden=%d  dtype=bf16  forward_fraction=%.3f  (Nf=%d)\n",
           N, H, args.forward_fraction, Nf);
    printf("  bytes A->D = %8.2f MB   bytes D->C = %8.2f MB\n", MB(bytes_AD), MB(bytes_DC));
    printf("  iters=%d (warmup=%d)\n", args.iters, args.warmup);
    printf("------------------------------------------------------------------------\n");
    printf("  direct       A->C (Nf rows)  : %9.4f ms\n", direct_max);
    printf("  two_hop      A->D->C (Nf)    : %9.4f ms\n", two_hop_max);
    printf("  coalesced    A->D (N), D->C  : %9.4f ms\n", coalesced_max);
    printf("  metadata     coalesced+gather: %9.4f ms\n", metadata_max);
    printf("  fundamental extra-hop tax    : %9.4f ms\n", hop_tax);
    printf("  coalescing/wire-volume tax    : %9.4f ms\n", coalescing_tax);
    printf("  metadata relay software tax  : %9.4f ms\n", software_tax);
    printf("------------------------------------------------------------------------\n");
    printf("  relay GPU-kernel time on D   : %9.4f ms\n", kernel_max);
    printf("  relay kernel HBM bandwidth   : %9.1f GB/s  (gather is memory-bound, ~0 FLOPs)\n",
           kernel_gbps);
    if (software_tax > 0)
      printf("  timed gather / software tax  : %6.1f%%\n", kernel_max / software_tax * 100);
    int sms_touched_upper = Nf < device_prop.multiProcessorCount
                                ? Nf
                                : device_prop.multiProcessorCount;
    int resident_blocks_upper = Nf < max_blocks_per_sm * device_prop.multiProcessorCount
                                    ? Nf
                                    : max_blocks_per_sm * device_prop.multiProcessorCount;
    int warps_per_block = (blk + device_prop.warpSize - 1) / device_prop.warpSize;
    printf("------------------------------------------------------------------------\n");
    printf("  gather launch                : %d blocks x %d threads (%lld warps launched)\n",
           Nf, blk, (long long)Nf * warps_per_block);
    printf("  gather registers/thread      : %d\n", gather_attr.numRegs);
    printf("  GPU SM count                 : %d\n", device_prop.multiProcessorCount);
    printf("  theoretical blocks/SM        : %d\n", max_blocks_per_sm);
    printf("  resident warps upper bound   : %d\n", resident_blocks_upper * warps_per_block);
    printf("  SM coverage upper bound      : %d / %d\n", sms_touched_upper,
           device_prop.multiProcessorCount);
    printf("  NOTE: upper bounds are launch geometry, not measured occupancy.\n");
    printf("        Use profile_ncu.sh for active-warps and achieved-occupancy metrics.\n");
    printf("========================================================================\n");
    printf("Stream-ordered relay: no host synchronization between receive and forward.\n");
    printf("Destination is fixed and host-enqueued; device metadata dispatch is future work.\n");
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  cudaFree(payload);
  cudaFree(fwd_buf);
  cudaFree(idx);
  nvshmem_free(data_recv);
  nvshmem_free(fwd_recv);
  nvshmem_free(flag);
  nvshmem_finalize();
  MPI_Finalize();
  return 0;
}
