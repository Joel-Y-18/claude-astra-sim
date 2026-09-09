/*************************************************************************
 * gpu2 PoC wait kernel. Thread 0 runs the protocol; one __syncthreads() at end.
 ************************************************************************/

#include "reconfig.h"

#define CUDACHECK_CU(cmd) do { \
  cudaError_t err = (cmd); \
  if (err != cudaSuccess) return ncclUnhandledCudaError; \
} while (0)

__device__ __forceinline__ uint32_t reconfigLd32(const uint32_t* p) {
  return *reinterpret_cast<const volatile uint32_t*>(p);
}
__device__ __forceinline__ void reconfigSt32(uint32_t* p, uint32_t v) {
  *reinterpret_cast<volatile uint32_t*>(p) = v;
}
__device__ __forceinline__ uint64_t reconfigLd64(const uint64_t* p) {
  return *reinterpret_cast<const volatile uint64_t*>(p);
}
__device__ __forceinline__ void reconfigSt64(uint64_t* p, uint64_t v) {
  *reinterpret_cast<volatile uint64_t*>(p) = v;
}

__device__ __forceinline__ void reconfigInvalidateMine(struct ReconfigFlag* mine) {
  reconfigSt32(&mine->magic, 0);
  __threadfence_system();
}

__device__ __forceinline__ uint32_t reconfigAltState(uint32_t required) {
  if (required == RECONFIG_STATE_TP) return RECONFIG_STATE_DP;
  if (required == RECONFIG_STATE_DP) return RECONFIG_STATE_PP;
  return RECONFIG_STATE_TP;
}

__global__ void reconfigCalibKernel() {
  long long start = clock64();
  while ((clock64() - start) < 50000000ll) {
  }
}

__global__ void reconfigWaitKernel(
    struct ReconfigFlag** flagPtrs,
    int nRanks,
    int rank,
    uint32_t* current_state,
    uint32_t* mismatch_armed,
    uint32_t* devErr,
    volatile uint32_t* abortFlag,
    struct ReconfigLastOp* lastOp,
    uint32_t required,
    uint64_t seq,
    int delay_mode,
    uint64_t delay_ticks,
    uint64_t timeout_ticks,
    int do_inject) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    reconfigSt32(devErr, RECONFIG_ERR_OK);
    uint32_t prev = current_state ? reconfigLd32(current_state) : 0;
    uint32_t did_delay = 0;
    uint32_t did_trans = (prev != required) ? 1u : 0u;
    uint64_t got_delay_ticks = 0;
    uint64_t got_wait_ticks = 0;
    uint32_t cleared = 0;
    struct ReconfigFlag* mine = (flagPtrs && rank >= 0 && rank < nRanks) ? flagPtrs[rank] : nullptr;

    if (delay_mode && current_state && prev != required && delay_ticks != 0) {
      unsigned long long t0 = clock64();
      while ((clock64() - t0) < delay_ticks) {
      }
      got_delay_ticks = (uint64_t)(clock64() - t0);
      did_delay = 1;
    }
    if (current_state) reconfigSt32(current_state, required);

    int inject = do_inject && mismatch_armed && rank == 0 && reconfigLd32(mismatch_armed) != 0;
    uint32_t pub_state = required;
    if (inject) {
      pub_state = reconfigAltState(required);
      reconfigSt32(mismatch_armed, 0);
    }

    if (mine != nullptr) {
      reconfigSt32(&mine->magic, 0);
      __threadfence_system();
      reconfigSt32(&mine->state, pub_state);
      reconfigSt64(&mine->seq, seq);
      reconfigSt32(&mine->error, inject ? RECONFIG_ERR_MISMATCH : RECONFIG_ERR_OK);
      __threadfence_system();
      reconfigSt32(&mine->magic, RECONFIG_MAGIC);
    }

    if (inject) {
      reconfigSt32(devErr, RECONFIG_ERR_MISMATCH);
    } else if (mine == nullptr || flagPtrs == nullptr || nRanks < 2 || nRanks > RECONFIG_MAX_RANKS) {
      reconfigSt32(devErr, RECONFIG_ERR_ABORT);
    } else {
      unsigned long long t0 = clock64();
      for (;;) {
        if (abortFlag && reconfigLd32((const uint32_t*)abortFlag) != 0) {
          reconfigSt32(devErr, RECONFIG_ERR_ABORT);
          reconfigInvalidateMine(mine);
          cleared = 1;
          break;
        }
        if ((clock64() - t0) > timeout_ticks) {
          reconfigSt32(devErr, RECONFIG_ERR_TIMEOUT);
          reconfigInvalidateMine(mine);
          cleared = 1;
          break;
        }
        int ready = 1;
        int mismatch = 0;
        for (int i = 0; i < nRanks; i++) {
          if (i == rank) continue;
          struct ReconfigFlag* peer = flagPtrs[i];
          if (peer == nullptr) {
            ready = 0;
            break;
          }
          uint32_t m1 = reconfigLd32(&peer->magic);
          __threadfence_system();
          uint32_t st = reconfigLd32(&peer->state);
          uint64_t sq = reconfigLd64(&peer->seq);
          __threadfence_system();
          uint32_t m2 = reconfigLd32(&peer->magic);
          if (m1 != RECONFIG_MAGIC || m2 != RECONFIG_MAGIC || sq != seq) {
            ready = 0;
            break;
          }
          if (st != required) {
            mismatch = 1;
            break;
          }
        }
        if (mismatch) {
          reconfigSt32(devErr, RECONFIG_ERR_MISMATCH);
          reconfigInvalidateMine(mine);
          cleared = 1;
          break;
        }
        if (ready) {
          reconfigSt32(devErr, RECONFIG_ERR_OK);
          break;
        }
      }
      got_wait_ticks = (uint64_t)(clock64() - t0);
    }

    if (lastOp) {
      reconfigSt32(&lastOp->delayed, did_delay);
      reconfigSt32(&lastOp->transitioned, did_trans);
      reconfigSt32(&lastOp->required, required);
      reconfigSt32(&lastOp->err, reconfigLd32(devErr));
      reconfigSt32(&lastOp->magic_cleared, cleared);
      reconfigSt64(&lastOp->seq, seq);
      reconfigSt64(&lastOp->delay_ticks, got_delay_ticks);
      reconfigSt64(&lastOp->wait_ticks, got_wait_ticks);
    }
  }
  __syncthreads();
}

extern "C" ncclResult_t ncclReconfigCalibrate(double* ticks_per_ns) {
  cudaEvent_t start, stop;
  CUDACHECK_CU(cudaEventCreate(&start));
  CUDACHECK_CU(cudaEventCreate(&stop));
  CUDACHECK_CU(cudaEventRecord(start, 0));
  CUDACHECK_CU(cudaLaunchKernel((void*)reconfigCalibKernel, dim3(1), dim3(1), nullptr, 0, 0));
  CUDACHECK_CU(cudaEventRecord(stop, 0));
  CUDACHECK_CU(cudaEventSynchronize(stop));
  float ms = 0;
  CUDACHECK_CU(cudaEventElapsedTime(&ms, start, stop));
  CUDACHECK_CU(cudaEventDestroy(start));
  CUDACHECK_CU(cudaEventDestroy(stop));
  if (ms < 1e-3f) ms = 1e-3f;
  // 5e7 ticks in `ms` milliseconds → ticks/ns = 5e7 / (ms * 1e6)
  *ticks_per_ns = 5.0e7 / ((double)ms * 1.0e6);
  return ncclSuccess;
}

extern "C" ncclResult_t ncclReconfigWaitLaunch(
    cudaStream_t stream,
    struct ReconfigFlag** flagPtrs,
    int nRanks,
    int rank,
    uint32_t* current_state,
    uint32_t* mismatch_armed,
    uint32_t* devErr,
    volatile uint32_t* abortFlag,
    struct ReconfigLastOp* lastOp,
    uint32_t required,
    uint64_t seq,
    int delay_mode,
    uint64_t delay_ticks,
    uint64_t timeout_ticks,
    int do_inject) {
  void* args[] = {
    &flagPtrs, &nRanks, &rank, &current_state, &mismatch_armed, &devErr, &abortFlag, &lastOp,
    &required, &seq, &delay_mode, &delay_ticks, &timeout_ticks, &do_inject
  };
  CUDACHECK_CU(cudaLaunchKernel((void*)reconfigWaitKernel, dim3(1), dim3(32), args, 0, stream));
  return ncclSuccess;
}
