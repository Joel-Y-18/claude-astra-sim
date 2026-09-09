/*************************************************************************
 * gpu2 PoC: neighbor wait-kernel gate launched from ncclLaunchKernel.
 ************************************************************************/

#ifndef NCCL_RECONFIG_H_
#define NCCL_RECONFIG_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stdint.h>

struct ncclComm;
struct ncclKernelPlan;

#define RECONFIG_MAGIC 0xC0FFEEu
#define RECONFIG_STATE_UNSET 0u
#define RECONFIG_STATE_DP 1u
#define RECONFIG_STATE_PP 2u
#define RECONFIG_STATE_TP 3u
#define RECONFIG_ERR_OK 0u
#define RECONFIG_ERR_MISMATCH 1u
#define RECONFIG_ERR_TIMEOUT 2u
#define RECONFIG_ERR_ABORT 3u
#define RECONFIG_MAX_RANKS 16

struct alignas(128) ReconfigFlag {
  uint32_t magic;
  uint32_t state;
  uint64_t seq;
  uint32_t error;
};

struct ReconfigLastOp {
  uint32_t delayed;
  uint32_t transitioned;
  uint32_t required;
  uint32_t err;
  uint32_t magic_cleared;
  uint32_t pad;
  uint64_t seq;
  uint64_t delay_ticks;
  uint64_t wait_ticks;
};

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
    int do_inject);

extern "C" ncclResult_t ncclReconfigCalibrate(double* ticks_per_ns);

ncclResult_t reconfigGateBeforeLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream);
ncclResult_t reconfigDestroy(struct ncclComm* comm);

#endif
