/*************************************************************************
 * gpu2 PoC host side: env, per-GPU mapped state, IPC/shm flags, launch hook.
 ************************************************************************/

#include "reconfig.h"
#include "comm.h"
#include "bootstrap.h"
#include "alloc.h"
#include "checks.h"
#include "debug.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define RECONFIG_MAX_GPU 32
#define RECONFIG_MAX_GROUPS 16
#define RECONFIG_SHM_BYTES 4096

enum ReconfigMode { RECONFIG_OFF = 0, RECONFIG_CHECK = 1, RECONFIG_DELAY = 2 };

struct ReconfigGpuState {
  int inited;
  uint32_t* current_state_host;
  uint32_t* current_state_dev;
  uint32_t* mismatch_armed_host;
  uint32_t* mismatch_armed_dev;
  uint32_t* error_host;
  uint32_t* error_dev;
  struct ReconfigLastOp* last_op_host;
  struct ReconfigLastOp* last_op_dev;
  double ticks_per_ns;
};

struct ReconfigCommState {
  int ready;
  int use_p2p;
  int nRanks;
  int rank;
  struct ReconfigFlag* flag_ptrs_host[RECONFIG_MAX_RANKS];
  struct ReconfigFlag** flag_ptrs_dev;
  volatile uint32_t* abort_dev;
  uint64_t seq;
  int shm_fd;
  void* shm_ptr;
  char shm_name[64];
  int shm_owner;
};

struct ReconfigMesh {
  int loaded;
  int tp_ng, dp_ng, pp_ng;
  int tp[RECONFIG_MAX_GROUPS][RECONFIG_MAX_RANKS];
  int tp_len[RECONFIG_MAX_GROUPS];
  int dp[RECONFIG_MAX_GROUPS][RECONFIG_MAX_RANKS];
  int dp_len[RECONFIG_MAX_GROUPS];
  int pp[RECONFIG_MAX_GROUPS][RECONFIG_MAX_RANKS];
  int pp_len[RECONFIG_MAX_GROUPS];
};

static ReconfigGpuState g_gpu[RECONFIG_MAX_GPU];
static ReconfigMesh g_mesh;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_logged_patch = 0;

static int64_t reconfigEnvI64(const char* name, int64_t def) {
  const char* v = getenv(name);
  if (v == nullptr || v[0] == '\0') return def;
  return strtoll(v, nullptr, 0);
}

static ReconfigMode reconfigMode() {
  const char* v = getenv("RECONFIG_MODE");
  if (v == nullptr || v[0] == '\0' || strcmp(v, "off") == 0) return RECONFIG_OFF;
  if (strcmp(v, "check") == 0) return RECONFIG_CHECK;
  if (strcmp(v, "delay") == 0) return RECONFIG_DELAY;
  return RECONFIG_OFF;
}

static void reconfigLogOnce() {
  if (g_logged_patch) return;
  g_logged_patch = 1;
  ReconfigMode mode = reconfigMode();
  const char* name = mode == RECONFIG_DELAY ? "delay" : (mode == RECONFIG_CHECK ? "check" : "off");
  INFO(NCCL_INIT, "RECONFIG patch=gpu2 v3 mode=%s delay_ns=%ld timeout_ns=%ld inject=%ld tp_groups=%s dp_groups=%s pp_groups=%s",
       name,
       (long)reconfigEnvI64("RECONFIG_DELAY_NS", 0),
       (long)reconfigEnvI64("RECONFIG_PEER_TIMEOUT_NS", 5000000000LL),
       (long)reconfigEnvI64("RECONFIG_INJECT_MISMATCH", 0),
       getenv("RECONFIG_TP_GROUPS") ? getenv("RECONFIG_TP_GROUPS") : "",
       getenv("RECONFIG_DP_GROUPS") ? getenv("RECONFIG_DP_GROUPS") : "",
       getenv("RECONFIG_PP_GROUPS") ? getenv("RECONFIG_PP_GROUPS") : "");
}

static int cmpint(const void* a, const void* b) {
  int x = *(const int*)a;
  int y = *(const int*)b;
  return (x > y) - (x < y);
}

static int parseGroupList(const char* s, int groups[][RECONFIG_MAX_RANKS], int* lens, int maxg) {
  if (s == nullptr || s[0] == '\0') return 0;
  int ng = 0;
  const char* p = s;
  while (*p && ng < maxg) {
    while (*p == ';') p++;
    if (*p == '\0') break;
    int n = 0;
    while (*p && *p != ';') {
      char* end = nullptr;
      long v = strtol(p, &end, 10);
      if (end == p) return -1;
      if (n < RECONFIG_MAX_RANKS) groups[ng][n++] = (int)v;
      p = end;
      if (*p == ',') p++;
    }
    if (n > 0) {
      lens[ng] = n;
      ng++;
    }
    if (*p == ';') p++;
  }
  return ng;
}

static void reconfigLoadMesh() {
  if (g_mesh.loaded) return;
  pthread_mutex_lock(&g_lock);
  if (!g_mesh.loaded) {
    const char* tp = getenv("RECONFIG_TP_GROUPS");
    const char* dp = getenv("RECONFIG_DP_GROUPS");
    const char* pp = getenv("RECONFIG_PP_GROUPS");
    g_mesh.tp_ng = parseGroupList(tp, g_mesh.tp, g_mesh.tp_len, RECONFIG_MAX_GROUPS);
    g_mesh.dp_ng = parseGroupList(dp, g_mesh.dp, g_mesh.dp_len, RECONFIG_MAX_GROUPS);
    g_mesh.pp_ng = parseGroupList(pp, g_mesh.pp, g_mesh.pp_len, RECONFIG_MAX_GROUPS);
    if (g_mesh.tp_ng < 0) g_mesh.tp_ng = 0;
    if (g_mesh.dp_ng < 0) g_mesh.dp_ng = 0;
    if (g_mesh.pp_ng < 0) g_mesh.pp_ng = 0;
    g_mesh.loaded = 1;
  }
  pthread_mutex_unlock(&g_lock);
}

static int sortedEq(const int* a, int na, const int* b, int nb) {
  if (na != nb || na <= 0) return 0;
  int aa[RECONFIG_MAX_RANKS];
  int bb[RECONFIG_MAX_RANKS];
  memcpy(aa, a, (size_t)na * sizeof(int));
  memcpy(bb, b, (size_t)nb * sizeof(int));
  qsort(aa, (size_t)na, sizeof(int), cmpint);
  qsort(bb, (size_t)nb, sizeof(int), cmpint);
  return memcmp(aa, bb, (size_t)na * sizeof(int)) == 0;
}

static int matchesAny(const int* devs, int n, int groups[][RECONFIG_MAX_RANKS], const int* lens, int ng) {
  for (int g = 0; g < ng; g++) {
    if (sortedEq(devs, n, groups[g], lens[g])) return 1;
  }
  return 0;
}

static int commCudaDevs(struct ncclComm* comm, int* devs) {
  if (comm == nullptr || comm->peerInfo == nullptr) return -1;
  if (comm->nRanks < 2 || comm->nRanks > RECONFIG_MAX_RANKS) return -1;
  for (int i = 0; i < comm->nRanks; i++) devs[i] = comm->peerInfo[i].cudaDev;
  return comm->nRanks;
}

static int reconfigHasMesh() {
  reconfigLoadMesh();
  return g_mesh.tp_ng + g_mesh.dp_ng + g_mesh.pp_ng > 0;
}

static uint32_t reconfigMatchMesh(struct ncclComm* comm) {
  reconfigLoadMesh();
  int devs[RECONFIG_MAX_RANKS];
  int n = commCudaDevs(comm, devs);
  if (n < 0) return RECONFIG_STATE_UNSET;
  if (matchesAny(devs, n, g_mesh.tp, g_mesh.tp_len, g_mesh.tp_ng)) return RECONFIG_STATE_TP;
  if (matchesAny(devs, n, g_mesh.dp, g_mesh.dp_len, g_mesh.dp_ng)) return RECONFIG_STATE_DP;
  if (matchesAny(devs, n, g_mesh.pp, g_mesh.pp_len, g_mesh.pp_ng)) return RECONFIG_STATE_PP;
  return RECONFIG_STATE_UNSET;
}

static ncclResult_t reconfigInitGpu(int cudaDev) {
  if (cudaDev < 0 || cudaDev >= RECONFIG_MAX_GPU) return ncclInternalError;
  if (g_gpu[cudaDev].inited) return ncclSuccess;
  pthread_mutex_lock(&g_lock);
  ncclResult_t res = ncclSuccess;
  uint32_t* block = nullptr;
  ReconfigGpuState* g = nullptr;
  if (g_gpu[cudaDev].inited) {
    pthread_mutex_unlock(&g_lock);
    return ncclSuccess;
  }
  g = &g_gpu[cudaDev];
  CUDACHECKGOTO(cudaSetDevice(cudaDev), res, fail);
  CUDACHECKGOTO(cudaHostAlloc((void**)&block, 3 * sizeof(uint32_t), cudaHostAllocMapped), res, fail);
  memset(block, 0, 3 * sizeof(uint32_t));
  g->current_state_host = block + 0;
  g->mismatch_armed_host = block + 1;
  g->error_host = block + 2;
  CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&g->current_state_dev, g->current_state_host, 0), res, fail);
  CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&g->mismatch_armed_dev, g->mismatch_armed_host, 0), res, fail);
  CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&g->error_dev, g->error_host, 0), res, fail);
  CUDACHECKGOTO(cudaHostAlloc((void**)&g->last_op_host, sizeof(struct ReconfigLastOp), cudaHostAllocMapped), res, fail);
  memset(g->last_op_host, 0, sizeof(struct ReconfigLastOp));
  CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&g->last_op_dev, g->last_op_host, 0), res, fail);
  if (reconfigEnvI64("RECONFIG_INJECT_MISMATCH", 0)) *g->mismatch_armed_host = 1;
  NCCLCHECKGOTO(ncclReconfigCalibrate(&g->ticks_per_ns), res, fail);
  INFO(NCCL_INIT, "RECONFIG gpu=%d ticks_per_ns=%g", cudaDev, g->ticks_per_ns);
  g->inited = 1;
  pthread_mutex_unlock(&g_lock);
  return ncclSuccess;
fail:
  pthread_mutex_unlock(&g_lock);
  return res;
}

static uint32_t reconfigRequired(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  uint32_t mesh = reconfigMatchMesh(comm);
  if (plan->isP2p) {
    if (mesh == RECONFIG_STATE_PP) return RECONFIG_STATE_PP;
    if (!reconfigHasMesh()) return RECONFIG_STATE_PP;
    return RECONFIG_STATE_UNSET;
  }
  if (mesh == RECONFIG_STATE_TP) return RECONFIG_STATE_TP;
  if (mesh == RECONFIG_STATE_DP) return RECONFIG_STATE_DP;
  if (!reconfigHasMesh() && comm->nRanks == 2 && plan->coll == ncclFuncAllReduce) return RECONFIG_STATE_DP;
  return RECONFIG_STATE_UNSET;
}

static bool reconfigShouldGate(struct ncclComm* comm, struct ncclKernelPlan* plan) {
  reconfigLogOnce();
  if (reconfigMode() == RECONFIG_OFF) return false;
  if (comm == nullptr || plan == nullptr) return false;
  if (comm->nRanks < 2 || comm->nRanks > RECONFIG_MAX_RANKS) return false;
  if (plan->persistent) return false;
  return reconfigRequired(comm, plan) != RECONFIG_STATE_UNSET;
}

static const char* reconfigStateName(uint32_t s) {
  if (s == RECONFIG_STATE_DP) return "DP";
  if (s == RECONFIG_STATE_PP) return "PP";
  if (s == RECONFIG_STATE_TP) return "TP";
  return "UNSET";
}

static int reconfigTraceOn() {
  return reconfigEnvI64("RECONFIG_TRACE", 0) != 0;
}

static void reconfigEmitOp(struct ncclComm* comm, uint32_t required, uint32_t err) {
  ReconfigGpuState* g = &g_gpu[comm->cudaDev];
  struct ReconfigLastOp* op = g->last_op_host;
  if (op == nullptr) return;
  uint32_t delayed = op->delayed;
  uint32_t trans = op->transitioned;
  uint64_t delay_ticks = op->delay_ticks;
  uint64_t wait_ticks = op->wait_ticks;
  uint64_t seq = op->seq;
  uint32_t cleared = op->magic_cleared;
  double delay_ns = g->ticks_per_ns > 0 ? (double)delay_ticks / g->ticks_per_ns : 0.0;
  double wait_ns = g->ticks_per_ns > 0 ? (double)wait_ticks / g->ticks_per_ns : 0.0;
  int before_nccl = (err == RECONFIG_ERR_OK) ? 1 : 0;
  INFO(NCCL_COLL,
       "RECONFIG op rank=%d seq=%lu required=%s delayed=%u delay_ns=%.0f trans=%u err=%u wait_done=1 before_nccl=%d magic_cleared=%u wait_ns=%.0f opCount=%lu nRanks=%d",
       comm->rank, (unsigned long)seq, reconfigStateName(required), delayed, delay_ns, trans, err,
       before_nccl, cleared, wait_ns, (unsigned long)comm->opCount, comm->nRanks);
  if (reconfigTraceOn()) {
    fprintf(stderr,
            "RECONFIG op rank=%d seq=%lu required=%s delayed=%u delay_ns=%.0f trans=%u err=%u wait_done=1 before_nccl=%d magic_cleared=%u wait_ns=%.0f opCount=%lu nRanks=%d\n",
            comm->rank, (unsigned long)seq, reconfigStateName(required), delayed, delay_ns, trans, err,
            before_nccl, cleared, wait_ns, (unsigned long)comm->opCount, comm->nRanks);
    fflush(stderr);
  }
  const char* path = getenv("RECONFIG_EVENT_LOG");
  if (path == nullptr || path[0] == '\0') return;
  FILE* f = fopen(path, "a");
  if (f == nullptr) return;
  fprintf(f,
          "{\"rank\":%d,\"seq\":%lu,\"required\":%u,\"required_name\":\"%s\",\"delayed\":%u,\"transitioned\":%u,"
          "\"delay_ticks\":%lu,\"delay_ns\":%.0f,\"wait_ticks\":%lu,\"wait_ns\":%.0f,\"err\":%u,"
          "\"wait_done\":1,\"before_nccl\":%d,\"magic_cleared\":%u,\"opCount\":%lu,\"nRanks\":%d}\n",
          comm->rank, (unsigned long)seq, required, reconfigStateName(required), delayed, trans,
          (unsigned long)delay_ticks, delay_ns, (unsigned long)wait_ticks, wait_ns, err,
          before_nccl, cleared, (unsigned long)comm->opCount, comm->nRanks);
  fclose(f);
}

static ncclResult_t reconfigUploadFlagPtrs(struct ReconfigCommState* cs) {
  CUDACHECK(cudaMalloc((void**)&cs->flag_ptrs_dev, (size_t)cs->nRanks * sizeof(struct ReconfigFlag*)));
  CUDACHECK(cudaMemcpy(cs->flag_ptrs_dev, cs->flag_ptrs_host,
                      (size_t)cs->nRanks * sizeof(struct ReconfigFlag*), cudaMemcpyHostToDevice));
  return ncclSuccess;
}

static ncclResult_t reconfigSetupShm(struct ncclComm* comm, struct ReconfigCommState* cs) {
  snprintf(cs->shm_name, sizeof(cs->shm_name), "/ncclr%016llx", (unsigned long long)comm->commHash);
  cs->shm_fd = -1;
  cs->shm_ptr = MAP_FAILED;
  if (comm->rank == 0) {
    shm_unlink(cs->shm_name);
    cs->shm_fd = shm_open(cs->shm_name, O_CREAT | O_RDWR, 0600);
    cs->shm_owner = 1;
    if (cs->shm_fd < 0) {
      WARN("RECONFIG shm_open create %s failed: %s", cs->shm_name, strerror(errno));
      return ncclSystemError;
    }
    if (ftruncate(cs->shm_fd, RECONFIG_SHM_BYTES) != 0) {
      WARN("RECONFIG ftruncate failed: %s", strerror(errno));
      return ncclSystemError;
    }
  }
  int* ranks = nullptr;
  NCCLCHECK(ncclCalloc(&ranks, comm->nRanks));
  for (int i = 0; i < comm->nRanks; i++) ranks[i] = i;
  NCCLCHECK(bootstrapBarrier(comm->bootstrap, ranks, comm->rank, comm->nRanks, 0x72636631));
  if (comm->rank != 0) {
    cs->shm_fd = shm_open(cs->shm_name, O_RDWR, 0600);
    if (cs->shm_fd < 0) {
      WARN("RECONFIG shm_open peer %s failed: %s", cs->shm_name, strerror(errno));
      free(ranks);
      return ncclSystemError;
    }
  }
  cs->shm_ptr = mmap(nullptr, RECONFIG_SHM_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, cs->shm_fd, 0);
  if (cs->shm_ptr == MAP_FAILED) {
    WARN("RECONFIG mmap failed: %s", strerror(errno));
    free(ranks);
    return ncclSystemError;
  }
  if (comm->rank == 0) memset(cs->shm_ptr, 0, RECONFIG_SHM_BYTES);
  NCCLCHECK(bootstrapBarrier(comm->bootstrap, ranks, comm->rank, comm->nRanks, 0x72636632));
  CUDACHECK(cudaHostRegister(cs->shm_ptr, RECONFIG_SHM_BYTES, cudaHostRegisterMapped));
  struct ReconfigFlag* slots = (struct ReconfigFlag*)cs->shm_ptr;
  for (int i = 0; i < comm->nRanks; i++) {
    CUDACHECK(cudaHostGetDevicePointer((void**)&cs->flag_ptrs_host[i], slots + i, 0));
  }
  NCCLCHECK(reconfigUploadFlagPtrs(cs));
  NCCLCHECK(bootstrapBarrier(comm->bootstrap, ranks, comm->rank, comm->nRanks, 0x72636633));
  if (cs->shm_owner) shm_unlink(cs->shm_name);
  free(ranks);
  cs->use_p2p = 0;
  INFO(NCCL_INIT, "RECONFIG flags via shm name=%s rank=%d nRanks=%d mesh=%s",
       cs->shm_name, comm->rank, comm->nRanks, reconfigStateName(reconfigMatchMesh(comm)));
  return ncclSuccess;
}

static ncclResult_t reconfigSetupIpc(struct ncclComm* comm, struct ReconfigCommState* cs) {
  CUDACHECK(cudaMalloc((void**)&cs->flag_ptrs_host[comm->rank], sizeof(struct ReconfigFlag)));
  CUDACHECK(cudaMemset(cs->flag_ptrs_host[comm->rank], 0, sizeof(struct ReconfigFlag)));
  cudaIpcMemHandle_t* handles = nullptr;
  NCCLCHECK(ncclCalloc(&handles, comm->nRanks));
  cudaError_t ierr = cudaIpcGetMemHandle(&handles[comm->rank], cs->flag_ptrs_host[comm->rank]);
  if (ierr != cudaSuccess) {
    WARN("RECONFIG cudaIpcGetMemHandle failed: %s", cudaGetErrorString(ierr));
    free(handles);
    return ncclUnhandledCudaError;
  }
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, handles, sizeof(cudaIpcMemHandle_t)));
  for (int i = 0; i < comm->nRanks; i++) {
    if (i == comm->rank) continue;
    ierr = cudaIpcOpenMemHandle((void**)&cs->flag_ptrs_host[i], handles[i], cudaIpcMemLazyEnablePeerAccess);
    if (ierr != cudaSuccess) {
      WARN("RECONFIG cudaIpcOpenMemHandle peer=%d failed: %s", i, cudaGetErrorString(ierr));
      for (int j = 0; j < i; j++) {
        if (j != comm->rank && cs->flag_ptrs_host[j]) cudaIpcCloseMemHandle(cs->flag_ptrs_host[j]);
      }
      cudaFree(cs->flag_ptrs_host[comm->rank]);
      cs->flag_ptrs_host[comm->rank] = nullptr;
      free(handles);
      return ncclUnhandledCudaError;
    }
  }
  free(handles);
  NCCLCHECK(reconfigUploadFlagPtrs(cs));
  cs->use_p2p = 1;
  INFO(NCCL_INIT, "RECONFIG flags via IPC rank=%d nRanks=%d mesh=%s",
       comm->rank, comm->nRanks, reconfigStateName(reconfigMatchMesh(comm)));
  return ncclSuccess;
}

static int reconfigCanIpcAll(struct ncclComm* comm) {
  for (int i = 0; i < comm->nRanks; i++) {
    if (i == comm->rank) continue;
    int can = 0;
    cudaError_t err = cudaDeviceCanAccessPeer(&can, comm->cudaDev, comm->peerInfo[i].cudaDev);
    if (err != cudaSuccess || !can) return 0;
  }
  return 1;
}

static ncclResult_t reconfigEnsureReady(struct ncclComm* comm) {
  if (comm->reconfigState != nullptr) {
    struct ReconfigCommState* existing = (struct ReconfigCommState*)comm->reconfigState;
    if (existing->ready) return ncclSuccess;
  }
  NCCLCHECK(reconfigInitGpu(comm->cudaDev));
  CUDACHECK(cudaSetDevice(comm->cudaDev));
  if (comm->nRanks > RECONFIG_MAX_RANKS) return ncclInternalError;
  if ((size_t)comm->nRanks * sizeof(struct ReconfigFlag) > RECONFIG_SHM_BYTES) return ncclInternalError;
  struct ReconfigCommState* cs = nullptr;
  NCCLCHECK(ncclCalloc(&cs, 1));
  cs->shm_fd = -1;
  cs->shm_ptr = MAP_FAILED;
  cs->nRanks = comm->nRanks;
  cs->rank = comm->rank;
  ncclResult_t res = ncclSuccess;
  if (reconfigCanIpcAll(comm)) {
    res = reconfigSetupIpc(comm, cs);
    if (res != ncclSuccess) {
      WARN("RECONFIG IPC setup failed, not falling back to sockets");
      free(cs);
      return res;
    }
  } else {
    NCCLCHECKGOTO(reconfigSetupShm(comm, cs), res, fail);
  }
  {
    void* abortDev = nullptr;
    CUDACHECKGOTO(cudaHostGetDevicePointer(&abortDev, (void*)comm->abortFlag, 0), res, fail);
    cs->abort_dev = (volatile uint32_t*)abortDev;
  }
  cs->ready = 1;
  comm->reconfigState = cs;
  return ncclSuccess;
fail:
  if (cs) {
    if (cs->flag_ptrs_dev) cudaFree(cs->flag_ptrs_dev);
    if (cs->use_p2p) {
      for (int i = 0; i < cs->nRanks; i++) {
        if (i == cs->rank) {
          if (cs->flag_ptrs_host[i]) cudaFree(cs->flag_ptrs_host[i]);
        } else if (cs->flag_ptrs_host[i]) {
          cudaIpcCloseMemHandle(cs->flag_ptrs_host[i]);
        }
      }
    } else if (cs->shm_ptr != MAP_FAILED && cs->shm_ptr) {
      cudaHostUnregister(cs->shm_ptr);
      munmap(cs->shm_ptr, RECONFIG_SHM_BYTES);
      if (cs->shm_fd >= 0) close(cs->shm_fd);
    }
    free(cs);
  }
  return res;
}

ncclResult_t reconfigDestroy(struct ncclComm* comm) {
  if (comm == nullptr || comm->reconfigState == nullptr) return ncclSuccess;
  struct ReconfigCommState* cs = (struct ReconfigCommState*)comm->reconfigState;
  comm->reconfigState = nullptr;
  if (cs->flag_ptrs_dev) cudaFree(cs->flag_ptrs_dev);
  if (cs->use_p2p) {
    for (int i = 0; i < cs->nRanks; i++) {
      if (i == cs->rank) {
        if (cs->flag_ptrs_host[i]) cudaFree(cs->flag_ptrs_host[i]);
      } else if (cs->flag_ptrs_host[i]) {
        cudaIpcCloseMemHandle(cs->flag_ptrs_host[i]);
      }
    }
  } else {
    if (cs->shm_ptr != MAP_FAILED && cs->shm_ptr != nullptr) {
      cudaHostUnregister(cs->shm_ptr);
      munmap(cs->shm_ptr, RECONFIG_SHM_BYTES);
    }
    if (cs->shm_fd >= 0) close(cs->shm_fd);
  }
  free(cs);
  return ncclSuccess;
}

ncclResult_t reconfigGateBeforeLaunch(struct ncclComm* comm, struct ncclKernelPlan* plan, cudaStream_t stream) {
  if (!reconfigShouldGate(comm, plan)) return ncclSuccess;
  NCCLCHECK(reconfigEnsureReady(comm));
  struct ReconfigCommState* cs = (struct ReconfigCommState*)comm->reconfigState;
  ReconfigGpuState* g = &g_gpu[comm->cudaDev];
  cs->seq += 1;
  uint64_t seq = cs->seq;
  uint32_t required = reconfigRequired(comm, plan);
  ReconfigMode mode = reconfigMode();
  int delay_mode = (mode == RECONFIG_DELAY) ? 1 : 0;
  int64_t delay_ns = reconfigEnvI64("RECONFIG_DELAY_NS", 0);
  int64_t timeout_ns = reconfigEnvI64("RECONFIG_PEER_TIMEOUT_NS", 5000000000LL);
  if (timeout_ns <= 0) timeout_ns = 5000000000LL;
  uint64_t delay_ticks = (uint64_t)((double)delay_ns * g->ticks_per_ns);
  uint64_t timeout_ticks = (uint64_t)((double)timeout_ns * g->ticks_per_ns);
  if (timeout_ticks < 1) timeout_ticks = 1;
  int do_inject = reconfigEnvI64("RECONFIG_INJECT_MISMATCH", 0) ? 1 : 0;
  *g->error_host = 0;
  if (g->last_op_host) memset(g->last_op_host, 0, sizeof(struct ReconfigLastOp));
  NCCLCHECK(ncclReconfigWaitLaunch(
      stream,
      cs->flag_ptrs_dev,
      cs->nRanks,
      cs->rank,
      g->current_state_dev,
      g->mismatch_armed_dev,
      g->error_dev,
      cs->abort_dev,
      g->last_op_dev,
      required,
      seq,
      delay_mode,
      delay_ticks,
      timeout_ticks,
      do_inject));
  CUDACHECK(cudaStreamSynchronize(stream));
  uint32_t err = *g->error_host;
  reconfigEmitOp(comm, required, err);
  if (err != RECONFIG_ERR_OK) {
    WARN("reconfig validation failed rank=%d err=%u seq=%lu required=%u opCount=%lu magic_cleared=%u",
         comm->rank, err, (unsigned long)seq, required, (unsigned long)comm->opCount,
         g->last_op_host ? g->last_op_host->magic_cleared : 0);
    (void)ncclCommSetAsyncError(comm, ncclInternalError);
    return ncclInternalError;
  }
  return ncclSuccess;
}
