# Real-GPU reconfiguration-overhead proof of concept (`gpu2`)

## Purpose

Measure the overhead of a **software-emulated, non-overlappable fabric reconfiguration** during genuine distributed GPU training. NCCL continues to carry the actual model communication; the experiment adds a gate immediately before the relevant operation that makes all participating GPUs agree on a logical fabric state, incurs a configurable transition delay when that state changes, and then permits the NCCL operation.

This is deliberately not an ASTRA-sim run, an MoE experiment, or a Baton experiment. It is a real-training validation of the reconfiguration-overhead model.

## Server and isolation requirements

- Target host: SSH alias `gpu2` (`ori.cohen@132.68.52.222`).
- It is a regular four-GPU server, not a Slurm node.
- Do **not** install or upgrade an NVIDIA driver, CUDA toolkit, PyTorch, NCCL, Docker, or system package on the host.
- Run the experiment in an ephemeral NVIDIA-enabled Docker container. The host must already provide its NVIDIA driver, Docker access, and NVIDIA Container Toolkit; a container cannot replace those prerequisites.
- Run containers unprivileged, as the invoking user, with source mounted read-only and a dedicated results directory mounted writable. Prefer an explicit `--shm-size` (for example `16g`) over `--ipc=host`, and do not use host networking.

## Read-only preflight

Run this before building or running an experiment. It must not alter `gpu2`.

```bash
ssh gpu2 '
hostname
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
nvidia-smi topo -m
nvidia-smi topo -p2p r
docker --version
docker info --format "{{json .Runtimes}}"
df -h /
'
```

Then run a minimal CUDA-container GPU-visibility test, followed by a two-rank NCCL all-reduce smoke test. Stop if Docker GPU support or peer connectivity is missing; do not try to repair the server as part of this project.

Record the GPU model, driver, topology, container digest, PyTorch/CUDA/NCCL versions, relevant environment variables, source commit, dirty state, model configuration, seed, and the exact launch command with each result set.

## GPU-count decision

Use the topology and the NCCL smoke test to select the pilot:

1. **Four-GPU pilot (preferred):** all four selected GPUs have usable peer-to-peer connectivity and pass a four-rank NCCL smoke test. Run `DP=2, PP=2, TP=1`; this exercises real transitions between DP and PP.
2. **Two-GPU pilot:** only one suitable pair is available. Run pure DDP and alternate artificial labels `DP_A` and `DP_B` before selected all-reduces. This validates the gate and its cost, but not real PP traffic.
3. **Uneven four-GPU topology:** select the rank mapping from the strongest available GPU pairs rather than relying on CUDA-device order. The required communication graph is a four-cycle: two PP edges and two DP edges.

For a conventional device order `0, 1, 2, 3`, use this four-GPU mapping:

| Rank | `(dp, pp)` | PP peer | DP peer |
| ---: | :---: | :---: | :---: |
| 0 | `(0, 0)` | 1 | 2 |
| 1 | `(0, 1)` | 0 | 3 |
| 2 | `(1, 0)` | 3 | 0 |
| 3 | `(1, 1)` | 2 | 1 |

Thus the PP pairs are `{0,1}` and `{2,3}`, while the DP pairs are `{0,2}` and `{1,3}`. An alternative rank ordering is acceptable if it makes all four edges use better connected devices.

## Workload and state model

Start with a standalone, small, static transformer benchmark. Use `torchrun --standalone`, fixed shapes and seeds, DDP, no unused parameters, and no data-dependent graph changes. This isolates the reconfiguration mechanism before integrating with Megatron.

Create:

- an NCCL data-plane process group for actual model communication;
- deterministic Gloo control groups for lightweight peer validation;
- finite timeouts on both process-group types; and
- `--max-restarts=0` so failures are visible rather than silently relaunched.

The initial state model is intentionally **one state per GPU**. A rank is in `DP` or `PP` (or `DP_A` / `DP_B` in the two-GPU pilot). Before a communication operation it requests the state named by that operation. This is the requested simplification, not yet a port/link-accurate hardware model.

For the future eight-GPU `DP=PP=TP=2` system, explicitly decide whether to keep this GPU-wide serialization or instead track state per port/link. That is an important fidelity decision.

## Gate protocol

Expose the mechanism through an interface conceptually like:

```text
request(axis, operation_id, data_group, control_group, peers)
```

Each peer exchanges a fixed-size CPU control tensor containing at least:

```text
rank, operation_id, current_state, requested_state
```

The operation is allowed only if every participant agrees on the operation sequence, current state, and requested state. A desired-state match alone is not sufficient: it would miss a peer that has silently diverged in its prior state.

When the requested state differs from the current state, model the strict, non-overlappable transition as:

```text
finish preceding GPU work
→ validate peer state
→ pre-transition peer barrier
→ all participants delay concurrently
→ post-transition peer barrier
→ update local state
→ launch genuine NCCL communication
```

For the first pass, use a monotonic deadline with sleep-then-spin and report both requested and achieved delay. Treat sub-millisecond values as exploratory because host scheduling is not precise enough for a microsecond claim. Base initial conclusions on reliable millisecond-scale sweeps such as 0, 1, 5, and 10 ms. A calibrated GPU-side delay can be a later improvement.

## Framework integration

### Two-GPU DDP pilot

Use a DDP communication hook. The hook replaces DDP's default bucket reduction, so it must itself launch the real asynchronous NCCL `all_reduce`. It must return a `torch.futures.Future[Tensor]`, using the NCCL work future and dividing the bucket by world size in its completion callback. Otherwise the benchmark would change training semantics by summing rather than averaging gradients.

Give every bucket operation a deterministic ID, for example `(measured_step, bucket_sequence)`. Keep the operation order deterministic: fixed model/input shapes, `find_unused_parameters=False`, fixed bucket size, and no conditional graph paths. Warm up until bucket layout stabilizes, then log the number and sizes of buckets. Start with one bucket per step; treat bucket count and transition frequency as separate experiment axes if needed.

### Four-GPU DP + PP pilot

The DDP hook gates only gradient all-reduces (DP). To obtain real DP-to-PP transitions, the standalone benchmark must also issue explicit pipeline-style activation and gradient send/receive operations on the PP pairs. Those PP calls must go through the same gate before their real NCCL send/receive.

Do not use a world-wide control collective in this version: pipeline ranks do not follow one global communication order and it can deadlock. Validate only the relevant DP pair or PP pair using their deterministic Gloo control group.

## Correctness gates

Complete these before performance measurement:

1. The container sees the intended two or four GPUs.
2. The corresponding NCCL all-reduce smoke test succeeds.
3. Hooked DDP produces numerically equivalent model updates to vanilla DDP.
4. Matching peer states complete normally.
5. A deliberately mismatched state fails cleanly, with rank-tagged error output, within the configured timeout.
6. Warm-up confirms stable bucket layout and deterministic operation order.

## Measurement matrix

Use the identical hook with the gate disabled as the **primary causal baseline**; vanilla DDP remains useful end-to-end context because installing a hook can affect scheduling and overlap.

| Variant | What it isolates |
| --- | --- |
| Vanilla DDP | Overall context |
| Hook installed, gate disabled | Primary baseline |
| Validation exchange only | Peer-check cost |
| Validation + synchronization/barriers, no transition | Coordination cost |
| Alternating states, zero modeled delay | State-transition path cost |
| Alternating states, 1/5/10 ms delay | Modeled reconfiguration overhead |

Warm up each run, run repeated fresh-process trials, and randomize/interleave variants to limit thermal and clock-drift bias. Synchronize CUDA at the end of every timed step. Do not place extra measurement collectives in the timed region. Each rank writes its own records; aggregate each step using the maximum rank time, then report median, spread, confidence interval, transition count, validation count, and actual achieved delay.

## Container lifecycle

The experiment container should be built or pulled after preflight, pinned to an immutable image digest, and run ephemerally. The initial launch shape is:

```bash
docker run --rm \
  --gpus '"device=0,1"' \
  --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$PWD",dst=/workspace,readonly \
  --mount type=bind,src="$PWD/results",dst=/results \
  --mount type=bind,src="$PWD/.cache-container",dst=/cache \
  -e XDG_CACHE_HOME=/cache \
  -e PYTHONPYCACHEPREFIX=/cache/pycache \
  <pinned-image-digest> \
  torchrun --standalone --nproc_per_node=2 /workspace/<experiment-script> ...
```

Use the appropriate `device=0,1,2,3` selection for the four-GPU case. Create the writable result/cache directories on the remote workspace deliberately; they are the only planned host-side experiment outputs.

## Later eight-GPU integration

The repository already contains the eventual `TP=2, PP=2, DP=2` Llama trace configuration at `oric/trace_generation/megatron_trace_generation_config/megatron_llama_small_8b_tp2_pp2_dp2.json`.

After the standalone pilot is validated, integrate the same gate at explicit Megatron communication sites:

- DP gradient reductions request `DP`;
- TP reductions/gathers request `TP`;
- PP activation and gradient transfers request `PP`.

The initial DDP hook alone does not intercept TP or PP operations in Megatron.

## Prompt for a new agent opened on `gpu2`

Copy the following as the first message to the agent running directly on `gpu2`:

> We are implementing a real-GPU proof of concept for reconfiguration overhead during distributed training. Work in the `astra-sim-pytorch` repository. Read `docs/gpu2_real_gpu_reconfiguration_poc.md` completely before acting.
>
> First, run only the read-only preflight described there and report: GPU inventory, `nvidia-smi topo -m`, P2P capability, driver version, Docker availability, NVIDIA Docker runtime availability, disk space, and whether a non-privileged CUDA container can see all four GPUs. Do not install, update, or remove any host software, driver, package, image, or user data.
>
> Based on topology plus an NCCL smoke test, choose the smallest valid pilot: four GPUs with `DP=2, PP=2, TP=1` only if all selected DP/PP pair edges work; otherwise two GPUs with artificial `DP_A`/`DP_B` transitions. Explain the selected rank mapping.
>
> Then propose an implementation plan before making code changes. The first implementation must be a standalone static PyTorch transformer benchmark, not Megatron. It must run in an ephemeral, unprivileged NVIDIA Docker container with a pinned base-image digest, read-only source mount, and writable results/cache mounts. Use real NCCL data-plane communication and deterministic Gloo control groups. Do not use a world-wide control collective for pipeline communication.
>
> Implement the state gate so each participating peer validates rank, operation sequence, current state, and requested state before a state change. Model a non-overlappable transition with GPU synchronization, peer barriers, concurrent configurable delay, post-delay barrier, state update, then genuine NCCL communication. The DDP communication hook must preserve DDP averaging semantics by returning the NCCL future and dividing by world size in its completion callback.
>
> Before performance runs, demonstrate GPU visibility, NCCL smoke success, numerical equivalence with vanilla DDP, stable bucket layout, and bounded clean failure for intentional state mismatch. Measure the variants listed in the document, with the hook-installed/gate-disabled run as the primary baseline. Use warm-up, fresh-process repetitions, interleaved trial order, per-rank logs, end-of-step CUDA synchronization, and max-rank aggregation. Record complete environment provenance with every result. Stop and ask for direction if any action would modify host software or requires credentials or privileges not already available.

