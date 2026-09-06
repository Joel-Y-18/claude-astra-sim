#!/usr/bin/env python3
"""Standalone DP=2/PP=2 transformer benchmark. Neighbor gate is in patched NCCL."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_partition, param_checksum
from reconfig_gate import EventTail, ReconfigGate

VARIANT_TO_GATE = {
    "vanilla": ("off", 0, False),
    "hook_disabled": ("off", 0, True),
    "validate_only": ("check", 0, True),
    "alt_0ms": ("delay", 0, True),
    "alt_1ms": ("delay", 1_000_000, True),
    "alt_5ms": ("delay", 5_000_000, True),
    "alt_8ms": ("delay", 8_000_000, True),
    "alt_10ms": ("delay", 10_000_000, True),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="hook_disabled", choices=list(VARIANT_TO_GATE))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measure-steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--vocab", type=int, default=128)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--bucket-cap-mb", type=float, default=1024.0)
    p.add_argument("--pg-timeout-s", type=float, default=120.0)
    p.add_argument("--inject-mismatch", action="store_true")
    p.add_argument("--save-state", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    return p.parse_args()


def timeout_td(seconds: float) -> dt.timedelta:
    return dt.timedelta(seconds=float(seconds))


def apply_reconfig_env(args: argparse.Namespace) -> Tuple[str, int, bool]:
    mode, delay_ns, install_hook = VARIANT_TO_GATE[args.variant]
    os.environ["RECONFIG_MODE"] = mode
    os.environ["RECONFIG_DELAY_NS"] = str(int(delay_ns))
    if args.inject_mismatch:
        os.environ["RECONFIG_INJECT_MISMATCH"] = "1"
    elif "RECONFIG_INJECT_MISMATCH" not in os.environ:
        os.environ["RECONFIG_INJECT_MISMATCH"] = "0"
    return mode, delay_ns, install_hook


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_preloaded_nccl() -> dict:
    preload_raw = os.environ.get("LD_PRELOAD", "")
    preload = preload_raw.split(":")[0] if preload_raw else ""
    mode = os.environ.get("RECONFIG_MODE", "off")
    found: List[str] = []
    with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "libnccl.so" not in line:
                continue
            parts = line.split()
            path = parts[-1]
            if path.startswith("/"):
                found.append(os.path.realpath(path))
    unique = sorted(set(found))
    info = {
        "maps": unique,
        "preload": preload,
        "preload_real": os.path.realpath(preload) if preload else "",
        "sha256": None,
        "ok": False,
    }
    if preload:
        pr = os.path.realpath(preload)
        if pr not in unique:
            raise RuntimeError(f"patched NCCL not loaded: preload={pr} maps={unique}")
        info["sha256"] = sha256_file(pr)
        info["ok"] = True
    elif mode not in ("", "off"):
        raise RuntimeError("RECONFIG_MODE requires LD_PRELOAD of patched libnccl")
    return info


def maybe_late_peer_sleep(rank: int) -> None:
    if getattr(maybe_late_peer_sleep, "done", False):
        return
    raw = os.environ.get("RECONFIG_DEBUG_SLEEP_S", "") or "0"
    try:
        sleep_s = float(raw)
    except ValueError:
        sleep_s = 0.0
    rr = os.environ.get("RECONFIG_DEBUG_SLEEP_RANK", "")
    if sleep_s <= 0:
        maybe_late_peer_sleep.done = True  # type: ignore[attr-defined]
        return
    if rr != "" and int(rr) != int(rank):
        return
    maybe_late_peer_sleep.done = True  # type: ignore[attr-defined]
    # Sleep on the DP allreduce path so both ranks have already entered NCCL.
    # Send/recv can stay on the CPU until the peer posts, which would hide the GPU wait.
    print(f"[reconfig-sleep] rank={rank} sleep_s={sleep_s}", flush=True)
    time.sleep(sleep_s)


def make_groups(rank: int, timeout: dt.timedelta):
    pp_rank = rank % 2
    dp_rank = rank // 2
    pp_peer = rank ^ 1
    dp_peer = rank ^ 2
    pp_peers = tuple(sorted((rank, pp_peer)))
    dp_peers = tuple(sorted((rank, dp_peer)))

    dp_nccl = {}
    for pp in (0, 1):
        ranks = [pp, pp + 2]
        dp_nccl[pp] = dist.new_group(ranks=ranks, backend="nccl", timeout=timeout)
    pp_nccl = {}
    for dp in (0, 1):
        ranks = [2 * dp, 2 * dp + 1]
        pp_nccl[dp] = dist.new_group(ranks=ranks, backend="nccl", timeout=timeout)
    return {
        "pp_rank": pp_rank,
        "dp_rank": dp_rank,
        "pp_peers": pp_peers,
        "dp_peers": dp_peers,
        "dp_nccl": dp_nccl[pp_rank],
        "pp_nccl": pp_nccl[dp_rank],
    }


def p2p_nccl(
    tensor: torch.Tensor,
    *,
    is_send: bool,
    nccl_group: dist.ProcessGroup,
    peers: Tuple[int, ...],
) -> None:
    world_rank = dist.get_rank()
    peer = int(peers[0] if int(peers[1]) == world_rank else peers[1])
    if is_send:
        dist.send(tensor.detach().contiguous(), dst=peer, group=nccl_group)
        return
    if not tensor.is_contiguous():
        raise RuntimeError("NCCL recv buffer must be contiguous")
    dist.recv(tensor, src=peer, group=nccl_group)


def make_batch(args: argparse.Namespace, step: int, dp_rank: int, device: torch.device):
    g = torch.Generator(device="cpu")
    g.manual_seed(args.seed + 1_000_003 * step + 17 * dp_rank)
    tokens = torch.randint(0, args.vocab, (args.batch_size, args.seq_len), generator=g)
    targets = torch.randint(0, args.vocab, (args.batch_size, args.seq_len), generator=g)
    return tokens.to(device), targets.to(device)


def collect_provenance(args: argparse.Namespace, rank: int, groups: dict, loaded: dict) -> dict:
    env_keys = sorted(k for k in os.environ if k.startswith(("NCCL", "CUDA", "TORCH", "POC_", "NVIDIA", "RECONFIG", "LD_PRELOAD")))
    driver = ""
    try:
        import subprocess

        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        driver = f"unavailable: {exc}"
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "hostname": socket.gethostname(),
        "rank": rank,
        "local_rank": int(os.environ.get("LOCAL_RANK", rank)),
        "world_size": dist.get_world_size(),
        "gpus": gpus,
        "driver": driver,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "nccl": list(torch.cuda.nccl.version()),
        "cuda_device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "pp_rank": groups["pp_rank"],
        "dp_rank": groups["dp_rank"],
        "pp_peers": list(groups["pp_peers"]),
        "dp_peers": list(groups["dp_peers"]),
        "env": {k: os.environ[k] for k in env_keys},
        "git_commit": os.environ.get("POC_GIT_COMMIT", ""),
        "git_dirty": os.environ.get("POC_GIT_DIRTY", ""),
        "launch_cmd": os.environ.get("POC_LAUNCH_CMD", " ".join(sys.argv)),
        "image_digest": os.environ.get("POC_IMAGE_DIGEST", ""),
        "variant": args.variant,
        "seed": args.seed,
        "loaded_nccl": loaded,
        "model": {
            "vocab": args.vocab,
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "d_ff": args.d_ff,
            "n_layers": args.n_layers,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
        },
        "warmup_steps": args.warmup_steps,
        "measure_steps": args.measure_steps,
        "bucket_cap_mb": args.bucket_cap_mb,
        "inject_mismatch": args.inject_mismatch,
        "deterministic": args.deterministic,
        "gate_drain_gpu": False,
        "gate_start_reconfig_without_peer": True,
    }


def reduce_dp_grads(module: DDP, gate: Optional[ReconfigGate], groups: dict) -> None:
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads:
        return
    flat = torch._utils._flatten_dense_tensors(grads)
    dp_size = dist.get_world_size(groups["dp_nccl"])
    if gate is not None:
        gate.stats.bucket_nbytes.append(int(flat.numel() * flat.element_size()))
    work = dist.all_reduce(flat, group=groups["dp_nccl"], async_op=True)
    fut = work.get_future().then(lambda f, size=dp_size: f.value()[0].div_(size))
    fut.wait()
    for dst, src in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
        dst.copy_(src)


def train_step(
    args: argparse.Namespace,
    *,
    step: int,
    module: DDP,
    opt: torch.optim.Optimizer,
    groups: dict,
    gate: Optional[ReconfigGate],
    device: torch.device,
    manual_dp: bool,
) -> Optional[float]:
    tokens, targets = make_batch(args, step, groups["dp_rank"], device)
    opt.zero_grad(set_to_none=True)
    if gate is not None:
        gate.reset_step(step)

    loss_val: Optional[float] = None
    pp_rank = groups["pp_rank"]
    hidden_shape = (args.batch_size, args.seq_len, args.d_model)
    rank = dist.get_rank()

    if pp_rank == 0:
        hidden = module(tokens)
        p2p_nccl(hidden, is_send=True, nccl_group=groups["pp_nccl"], peers=groups["pp_peers"])
        grad_hidden = torch.empty_like(hidden, requires_grad=False)
        p2p_nccl(grad_hidden, is_send=False, nccl_group=groups["pp_nccl"], peers=groups["pp_peers"])
        hidden.backward(grad_hidden)
    else:
        hidden = torch.empty(hidden_shape, device=device)
        p2p_nccl(hidden, is_send=False, nccl_group=groups["pp_nccl"], peers=groups["pp_peers"])
        hidden.requires_grad_(True)
        loss = module(hidden, targets)
        loss.backward()
        loss_val = float(loss.detach().item())
        assert hidden.grad is not None
        p2p_nccl(hidden.grad, is_send=True, nccl_group=groups["pp_nccl"], peers=groups["pp_peers"])
    maybe_late_peer_sleep(rank)
    if manual_dp:
        reduce_dp_grads(module, gate, groups)
    opt.step()
    return loss_val


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise SystemExit(f"this pilot expects world_size=4, got {world}")

    _mode, _delay_ns, install_hook = apply_reconfig_env(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / f"reconfig.r{rank}.jsonl"
    event_log.write_text("")
    os.environ["RECONFIG_EVENT_LOG"] = str(event_log)
    event_tail = EventTail(event_log)
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    timeout = timeout_td(args.pg_timeout_s)
    dist.init_process_group(backend="nccl", timeout=timeout)
    loaded = check_preloaded_nccl()
    groups = make_groups(rank, timeout)

    if args.deterministic:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.manual_seed(args.seed + 31 * groups["pp_rank"])
        torch.cuda.manual_seed_all(args.seed + 31 * groups["pp_rank"])

    gate: Optional[ReconfigGate] = None
    if args.variant != "vanilla":
        gate = ReconfigGate(rank=rank)

    model = build_partition(
        groups["pp_rank"],
        vocab=args.vocab,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
        seq_len=args.seq_len,
    ).to(device)
    try:
        import torch.nn.parallel.distributed as _ddp_impl

        if hasattr(_ddp_impl, "_DEFAULT_FIRST_BUCKET_BYTES"):
            _ddp_impl._DEFAULT_FIRST_BUCKET_BYTES = int(args.bucket_cap_mb * 1024 * 1024)
    except Exception:
        pass
    ddp = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        process_group=groups["dp_nccl"],
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
        bucket_cap_mb=args.bucket_cap_mb,
        broadcast_buffers=True,
    )
    opt = torch.optim.SGD(ddp.parameters(), lr=args.lr)
    n_params = sum(int(p.numel()) for p in ddp.parameters())

    provenance = collect_provenance(args, rank, groups, loaded)
    provenance["n_params"] = n_params
    provenance["param_bytes"] = n_params * 4
    write_json(out_dir / f"provenance.r{rank}.json", provenance)

    try:
        if install_hook:
            ddp.require_backward_grad_sync = False
    except Exception as exc:
        write_json(out_dir / f"error.r{rank}.json", {"rank": rank, "error": f"{type(exc).__name__}: {exc}"})
        raise

    ddp.train()
    event_tail.poll()

    log_path = out_dir / f"steps.r{rank}.jsonl"
    warmup_buckets: List[int] = []

    def run_indexed(step: int, measured: bool) -> dict:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        loss_val = train_step(
            args,
            step=step,
            module=ddp,
            opt=opt,
            groups=groups,
            gate=gate,
            device=device,
            manual_dp=install_hook,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        events = event_tail.poll()
        if gate is not None:
            gate.ingest_kernel_events(events)
        stats = gate.stats if gate is not None else None
        rec = {
            "rank": rank,
            "step": step,
            "measured": measured,
            "step_seconds": elapsed,
            "loss": loss_val,
            "current_state": None if stats is None else stats.current_state,
            "validations": None if stats is None else stats.validations,
            "transitions": None if stats is None else stats.transitions,
            "delay_requested_ns": None if stats is None else stats.delay_requested_ns,
            "delay_achieved_ns": None if stats is None else list(stats.delay_achieved_ns),
            "reconfig_ops": [] if stats is None else list(stats.events),
            "bucket_nbytes": [] if stats is None else list(stats.bucket_nbytes),
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "cuda_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "cuda_max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
        return rec

    try:
        for i in range(args.warmup_steps):
            rec = run_indexed(i, measured=False)
            if rec["bucket_nbytes"]:
                warmup_buckets = rec["bucket_nbytes"]
        mem = {
            "rank": rank,
            "n_params": n_params,
            "param_bytes": n_params * 4,
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
        write_json(out_dir / f"memory.r{rank}.json", mem)
        if rank == 0:
            gib = mem["max_allocated_bytes"] / (1024 ** 3)
            print(
                f"n_params={n_params} max_allocated_GiB={gib:.2f} "
                f"frac_32GiB={gib / 32.0:.2f}",
                flush=True,
            )
        write_json(
            out_dir / f"buckets.r{rank}.json",
            {
                "rank": rank,
                "n_buckets": len(warmup_buckets),
                "bucket_nbytes": warmup_buckets,
                "unique_layout": True,
            },
        )
        with log_path.open("w", encoding="utf-8") as fh:
            for i in range(args.measure_steps):
                rec = run_indexed(args.warmup_steps + i, measured=True)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if rank == 0 and (i == 0 or (i + 1) % 5 == 0):
                    print(
                        f"variant={args.variant} measured_step={i} "
                        f"step_s={rec['step_seconds']:.6f} "
                        f"max_alloc_GiB={rec['cuda_max_allocated_bytes'] / (1024 ** 3):.2f}",
                        flush=True,
                    )
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if args.inject_mismatch or os.environ.get("RECONFIG_MODE", "off") not in ("", "off"):
            msg = f"reconfig validation failed; {msg}"
        err = {"rank": rank, "error": msg}
        write_json(out_dir / f"error.r{rank}.json", err)
        print(f"[rank {rank}] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise

    if args.save_state:
        payload: Dict[str, torch.Tensor] = {k: v.detach().cpu() for k, v in ddp.module.state_dict().items()}
        torch.save(
            {
                "state": payload,
                "checksum": param_checksum(ddp.module),
                "pp_rank": groups["pp_rank"],
                "dp_rank": groups["dp_rank"],
            },
            out_dir / f"state_pp{groups['pp_rank']}_dp{groups['dp_rank']}.pt",
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
