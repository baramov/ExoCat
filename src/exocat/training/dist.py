"""Multi-GPU (torchrun) helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

from exocat.errors import ConfigError
from exocat.training import auto


@dataclass
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: str = "cpu"
    initialized: bool = False
    gpu: int | None = None


def is_torchrun_env(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    try:
        world_size = int(source.get("WORLD_SIZE", "1"))
    except ValueError:
        return False
    return world_size > 1 and "RANK" in source


def _single_cuda_context(gpu: int | str, physical_gpu: int | None) -> DistContext:
    if physical_gpu is not None:
        if not isinstance(physical_gpu, int) or isinstance(physical_gpu, bool) or physical_gpu < 0:
            raise ConfigError("physical gpu must be a non-negative integer")
        return DistContext(device="cuda:0", gpu=physical_gpu)
    if gpu == "auto":
        try:
            current = int(torch.cuda.current_device())
        except Exception:
            current = 0
        return DistContext(device="cuda", gpu=current)
    if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
        raise ConfigError("gpu must be 'auto' or a non-negative integer")
    count = int(torch.cuda.device_count())
    if gpu >= count:
        raise ConfigError(f"GPU {gpu} is not available (found {count} CUDA GPU(s))")
    return DistContext(device=f"cuda:{gpu}", gpu=gpu)


def init_distributed(
    requested_device: str,
    gpu: int | str = "auto",
    physical_gpu: int | None = None,
) -> DistContext:
    if not is_torchrun_env():
        device = auto.resolve_device(requested_device)
        if torch.device(device).type == "cuda":
            return _single_cuda_context(gpu, physical_gpu)
        return DistContext(device=device, initialized=False)
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        backend = "nccl"
        device = f"cuda:{local_rank}"
        physical = local_rank
    else:
        backend = "gloo"
        device = "cpu"
        physical = None
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
        initialized=True,
        gpu=physical,
    )


def is_main(ctx: DistContext) -> bool:
    return ctx.rank == 0


def barrier(ctx: DistContext) -> None:
    if ctx.initialized and torch.distributed.is_initialized():
        torch.distributed.barrier()


def cleanup(ctx: DistContext) -> None:
    if ctx.initialized and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def shard_indices(num_items: int, rank: int, world_size: int) -> list[int]:
    return [index for index in range(num_items) if index % world_size == rank]


def epoch_batch_indices(
    num_pairs: int,
    batch_size: int,
    world_size: int,
    *,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    if num_pairs <= 0:
        return []
    global_batch = batch_size * world_size
    steps = max(1, (num_pairs + global_batch - 1) // global_batch)
    rng = np.random.default_rng(seed + epoch * 7919)
    order = rng.permutation(num_pairs).tolist()
    if world_size > 1:
        while len(order) < steps * global_batch:
            order.extend(
                rng.integers(0, num_pairs, size=steps * global_batch - len(order)).tolist()
            )
    return [order[step * global_batch : (step + 1) * global_batch] for step in range(steps)]


def rank_slice(
    global_batch: list[int],
    *,
    rank: int,
    world_size: int,
    batch_size: int,
) -> list[int]:
    start = rank * batch_size
    return global_batch[start : start + batch_size]


def wrap_model(model: torch.nn.Module, ctx: DistContext) -> torch.nn.Module:
    if ctx.world_size <= 1:
        return model
    if not ctx.initialized:
        return model
    kwargs: dict[str, object] = {}
    if torch.device(ctx.device).type == "cuda":
        kwargs["device_ids"] = [ctx.local_rank]
    return torch.nn.parallel.DistributedDataParallel(model, **kwargs)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model
