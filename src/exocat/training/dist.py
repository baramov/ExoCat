"""Multi-GPU (torchrun) helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch

from exocat.training import auto


@dataclass
class DistContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    device: str = "cpu"
    initialized: bool = False


def is_torchrun_env(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    try:
        world_size = int(source.get("WORLD_SIZE", "1"))
    except ValueError:
        return False
    return world_size > 1 and "RANK" in source


def init_distributed(requested_device: str) -> DistContext:
    if not is_torchrun_env():
        return DistContext(device=auto.resolve_device(requested_device), initialized=False)
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        backend = "nccl"
        device = f"cuda:{local_rank}"
    else:
        backend = "gloo"
        device = "cpu"
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
        initialized=True,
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
