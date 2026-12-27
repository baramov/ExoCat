import pytest

from exocat.training import dist

pytestmark = pytest.mark.unit


def test_detect_torchrun_reads_environment(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert dist.is_torchrun_env() is False
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    assert dist.is_torchrun_env() is False
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert dist.is_torchrun_env() is True


def test_init_distributed_without_torchrun_returns_single_process(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    ctx = dist.init_distributed("cpu")
    assert ctx.rank == 0
    assert ctx.world_size == 1
    assert ctx.initialized is False
    assert ctx.device == "cpu"
    assert dist.is_main(ctx) is True
    dist.barrier(ctx)
    dist.cleanup(ctx)


def test_init_distributed_ignores_gpu_for_cpu(monkeypatch):
    import torch

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ctx = dist.init_distributed("cpu", gpu=2)
    assert ctx.device == "cpu"
    assert ctx.gpu is None


def test_init_distributed_selects_explicit_and_auto_cuda_gpu(monkeypatch):
    import torch

    from exocat.errors import ConfigError

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    explicit = dist.init_distributed("cuda", gpu=1)
    assert explicit.device == "cuda:1"
    assert explicit.gpu == 1
    auto = dist.init_distributed("auto", gpu="auto")
    assert auto.device == "cuda"
    assert auto.gpu == 0
    masked = dist.init_distributed("cuda", gpu=1, physical_gpu=1)
    assert masked.device == "cuda:0"
    assert masked.gpu == 1
    with pytest.raises(ConfigError, match="GPU 5 is not available"):
        dist.init_distributed("cuda", gpu=5)
    with pytest.raises(ConfigError):
        dist.init_distributed("cuda", gpu=-1)


def test_init_distributed_ignores_gpu_for_mps(monkeypatch):
    import torch

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    ctx = dist.init_distributed("mps", gpu=1)
    assert ctx.device == "mps"
    assert ctx.gpu is None


def test_shard_indices_are_disjoint_and_cover_all_items():
    shards = [dist.shard_indices(10, rank, 3) for rank in range(3)]
    flat = sorted(index for shard in shards for index in shard)
    assert flat == list(range(10))
    assert all(len(shard) in (3, 4) for shard in shards)


def test_global_batch_indices_are_deterministic_and_cover_pairs():
    first = dist.epoch_batch_indices(7, 4, 2, seed=3, epoch=0)
    second = dist.epoch_batch_indices(7, 4, 2, seed=3, epoch=0)
    assert first == second
    assert all(len(step) == 4 * 2 for step in first)
    assert len(first) == 1
    other = dist.epoch_batch_indices(7, 4, 2, seed=3, epoch=1)
    assert other != first


def test_single_process_epoch_batches_associate_each_pair_once_with_partial_last():
    batches = dist.epoch_batch_indices(7, 4, 1, seed=3, epoch=0)
    assert len(batches) == 2
    assert [len(batch) for batch in batches] == [4, 3]
    flat = [index for batch in batches for index in batch]
    assert sorted(flat) == list(range(7))


def test_rank_slice_extracts_batch_for_rank():
    global_batch = [0, 1, 2, 3, 4, 5, 6, 7]
    assert dist.rank_slice(global_batch, rank=0, world_size=2, batch_size=4) == [0, 1, 2, 3]
    assert dist.rank_slice(global_batch, rank=1, world_size=2, batch_size=4) == [4, 5, 6, 7]


def test_wrap_ddp_is_noop_for_single_process():
    import torch

    model = torch.nn.Linear(2, 2)
    ctx = dist.DistContext(rank=0, world_size=1, local_rank=0, device="cpu")
    assert dist.wrap_model(model, ctx) is model
    assert dist.unwrap_model(model) is model
