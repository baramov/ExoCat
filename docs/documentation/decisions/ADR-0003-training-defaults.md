# ADR-0003: Training Defaults, Losses, Stages and Resume

## Status

Accepted.

## Context

The training design fixes the optimizer, schedule, loss defaults, multi-resolution fractions, EMA
and resume semantics. Other implementation details must stay deterministic, resumable and testable
on CPU fixtures.

## Decision

- U-Net built from standard modules (`Conv2d`, `GroupNorm(8)`, ReLU, `MaxPool2d`, nearest
  `Upsample`, concat, 1×1 head) with explicit classes per size to avoid TorchScript-incompatible
  dynamic module lists or inheritance; wrapper padding uses replicate padding to `2^levels`.
- AdamW base lr 1e-3, 5% warm-up, cosine decay, grad clip 1.0; AMP autocast fp16 on MPS and
  fp16/bf16 on CUDA with `torch.amp.GradScaler`, loss computed in fp32; non-finite loss/gradient
  disables AMP and retries in fp32.
- Loss: L1 weight 1, L2 weight 0, matte channels linear + soft-Dice weight 1; symlog b=0.18 default;
  perceptual loss off by default with weight 0.1 and fixed differentiable symlog+sRGB view
  transform; VGG16 weights are read from `vgg/vgg16-397923af.pth` in the program folder (or an
  explicit path) and are not downloaded automatically.
- Epoch = one random crop per pair; per-epoch crop/augmentation plans derived from
  `seed + epoch * 1000003` and global batch order from `seed + epoch * 7919` so resume reproduces
  epoch sampling without RNG snapshots. Byte-level reproducibility promised on CPU only.
- Multi-resolution stages 30/30/40% by global step with area downscaling before normalisation.
- Metric crops: up to 8 distinct frames chosen once from seed; PSNR mean per-channel with peak 1;
  baseline input-for-matching-channels/0-otherwise; quality threshold warns only.
- EMA 0.999 starts after 10% steps by copying current model into EMA then decaying; exported model
  uses EMA only once started; both sets stored in checkpoint.
- Checkpoints: every interval and last epoch plus soft stop; only the latest checkpoint pair per run
  is kept; safetensors prefixes `model.`, `ema.`,
  `optimizer.<i>.<field>`; JSON carries model spec, optimizer groups, scaler, amp, ema state.
- Resume: newest run record + latest checkpoint of that run; only epochs and interval may change;
  new epochs must exceed current; schedule rebuilt for new total steps evaluated at current step.
- OOM: reduce batch by half and restart epoch; batch 1 OOM fails cleanly.
- DDP via torchrun: rank 0 prepares files/cache/artifacts; all ranks scan read-only after barrier,
  deterministic global batches split across ranks; gloo CPU test validates two-rank parity.

## Consequences

- Batch-dependent non-additive loss terms (soft-Dice) mean DDP with per-rank batches differs from a
  single process in low-order numerical terms; tests allow noise tolerance on weights/PSNR.
- Resume from a run with a different dataset file set re-validates channels but continues with the
  existing model/normalisation.
- Perceptual training cannot reproduce an OCIO preview view inside gradients; fixed transform is
  used and documented.
