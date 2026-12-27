# Open Questions

Unresolved technical items that are not fixed by the current contracts.

1. **Inference tiling in the host application.** Nuke 17 exposes `tileSize` and `tileOverlap` on
   `Inference`. ExoCat models do not depend on them; whether host-side tiling can relax the
   full-frame memory limits in [limitations.md](limitations.md) is undecided.
2. **Export environment wheel index.** The export project resolves torch 2.7.1 from the default
   index including platform wheels. An explicit CPU-only index could reduce download size on
   Linux/Windows; wheel availability and pinning policy are open.
3. **Optional CPU-only main environment on Linux.** Not implemented; the main environment installs
   default torch wheels for the platform.
4. **Perceptual weights path in TUI.** The setup form toggles perceptual loss but has no path field
   by design (no path fields on the setup screen); the desired UX for entering the VGG16 weights
   path (for example a palette prompt or prefill-only) is open.
5. **Torch 2.16 TorchScript public attributes.** In the main environment `torch.jit` lacks public
   `load`/`script`/`save` attributes; `predict` uses an internal serialization loader fallback.
   Whether this is an upstream packaging change and whether a supported public loader will be
   provided is open.
