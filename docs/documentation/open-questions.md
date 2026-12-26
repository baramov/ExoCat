# Open Questions and Unverified Items

Items that could not be settled from code/tests or that differ from earlier planning notes.

1. **Host knob names in documentation vs runtime.** Planning notes listed `torchScriptFileKnob`,
   `catFileKnob`, `channelsInKnob`, `channelsOuKnob`, `modelIdKnob`, `createCatFileKnob` and
   `Inference.inferencePrecision`. Actual Nuke 17.0v4 Python knobs inspected locally are
   `torchScriptFile`, `catFile`, `channelsIn`, `channelsOut`, `modelId`, `createCatFile` (button is
   triggered with `nuke.execute(node, FrameRanges([1]))`) and `Inference.halfPrecision`; the
   `Inference.channelsIn`/`channelsOut` knobs are read-only text knobs. Confirm whether the
   documented names apply to another Nuke build/version.
2. **Inference tiling knob.** Nuke 17.0v4 exposes `tileSize` (`None` default) and `tileOverlap` on
   `Inference`, contrary to the planning statement that it has no tile knob. It was not used or
   validated; confirm whether tiling is functional and could relax full-frame memory limits later.
3. **Nuke GPU/fp16 validation.** On the development Mac Nuke 17.0v4 reported `gpuName = Not
   available`, so the GPU/fp16 inference path could not be exercised locally. Verify on a machine
   with a supported GPU that `halfPrecision=true` output matches `predict` within fp16 tolerance
   (~1e-3..1e-2) and note any channel/alpha artefacts.
4. **Linux and Windows launchers on real machines.** POSIX launcher logic is covered by tests with
   fake uv/uname binaries, but full first-run provisioning (uv download, Python, torch wheels) and
   the Windows batch script have not been run on real Linux/Windows hosts.
5. **Export environment CPU wheels index.** The export project currently resolves torch 2.7.1 from
   the default index including platform wheels. An explicit CPU-only index could shrink download
   size on Linux/Windows; confirm wheel availability and whether to pin an index URL.
6. **Optional CPU-only main environment on Linux.** Not implemented; main environment installs
   default torch wheels for the platform.
7. **Perceptual weights path in TUI.** The setup form toggles perceptual loss but has no path field
   by design (no path fields on setup screen); confirm desired UX for entering the VGG16 weights
   path in the TUI (e.g., palette prompt or prefill-only).
8. **Name availability.** The ExoCat name was not checked against package registries or trademarks
   because web search was unavailable during planning.
9. **Torch 2.16 TorchScript public attributes.** In the resolved main environment, `torch.jit` lacks
   public `load`/`script`/`save` attributes; code uses an internal fallback for `predict`. Confirm
   whether this is an upstream packaging change and whether a supported public loader is planned.
10. **Gatekeeper/SmartScreen wording.** README workarounds follow the planned wording; confirm on a
    real browser-downloaded zip on macOS 15.7.3 and Windows.
11. **Full release verification on real production data.** All gates were exercised on generated
    fixtures and a small trained model; a full 4K real-shot verify and quality evaluation are
    recommended before field use.
