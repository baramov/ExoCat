import pytest

from exocat.config import Settings
from exocat.data.dataset import InspectEntry
from exocat.ui.logo import render_start_lines
from exocat.ui.theme import cell_width
from exocat.ui.tui import widgets as w

pytestmark = pytest.mark.unit

START_SCREEN = [
    "",
    "  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\\_/\\",
    "  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )",
    "  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <",
    "  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\\",
    "  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|_|_|_)",
    "  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝",
    "",
    "  EXR pairs -> TorchScript .pt                v1.0.0",
    "",
    "  ▸ Inspect      check datasets and channels",
    "    Train        set up and start training",
    "    Resume       continue training runs",
    "    Predict      run the final model on test frames",
    "    Verify       check the exported model",
    "    Select GPU   enable/disable CUDA GPUs",
    "    Previews     browse previews and contact sheets",
    "    Quit         close ExoCat",
    "",
    "  ↑↓ select · enter open · q quit",
    "",
    "  idle · mps · torch 2.16 · 20 datasets in _work",
]
SETUP3 = [
    "╭─ exocat ─ SETUP · 3 datasets in _work ───────────────────────────────────────────────────╮",
    "│ DATASETS                                                                        1–3 of 3 │",
    "│    NAME           STATUS     PAIRS  TEST SIZE        EPOCHS    CKPT MODEL                │",
    "│    shot01         ready         48     2 4096x2160   500         50 auto                 │",
    "│ ▸* shot02         new exr       48     1 4096x2160   500         50 auto                 │",
    "│    shot03         empty          -     - -           defaults     - -                    │",
    "├──────────────────────────────────────────────────────────────────────────────────────────┤",
    "│ SETTINGS · shot02                                                                        │",
    "│   epochs            500        model size        auto       perceptual loss   off        │",
    "│   checkpoint every  50         batch size        auto       EMA               off        │",
    "│   crop size         256        loss domain       symlog     resolution stages on         │",
    "│   seed              1337       symlog b          0.18       cache             off        │",
    "│   augmentations     on         device            auto       gpu               auto       │",
    "│     horizontal flip · rotation 90° · exposure ±1 stop                                    │",
    "│                                                                                          │",
    "╰─ ↑↓ dataset · tab settings · ctrl+d copy · ctrl+r reset · enter run · esc · q quit ──────╯",
]
SETUP20 = [
    "╭─ exocat ─ SETUP · 20 datasets in _work ──────────────────────────────────────────────────╮",
    "│ DATASETS                                                                      5–10 of 20 │",
    "│    NAME           STATUS     PAIRS  TEST SIZE        EPOCHS    CKPT MODEL                │",
    "│    shot05         new exr       48     2 4096x2160   500         50 auto                 │",
    "│    shot06         new exr       31     1 4096x2160   500         50 auto                 │",
    "│ ▸* shot07         new exr       48     2 4096x2160   500         50 auto                 │",
    "│    shot08         new exr       48     1 2048x1080   500         50 auto                 │",
    "│    shot09         new exr       31     2 4096x2160   500         50 auto                 │",
    "│    shot10         new exr       48     1 4096x2160   500         50 auto                 │",
    "├──────────────────────────────────────────────────────────────────────────────────────────┤",
    "│ SETTINGS · shot07                                                                        │",
    "│   epochs            500        model size        auto       perceptual loss   off        │",
    "│   checkpoint every  50         batch size        auto       EMA               off        │",
    "│   crop size         256        loss domain       symlog     resolution stages on         │",
    "│   seed              1337       symlog b          0.18       cache             off        │",
    "│   augmentations     on         device            auto       gpu               auto       │",
    "│     horizontal flip · rotation 90° · exposure ±1 stop                                    │",
    "│                                                                                          │",
    "╰─ ↑↓ dataset · tab settings · ctrl+d copy · ctrl+r reset · enter run · esc · q quit ──────╯",
]
RESUME = [
    "╭─ exocat ─ RESUME · shot07 · run 20261226_183520 ─────────────────────────────────────────╮",
    "│   epochs            [800]   (was 500)                                                    │",
    "│   checkpoint every  50                                                                   │",
    "│   gpu               auto                                                                 │",
    "│                                                                                          │",
    "│   locked by the run record:                                                              │",
    "│   model size M · batch 8 · crop 256 · symlog L1 · stages on · cache off · seed 1337      │",
    "╰─ ↑↓ field · ←→/space change · digits/backspace edit · enter resume · esc cancel · q quit ╯",
]
INSPECT = [
    "╭─ exocat ─ INSPECT · _work ───────────────────────────────────────────────────────────────╮",
    "│ DATASETS                                                                       1–6 of 20 │",
    "│ DATASET        STATUS     PAIRS  TEST SIZE        DTYPE  IN              OUT             │",
    "│ shot01         ready         48     2 4096x2160   half   R G B           R G B A         │",
    "│ shot02         new exr       48     1 4096x2160   half   R G B depth.Z   R G B A         │",
    "│ shot03         empty          -     - -           -      -               -               │",
    "│ shot04         new exr       48     1 2048x1080   half   R G B           R G B A +8      │",
    "│ shot05         new exr       48     2 4096x2160   half   R G B           R G B A         │",
    "│ shot06         new exr       31     1 4096x2160   half   R G B           R G B A         │",
    "│                                                                                          │",
    "│ ! shot02: norm in depth.Z 0.01                                                           │",
    "│ ! shot03: empty, skipped                                                                 │",
    "│ ! shot04: 12 output channels, full list in the log                                       │",
    "│ ! shot07: no test frames, previews disabled                                              │",
    "│ ! +1 more, scroll with ↑↓                                                                │",
    "╰─ ↑↓ scroll · esc back · q quit · exr half · ACEScg ──────────────────────────────────────╯",
]
TRAINING_MULTI = [
    "╭─ exocat ─ TRAINING · cuda · 2 GPUs ──────────────────────────────────────────────────────╮",
    "│ GPU 0 · NVIDIA RTX 4090                             shot02 │ ACTIVE             2 active │",
    "│ epoch  ███████████████░░░░░░░░░░       31000/50000  62%    │ ● shot02       GPU 0    62% │",
    "│ step   14880/24000   ETA 08:12         mem 6.1/16 GB       │ ● shot03       GPU 1    24% │",
    "│ loss   0.0183   ▁▁▂▂▃▃▄▄▅▅▆▆▇▇██       0.0312 -> 0.0183    │ QUEUE                     3 │",
    "│ psnr   34.1 dB    baseline 22.7 dB     delta +11.4         │ ○ shot04                    │",
    "│ speed  3.2 it/s   stg 2/3 · 1/2 res    batch 8, crop 256   │ ○ shot05                    │",
    "│ ────────────────────────────────────────────────────────── │ ○ shot06                    │",
    "│ GPU 1 · NVIDIA H200                                 shot03 │                             │",
    "│ epoch  ██████░░░░░░░░░░░░░░░░░░░       4800/20000  24%     │                             │",
    "│ step   5760/24000    ETA 01:45:20      mem 5.8/16 GB       │                             │",
    "│ loss   0.0241   ▁▂▂▃▃▄▄▅▅▆▆▇▇███       0.0400 -> 0.0241    │                             │",
    "│ psnr   31.8 dB    baseline 22.4 dB     delta +9.4          │                             │",
    "│ speed  12.9 it/s  stg 3/3 · full res   batch 8, crop 1024  │                             │",
    "│                                                            │                             │",
    "│                                                            │                             │",
    "│                                                            │ ✓ 1 done · ○ 3 queued       │",
    "╰─ ↑↓ scroll · ctrl+c stop ───────────────────────────────────────────────────── 00:12:40 ─╯",
]
DONE = [
    "╭─ exocat ─ DONE · 17 done · 2 failed · 1 skipped ─────────────────────────────────────────╮",
    "│   DATASET        PSNR        BASELINE  DELTA   EPOCHS   TIME      NOTE                   │",
    "│ ✓ shot01         33.5 dB     22.3      +11.2   500 ep   00:40:11                         │",
    "│ ✓ shot02         32.9 dB     21.9      +11.0   500 ep   00:39:12                         │",
    "│ ! shot03         -           -         -       -        -         skipped: no EXR files  │",
    "│ ✓ shot04         31.7 dB     21.1      +10.6   500 ep   00:37:14                         │",
    "│ ✗ shot05         -           -         -       -        -         channel set differs b… │",
    "│ ✓ shot06         30.5 dB     22.3      +8.2    500 ep   00:35:16                         │",
    "│                                                                                1–6 of 20 │",
    "│                                                                                          │",
    "│ selected: shot01                                                                         │",
    "│ _work/shot01/output/model_epoch_00500_20261226_180120.pt                                 │",
    "│ more epochs:  ctrl+r resume shot01                                                       │",
    "╰─ ctrl+r resume selected · ↑↓ select · esc back · q quit ─────────────────────────────────╯",
]
ERROR = [
    "╭─ exocat ─ ✗ shot02 ──────────────────────────────────────────────────────────────────────╮",
    "│ input/plate_in_1001.exr already exists, the file in the folder root was not moved        │",
    "│                                                                                          │",
    "│ hint: rename or remove one of the two files, then run again                              │",
    "╰─ esc back · q quit ──────────────────────────────────────────────────────────────────────╯",
]
PREVIEWS = [
    "╭─ exocat ─ PREVIEWS · shot07 ─────────────────────────────────────────────────────────────╮",
    "│ _work/shot07/output/previews_20261226_183520/                                            │",
    "│ ▸ shot07_test_1050.png    input | output, view transform                                 │",
    "│   shot07_test_1050.exr    output channels, scene-linear                                  │",
    "│ _work/shot07/output/contact_sheets_20261226_183520/                                      │",
    "│   epoch_00100.png         input | gt | output                                            │",
    "│   epoch_00200.png                                                                        │",
    "╰─ ↑↓ select · enter open in system viewer · esc back · q quit ────────────────────────────╯",
]
GPU_SELECT = [
    "╭─ exocat ─ SELECT GPU · 2 of 3 enabled ───────────────────────────────────────────────────╮",
    "│ GPUS                                                                            1–3 of 3 │",
    "│   ✓ GPU 0    NVIDIA RTX 4090                                              24 GB enabled  │",
    "│ ▸ ✓ GPU 1    NVIDIA RTX 4090                                              24 GB enabled  │",
    "│   ○ GPU 2    NVIDIA A100                                                  80 GB disabled │",
    "│                                                                                          │",
    "│ at least one GPU stays enabled                                                           │",
    "│                                                                                          │",
    "╰─ ↑↓ select · space toggle · enter/esc save and back · q quit ────────────────────────────╯",
]


def make_setup3():
    rows = [
        w.SetupRow("shot01", "ready", 48, 2, 4096, 2160, Settings(), "mps"),
        w.SetupRow("shot02", "new exr", 48, 1, 4096, 2160, Settings(), "mps", edited=True),
        w.SetupRow("shot03", "empty", None, None, None, None, Settings(), "mps"),
    ]
    return w.SetupState(rows=rows, selected=1)


def make_setup20():
    rows = []
    for i in range(1, 21):
        name = f"shot{i:02d}"
        if i == 6:
            rows.append(w.SetupRow(name, "new exr", 31, 1, 4096, 2160, Settings(), "mps"))
        elif i == 7:
            rows.append(
                w.SetupRow(name, "new exr", 48, 2, 4096, 2160, Settings(), "mps", edited=True)
            )
        elif i == 8:
            rows.append(w.SetupRow(name, "new exr", 48, 1, 2048, 1080, Settings(), "mps"))
        elif i == 9:
            rows.append(w.SetupRow(name, "new exr", 31, 2, 4096, 2160, Settings(), "mps"))
        elif i in (5, 10):
            rows.append(
                w.SetupRow(name, "new exr", 48, 2 if i == 5 else 1, 4096, 2160, Settings(), "mps")
            )
        elif i < 5 or i > 10:
            rows.append(w.SetupRow(name, "ready", 48, 2, 4096, 2160, Settings(), "mps"))
    return w.SetupState(rows=rows, selected=6)


def make_inspect():
    entries = []
    for i in range(1, 21):
        name = f"shot{i:02d}"
        if i == 3:
            entries.append(InspectEntry(name=name, status="empty", notes=["empty, skipped"]))
        elif i == 1:
            entries.append(
                InspectEntry(
                    name=name,
                    status="ready",
                    pairs=48,
                    tests=2,
                    width=4096,
                    height=2160,
                    dtype="half",
                    channels_in=["R", "G", "B"],
                    channels_out=["R", "G", "B", "A"],
                )
            )
        elif i == 2:
            entries.append(
                InspectEntry(
                    name=name,
                    status="new exr",
                    pairs=48,
                    tests=1,
                    width=4096,
                    height=2160,
                    dtype="half",
                    channels_in=["R", "G", "B", "depth.Z"],
                    channels_out=["R", "G", "B", "A"],
                    notes=["norm in depth.Z 0.01"],
                )
            )
        elif i == 4:
            entries.append(
                InspectEntry(
                    name=name,
                    status="new exr",
                    pairs=48,
                    tests=1,
                    width=2048,
                    height=1080,
                    dtype="half",
                    channels_in=["R", "G", "B"],
                    channels_out=["R", "G", "B", "A"] + [f"c{k}" for k in range(8)],
                    notes=["12 output channels, full list in the log"],
                )
            )
        elif i in (5, 6):
            entries.append(
                InspectEntry(
                    name=name,
                    status="new exr",
                    pairs=48 if i == 5 else 31,
                    tests=2 if i == 5 else 1,
                    width=4096,
                    height=2160,
                    dtype="half",
                    channels_in=["R", "G", "B"],
                    channels_out=["R", "G", "B", "A"],
                )
            )
        elif i == 7:
            entries.append(
                InspectEntry(
                    name=name,
                    status="new exr",
                    pairs=48,
                    tests=0,
                    width=4096,
                    height=2160,
                    dtype="half",
                    channels_in=["R", "G", "B"],
                    channels_out=["R", "G", "B", "A"],
                    notes=["no test frames, previews disabled"],
                )
            )
        else:
            entries.append(
                InspectEntry(
                    name=name,
                    status="ready",
                    pairs=48,
                    tests=2,
                    width=4096,
                    height=2160,
                    dtype="half",
                    channels_in=["R", "G", "B"],
                    channels_out=["R", "G", "B", "A"],
                    notes=["norm in depth.Z 0.01"] if i == 8 else [],
                )
            )
    return w.InspectState(entries=entries)


def make_gpu_progress(index, assigned, **overrides):
    values = {
        "label": f"GPU {index}",
        "name": "NVIDIA RTX 4090",
        "gpu_index": index,
        "assigned": assigned,
        "status": "training" if assigned else "idle",
        "epoch": 310,
        "total_epochs": 500,
        "step": 14880,
        "total_steps": 24000,
        "loss": 0.0183,
        "sparkline": "▁▁▂▂▃▃▄▄▅▅▆▆▇▇██",
        "loss_first": 0.0312,
        "loss_last": 0.0183,
        "psnr": 34.1,
        "baseline_psnr": 22.7,
        "delta": 11.4,
        "speed": 3.2,
        "eta_seconds": 492,
        "stage": 3,
        "stage_count": 3,
        "stage_label": "full res",
        "memory_used_gb": 6.1,
        "memory_total_gb": 16,
        "batch": 8,
        "crop": 256,
        "amp": "fp16",
    }
    values.update(overrides)
    return w.GpuProgressState(**values)


def make_training_multi():
    gpu0 = make_gpu_progress(
        0,
        "shot02",
        epoch=31000,
        total_epochs=50000,
        step=14880,
        total_steps=24000,
        stage=2,
        stage_label="1/2 res",
        batch=8,
        crop=256,
    )
    gpu1 = make_gpu_progress(
        1,
        "shot03",
        name="NVIDIA H200",
        epoch=4800,
        total_epochs=20000,
        step=5760,
        total_steps=24000,
        loss=0.0241,
        sparkline="▁▂▂▃▃▄▄▅▅▆▆▇▇███",
        loss_first=0.0400,
        loss_last=0.0241,
        psnr=31.8,
        baseline_psnr=22.4,
        delta=9.4,
        speed=12.9,
        eta_seconds=6320,
        stage=3,
        stage_label="full res",
        memory_used_gb=5.8,
        batch=8,
        crop=1024,
    )
    return w.TrainingState(
        device="cuda",
        gpus=[gpu0, gpu1],
        datasets=[
            w.TrainingDatasetRow("shot01", "done", "500 ep", 0, "GPU 0"),
            w.TrainingDatasetRow("shot02", "training", "62%", 0, "GPU 0"),
            w.TrainingDatasetRow("shot03", "training", "24%", 1, "GPU 1"),
            w.TrainingDatasetRow("shot04", "queued", ""),
            w.TrainingDatasetRow("shot05", "queued", ""),
            w.TrainingDatasetRow("shot06", "queued", ""),
        ],
        torch_version="2.16",
        elapsed_seconds=760,
    )


def make_training4():
    gpus = [make_gpu_progress(i, f"shot0{i + 1}") for i in range(3)]
    gpus.append(make_gpu_progress(3, ""))
    rows = [
        w.TrainingDatasetRow(f"shot0{i + 1}", "training", "62%", i, f"GPU {i}") for i in range(3)
    ]
    rows.extend(w.TrainingDatasetRow(f"shot{i:02d}", "queued", "") for i in range(4, 8))
    return w.TrainingState(
        device="cuda",
        gpus=gpus,
        datasets=rows,
        torch_version="2.16",
        elapsed_seconds=760,
    )


def make_training_scroll():
    gpus = [make_gpu_progress(i, f"shot0{i + 1}") for i in range(6)]
    rows = [
        w.TrainingDatasetRow(f"shot0{i + 1}", "training", "62%", i, f"GPU {i}") for i in range(6)
    ]
    return w.TrainingState(
        device="cuda",
        gpus=gpus,
        datasets=rows,
        torch_version="2.16",
        elapsed_seconds=760,
    )


def make_done():
    rows = []
    specs = {
        1: ("done", 33.5, 22.3, 11.2, 500, 40 * 60 + 11),
        2: ("done", 32.9, 21.9, 11.0, 500, 39 * 60 + 12),
        3: ("skipped", None, None, None, None, None),
        4: ("done", 31.7, 21.1, 10.6, 500, 37 * 60 + 14),
        5: ("failed", None, None, None, None, None),
        6: ("done", 30.5, 22.3, 8.2, 500, 35 * 60 + 16),
    }
    for i in range(1, 21):
        name = f"shot{i:02d}"
        if i in specs:
            status, psnr, baseline, delta, epochs, elapsed = specs[i]
            note = (
                "skipped: no EXR files"
                if status == "skipped"
                else "channel set differs between files"
                if status == "failed"
                else ""
            )
            rows.append(
                w.DoneRow(
                    dataset=name,
                    status=status,
                    psnr=psnr,
                    baseline=baseline,
                    delta=delta,
                    epochs=epochs,
                    elapsed_seconds=elapsed,
                    note=note,
                    model_path=f"_work/{name}/output/model_epoch_00500_20261226_180120.pt"
                    if status == "done"
                    else "",
                    can_resume=status == "done",
                )
            )
        elif i == 8:
            rows.append(
                w.DoneRow(dataset=name, status="failed", note="channel set differs between files")
            )
        else:
            rows.append(
                w.DoneRow(
                    dataset=name,
                    status="done",
                    psnr=31.0,
                    baseline=22.0,
                    delta=9.0,
                    epochs=500,
                    elapsed_seconds=2000,
                    model_path=f"_work/{name}/output/model_epoch_00500_20261226_180120.pt",
                )
            )
    return w.DoneState(rows=rows, selected=0)


def make_previews():
    return w.PreviewsState(
        dataset="shot07",
        preview_folder="_work/shot07/output/previews_20261226_183520/",
        previews=[
            w.PreviewFile("shot07_test_1050.png", "input | output, view transform"),
            w.PreviewFile("shot07_test_1050.exr", "output channels, scene-linear"),
        ],
        sheets_folder="_work/shot07/output/contact_sheets_20261226_183520/",
        sheets=[
            w.PreviewFile("epoch_00100.png", "input | gt | output"),
            w.PreviewFile("epoch_00200.png", ""),
        ],
    )


def assert_lines(got, expected):
    assert len(got) == len(expected), (len(got), len(expected))
    for index, (a, b) in enumerate(zip(got, expected, strict=True)):
        assert a == b, f"line {index}: {a!r} != {b!r}"


def test_start_menu_descriptions_use_muted_colour():
    lines = render_start_lines(
        version="1.0.0",
        mode="idle",
        device="mps",
        torch_version="2.16",
        dataset_count=20,
        width=92,
    )
    styled = w.style_lines(lines)
    muted = w.PALETTE["muted"].lower()
    accent = w.PALETTE["accent"].lower()
    selected = next(line for line in styled if "check datasets and channels" in line.plain)
    spans = [
        (selected.plain[span.start : span.end], str(span.style).lower()) for span in selected.spans
    ]
    assert any("Inspect" in text and accent in style for text, style in spans)
    assert any("check datasets and channels" in text and muted in style for text, style in spans)
    train = next(line for line in styled if "set up and start training" in line.plain)
    spans = [(train.plain[span.start : span.end], str(span.style).lower()) for span in train.spans]
    assert any("set up and start training" in text and muted in style for text, style in spans)
    assert not any("set up and start training" in text and accent in style for text, style in spans)


def test_start_screen_matches_mockup():
    assert_lines(
        render_start_lines(
            version="1.0.0",
            mode="idle",
            device="mps",
            torch_version="2.16",
            dataset_count=20,
            width=92,
        ),
        START_SCREEN,
    )
    narrow = render_start_lines(
        version="1.0.0", mode="idle", device="mps", torch_version="2.16", dataset_count=20, width=40
    )
    assert not any("█" in line for line in narrow)
    assert narrow[0] == ""
    assert narrow[1].startswith("  EXOCAT")
    ascii_lines = render_start_lines(
        version="1.0.0",
        mode="idle",
        device="mps",
        torch_version="2.16",
        dataset_count=3,
        ascii_mode=True,
        width=92,
    )
    assert not any("█" in line for line in ascii_lines)
    assert ascii_lines[-1] == "  idle - mps - torch 2.16 - 3 datasets in _work"
    implicit = render_start_lines(
        version="1.0.0",
        mode="idle",
        device="mps",
        torch_version="2.16",
        dataset_count=1,
        term_dumb=True,
        width=92,
    )
    assert any("1 dataset in _work" in line for line in implicit)


def test_setup_mockups():
    assert_lines(w.render_setup(make_setup3(), width=92), SETUP3)
    assert_lines(w.render_setup(make_setup20(), width=92), SETUP20)


def test_setup_disabled_fields_and_augmentation_hint_are_muted():
    state = make_setup3()
    state.form_focus = True
    state.field_index = 2
    row = state.rows[state.selected]
    row.perceptual_available = False
    row.gpu_selectable = False
    lines = w.render_setup(state, width=92)
    text = "\n".join(lines)
    assert "perceptual loss   off" in text
    assert "perceptual loss   [off]" not in text
    assert "gpu               auto" in text
    assert "gpu               [auto]" not in text
    muted = w.PALETTE["muted"].lower()
    styled = w.style_lines(lines, w.setup_muted_spans(state, width=92))
    perceptual_line = next(line for line in styled if "perceptual loss" in line.plain)
    spans = [
        (perceptual_line.plain[s.start : s.end], str(s.style).lower())
        for s in perceptual_line.spans
    ]
    assert any(text == "off" and muted in style for text, style in spans)
    gpu_line = next(line for line in styled if "gpu" in line.plain and "auto" in line.plain)
    spans = [(gpu_line.plain[s.start : s.end], str(s.style).lower()) for s in gpu_line.spans]
    assert any(text == "auto" and muted in style for text, style in spans)
    hint_line = next(line for line in styled if "horizontal flip" in line.plain)
    assert any(muted in str(span.style).lower() for span in hint_line.spans)
    row.settings = Settings(augmentations=False)
    lines = w.render_setup(state, width=92)
    assert not any("horizontal flip" in line for line in lines)


def test_resume_mockup():
    old = Settings(
        epochs=500, checkpoint_interval=50, model_size="M", batch_size=8, crop_size=256, seed=1337
    )
    assert_lines(
        w.render_resume(w.ResumeState("shot07", "20261226_183520", old, 800, 50), width=92), RESUME
    )
    changed = w.ResumeState("shot07", "20261226_183520", old, 800, 50, new_gpu=1)
    lines = w.render_resume(changed, width=92)
    assert any("gpu               1   (was auto)" in line for line in lines)
    for field, expected in ((0, "[800]"), (1, "[50]"), (2, "[auto]")):
        focused = w.ResumeState("shot07", "20261226_183520", old, 800, 50, field_index=field)
        assert any(expected in line for line in w.render_resume(focused, width=92))
    assert_lines(w.render_resume(make_resume_batch(), width=92), RESUME_BATCH)
    batch_second = make_resume_batch()
    batch_second.field_index = 1
    assert any(
        "[50]   (from run record)" in line for line in w.render_resume(batch_second, width=92)
    )
    override = make_resume_batch()
    override.epochs_override = 900
    override.gpu_override = 1
    lines = w.render_resume(override, width=92)
    assert any("epochs            [900]" in line for line in lines)
    assert any("gpu               1" in line for line in lines)


def test_dataset_picker_mockup():
    assert_lines(w.render_dataset_picker(make_dataset_picker(), width=92), DATASET_PICKER)
    preview = w.DatasetPickerState(
        mode="previews",
        multi=False,
        entries=[
            w.DatasetChoice("shot01", True, False, "", "previews_20260101"),
            w.DatasetChoice("shot02", False, False, "no previews", ""),
        ],
    )
    assert_lines(w.render_dataset_picker(preview, width=92), PREVIEW_PICKER)
    empty = w.render_dataset_picker(w.DatasetPickerState(mode="predict"), width=92)
    assert any("no datasets in _work" in line for line in empty)


DATASET_PICKER = [
    "╭─ exocat ─ RESUME · select datasets ──────────────────────────────────────────────────────╮",
    "│ DATASETS                                                                        1–3 of 3 │",
    "│ ▸ ✓ shot01             run 20260101_000000, checkpoint epoch 500                         │",
    "│   ○ shot02             no checkpoint                                                     │",
    "│   ○ shot03             run 20260101_010000, checkpoint epoch 3                           │",
    "│                                                                                          │",
    "│ selected 1 of 3                                                                          │",
    "╰─ ↑↓ move · space toggle · ctrl+a all · enter resume · esc back · q quit ─────────────────╯",
]
PREVIEW_PICKER = [
    "╭─ exocat ─ PREVIEWS · select datasets ────────────────────────────────────────────────────╮",
    "│ DATASETS                                                                        1–2 of 2 │",
    "│ ▸ ✓ shot01             previews_20260101                                                 │",
    "│   ○ shot02             no previews                                                       │",
    "│                                                                                          │",
    "│ 1 of 2 available                                                                         │",
    "╰─ ↑↓ move · enter open · esc back · q quit ───────────────────────────────────────────────╯",
]
RESUME_BATCH = [
    "╭─ exocat ─ RESUME · 2 datasets ───────────────────────────────────────────────────────────╮",
    "│   epochs            [501]   (from run record)                                            │",
    "│   checkpoint every  50   (from run record)                                               │",
    "│   gpu               auto   (from run record)                                             │",
    "│   datasets          shot01, shot02                                                       │",
    "│                                                                                          │",
    "│   locked settings stay per run record:                                                   │",
    "│   model size M · batch 8 · crop 256 · symlog L1 · stages on · cache off · seed 1337      │",
    "╰─ ↑↓ field · ←→/space change · digits/backspace edit · enter resume · esc cancel · q quit ╯",
]


def make_dataset_picker():
    return w.DatasetPickerState(
        mode="resume",
        entries=[
            w.DatasetChoice("shot01", True, True, "", "run 20260101_000000, checkpoint epoch 500"),
            w.DatasetChoice("shot02", False, False, "no checkpoint", ""),
            w.DatasetChoice("shot03", True, False, "", "run 20260101_010000, checkpoint epoch 3"),
        ],
    )


def make_resume_batch():
    old = Settings(
        epochs=500, checkpoint_interval=50, model_size="M", batch_size=8, crop_size=256, seed=1337
    )
    return w.ResumeState(
        "2 datasets",
        "",
        old,
        501,
        50,
        targets=[
            w.ResumeTarget("shot01", "20260101_000000", old, 500, 501, "cpu"),
            w.ResumeTarget("shot02", "20260101_010000", old, 500, 501, "cpu"),
        ],
    )


def make_gpu_select():
    return w.GpuSelectState(
        entries=[
            w.GpuEntry(0, "NVIDIA RTX 4090", 24.0, True),
            w.GpuEntry(1, "NVIDIA RTX 4090", 24.0, True),
            w.GpuEntry(2, "NVIDIA A100", 80.0, False),
        ],
        selected=1,
    )


def test_gpu_select_mockup():
    assert_lines(w.render_gpu_select(make_gpu_select(), width=92), GPU_SELECT)
    empty = w.render_gpu_select(w.GpuSelectState(entries=[]), width=92)
    assert empty[0].startswith("╭─ exocat ─ SELECT GPU · 0 of 0 enabled ")
    assert any("no CUDA GPUs detected — selection unavailable" in line for line in empty)
    assert "esc back · q quit" in empty[-1]


def test_inspect_mockup():
    assert_lines(w.render_inspect(make_inspect(), width=92), INSPECT)


def test_training_mockups():
    assert_lines(w.render_training(make_training_multi(), width=92, height=18), TRAINING_MULTI)


def test_done_mockup():
    assert_lines(w.render_done(make_done(), width=92), DONE)


def test_done_aggregates_stopped_failed_skipped_and_not_started_rows():
    state = w.DoneState(
        rows=[
            w.DoneRow(
                "shot01",
                "done",
                psnr=33.5,
                baseline=22.3,
                delta=11.2,
                epochs=500,
                elapsed_seconds=2400,
                model_path="_work/shot01/output/model.pt",
            ),
            w.DoneRow("shot02", "skipped", note="stopped"),
            w.DoneRow("shot03", "skipped", note="skipped: not started (stopped)"),
            w.DoneRow("shot04", "failed", note="boom"),
        ],
        selected=1,
    )
    lines = w.render_done(state, width=92)
    text = "\n".join(lines)
    assert "1 done" in lines[0] and "1 failed" in lines[0] and "2 skipped" in lines[0]
    assert "stopped" in text
    assert "skipped: not started" in text
    assert "boom" in text


def test_error_mockup():
    state = w.ErrorState(
        "shot02",
        "input/plate_in_1001.exr already exists, the file in the folder root was not moved",
        "rename or remove one of the two files, then run again",
    )
    assert_lines(w.render_error(state, width=92), ERROR)
    footer = w.render_error(w.ErrorState("", "no checkpoint"), width=92)[-1]
    assert "esc back" in footer and "q quit" in footer


def test_previews_mockup():
    assert_lines(w.render_previews(make_previews(), width=92), PREVIEWS)
    state = make_previews()
    state.selected = 2
    lines = w.render_previews(state, width=92)
    assert any("▸ epoch_00100.png" in line for line in lines)
    assert not any("▸ shot07_test_1050.png" in line for line in lines)
    state.ascii_mode = True
    assert any("> epoch_00100.png" in line for line in w.render_previews(state, width=92))


def test_previews_scroll_window_fits_height_and_follows_selection():
    state = make_previews()
    for index in range(40):
        state.sheets.append(w.PreviewFile(f"epoch_{index:05d}.png", "input | gt | output"))
    state.selected = len(state.previews) + len(state.sheets) - 1
    lines = w.render_previews(state, width=92, height=12)
    assert len(lines) == 12
    assert all(cell_width(line) == 92 for line in lines)
    assert any("▸ epoch_00039.png" in line for line in lines)
    assert "of 46" in lines[0]
    state.selected = 0
    lines = w.render_previews(state, width=92, height=12)
    assert len(lines) == 12
    assert any("▸ shot07_test_1050.png" in line for line in lines)
    assert not any("epoch_00039.png" in line for line in lines)


def test_all_screens_fit_widths_80_92_120():
    old = Settings(epochs=500, checkpoint_interval=50, model_size="M", batch_size=8)
    states = [
        (make_setup3(), w.render_setup),
        (make_setup20(), w.render_setup),
        (w.ResumeState("shot07", "20261226_183520", old, 800, 50), w.render_resume),
        (make_resume_batch(), w.render_resume),
        (make_dataset_picker(), w.render_dataset_picker),
        (
            w.DatasetPickerState(
                mode="previews",
                multi=False,
                entries=[w.DatasetChoice("shot01", True, False, "", "previews_20260101")],
            ),
            w.render_dataset_picker,
        ),
        (make_inspect(), w.render_inspect),
        (make_training_multi(), lambda s, width: w.render_training(s, width=width, height=20)),
        (make_training4(), lambda s, width: w.render_training(s, width=width, height=24)),
        (make_done(), w.render_done),
        (make_previews(), w.render_previews),
        (make_gpu_select(), w.render_gpu_select),
        (w.ErrorState("shot02", "message", "hint"), w.render_error),
    ]
    for state, render in states:
        for width in (80, 92, 120):
            lines = render(state, width=width)
            assert all(cell_width(line) == width for line in lines), (
                type(state).__name__,
                width,
                [cell_width(line) for line in lines if cell_width(line) != width][:3],
            )


def test_compact_mode_drops_columns_in_order():
    setup80 = w.render_setup(make_setup20(), width=80)
    assert "SIZE" not in setup80[2]
    assert "TEST" in setup80[2]
    assert "MODEL" in setup80[2]
    inspect80 = w.render_inspect(make_inspect(), width=80)
    assert "SIZE" not in inspect80[2]
    assert "TEST" in inspect80[2]
    assert "DTYPE" in inspect80[2]
    setup120 = w.render_setup(make_setup20(), width=120)
    assert "SIZE" in setup120[2] and "MODEL" in setup120[2]


def test_ascii_mode_replaces_status_glyphs():
    for state, render in (
        (make_setup20(), w.render_setup),
        (make_done(), w.render_done),
        (make_training_multi(), lambda s, width: w.render_training(s, width=width, height=18)),
        (make_gpu_select(), w.render_gpu_select),
    ):
        state.ascii_mode = True
        lines = render(state, width=92)
        text = "\n".join(lines)
        for glyph in ("▸", "✓", "✗", "●", "○"):
            assert glyph not in text
        assert "*" in text or "v" in text or "x" in text or "o" in text


def test_scrolling_windows_keep_selected_row_visible():
    state = make_setup20()
    state.selected = 19
    lines = w.render_setup(state, width=92)
    assert "shot20" in "\n".join(lines)
    assert "15–20 of 20" in lines[1]
    inspect = make_inspect()
    inspect.scroll = 14
    lines = w.render_inspect(inspect, width=92)
    assert "shot15" in "\n".join(lines)
    assert "15–20 of 20" in lines[1]


def test_styled_lines_keep_plain_text_and_apply_palette():
    lines = w.render_done(make_done(), width=92)
    styled = w.style_lines(lines)
    assert [text.plain for text in styled] == lines
    assert any(text.spans for text in styled)
    setup_styled = w.style_lines(w.render_setup(make_setup3(), width=92))
    assert any(text.spans for text in setup_styled)


def test_active_menu_item_highlights_marker_and_label():
    lines = render_start_lines(
        version="1.0.0",
        mode="idle",
        device="mps",
        torch_version="2.16",
        dataset_count=20,
        width=92,
        menu_selected=2,
    )
    menu_line = next(line for line in lines if "Resume" in line)
    styled = w.style_lines([menu_line])[0]
    accent = w.PALETTE["accent"].lower()
    assert any(
        accent in str(span.style).lower() and "Resume" in styled.plain[span.start : span.end]
        for span in styled.spans
    )
    train_line = next(line for line in lines if "Train" in line)
    plain = w.style_lines([train_line])[0]
    assert not any(
        "Train" in plain.plain[span.start : span.end] and accent in str(span.style).lower()
        for span in plain.spans
    )


def test_style_lines_does_not_colour_ordinary_ascii_letters():
    plain = w.style_lines(["  v1.0.0 every export one x o * !"])[0]
    assert len(plain.spans) == 1
    assert w.PALETTE["success"].lower() not in str(plain.spans[0].style).lower()
    assert w.PALETTE["error"].lower() not in str(plain.spans[0].style).lower()
    assert w.PALETTE["muted"].lower() not in str(plain.spans[0].style).lower()
    done = w.style_lines(["│ ✓ shot01 │"])[0]
    assert any(w.PALETTE["success"].lower() in str(span.style).lower() for span in done.spans)
    warning = w.style_lines(["│ ! shot03 note"])[0]
    assert any(w.PALETTE["warning"].lower() in str(span.style).lower() for span in warning.spans)
    ascii_line = w.style_lines(["│ v shot01 x o *"])[0]
    for span in ascii_line.spans:
        style = str(span.style).lower()
        assert w.PALETTE["success"].lower() not in style
        assert w.PALETTE["error"].lower() not in style
        assert w.PALETTE["muted"].lower() not in style


def test_setup_form_marks_selected_field_only_when_focused():
    state = make_setup3()
    focused = w.SetupState(
        rows=state.rows,
        selected=1,
        form_focus=True,
        field_index=0,
    )
    lines = w.render_setup(focused, width=92)
    form_text = "\n".join(lines)
    assert "[500]" in form_text
    assert "| 500 " not in form_text.replace("[500]", "")
    assert "model size        auto" in form_text
    state.form_focus = False
    assert "[500]" not in "\n".join(w.render_setup(state, width=92))
    focused.field_index = 1
    lines = w.render_setup(focused, width=92)
    assert "model size        [auto]" in "\n".join(lines)
    assert "batch size        auto" in "\n".join(lines)
    state.rows[1].settings = Settings(gpu=1)
    focused.field_index = 14
    lines = w.render_setup(focused, width=92)
    assert "gpu               [1]" in "\n".join(lines)


def test_long_dataset_name_keeps_gap_before_next_column():
    long_name = "shot_with_a_very_long_name_01"
    state = w.SetupState(
        rows=[w.SetupRow(long_name, "ready", 10, 1, 1920, 1080, Settings(), "mps", True)],
        selected=0,
    )
    lines = w.render_setup(state, width=92)
    row = next(line for line in lines if "ready" in line and "…" in line)
    cell = row.split("│")[1]
    assert "…name_01 ready" in cell
    inspect_state = w.InspectState(
        entries=[
            InspectEntry(
                long_name, "ready", 10, 1, 1920, 1080, "float", ["R", "G", "B"], ["R", "G", "B"], {}
            )
        ]
    )
    inspect_line = next(
        line
        for line in w.render_inspect(inspect_state, width=92)
        if "ready" in line and "…" in line
    )
    assert "…name_01 ready" in inspect_line


def test_training_multi_gpu_has_no_log_and_shows_active_and_queue():
    lines = w.render_training(make_training_multi(), width=92, height=18)
    text = "\n".join(lines)
    assert "scan      " not in text
    assert "12:04:11" not in text
    assert "ckpt      " not in text
    assert all(f"GPU {index}" in text for index in range(2))
    assert "ACTIVE" in text and "QUEUE" in text
    right = [line.split(" │ ")[1].strip() for line in lines if " │ " in line]
    assert any("2 active" in line for line in right)
    assert any("shot04" in line for line in right)


def test_training_four_gpus_uses_scroll_when_height_is_tight():
    lines = w.render_training(make_training4(), width=92, height=24)
    assert len(lines) == 24
    text = "\n".join(lines)
    assert "4 GPUs" in lines[0]
    assert "GPUs 1–3 of 4" in lines[0]
    assert "GPU 0" in text and "GPU 1" in text and "GPU 2" in text
    assert "GPU 3" not in text
    assert sum(1 for line in lines if line.startswith("│ ──")) == 2
    state = make_training4()
    state.scroll_offset = 1
    scrolled = w.render_training(state, width=92, height=24)
    scrolled_text = "\n".join(scrolled)
    assert "GPU 3" in scrolled_text and "idle" in scrolled_text
    assert "GPUs 2–4 of 4" in scrolled[0]
    all_lines = w.render_training(make_training4(), width=92, height=30)
    all_text = "\n".join(all_lines)
    assert all(f"GPU {index}" in all_text for index in range(4))
    assert "of 4" not in all_lines[0].split("GPUs")[-1]
    assert sum(1 for line in all_lines if line.startswith("│ ──")) == 3


def test_training_without_resolution_stages_shows_full_resolution_only():
    gpu = make_gpu_progress(0, "shot01", stage_count=0, stage_label="full resolution")
    state = w.TrainingState(
        device="cuda",
        gpus=[gpu],
        datasets=[w.TrainingDatasetRow("shot01", "training", "62%", 0, "GPU 0")],
        torch_version="2.16",
        elapsed_seconds=760,
    )
    lines = w.render_training(state, width=92, height=18)
    speed = next(line for line in lines if "speed" in line)
    assert "full resolution" in speed
    assert "stg" not in speed
    assert "batch 8, crop 256" in speed


def test_training_waiting_state_uses_placeholders_and_keeps_columns():
    gpu = w.GpuProgressState(label="mps", name="", gpu_index=None, amp="fp32")
    gpu.start_dataset("shot01")
    assert gpu.has_progress is False
    state = w.TrainingState(
        device="mps",
        gpus=[gpu],
        datasets=[w.TrainingDatasetRow("shot01", "training", "…", None, "mps")],
    )
    lines = w.render_training(state, width=92, height=18)
    text = "\n".join(lines)
    assert "0.0000" not in text and "0/1" not in text and "stg 3/3" not in text
    left = [line.split(" │ ")[0][2:] for line in lines if " │ " in line]
    epoch_line = next(line for line in left if line.startswith("epoch"))
    step_line = next(line for line in left if line.startswith("step"))
    loss_line = next(line for line in left if line.startswith("loss"))
    psnr_line = next(line for line in left if line.startswith("psnr"))
    speed_line = next(line for line in left if line.startswith("speed"))
    assert epoch_line.index("-  -") == 39
    assert step_line.index("ETA") == 21
    assert step_line.index("mem") == 39
    assert loss_line.index("-") == 7
    assert psnr_line.index("-") == 7
    assert psnr_line.index("baseline") == 18
    assert psnr_line.index("-", 20) == 27
    assert psnr_line.index("delta") == 39
    assert psnr_line.index("-", 40) == 45
    assert speed_line.index("-", 18) == 18
    assert "stg" not in speed_line
    assert speed_line.index("batch") == 39


def test_training_block_labels_align_after_speed_label_fix():
    lines = w.render_training(make_training_multi(), width=92, height=18)
    left = [line.split(" │ ")[0][2:] for line in lines if " │ " in line]
    loss_line = next(line for line in left if line.startswith("loss"))
    psnr_line = next(line for line in left if line.startswith("psnr"))
    speed_line = next(line for line in left if line.startswith("speed"))
    step_line = next(line for line in left if line.startswith("step"))
    assert psnr_line.index("baseline") == 18
    assert psnr_line.index("delta") == 39
    assert psnr_line.index("+11.4") == 45
    assert loss_line.index("0.0183") == 7
    assert speed_line.index("3.2") == 7
    assert step_line.index("14880") == 7
    assert sum(1 for line in lines if line.startswith("│ ──")) == 1


def test_training_scrolls_gpu_blocks_when_more_than_height_allows():
    state = make_training_scroll()
    lines = w.render_training(state, width=92, height=18)
    left = "\n".join(line.split(" │ ")[0] for line in lines)
    assert "GPU 0" in left and "GPU 1" in left
    assert "GPU 2" not in left
    assert "GPUs 1–2 of 6" in lines[0]
    assert "↑↓ scroll" in lines[-1]
    state.scroll_offset = 4
    scrolled = w.render_training(state, width=92, height=18)
    scrolled_left = "\n".join(line.split(" │ ")[0] for line in scrolled)
    assert "GPU 4" in scrolled_left and "GPU 5" in scrolled_left
    assert "GPU 0" not in scrolled_left
    assert "GPUs 5–6 of 6" in scrolled[0]


def test_training_long_dataset_name_uses_middle_ellipsis_in_right_panel():
    state = make_training_multi()
    state.datasets[1] = w.TrainingDatasetRow(
        "cln_0400_comp_v002",
        "training",
        "50%",
        0,
        "GPU 0",
    )
    lines = w.render_training(state, width=92, height=18)
    right = [
        line.split(" │ ")[1]
        for line in lines
        if " │ " in line and "GPU 0" in line and "cln" in line
    ]
    assert right
    assert "…" in right[0] and " GPU 0" in right[0]
    assert "…" in right[0] and "GPU 0" in right[0]


def test_training_ascii_uses_ascii_progress_bar():
    state = make_training_multi()
    state.ascii_mode = True
    for gpu in state.gpus:
        gpu.sparkline = ""
        gpu.sparkline_values = [0.03, 0.02, 0.01]
    lines = w.render_training(state, width=92, height=18)
    text = "\n".join(lines)
    assert "█" not in text and "░" not in text
    assert "#" in text and "." in text
