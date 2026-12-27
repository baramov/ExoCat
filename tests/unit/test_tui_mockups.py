import pytest

from exocat.config import Settings
from exocat.data.dataset import InspectEntry
from exocat.events import (
    ChannelsReported,
    CheckpointSaved,
    DatasetScanned,
    InputMoved,
    ModelSelected,
    TrainingConfig,
)
from exocat.ui.logo import render_start_lines
from exocat.ui.theme import cell_width
from exocat.ui.tui import widgets as w

pytestmark = pytest.mark.unit

START_SCREEN = [
    "  ███████╗██╗  ██╗ ██████╗  ██████╗ █████╗ ████████╗     /\\_/\\",
    "  ██╔════╝╚██╗██╔╝██╔═══██╗██╔════╝██╔══██╗╚══██╔══╝    ( o.o )",
    "  █████╗   ╚███╔╝ ██║   ██║██║     ███████║   ██║        > ^ <",
    "  ██╔══╝   ██╔██╗ ██║   ██║██║     ██╔══██║   ██║       /|   |\\",
    "  ███████╗██╔╝ ██╗╚██████╔╝╚██████╗██║  ██║   ██║      (_|   |_)",
    "  ╚══════╝╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝   ╚═╝",
    "",
    "  EXR pairs -> TorchScript .pt                v1.0.0",
    "",
    "  /inspect              scan datasets in _work",
    "  /train                train every dataset, one after another",
    "  /resume <dataset>     continue the newest run, more epochs allowed",
    "  /predict <dataset>    run the final model on frames",
    "  /verify <dataset>     export gates",
    "  /help    /quit",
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
    "│   augmentations     on         device            mps        gpu               auto       │",
    "│     flip 0.5 · rot90 0.5 · exposure ±1 stop 0.5                                          │",
    "│                                                                                          │",
    "│ >                                                                                        │",
    "╰─ ↑↓ dataset · tab settings · ctrl+a copy · ctrl+r reset · enter start · esc ─────────────╯",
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
    "│   augmentations     on         device            mps        gpu               auto       │",
    "│     flip 0.5 · rot90 0.5 · exposure ±1 stop 0.5                                          │",
    "│                                                                                          │",
    "│ >                                                                                        │",
    "╰─ ↑↓ dataset · tab settings · ctrl+a copy · ctrl+r reset · enter start · esc ─────────────╯",
]
RESUME = [
    "╭─ exocat ─ RESUME · shot07 · run 20261226_183520 ─────────────────────────────────────────╮",
    "│   epochs            800   (was 500)                                                      │",
    "│   checkpoint every  50                                                                   │",
    "│   gpu               auto                                                                 │",
    "│                                                                                          │",
    "│   locked by the run record:                                                              │",
    "│   model size M · batch 8 · crop 256 · symlog L1 · stages on · cache off · seed 1337      │",
    "│                                                                                          │",
    "│ >                                                                                        │",
    "╰─ enter resume · esc cancel ──────────────────────────────────────────────────────────────╯",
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
    "╰─ ↑↓ scroll · /train to start · exr half · ACEScg ────────────────────────────────────────╯",
]
TRAINING20 = [
    "╭─ exocat 1.0.0 ─ TRAIN · shot07 · mps ────────────────────────────────────────────────────╮",
    "│ 12:04:11  scan      shot07: 48 pairs, 1 test frame, 4096x2160, exr half                  │",
    "│ 12:04:11  input     moved 96 EXR files into input/                                       │",
    "│ 12:04:12  channels  in   R G B                                                           │",
    "│                     out  R G B A                                                         │",
    "│ 12:04:12  model     U-Net M, residual on, batch 8, crop 256                              │",
    "│ 12:04:12  loss      symlog L1, lr 1.0e-3 cosine, amp fp16                                │",
    "│ 12:05:40  ckpt      epoch 00100 -> model_epoch_00100_20261226_183520.pt                  │",
    "├──────────────────────────────────────────────────────────┬───────────────────────────────┤",
    "│ epoch  ███████████████░░░░░░░░░░  310 / 500  62%         │ DATASETS              7 of 20 │",
    "│ step   14 880 / 24 000            ETA 08:12              │ ● shot07   training   62%     │",
    "│ loss   0.0183   ▁▁▂▂▃▃▄▄▅▅▆▆▇▇██  0.0312 -> 0.0183       │ ✓ shot06   done     500 ep    │",
    "│ psnr   34.1 dB          baseline 22.7 dB    +11.4        │ ✓ shot05   done     500 ep    │",
    "│ speed  3.2 it/s         stage 3/3 · full res             │ ✓ 6 done · ○ 13 queued        │",
    "│ mem    6.1 / 16 GB      batch 8 · crop 256               │ mps · torch 2.16 · fp16       │",
    "├──────────────────────────────────────────────────────────┴───────────────────────────────┤",
    "│ > /stop                                                                                  │",
    "╰─ ctrl+c stop · ctrl+p commands · ? help ────────────────────────────────────── 00:12:40 ─╯",
]
TRAINING3 = [
    "╭─ exocat 1.0.0 ─ TRAIN · shot02 · mps ────────────────────────────────────────────────────╮",
    "│ 12:04:11  scan      shot02: 31 pairs, 1 test frame, 4096x2160, exr half                  │",
    "│ 12:04:11  input     moved 63 EXR files into input/                                       │",
    "│ 12:04:12  channels  in   R G B depth.Z                                                   │",
    "│                     out  R G B A                                                         │",
    "│                     norm in depth.Z 0.01                                                 │",
    "│ 12:04:12  model     U-Net M, residual off, batch 8, crop 256                             │",
    "│ 12:04:12  loss      symlog L1, lr 1.0e-3 cosine, amp fp16                                │",
    "│ 12:05:40  ckpt      epoch 00100 -> model_epoch_00100_20261226_190211.pt                  │",
    "├──────────────────────────────────────────────────────────┬───────────────────────────────┤",
    "│ epoch  ███████████████░░░░░░░░░░  310 / 500  62%         │ DATASETS               2 of 3 │",
    "│ step   14 880 / 24 000            ETA 08:12              │ ● shot02   training   62%     │",
    "│ loss   0.0183   ▁▁▂▂▃▃▄▄▅▅▆▆▇▇██  0.0312 -> 0.0183       │ ✓ shot01   done     500 ep    │",
    "│ psnr   34.1 dB          baseline 22.7 dB    +11.4        │ ○ shot03   skipped   empty    │",
    "│ speed  3.2 it/s         stage 3/3 · full res             │                               │",
    "│ mem    6.1 / 16 GB      batch 8 · crop 256               │ mps · torch 2.16 · fp16       │",
    "├──────────────────────────────────────────────────────────┴───────────────────────────────┤",
    "│ > /stop                                                                                  │",
    "╰─ ctrl+c stop · ctrl+p commands · ? help ────────────────────────────────────── 00:12:40 ─╯",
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
    "│ more epochs:  /resume shot01                                                             │",
    "╰─ ctrl+r resume last · ↑↓ select · q quit ────────────────────────────────────────────────╯",
]
ERROR = [
    "╭─ ✗ shot02 ───────────────────────────────────────────────────────────────────────────────╮",
    "│ input/plate_in_1001.exr already exists, the file in the folder root was not moved        │",
    "│                                                                                          │",
    "│ hint: rename or remove one of the two files, then run again                              │",
    "╰──────────────────────────────────────────────────────────────────────────────────────────╯",
]
PREVIEWS = [
    "╭─ exocat ─ PREVIEWS · shot07 ─────────────────────────────────────────────────────────────╮",
    "│ _work/shot07/output/previews_20261226_183520/                                            │",
    "│   shot07_test_1050.png    input | output, view transform                                 │",
    "│   shot07_test_1050.exr    output channels, scene-linear                                  │",
    "│ _work/shot07/output/contact_sheets_20261226_183520/                                      │",
    "│   epoch_00100.png         input | gt | output                                            │",
    "│   epoch_00200.png                                                                        │",
    "╰─ enter open in system viewer · esc back ─────────────────────────────────────────────────╯",
]
HELP = [
    "╭─ help ───────────────────────────────────────────────────────────────────────────────────╮",
    "│ KEYS                                                     │ COMMANDS                      │",
    "├──────────────────────────────────────────────────────────┬───────────────────────────────┤",
    "│ ctrl+c    stop run, save checkpoint                      │ /inspect                      │",
    "│ ctrl+p    command palette                                │ /train                        │",
    "│ ctrl+l    focus log                                      │ /resume <dataset>             │",
    "│ tab       next panel                                     │ /predict <dataset>            │",
    "│ ctrl+a    copy settings to all datasets                  │ /verify <dataset>             │",
    "│ ctrl+r    reset settings / resume on done                │ /selectgpu                    │",
    "│ ↑↓        select dataset                                 │ /preview                      │",
    "│ ?         this help                                      │ /quit                         │",
    "│ q         quit                                           │                               │",
    "╰─ esc close ──────────────────────────────────────────────────────────────────────────────╯",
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
    "╰─ ↑↓ select · space toggle · enter/esc save and back ─────────────────────────────────────╯",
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


def training_events(
    dataset, pairs, moved, channels_in, out_norm, residual, model_name, timestamp="12:05:40"
):
    return [
        DatasetScanned(
            timestamp="12:04:11",
            dataset=dataset,
            pairs=pairs,
            tests=1,
            width=4096,
            height=2160,
            dtype="half",
        ),
        InputMoved(timestamp="12:04:11", dataset=dataset, count=moved),
        ChannelsReported(
            timestamp="12:04:12",
            dataset=dataset,
            channels_in=channels_in,
            channels_out=["R", "G", "B", "A"],
            norm_in=out_norm,
        ),
        ModelSelected(
            timestamp="12:04:12", dataset=dataset, size="M", residual=residual, batch=8, crop=256
        ),
        TrainingConfig(timestamp="12:04:12", dataset=dataset, loss_domain="symlog", amp="fp16"),
        CheckpointSaved(timestamp=timestamp, dataset=dataset, epoch=100, model_name=model_name),
    ]


def make_training20():
    datasets = []
    for i in range(1, 21):
        name = f"shot{i:02d}"
        if i < 7:
            datasets.append(w.TrainingDatasetRow(name, "done", "500 ep"))
        elif i == 7:
            datasets.append(w.TrainingDatasetRow(name, "training", "62%"))
        else:
            datasets.append(w.TrainingDatasetRow(name, "queued", ""))
    return w.TrainingState(
        version="1.0.0",
        dataset="shot07",
        device="mps",
        events=training_events(
            "shot07", 48, 96, ["R", "G", "B"], {}, True, "model_epoch_00100_20261226_183520.pt"
        ),
        datasets=datasets,
        epoch=310,
        total_epochs=500,
        step=14880,
        total_steps=24000,
        loss=0.0183,
        sparkline="▁▁▂▂▃▃▄▄▅▅▆▆▇▇██",
        loss_first=0.0312,
        loss_last=0.0183,
        psnr=34.1,
        baseline_psnr=22.7,
        delta=11.4,
        speed=3.2,
        eta_seconds=492,
        stage=3,
        stage_count=3,
        stage_label="full res",
        memory_used_gb=6.1,
        memory_total_gb=16,
        batch=8,
        crop=256,
        amp="fp16",
        elapsed_seconds=760,
        input_text="/stop",
    )


def make_training3():
    datasets = [
        w.TrainingDatasetRow("shot01", "done", "500 ep"),
        w.TrainingDatasetRow("shot02", "training", "62%"),
        w.TrainingDatasetRow("shot03", "skipped", "empty"),
    ]
    return w.TrainingState(
        version="1.0.0",
        dataset="shot02",
        device="mps",
        events=training_events(
            "shot02",
            31,
            63,
            ["R", "G", "B", "depth.Z"],
            {"depth.Z": 0.01},
            False,
            "model_epoch_00100_20261226_190211.pt",
        ),
        datasets=datasets,
        epoch=310,
        total_epochs=500,
        step=14880,
        total_steps=24000,
        loss=0.0183,
        sparkline="▁▁▂▂▃▃▄▄▅▅▆▆▇▇██",
        loss_first=0.0312,
        loss_last=0.0183,
        psnr=34.1,
        baseline_psnr=22.7,
        delta=11.4,
        speed=3.2,
        eta_seconds=492,
        stage=3,
        stage_count=3,
        stage_label="full res",
        memory_used_gb=6.1,
        memory_total_gb=16,
        batch=8,
        crop=256,
        amp="fp16",
        elapsed_seconds=760,
        input_text="/stop",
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
    assert narrow[0].startswith("  EXOCAT")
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


def test_inspect_mockup():
    assert_lines(w.render_inspect(make_inspect(), width=92), INSPECT)


def test_training_mockups():
    assert_lines(w.render_training(make_training20(), width=92, height=18), TRAINING20)
    assert_lines(w.render_training(make_training3(), width=92, height=19), TRAINING3)


def test_done_mockup():
    assert_lines(w.render_done(make_done(), width=92), DONE)


def test_error_mockup():
    state = w.ErrorState(
        "shot02",
        "input/plate_in_1001.exr already exists, the file in the folder root was not moved",
        "rename or remove one of the two files, then run again",
    )
    assert_lines(w.render_error(state, width=92), ERROR)


def test_previews_mockup():
    assert_lines(w.render_previews(make_previews(), width=92), PREVIEWS)


def test_help_mockup():
    lines = w.render_help(w.HelpState(), width=92)
    assert_lines(lines, HELP)
    assert any("/selectgpu" in line for line in lines)


def test_all_screens_fit_widths_80_92_120():
    old = Settings(epochs=500, checkpoint_interval=50, model_size="M", batch_size=8)
    states = [
        (make_setup3(), w.render_setup),
        (make_setup20(), w.render_setup),
        (w.ResumeState("shot07", "20261226_183520", old, 800, 50), w.render_resume),
        (make_inspect(), w.render_inspect),
        (make_training20(), lambda s, width: w.render_training(s, width=width, height=20)),
        (make_done(), w.render_done),
        (make_previews(), w.render_previews),
        (w.HelpState(), w.render_help),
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
        (make_training20(), w.render_training),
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


def test_training_panel_long_dataset_name_keeps_gap_before_status():
    state = make_training3()
    state.dataset = "cln_0400_comp_v002"
    state.datasets[1] = w.TrainingDatasetRow("cln_0400_comp_v002", "training", "50%")
    lines = w.render_training(state, width=92, height=19)
    right = next(line.split("│")[2] for line in lines if "…" in line and "training" in line)
    assert "…v002 training" in right


def test_training_percent_and_delta_alignment_ignores_sign():
    state = make_training20()
    state.epoch = 38403
    state.total_epochs = 50000
    state.psnr = 76.7
    state.baseline_psnr = 72.7
    state.delta = 4.0
    state.loss = 0.0004
    state.loss_first = 0.6131
    state.loss_last = 0.0004
    state.step = 38403
    state.total_steps = 50000
    state.eta_seconds = 2975
    state.speed = 3.9
    state.memory_used_gb = 11.6
    state.memory_total_gb = 52
    state.batch = 7
    state.crop = 256
    lines = w.render_training(state, width=92, height=18)
    left = [line.split("│")[1][1:].rstrip() for line in lines[9:15]]
    assert left[0] == "epoch  ███████████████████░░░░░░  38 403 / 50 000  77%"
    assert left[3] == "psnr   76.7 dB          baseline 72.7 dB          +4.0"
    percent_start = left[0].index("77%")
    assert left[3].index("+4.0") == percent_start - 1
    assert left[3].index("4.0") == percent_start
