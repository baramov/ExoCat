"""Run inside Nuke 17 via `Nuke -t`: build a .cat and render through Inference."""

import json
import os
import sys

import nuke


def _require_env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError("missing environment variable " + name)
    return value


def main():
    pt_path = _require_env("EXOCAT_NUKE_PT")
    input_exr = _require_env("EXOCAT_NUKE_INPUT")
    cat_path = _require_env("EXOCAT_NUKE_CAT")
    output_exr = _require_env("EXOCAT_NUKE_OUTPUT")
    channels_in = os.environ.get("EXOCAT_NUKE_CHANNELS_IN", "rgba.red, rgba.green, rgba.blue")
    channels_out = os.environ.get(
        "EXOCAT_NUKE_CHANNELS_OUT",
        "rgba.red, rgba.green, rgba.blue, rgba.alpha",
    )
    use_gpu = os.environ.get("EXOCAT_NUKE_GPU", "0") == "1"
    half_precision = os.environ.get("EXOCAT_NUKE_HALF", "0") == "1"
    frame = int(os.environ.get("EXOCAT_NUKE_FRAME", "1"))

    for node in list(nuke.allNodes()):
        nuke.delete(node)

    read = nuke.createNode("Read", inpanel=False)
    read["file"].setValue(input_exr)
    read["raw"].setValue(True)

    creator = nuke.createNode("CatFileCreator", inpanel=False)
    creator["torchScriptFile"].setValue(pt_path)
    creator["catFile"].setValue(cat_path)
    creator["channelsIn"].setValue(channels_in)
    creator["channelsOut"].setValue(channels_out)
    creator["modelId"].setValue("exocat-test")
    nuke.execute(creator, nuke.FrameRanges([1]))
    if not os.path.isfile(cat_path):
        raise RuntimeError("CatFileCreator did not create " + cat_path)

    inference = None
    for node in nuke.allNodes("Inference"):
        inference = node
    if inference is None:
        inference = nuke.createNode("Inference", inpanel=False)
    inference["modelFile"].setValue(cat_path)
    inference["useGPUIfAvailable"].setValue(use_gpu)
    if inference.knob("halfPrecision") is not None:
        inference["halfPrecision"].setValue(half_precision)
    inference.setInput(0, read)

    write = nuke.createNode("Write", inpanel=False)
    write["file"].setValue(output_exr)
    write["file_type"].setValue("exr")
    write["datatype"].setValue("32 bit float")
    write["raw"].setValue(True)
    write["channels"].setValue("rgba")
    write.setInput(0, inference)
    nuke.execute(write, frame, frame)

    if not os.path.isfile(output_exr):
        raise RuntimeError("Write did not create " + output_exr)
    payload = {
        "ok": True,
        "inference": inference.name(),
        "channels": list(inference.channels()),
        "gpu_name": inference["gpuName"].value(),
        "use_gpu": use_gpu,
        "half_precision": half_precision,
    }
    print("EXOCAT_NUKE_RESULT " + json.dumps(payload))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("EXOCAT_NUKE_FAIL " + str(exc))
        sys.exit(1)
