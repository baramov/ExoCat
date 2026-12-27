"""Child process entrypoint and JSON protocol for scheduled training jobs."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from exocat.errors import ExoCatError
from exocat.events import Event


def result_to_dict(result: Any) -> dict[str, Any]:
    return {
        "dataset": result.dataset,
        "status": result.status,
        "run_suffix": result.run_suffix,
        "run_record": str(result.run_record) if result.run_record is not None else None,
        "final_model": str(result.final_model) if result.final_model is not None else None,
        "epochs_completed": int(result.epochs_completed),
        "elapsed": float(result.elapsed),
        "metrics": dict(result.metrics) if result.metrics is not None else None,
        "error": result.error.to_dict() if result.error is not None else None,
        "message": result.message,
    }


def result_from_dict(data: dict[str, Any]) -> Any:
    from exocat.training.session import TrainResult

    error = None
    error_data = data.get("error")
    if isinstance(error_data, dict):
        error = ExoCatError(
            str(error_data.get("message", "")),
            hint=error_data.get("hint"),
        )
    metrics = data.get("metrics")
    return TrainResult(
        dataset=str(data.get("dataset", "")),
        status=str(data.get("status", "failed")),
        run_suffix=data.get("run_suffix"),
        run_record=Path(str(data["run_record"])) if data.get("run_record") else None,
        final_model=Path(str(data["final_model"])) if data.get("final_model") else None,
        epochs_completed=int(data.get("epochs_completed", 0)),
        elapsed=float(data.get("elapsed", 0.0)),
        metrics={key: float(value) for key, value in metrics.items()}
        if isinstance(metrics, dict)
        else None,
        error=error,
        message=str(data.get("message", "")),
    )


def encode_message(message: dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False)


def encode_event(event: Event) -> str:
    return encode_message({"kind": "event", "event": event.to_dict()})


def _watch_stop_stdin(stop_event: threading.Event) -> None:
    try:
        for line in sys.stdin:
            if line.strip().lower() in {"stop", "quit"}:
                stop_event.set()
                return
    except (OSError, ValueError):
        return


def _install_stop_signals(stop_event: threading.Event) -> None:
    def handler(_signum, _frame) -> None:
        stop_event.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig, handler)


def _run_worker(payload: dict[str, Any], protocol_out: Any) -> int:
    from exocat.config import Settings
    from exocat.events import ErrorEvent, RunFinished
    from exocat.training import loop
    from exocat.training.session import TrainResult

    dataset = str(payload.get("dataset", ""))
    dataset_dir = Path(str(payload.get("dataset_dir", "")))
    stop_event = threading.Event()
    _install_stop_signals(stop_event)
    threading.Thread(target=_watch_stop_stdin, args=(stop_event,), daemon=True).start()

    threads_text = os.environ.get("EXOCAT_WORKER_THREADS", "")
    if threads_text.isdigit() and int(threads_text) > 0:
        import torch

        torch.set_num_threads(int(threads_text))

    def emit(event: Event) -> None:
        protocol_out.write(encode_event(event) + "\n")
        protocol_out.flush()

    try:
        if payload.get("mode") == "resume":
            result = loop.resume_dataset(
                dataset,
                dataset_dir,
                epochs=payload.get("epochs"),
                checkpoint_interval=payload.get("checkpoint_interval"),
                gpu=payload.get("gpu"),
                emit=emit,
                stop_event=stop_event,
                rebuild_cache=bool(payload.get("rebuild_cache", False)),
                physical_gpu=payload.get("physical_gpu"),
            )
        else:
            settings = Settings.from_dict(payload.get("settings", {})).validate()
            result = loop.train_dataset(
                dataset,
                dataset_dir,
                settings,
                emit=emit,
                stop_event=stop_event,
                rebuild_cache=bool(payload.get("rebuild_cache", False)),
                physical_gpu=payload.get("physical_gpu"),
            )
    except Exception as exc:  # pragma: no cover - defensive child boundary
        error = exc if isinstance(exc, ExoCatError) else ExoCatError(f"{type(exc).__name__}: {exc}")
        emit(ErrorEvent(dataset=dataset, message=error.message, hint=error.hint))
        emit(RunFinished(dataset=dataset, status="failed", reason=error.message))
        result = TrainResult(dataset=dataset, status="failed", error=error, message=error.message)
    protocol_out.write(encode_message({"kind": "result", "result": result_to_dict(result)}) + "\n")
    protocol_out.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: python -m exocat.training.worker <job-json>\n")
        return 2
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    try:
        payload = json.loads(args[0])
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"invalid worker payload: {exc}\n")
        return 2
    if not isinstance(payload, dict):
        sys.stderr.write("worker payload must be a JSON object\n")
        return 2
    return _run_worker(payload, protocol_out)


if __name__ == "__main__":
    raise SystemExit(main())
