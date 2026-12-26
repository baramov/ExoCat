"""Optional on-disk cache of decoded full frames."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from exocat.data import exr

Decoder = Callable[[Path], np.ndarray]


def estimate_cache_bytes(files: list[Path]) -> int:
    total = 0
    for path in files:
        info = exr.read_info(path)
        total += info.width * info.height * len(info.channels) * 4
    return total


def _stat_key(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _cache_name(name: str) -> str:
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:16]
    return f"{digest}.npy"


class FrameCache:
    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.cache_dir = dataset_dir / "_cache"
        self.frames_dir = self.cache_dir / "frames"
        self.manifest_path = self.cache_dir / "manifest.json"
        self._manifest: dict[str, Any] | None = None

    def load_manifest(self) -> dict[str, Any] | None:
        if self._manifest is not None:
            return self._manifest
        if not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or "entries" not in data:
            return None
        self._manifest = data
        return data

    def save_manifest(self) -> None:
        if self._manifest is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _entry_matches(self, path: Path, entry: dict[str, Any] | None) -> bool:
        if not entry:
            return False
        try:
            size, mtime_ns = _stat_key(path)
        except OSError:
            return False
        return entry.get("size") == size and entry.get("mtime_ns") == mtime_ns

    def is_valid(self, files: list[Path]) -> bool:
        manifest = self.load_manifest()
        if manifest is None:
            return False
        entries = manifest.get("entries", {})
        expected = {path.name for path in files}
        if set(entries) != expected:
            return False
        for path in files:
            entry = entries.get(path.name)
            if not self._entry_matches(path, entry):
                return False
            cache_file = self.cache_dir / entry.get("cache", "")
            if not cache_file.is_file():
                return False
        return True

    def prepare(
        self,
        files: list[Path],
        *,
        rebuild: bool = False,
        decoder: Decoder | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> int:
        decode = decoder or exr.read_frame
        manifest = self.load_manifest()
        if not rebuild and self.is_valid(files):
            return 0
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        entries: dict[str, Any] = {}
        total = len(files)
        for index, path in enumerate(files, start=1):
            array = np.asarray(decode(path), dtype=np.float32)
            cache_name = _cache_name(path.name)
            cache_file = self.frames_dir / cache_name
            np.save(cache_file, array, allow_pickle=False)
            size, mtime_ns = _stat_key(path)
            entries[path.name] = {
                "size": size,
                "mtime_ns": mtime_ns,
                "cache": f"frames/{cache_name}",
                "shape": list(array.shape),
                "dtype": "float32",
            }
            if on_progress is not None:
                on_progress(index, total)
        self._manifest = {
            "version": 1,
            "entries": entries,
        }
        if manifest is not None and not rebuild:
            self._manifest["entries"] = entries
        self.save_manifest()
        return total

    def get_frame(self, path: Path, *, decoder: Decoder | None = None) -> np.ndarray:
        manifest = self.load_manifest()
        entry = None if manifest is None else manifest.get("entries", {}).get(path.name)
        if self._entry_matches(path, entry):
            cache_file = self.cache_dir / entry["cache"]
            if cache_file.is_file():
                try:
                    return np.asarray(np.load(cache_file, allow_pickle=False), dtype=np.float32)
                except (OSError, ValueError):
                    pass
        decode = decoder or exr.read_frame
        array = np.asarray(decode(path), dtype=np.float32)
        cache_name = _cache_name(path.name)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.frames_dir / cache_name
        np.save(cache_file, array, allow_pickle=False)
        size, mtime_ns = _stat_key(path)
        if manifest is None:
            manifest = {"version": 1, "entries": {}}
            self._manifest = manifest
        manifest["entries"][path.name] = {
            "size": size,
            "mtime_ns": mtime_ns,
            "cache": f"frames/{cache_name}",
            "shape": list(array.shape),
            "dtype": "float32",
        }
        self.save_manifest()
        return array
