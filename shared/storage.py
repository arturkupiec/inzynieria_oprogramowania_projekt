"""Storage layout helpers and guaranteed ephemeral working directory cleanup."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from shared.config import get_settings
from shared.crypto import secure_delete_file


def ensure_storage_dirs(root: Path | None = None) -> Path:
    base = root or get_settings().storage_root
    for sub in ("originals", "work", "previews", "outputs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def original_file_path(task_id: str, root: Path | None = None) -> Path:
    base = root or get_settings().storage_root
    return base / "originals" / f"{task_id}.enc"


def work_dir_path(task_id: str, root: Path | None = None) -> Path:
    base = root or get_settings().storage_root
    return base / "work" / task_id


def preview_file_path(task_id: str, ext: str, root: Path | None = None) -> Path:
    base = root or get_settings().storage_root
    clean_ext = ext.lstrip(".")
    return base / "previews" / f"{task_id}.{clean_ext}"


def output_file_path(task_id: str, ext: str, root: Path | None = None) -> Path:
    base = root or get_settings().storage_root
    clean_ext = ext.lstrip(".")
    return base / "outputs" / f"{task_id}.{clean_ext}"


@contextmanager
def ephemeral_work_dir(task_id: str, root: Path | None = None) -> Iterator[Path]:
    """Create a task-scoped temporary directory and securely clean it up on exit."""
    d = work_dir_path(task_id, root=root)
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        if d.exists():
            for item in d.rglob("*"):
                if item.is_file():
                    try:
                        secure_delete_file(item)
                    except Exception:
                        item.unlink(missing_ok=True)
            shutil.rmtree(d, ignore_errors=True)
