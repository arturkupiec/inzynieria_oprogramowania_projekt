"""Convenience re-export when importing via `workers.video` from repository root."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from video_worker import VideoAnonymizerPipeline, celery_app  # noqa: E402

__all__ = ["VideoAnonymizerPipeline", "celery_app"]
