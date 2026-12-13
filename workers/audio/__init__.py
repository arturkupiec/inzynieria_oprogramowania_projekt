"""Namespace shim re-exporting `audio_worker` for `from workers.audio import ...` imports."""

from __future__ import annotations

import sys
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from audio_worker import *  # noqa: F401,F403
