"""Download locally cached, commercially licensed (MIT / Apache 2.0) video model weights.

Run during Docker image build or offline provisioning:
    python -m video_worker.download_models [--dest /models/video]

Models downloaded (100% commercially permissible licenses — NO AGPL / NO non-commercial weights):
1. OpenCV Zoo YuNet (``face_detection_yunet_2023mar.onnx``) — MIT License
2. facenet-pytorch InceptionResnetV1 VGGFace2 (``20180402-114759-vggface2.pt``) — MIT License
3. RapidOCR ONNX models (bundled with ``rapidocr-onnxruntime``) — Apache 2.0 License
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

from video_worker.detectors.embeddings import INCEPTION_WEIGHTS_FILENAME
from video_worker.detectors.faces import YUNET_FILENAME
from video_worker.settings import models_dir

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    filename: str
    url: str
    license: str
    purpose: str


COMMERCIAL_MODELS: tuple[ModelArtifact, ...] = (
    ModelArtifact(
        name="opencv-zoo-yunet-2023mar",
        filename=YUNET_FILENAME,
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        license="MIT",
        purpose="Face detection (cv2.FaceDetectorYN, score threshold 0.3)",
    ),
    ModelArtifact(
        name="facenet-pytorch-inception-resnet-v1-vggface2",
        filename=INCEPTION_WEIGHTS_FILENAME,
        url="https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        license="MIT",
        purpose="512-dim face embeddings for reporter verification",
    ),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_all(dest: Path | None = None, skip_existing: bool = True) -> dict[str, dict]:
    target_dir = Path(dest) if dest else models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {}

    for art in COMMERCIAL_MODELS:
        out_path = target_dir / art.filename
        if out_path.is_file() and out_path.stat().st_size > 0 and skip_existing:
            logger.info("Already present: %s", out_path)
        else:
            tmp_path = out_path.with_suffix(out_path.suffix + ".part")
            logger.info("Downloading %s (%s) -> %s", art.name, art.license, out_path)
            req = urllib.request.Request(art.url, headers={"User-Agent": "ReportersWatch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(out_path)

        manifest[art.name] = {
            **asdict(art),
            "path": str(out_path),
            "size_bytes": out_path.stat().st_size,
            "sha256": _sha256_file(out_path),
        }

    # Verify bundled RapidOCR (Apache 2.0) models if installed
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        _ = RapidOCR()
        manifest["rapidocr-onnxruntime"] = {
            "name": "rapidocr-onnxruntime",
            "license": "Apache-2.0",
            "purpose": "Scene text and license plate OCR (bundled ONNX models)",
            "status": "ready",
        }
    except Exception as exc:
        manifest["rapidocr-onnxruntime"] = {
            "name": "rapidocr-onnxruntime",
            "license": "Apache-2.0",
            "status": f"not_installed ({exc})",
        }

    manifest_path = target_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote model license manifest to %s", manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download commercially licensed video worker models.")
    parser.add_argument("--dest", type=Path, default=None, help="Destination directory (default: $VIDEO_MODELS_DIR)")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args(argv)
    download_all(dest=args.dest, skip_existing=not args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
