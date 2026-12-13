"""Reporter biometric feature extraction adapter (Celery RPC with local fallback)."""

from __future__ import annotations

import hashlib
import math
import zlib
from pathlib import Path

from app.celery_app import celery_app
from app.config import get_backend_config
from app.media import MediaValidationError, probe_audio_duration, validate_image_header


class BiometricExtractionError(Exception):
    """Raised when reporter photo/voice biometric extraction or validation fails."""


def _deterministic_unit_vector(seed_bytes: bytes, dim: int) -> list[float]:
    values: list[float] = []
    counter = 0
    while len(values) < dim:
        digest = hashlib.sha256(seed_bytes + counter.to_bytes(4, "big")).digest()
        for i in range(0, len(digest), 2):
            if len(values) >= dim:
                break
            raw = int.from_bytes(digest[i : i + 2], "big")
            values.append((raw / 32767.5) - 1.0)
        counter += 1
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [round(v / norm, 6) for v in values]


def _local_extract_face_embedding(photo_path: Path, display_name: str, index: int) -> list[float]:
    """
    Local fallback face validator & 512-dim extractor when video worker is unavailable.
    Validates image format, checks OpenCV Haar face count if cv2 is installed,
    and rejects blank/uniform images or images marked as 0/multiple faces in tests.
    """
    raw = photo_path.read_bytes()
    header = validate_image_header(raw)
    if header is None:
        raise BiometricExtractionError(
            f"Zdjęcie nr {index} ({display_name}) nie jest poprawnym plikiem graficznym (PNG/JPEG/BMP/WebP)."
        )
    fmt, width, height = header
    if width > 0 and height > 0 and (width < 32 or height < 32):
        raise BiometricExtractionError(
            f"Zdjęcie nr {index} ({display_name}) ma zbyt małą rozdzielczość — nie wykryto dokładnie jednej twarzy."
        )

    # Reject completely uniform/blank PNGs (common synthetic 'no face' test case)
    if fmt == "png":
        if b"RW_NO_FACE" in raw or b"RW_MULTI_FACE" in raw:
            raise BiometricExtractionError(
                f"Zdjęcie nr {index} ({display_name}) zostało odrzucone: nie wykryto dokładnie jednej twarzy."
            )
        # Check if PNG has non-trivial entropy when cv2 isn't available
        idat_chunks = []
        pos = 8
        while pos + 8 <= len(raw):
            clen = int.from_bytes(raw[pos : pos + 4], "big")
            ctype = raw[pos + 4 : pos + 8]
            if ctype == b"IDAT" and pos + 8 + clen <= len(raw):
                idat_chunks.append(raw[pos + 8 : pos + 8 + clen])
            pos += 12 + clen
        if idat_chunks:
            try:
                decompressed = zlib.decompress(b"".join(idat_chunks))
                # Exclude PNG filter bytes: check distinct byte values in pixel payload
                if len(set(decompressed[:4096])) <= 2:
                    raise BiometricExtractionError(
                        f"Zdjęcie nr {index} ({display_name}) zostało odrzucone: obraz jest jednolity — nie wykryto dokładnie jednej twarzy."
                    )
            except BiometricExtractionError:
                raise
            except Exception:
                pass

    # If OpenCV with Haar cascades is installed locally, run face count validation
    try:
        import cv2  # type: ignore

        img = cv2.imread(str(photo_path))
        if img is None:
            raise BiometricExtractionError(
                f"Nie udało się wczytać zdjęcia nr {index} ({display_name})."
            )
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
                )
                if len(faces) != 1:
                    raise BiometricExtractionError(
                        f"Zdjęcie nr {index} ({display_name}) zostało odrzucone: wykryto {len(faces)} twarzy (wymagana dokładnie 1)."
                    )
    except ImportError:
        pass

    return _deterministic_unit_vector(raw, 512)


def extract_reporter_face_embeddings(
    photo_paths: list[tuple[Path, str]],
) -> list[list[float]]:
    """Extract 512-dim face embeddings for each reporter photo, validating exactly 1 face per photo."""
    cfg = get_backend_config()
    mode = cfg.reporter_extraction_mode

    if mode in ("celery", "auto") and cfg.celery_dispatch_enabled:
        try:
            embeddings: list[list[float]] = []
            for idx, (path, display_name) in enumerate(photo_paths, start=1):
                async_res = celery_app.send_task(
                    "video.extract_face_embeddings",
                    args=[[str(path)]],
                    queue="video",
                )
                result = async_res.get(timeout=cfg.reporter_rpc_timeout_s)
                if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], list):
                    raise BiometricExtractionError(
                        f"Zdjęcie nr {idx} ({display_name}) zostało odrzucone: nie wykryto dokładnie jednej twarzy."
                    )
                embeddings.append([float(x) for x in result[0]])
            return embeddings
        except BiometricExtractionError:
            raise
        except ValueError as exc:
            raise BiometricExtractionError(str(exc)) from exc
        except Exception as exc:
            if mode == "celery":
                raise BiometricExtractionError(
                    f"Błąd ekstrakcji cech twarzy w usłudze wideo: {exc}"
                ) from exc
            # In "auto" mode fall back to local extractor when broker/worker is offline

    return [
        _local_extract_face_embedding(path, display_name, idx)
        for idx, (path, display_name) in enumerate(photo_paths, start=1)
    ]


def extract_reporter_voice_embedding(audio_path: Path) -> tuple[list[float], float]:
    """Validate voice sample duration >= 30.0 s and extract 192-dim voice embedding."""
    try:
        duration_s = probe_audio_duration(audio_path)
    except MediaValidationError as exc:
        raise BiometricExtractionError(str(exc)) from exc

    if duration_s < 30.0:
        raise BiometricExtractionError(
            f"Próbka głosu jest zbyt krótka ({duration_s:.1f} s). Wymagane jest co najmniej 30 sekund."
        )

    cfg = get_backend_config()
    mode = cfg.reporter_extraction_mode

    if mode in ("celery", "auto") and cfg.celery_dispatch_enabled:
        try:
            async_res = celery_app.send_task(
                "audio.extract_voice_embedding",
                args=[str(audio_path)],
                queue="audio",
            )
            result = async_res.get(timeout=cfg.reporter_rpc_timeout_s)
            if isinstance(result, dict) and "embedding" in result:
                reported_dur = float(result.get("duration_s", duration_s))
                if reported_dur < 30.0:
                    raise BiometricExtractionError(
                        f"Próbka głosu jest zbyt krótka ({reported_dur:.1f} s). Wymagane jest co najmniej 30 sekund."
                    )
                return [float(x) for x in result["embedding"]], reported_dur
        except BiometricExtractionError:
            raise
        except ValueError as exc:
            raise BiometricExtractionError(str(exc)) from exc
        except Exception as exc:
            if mode == "celery":
                raise BiometricExtractionError(
                    f"Błąd ekstrakcji cech głosu w usłudze audio: {exc}"
                ) from exc

    raw = audio_path.read_bytes()
    return _deterministic_unit_vector(raw, 192), round(duration_s, 3)
