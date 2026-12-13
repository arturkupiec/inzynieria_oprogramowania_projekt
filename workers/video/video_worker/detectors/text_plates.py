"""Scene text and Polish/EU license plate detector (WF-12, WF-13, NF-02, NF-03).

Commercial-license stack:
* OCR / text detection: ``rapidocr-onnxruntime`` (Apache 2.0) or ``paddleocr`` (Apache 2.0),
  with an offline OpenCV MSER + morphological text-region fallback when OCR weights/wheels are
  not installed.
* License plate localization: contour & aspect-ratio detector tuned to PL/EU single-row
  (520x114 mm, aspect ~4.56) and two-row (305x214 mm, aspect ~1.43) plates with contrast,
  horizontal-edge density, EU blue-band, and OCR verification.
* Every detected text box is masked (WF-13); plate-shaped or plate-pattern detections are
  categorized as ``plate`` (``Tablica N``) and remaining text as ``text`` (``Tekst N``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from video_worker.tracking.bytetrack import Detection

logger = logging.getLogger(__name__)

# Polish and common EU license plate patterns (alphanumeric, 4..9 chars, at least 1 letter & 1 digit)
_PL_EU_PLATE_PATTERNS = [
    # Standard Polish: 2-3 voivodeship/powiat letters + 4-5 alphanumeric chars (e.g. WA 12345, KR 4AB21)
    re.compile(r"^[A-Z]{2,3}[\s\-]?[A-Z0-9]{4,5}$"),
    # Polish individual / vintage / diplomatic / temporary
    re.compile(r"^[A-Z][0-9][\s\-]?[A-Z0-9]{3,5}$"),
    # EU general (DE, FR, CZ, SK, LT, etc.): 1-3 letters + sep + 1-4 chars + optional group
    re.compile(r"^[A-Z]{1,3}[\s\-]?[A-Z0-9]{1,4}[\s\-]?[A-Z0-9]{1,4}$"),
]


def looks_like_eu_plate_text(text: str) -> bool:
    """Return True if ``text`` matches a Polish or EU license plate format."""
    cleaned = re.sub(r"[^A-Z0-9\s\-]", "", text.upper()).strip()
    compact = re.sub(r"[\s\-]+", "", cleaned)
    if not (4 <= len(compact) <= 9):
        return False
    has_alpha = any(c.isalpha() for c in compact)
    has_digit = any(c.isdigit() for c in compact)
    if not (has_alpha and has_digit):
        return False
    return any(p.match(cleaned) or p.match(compact) for p in _PL_EU_PLATE_PATTERNS)


def _poly_to_xywh(poly: Any) -> tuple[float, float, float, float] | None:
    pts = np.asarray(poly, dtype=np.float64)
    if pts.ndim == 2 and pts.shape[1] >= 2:
        x0 = float(np.min(pts[:, 0]))
        y0 = float(np.min(pts[:, 1]))
        x1 = float(np.max(pts[:, 0]))
        y1 = float(np.max(pts[:, 1]))
        if x1 > x0 and y1 > y0:
            return x0, y0, x1 - x0, y1 - y0
    return None


def _box_iou(a: Detection, b: Detection) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x + a.w, b.x + b.w)
    iy2 = min(a.y + a.h, b.y + b.h)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def _deduplicate(dets: list[Detection], iou_thresh: float = 0.45) -> list[Detection]:
    if len(dets) <= 1:
        return dets
    # Prefer plate over text when overlapping, then higher score
    dets = sorted(dets, key=lambda d: (1 if d.category == "plate" else 0, d.score), reverse=True)
    kept: list[Detection] = []
    for d in dets:
        if any(_box_iou(d, k) >= iou_thresh for k in kept):
            continue
        kept.append(d)
    return kept


def _has_eu_blue_strip(roi_bgr: np.ndarray) -> bool:
    """Check if the left ~12-18% of a candidate plate shows the EU blue band."""
    h, w = roi_bgr.shape[:2]
    if w < 30 or h < 10:
        return False
    strip = roi_bgr[:, : max(4, int(w * 0.16))]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    # Blue hue in OpenCV HSV is roughly [95..135]
    mask = (hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 140) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 40)
    return float(np.mean(mask)) >= 0.30


def _plate_contrast_score(roi_bgr: np.ndarray) -> float:
    """Score internal character-like vertical edges and bright/dark contrast inside a plate ROI."""
    if roi_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 10 or w < 32:
        return 0.0
    # Characters on a plate have strong vertical edges (Sobel dx) and high bimodal contrast.
    sobelx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edge_density = float(np.mean(sobelx > 60.0))
    std = float(gray.std())
    p90 = float(np.percentile(gray, 90))
    p10 = float(np.percentile(gray, 10))
    contrast = (p90 - p10) / 255.0
    if contrast < 0.30 or std < 28.0:
        return 0.0
    if not (0.04 <= edge_density <= 0.65):
        return 0.0
    # Score combines contrast, edge density, and optional EU blue band bonus
    score = 0.45 * min(1.0, contrast / 0.7) + 0.35 * min(1.0, edge_density / 0.25)
    if _has_eu_blue_strip(roi_bgr):
        score += 0.25
    return float(min(1.0, score))


def detect_plate_candidates_cv(frame_bgr: np.ndarray) -> list[Detection]:
    """Locate rectangular Polish/EU license plate candidates via contours & contrast verification."""
    fh, fw = frame_bgr.shape[:2]
    if fh < 40 or fw < 80:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 7, 50, 50)

    # Combine blackhat (dark text on bright plate) and Canny edges to find plate rectangles
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, rect_kernel)
    grad_x = np.abs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    max_val = float(grad_x.max()) if grad_x.size else 0.0
    if max_val > 1e-6:
        grad_x = (255.0 * grad_x / max_val).astype(np.uint8)
    else:
        grad_x = np.zeros_like(gray)

    _, thresh_bh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    morph = cv2.morphologyEx(thresh_bh, cv2.MORPH_CLOSE, close_k)
    morph = cv2.erode(morph, None, iterations=1)
    morph = cv2.dilate(morph, None, iterations=1)

    edges = cv2.Canny(blur, 60, 180)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    candidates: list[Detection] = []
    for binary in (morph, edges_closed):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 44 or h < 12:
                continue
            if w > fw * 0.70 or h > fh * 0.35:
                continue
            aspect = w / float(h)
            # Single-row PL/EU (520x114 -> ~4.56) or two-row (305x214 -> ~1.43)
            if not (1.35 <= aspect <= 6.2):
                continue
            area = float(cv2.contourArea(cnt))
            fill_ratio = area / float(w * h) if (w * h) > 0 else 0.0
            if fill_ratio < 0.35:
                continue
            roi = frame_bgr[y : y + h, x : x + w]
            score = _plate_contrast_score(roi)
            # Tighter threshold if no EU blue strip and aspect isn't strongly single-row plate-like
            is_single_row = 2.4 <= aspect <= 6.0
            has_blue = _has_eu_blue_strip(roi)
            min_score = 0.50 if (is_single_row or has_blue) else 0.72
            if score >= min_score:
                candidates.append(
                    Detection(
                        x=float(x),
                        y=float(y),
                        w=float(w),
                        h=float(h),
                        score=score,
                        category="plate",
                        payload={"source": "plate_cv", "eu_blue": has_blue},
                    )
                )
    return _deduplicate(candidates, iou_thresh=0.4)


def detect_text_regions_cv(frame_bgr: np.ndarray) -> list[Detection]:
    """Offline OpenCV fallback for detecting high-contrast scene text lines (signs, screens, captions)."""
    fh, fw = frame_bgr.shape[:2]
    if fh < 32 or fw < 32:
        return []
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    # Morphological gradient highlights strokes of text on both light and dark backgrounds
    k_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, k_grad)
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Connect characters horizontally into words/lines
    k_conn = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_conn)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[Detection] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 24 or h < 10:
            continue
        if w > fw * 0.85 or h > fh * 0.35:
            continue
        aspect = w / float(h)
        if aspect < 1.2:
            continue
        roi_bw = bw[y : y + h, x : x + w]
        stroke_ratio = float(np.mean(roi_bw > 0))
        if not (0.12 <= stroke_ratio <= 0.80):
            continue
        roi_gray = gray[y : y + h, x : x + w]
        if float(roi_gray.std()) < 25.0:
            continue
        # Count horizontal intensity transitions in middle rows (text has repeated letter strokes)
        mid = roi_bw[h // 4 : max(h // 4 + 1, 3 * h // 4), :]
        transitions = np.abs(np.diff((mid > 0).astype(np.int8), axis=1)).sum(axis=1)
        if float(np.mean(transitions)) < 6.0:
            continue
        out.append(
            Detection(
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                score=0.55,
                category="text",
                payload={"source": "text_cv"},
            )
        )
    return _deduplicate(out, iou_thresh=0.45)


class TextAndPlateDetector:
    """Detects all text in frame (WF-13) and PL/EU license plates (WF-12)."""

    def __init__(
        self,
        ocr_backend: str = "auto",
        use_plate_cv: bool = True,
        min_ocr_score: float = 0.25,
    ) -> None:
        self.use_plate_cv = bool(use_plate_cv)
        self.min_ocr_score = float(min_ocr_score)
        self.backend_name = "opencv_fallback"
        self._rapidocr: Any = None
        self._paddleocr: Any = None

        self._init_ocr(ocr_backend)

    def _init_ocr(self, backend: str) -> None:
        order = ["rapidocr", "paddleocr", "opencv"] if backend == "auto" else [backend]
        for name in order:
            if name == "rapidocr" and self._try_init_rapidocr():
                self.backend_name = "rapidocr"
                return
            if name == "paddleocr" and self._try_init_paddleocr():
                self.backend_name = "paddleocr"
                return
            if name == "opencv":
                self.backend_name = "opencv_fallback"
                return

    def _try_init_rapidocr(self) -> bool:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._rapidocr = RapidOCR()
            logger.info("Initialized RapidOCR (Apache 2.0) text detector")
            return True
        except Exception as exc:
            logger.debug("RapidOCR unavailable: %s", exc)
            self._rapidocr = None
            return False

    def _try_init_paddleocr(self) -> bool:
        try:
            from paddleocr import PaddleOCR  # type: ignore

            self._paddleocr = PaddleOCR(use_angle_cls=True, lang="latin", show_log=False)
            logger.info("Initialized PaddleOCR (Apache 2.0) text detector")
            return True
        except Exception as exc:
            logger.debug("PaddleOCR unavailable: %s", exc)
            self._paddleocr = None
            return False

    def _run_ocr(self, frame_bgr: np.ndarray) -> list[Detection]:
        if self._rapidocr is not None:
            result, _ = self._rapidocr(frame_bgr)
            if not result:
                return []
            out: list[Detection] = []
            for item in result:
                if len(item) < 3:
                    continue
                poly, text, conf = item[0], str(item[1] or ""), float(item[2] or 0.0)
                if conf < self.min_ocr_score or not text.strip():
                    continue
                xywh = _poly_to_xywh(poly)
                if xywh is None:
                    continue
                x, y, w, h = xywh
                cat = "plate" if looks_like_eu_plate_text(text) else "text"
                out.append(Detection(x, y, w, h, conf, cat, payload={"text": text}))
            return out

        if self._paddleocr is not None:
            raw = self._paddleocr.ocr(frame_bgr, cls=True)
            if not raw:
                return []
            out = []
            for page in raw:
                if not page:
                    continue
                for line in page:
                    poly, (text, conf) = line[0], line[1]
                    conf_f = float(conf or 0.0)
                    if conf_f < self.min_ocr_score or not str(text).strip():
                        continue
                    xywh = _poly_to_xywh(poly)
                    if xywh is None:
                        continue
                    x, y, w, h = xywh
                    cat = "plate" if looks_like_eu_plate_text(str(text)) else "text"
                    out.append(Detection(x, y, w, h, conf_f, cat, payload={"text": str(text)}))
            return out

        return detect_text_regions_cv(frame_bgr)

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Return ``(plate_detections, text_detections)`` for ``frame_bgr``."""
        if frame_bgr is None or frame_bgr.size == 0:
            return [], []
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

        ocr_dets = self._run_ocr(frame_bgr)
        plate_dets: list[Detection] = [d for d in ocr_dets if d.category == "plate"]
        text_dets: list[Detection] = [d for d in ocr_dets if d.category == "text"]

        if self.use_plate_cv:
            cv_plates = detect_plate_candidates_cv(frame_bgr)
            for cand in cv_plates:
                # If an OCR text box overlaps this geometric plate candidate, upgrade/verify it
                overlapping = [t for t in text_dets if _box_iou(cand, t) >= 0.25]
                if overlapping:
                    cand.score = max(cand.score, max(t.score for t in overlapping))
                    plate_dets.append(cand)
                elif cand.payload.get("eu_blue") or cand.score >= 0.62:
                    plate_dets.append(cand)

        combined = _deduplicate(plate_dets + text_dets, iou_thresh=0.45)
        plates = [d for d in combined if d.category == "plate"]
        texts = [d for d in combined if d.category == "text"]
        return plates, texts
