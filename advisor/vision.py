from __future__ import annotations

import re
import threading
from difflib import SequenceMatcher
from typing import Any

import cv2
import numpy as np

# Umamusume green CTA buttons ("OK", "Race!", "Use", "Next", "See Results", "View Results", etc.)
# Bright lime-to-emerald green in OpenCV HSV (H: 34..68, S: 110..255, V: 120..255)
_GREEN_LO = np.array([34, 110, 120], dtype=np.uint8)
_GREEN_HI = np.array([68, 255, 255], dtype=np.uint8)

_ocr_lock = threading.Lock()
_ocr_reader: Any = None


def _get_ocr_reader() -> Any:
    global _ocr_reader
    with _ocr_lock:
        if _ocr_reader is None:
            import easyocr
            _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        return _ocr_reader


def find_green_buttons(
    bgr: np.ndarray,
    *,
    y_min: float = 0.55,
    y_max: float = 0.98,
    min_width_frac: float = 0.22,
    min_height_frac: float = 0.03,
) -> list[tuple[float, float, float, float]]:
    """
    Detect bright green Umamusume CTA buttons inside a play-pane BGR image.
    Returns list of (cx_norm, cy_norm, w_norm, h_norm) sorted top-to-bottom.
    """
    if bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    y0 = max(0, int(y_min * h))
    y1 = min(h, int(y_max * h))
    roi = bgr[y0:y1, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _GREEN_LO, _GREEN_HI)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    buttons: list[tuple[float, float, float, float]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < w * min_width_frac or bh < h * min_height_frac:
            continue
        if bh > h * 0.14:
            continue
        cx = (bx + bw * 0.5) / w
        cy = (y0 + by + bh * 0.5) / h
        buttons.append((cx, cy, bw / w, bh / h))
    buttons.sort(key=lambda item: (item[1], item[0]))
    return buttons


def detect_event_choice_centers(bgr: np.ndarray, expected_count: int) -> list[tuple[float, float]]:
    """
    Locate event choice bars in the play pane (typically stacked horizontally wide white/cream
    rounded bars with colored left badges in y=0.22..0.76).
    Returns up to `expected_count` normalized (cx, cy) centers sorted top-to-bottom.
    """
    if bgr is None or bgr.size == 0 or expected_count <= 0:
        return []
    h, w = bgr.shape[:2]
    y0, y1 = int(0.18 * h), int(0.80 * h)
    roi = bgr[y0:y1, :]

    # Choice bars are bright near-white rounded rectangles (~80% of pane width)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 215], dtype=np.uint8),
        np.array([180, 48, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bars: list[tuple[float, float]] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.62 or bw > w * 0.96:
            continue
        if bh < h * 0.038 or bh > h * 0.115:
            continue
        cx = (bx + bw * 0.5) / w
        if not (0.35 <= cx <= 0.65):
            continue
        cy = (y0 + by + bh * 0.5) / h
        bars.append((cx, cy))

    bars.sort(key=lambda pt: pt[1])
    # Deduplicate bars that are vertically too close
    merged: list[tuple[float, float]] = []
    for pt in bars:
        if not merged or abs(pt[1] - merged[-1][1]) > 0.04:
            merged.append(pt)
    if len(merged) == expected_count:
        return merged
    return []


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def find_text_match_in_pane(
    bgr: np.ndarray,
    target_text: str,
    *,
    y_min: float = 0.40,
    y_max: float = 0.86,
    min_ratio: float = 0.62,
) -> tuple[float, float] | None:
    """
    Use EasyOCR on a vertical slice of the play pane to find the center (cx_norm, cy_norm)
    of the best fuzzy match for `target_text` (e.g., a voluntary race name in the race list).
    """
    if bgr is None or bgr.size == 0 or not target_text.strip():
        return None
    target_norm = _norm_text(target_text)
    if not target_norm:
        return None

    h, w = bgr.shape[:2]
    y0 = max(0, int(y_min * h))
    y1 = min(h, int(y_max * h))
    roi = bgr[y0:y1, :]

    try:
        reader = _get_ocr_reader()
        results = reader.readtext(roi)
    except Exception:
        return None

    best_score = 0.0
    best_pt: tuple[float, float] | None = None
    for box, text, _conf in results:
        cand_norm = _norm_text(text)
        if not cand_norm:
            continue
        if target_norm in cand_norm or cand_norm in target_norm:
            score = max(0.85, SequenceMatcher(None, target_norm, cand_norm).ratio())
        else:
            score = SequenceMatcher(None, target_norm, cand_norm).ratio()
        if score > best_score:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            cx = (sum(xs) / len(xs)) / w
            cy = (y0 + (sum(ys) / len(ys))) / h
            best_score = score
            best_pt = (cx, cy)

    if best_score >= min_ratio and best_pt is not None:
        return best_pt
    return None
