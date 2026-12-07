"""Stage 1: find card regions with thresholding and morphological processing.

Gray image -> (optional top-hat shading correction) -> Otsu threshold ->
opening -> closing -> hole filling -> connected regions -> shape tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config


@dataclass
class Blob:
    contour: np.ndarray        # dense boundary, (N, 1, 2) int32, work-image coords
    area: float
    solidity: float
    rectangularity: float
    aspect: float
    status: str                # "card" or the reason it was rejected


@dataclass
class SegResult:
    work: np.ndarray           # resized colour image
    scale: float               # work = original * scale
    gray: np.ndarray           # after blur and optional shading correction
    binary: np.ndarray         # raw threshold output
    cleaned: np.ndarray        # after morphology and hole filling
    blobs: list = field(default_factory=list)

    @property
    def cards(self):
        return [b for b in self.blobs if b.status == "card"]

    @property
    def rejected(self):
        return [b for b in self.blobs if b.status != "card"]


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def resize_for_work(bgr: np.ndarray, cfg: Config):
    h, w = bgr.shape[:2]
    scale = min(1.0, cfg.work_long_side / max(h, w))
    if scale < 1.0:
        work = cv2.resize(bgr, (round(w * scale), round(h * scale)),
                          interpolation=cv2.INTER_AREA)
    else:
        work = bgr.copy()
    return work, scale


def to_gray(work: np.ndarray, cfg: Config) -> np.ndarray:
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work.copy()
    if not cfg.cards_brighter:
        gray = 255 - gray
    k = _odd(cfg.blur_ksize)
    if k > 1:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    if cfg.tophat_correction:
        gray = tophat(gray, cfg)
    return gray


def tophat(gray: np.ndarray, cfg: Config) -> np.ndarray:
    """Top-hat = image minus its opening.

    The structuring element is larger than a card, so the opening removes the
    cards and keeps only the slowly varying background. Subtracting it flattens
    lighting gradients before the global threshold. Done on a downsized copy
    because the element is large.
    """
    s = cfg.tophat_scale
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = _odd(cfg.tophat_ksize_frac * min(small.shape[:2]))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(small, cv2.MORPH_OPEN, se)
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
    return cv2.subtract(gray, background)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Global Otsu threshold. Cards are the bright class."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def clean_mask(binary: np.ndarray, cfg: Config) -> np.ndarray:
    ko, kc = _odd(cfg.open_ksize), _odd(cfg.close_ksize)
    mask = binary
    if ko > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    if kc > 1:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    # Hole filling: pips and face-card artwork are dark holes inside a card.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def find_blobs(cleaned: np.ndarray, cfg: Config) -> list:
    h, w = cleaned.shape[:2]
    img_area = float(h * w)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < cfg.min_area_frac * img_area:
            continue  # noise, not worth reporting
        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = area / hull_area if hull_area > 0 else 0.0
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        rect_area = rw * rh
        rectangularity = area / rect_area if rect_area > 0 else 0.0
        aspect = max(rw, rh) / max(1e-6, min(rw, rh))
        x, y, bw, bh = cv2.boundingRect(c)

        if area > cfg.max_area_frac * img_area:
            status = "too_large"
        elif x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            status = "touches_border"
        elif solidity < cfg.min_solidity:
            status = "not_convex"      # typical of overlapping cards
        elif rectangularity < cfg.min_rectangularity:
            status = "not_rectangular"
        elif aspect > cfg.max_aspect:
            status = "bad_aspect"
        else:
            status = "card"
        blobs.append(Blob(c, area, solidity, rectangularity, aspect, status))
    return blobs


def segment(bgr: np.ndarray, cfg: Config) -> SegResult:
    work, scale = resize_for_work(bgr, cfg)
    gray = to_gray(work, cfg)
    binary = binarize(gray)
    cleaned = clean_mask(binary, cfg)
    blobs = find_blobs(cleaned, cfg)
    return SegResult(work, scale, gray, binary, cleaned, blobs)
