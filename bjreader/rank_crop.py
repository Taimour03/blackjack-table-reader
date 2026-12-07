"""Stage 3: isolate the rank symbol in a corner of the rectified card."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config

CORNERS = ("tl", "br")


@dataclass
class RankSymbol:
    ok: bool
    mask: np.ndarray | None = None        # tight binary mask of the rank, 0/255
    norm: np.ndarray | None = None        # norm_size x norm_size uint8, ink bright
    roi_binary: np.ndarray | None = None  # thresholded corner window, for debugging
    bbox: tuple | None = None             # x, y, w, h inside the corner window
    reason: str = ""


def ink_channel(card: np.ndarray) -> np.ndarray:
    """Minimum over B, G, R.

    Black ink is dark in every channel and red ink is dark in blue and green,
    so both come out dark while the white card stays bright. A plain grey
    conversion leaves red ranks much fainter than black ones.
    """
    return card.min(axis=2) if card.ndim == 3 else card


def _row_runs(rows: np.ndarray, max_gap: int):
    """Runs of True in a boolean vector, merging gaps of at most max_gap."""
    runs, start = [], None
    for i, v in enumerate(rows):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(rows)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= max_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


def letterbox(img: np.ndarray, size: int, pad: int = 2) -> np.ndarray:
    """Resize keeping aspect ratio and centre on a black square."""
    h, w = img.shape[:2]
    inner = size - 2 * pad
    s = inner / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def extract_rank_symbol(card: np.ndarray, cfg: Config, corner: str = "tl") -> RankSymbol:
    """Find the rank symbol in the top-left ("tl") or bottom-right ("br") corner.

    The bottom-right index is printed upside down, so the card is turned
    180 degrees first and the same top-left logic is reused.
    """
    if corner == "br":
        card = cv2.rotate(card, cv2.ROTATE_180)
    h, w = card.shape[:2]
    ix, iy = int(cfg.corner_inset_frac * w), int(cfg.corner_inset_frac * h)
    roi = ink_channel(card)[iy:int(cfg.corner_h_frac * h), ix:int(cfg.corner_w_frac * w)]
    rh, rw = roi.shape[:2]

    lo, hi = np.percentile(roi, [2, 98])
    if hi - lo < cfg.min_contrast:
        return RankSymbol(False, reason="low_contrast")

    _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Keep components that are large enough and do not touch the window edge.
    # Edge-touching components are the card border, or pips and artwork that
    # reach into the window from the body of the card.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros_like(binary)
    min_area = cfg.symbol_min_area_frac * rh * rw
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_area:
            continue
        if x == 0 or y == 0 or x + cw >= rw or y + ch >= rh:
            continue
        keep[labels == i] = 255
    if not keep.any():
        return RankSymbol(False, roi_binary=binary, reason="no_symbol")

    # The rank sits above the suit with a gap between them, so the first tall
    # run of inked rows is the rank. Both glyphs of "10" fall in the same run.
    rows = keep.any(axis=1)
    runs = _row_runs(rows, max_gap=max(1, round(0.02 * rh)))
    band = next((r for r in runs if r[1] - r[0] >= cfg.rank_min_h_frac * rh), None)
    if band is None:
        return RankSymbol(False, roi_binary=binary, reason="no_rank_band")
    y0, y1 = band
    if y1 - y0 > 0.62 * rh:
        # Rank and suit have merged into one run: cut at the emptiest row.
        profile = keep[y0:y1].sum(axis=1).astype(np.float64)
        a, b = int(0.35 * (y1 - y0)), int(0.75 * (y1 - y0))
        if b > a:
            y1 = y0 + a + int(np.argmin(profile[a:b]))
    band_mask = keep[y0:y1]
    cols = np.where(band_mask.any(axis=0))[0]
    if len(cols) == 0:
        return RankSymbol(False, roi_binary=binary, reason="empty_band")
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    mask = band_mask[:, x0:x1].copy()
    rows_in = np.where(mask.any(axis=1))[0]
    mask = mask[rows_in[0]:rows_in[-1] + 1]
    y0 += int(rows_in[0])
    y1 = y0 + mask.shape[0]

    # Grey crop for the CNN: ink bright, contrast stretched, centred in a square.
    crop = 255 - roi[y0:y1, x0:x1].astype(np.float32)
    crop = (crop - crop.min()) / max(1.0, float(crop.max() - crop.min())) * 255.0
    norm = letterbox(crop.astype(np.uint8), cfg.norm_size)

    return RankSymbol(True, mask=mask, norm=norm, roi_binary=binary,
                      bbox=(x0, y0, x1 - x0, y1 - y0))


def extract_both(card: np.ndarray, cfg: Config) -> dict:
    return {c: extract_rank_symbol(card, cfg, c) for c in CORNERS}
