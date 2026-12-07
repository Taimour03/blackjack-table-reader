"""End-to-end reader: photo -> cards -> ranks -> hands -> recommendation."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config
from .geometry import approx_quad, order_corners, refine_quad, warp_card
from .hands import assign_hand, describe_total, hand_total
from .models import classify_card
from .rank_crop import extract_both
from .segment import SegResult, segment
from .strategy import recommend


@dataclass
class Detection:
    quad: np.ndarray              # 4 x 2 float32, ORIGINAL image coordinates, portrait order
    exact: bool                   # False if the minimum-area rectangle fallback was used
    solidity: float = 1.0

    @property
    def centroid(self) -> np.ndarray:
        return self.quad.mean(axis=0)


@dataclass
class CardResult:
    quad: np.ndarray
    warped: np.ndarray
    symbols: dict
    rank: str | None
    confidence: float
    hand: str

    @property
    def centroid(self) -> np.ndarray:
        return self.quad.mean(axis=0)


@dataclass
class TableResult:
    cards: list = field(default_factory=list)
    seg: SegResult | None = None
    dealer: list = field(default_factory=list)       # ranks, left to right
    player: list = field(default_factory=list)
    dealer_total: int | None = None
    player_total: int | None = None
    recommendation: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def detect_cards(bgr: np.ndarray, cfg: Config):
    """Stages 1 and 2. Returns (detections, SegResult)."""
    seg = segment(bgr, cfg)
    detections = []
    for blob in seg.cards:
        quad, exact = approx_quad(blob.contour)
        if cfg.refine_corners:
            quad = refine_quad(blob.contour, quad)
        quad = order_corners(quad / seg.scale)       # back to original resolution
        detections.append(Detection(quad, exact, blob.solidity))
    detections.sort(key=lambda d: (d.centroid[1], d.centroid[0]))
    return detections, seg


def read_card(bgr: np.ndarray, quad: np.ndarray, cfg: Config):
    """Stage 2 (warp) and stage 3 (rank crops) for one card."""
    warped = warp_card(bgr, quad, cfg.card_w, cfg.card_h)
    return warped, extract_both(warped, cfg)


def summarise_hands(cards, image_h: int, cfg: Config, hands=None) -> dict:
    """Totals and recommendation from a list of (centroid, rank[, hand]).

    Used for both predictions and ground truth so the two are scored by
    exactly the same logic.
    """
    out = {"dealer": [], "player": []}
    for i, (centroid, rank) in enumerate(cards):
        hand = hands[i] if hands is not None else assign_hand(centroid[1], image_h, cfg)
        out[hand].append((float(centroid[0]), rank))
    dealer = [r for _, r in sorted(out["dealer"], key=lambda t: t[0])]
    player = [r for _, r in sorted(out["player"], key=lambda t: t[0])]
    known_d = [r for r in dealer if r is not None]
    known_p = [r for r in player if r is not None]
    return {
        "dealer": dealer, "player": player,
        "dealer_total": hand_total(known_d)[0] if known_d else None,
        "player_total": hand_total(known_p)[0] if known_p else None,
        "complete": len(known_d) == len(dealer) and len(known_p) == len(player),
        "recommendation": recommend(known_p, known_d[0] if known_d else None),
    }


def read_table(bgr: np.ndarray, model, cfg: Config) -> TableResult:
    detections, seg = detect_cards(bgr, cfg)
    h = bgr.shape[0]
    res = TableResult(seg=seg)
    for det in detections:
        warped, symbols = read_card(bgr, det.quad, cfg)
        rank, conf, _ = classify_card(model, symbols)
        hand = assign_hand(det.centroid[1], h, cfg)
        res.cards.append(CardResult(det.quad, warped, symbols, rank, conf, hand))
        if rank is None:
            res.notes.append("a card was found but its rank could not be read")
    s = summarise_hands([(c.centroid, c.rank) for c in res.cards], h, cfg)
    res.dealer, res.player = s["dealer"], s["player"]
    res.dealer_total, res.player_total = s["dealer_total"], s["player_total"]
    res.recommendation = s["recommendation"]
    if len(res.dealer) > 1:
        res.notes.append("more than one dealer card: the leftmost is used as the upcard")
    for blob in seg.rejected:
        res.notes.append(f"a region was rejected ({blob.status})")
    return res


# ---------------------------------------------------------------- drawing

_COLOURS = {"dealer": (60, 60, 230), "player": (230, 150, 40)}


def draw_overlay(bgr: np.ndarray, res: TableResult) -> np.ndarray:
    out = bgr.copy()
    s = max(1.0, max(out.shape[:2]) / 1200.0)
    th = max(2, round(2 * s))
    if res.seg is not None:
        for blob in res.seg.rejected:
            c = (blob.contour.astype(np.float32) / res.seg.scale).astype(np.int32)
            cv2.drawContours(out, [c], -1, (0, 255, 255), th)
    for card in res.cards:
        colour = _COLOURS[card.hand]
        cv2.polylines(out, [card.quad.astype(np.int32).reshape(-1, 1, 2)], True, colour, th + 1)
        label = f"{card.rank or '?'} {card.confidence:.2f}"
        x, y = card.centroid.astype(int)
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, th)
        cv2.rectangle(out, (x - tw // 2 - 6, y - tht - 8), (x + tw // 2 + 6, y + 8), (0, 0, 0), -1)
        cv2.putText(out, label, (x - tw // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s,
                    (255, 255, 255), th, cv2.LINE_AA)
    lines = [
        f"Dealer: {' '.join(r or '?' for r in res.dealer) or '-'}  =  {describe_total([r for r in res.dealer if r])}",
        f"Player: {' '.join(r or '?' for r in res.player) or '-'}  =  {describe_total([r for r in res.player if r])}",
        f"Move:   {res.recommendation.get('text', '-')}",
    ]
    # The text goes in a bar ABOVE the photo so it never hides a card.
    bar = np.zeros((round(40 * s) * len(lines) + round(16 * s), out.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (round(14 * s), round(40 * s) * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (255, 255, 255), th, cv2.LINE_AA)
    return np.vstack([bar, out])


def debug_panels(res: TableResult) -> np.ndarray:
    """Threshold output, cleaned mask and accepted/rejected regions side by side."""
    seg = res.seg
    regions = seg.work.copy()
    for blob in seg.blobs:
        colour = (0, 200, 0) if blob.status == "card" else (0, 0, 255)
        cv2.drawContours(regions, [blob.contour], -1, colour, 3)
        x, y, _, _ = cv2.boundingRect(blob.contour)
        cv2.putText(regions, blob.status, (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, colour, 2, cv2.LINE_AA)
    panels = [cv2.cvtColor(seg.binary, cv2.COLOR_GRAY2BGR),
              cv2.cvtColor(seg.cleaned, cv2.COLOR_GRAY2BGR), regions]
    return np.hstack(panels)


def card_strip(res: TableResult, cfg: Config) -> np.ndarray | None:
    """Rectified cards with the thresholded corner window under each one."""
    if not res.cards:
        return None
    tiles = []
    for card in res.cards:
        tile = np.full((cfg.card_h + 110, cfg.card_w, 3), 40, np.uint8)
        tile[:cfg.card_h] = card.warped
        x = 4
        for sym in card.symbols.values():
            if sym.roi_binary is not None:
                rb = cv2.cvtColor(sym.roi_binary, cv2.COLOR_GRAY2BGR)
                rb = cv2.resize(rb, (rb.shape[1] * 100 // rb.shape[0], 100))
                rb = rb[:, :cfg.card_w - x]
                tile[cfg.card_h + 5:cfg.card_h + 105, x:x + rb.shape[1]] = rb
                x += rb.shape[1] + 6
                if x >= cfg.card_w - 10:
                    break
        tiles.append(tile)
    return np.hstack(tiles)
