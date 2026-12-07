"""Logic and drawing for the keyboard labelling tool (tools/label_tool.py).

The session object holds all state and has no window code in it, so it can be
unit tested. The tool only forwards keys and mouse clicks to it.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import RANKS, TAGS, Config
from .geometry import order_corners, point_in_quad, warp_card
from .hands import assign_hand

RANK_KEYS = {"a": "A", "1": "A", "2": "2", "3": "3", "4": "4", "5": "5", "6": "6",
             "7": "7", "8": "8", "9": "9", "0": "10", "t": "10",
             "j": "J", "q": "Q", "k": "K"}

HELP = {
    "rank": ["a 2-9 0/t j q k : rank", "h : swap dealer/player", "x : not a card",
             "b : back", "m : add a missed card", "click : select a card",
             "s : skip photo", "esc : quit"],
    "manual": ["click the 4 corners", "u : undo last click", "m / b : cancel"],
    "review": ["1-6 : toggle tags", "enter / space : save", "click : relabel a card",
               "right click : swap hand", "m : add a missed card", "b : back",
               "s : skip photo", "esc : quit"],
}


class LabelSession:
    def __init__(self, image_shape, quads, cfg: Config, existing: dict | None = None):
        self.h, self.w = image_shape[:2]
        self.cfg = cfg
        self.cards = []
        self.tags = set()
        self.clicks = []
        self.result = None                 # "save", "skip" or "quit" when finished
        self._prev_mode = "rank"
        if existing is not None:
            self.tags = set(existing.get("tags", []))
            for c in existing.get("cards", []):
                self.cards.append({"quad": order_corners(np.asarray(c["quad"], np.float32)),
                                   "rank": c["rank"], "hand": c["hand"],
                                   "source": c.get("source", "auto"), "rejected": False})
        else:
            for q in quads:
                self._add(q, "auto")
            # Walk through the cards in reading order: dealer row first, then
            # the player row, each from left to right.
            self.cards.sort(key=lambda c: (c["hand"] != "dealer", float(c["quad"][:, 0].mean())))
        self.idx = 0
        self.mode = "rank"
        self._advance(from_start=True)

    # ------------------------------------------------------------ helpers
    def _add(self, quad, source: str) -> int:
        quad = order_corners(np.asarray(quad, np.float32))
        hand = assign_hand(float(quad[:, 1].mean()), self.h, self.cfg)
        self.cards.append({"quad": quad, "rank": None, "hand": hand,
                           "source": source, "rejected": False})
        return len(self.cards) - 1

    def _pending(self) -> list:
        return [i for i, c in enumerate(self.cards) if c["rank"] is None and not c["rejected"]]

    def _advance(self, from_start: bool = False) -> None:
        pending = self._pending()
        if not pending:
            self.mode = "review"
            return
        later = [i for i in pending if i > self.idx] if not from_start else pending
        self.idx = (later or pending)[0]
        self.mode = "rank"

    @property
    def current(self):
        if self.mode == "rank" and 0 <= self.idx < len(self.cards):
            return self.cards[self.idx]
        return None

    def card_at(self, x: float, y: float):
        for i, c in enumerate(self.cards):
            if point_in_quad((x, y), c["quad"]):
                return i
        return None

    # ------------------------------------------------------------- input
    def key(self, ch: str) -> None:
        if ch == "esc":
            self.result = "quit"
            return
        if self.mode == "manual":
            if ch in ("m", "b"):
                self.clicks = []
                self.mode = self._prev_mode
            elif ch == "u" and self.clicks:
                self.clicks.pop()
            return
        if ch == "s":
            self.result = "skip"
            return
        if ch == "m":
            self._prev_mode, self.mode, self.clicks = self.mode, "manual", []
            return

        if self.mode == "rank":
            card = self.current
            if ch in RANK_KEYS:
                card["rank"], card["rejected"] = RANK_KEYS[ch], False
                self._advance()
            elif ch == "x":
                card["rejected"], card["rank"] = True, None
                self._advance()
            elif ch == "h":
                card["hand"] = "player" if card["hand"] == "dealer" else "dealer"
            elif ch == "b":
                self._back()
        elif self.mode == "review":
            if ch in ("enter", "space"):
                self.result = "save"
            elif ch == "b":
                self._back(last=True)
            elif ch.isdigit() and 1 <= int(ch) <= len(TAGS):
                self.tags ^= {TAGS[int(ch) - 1]}

    def _back(self, last: bool = False) -> None:
        if not self.cards:
            return
        target = len(self.cards) - 1 if last else max(0, self.idx - 1)
        self.idx = target
        self.cards[target]["rank"] = None
        self.cards[target]["rejected"] = False
        self.mode = "rank"

    def click(self, x: float, y: float) -> None:
        if self.mode == "manual":
            self.clicks.append((float(x), float(y)))
            if len(self.clicks) == 4:
                self.idx = self._add(self.clicks, "manual")
                self.clicks = []
                self.mode = "rank"
            return
        i = self.card_at(x, y)
        if i is not None:
            self.idx = i
            self.cards[i]["rank"] = None
            self.cards[i]["rejected"] = False
            self.mode = "rank"

    def right_click(self, x: float, y: float) -> None:
        i = self.card_at(x, y)
        if i is not None:
            c = self.cards[i]
            c["hand"] = "player" if c["hand"] == "dealer" else "dealer"

    # ------------------------------------------------------------ output
    def to_label(self, image_name: str) -> dict:
        cards = [{"quad": [[round(float(x), 1), round(float(y), 1)] for x, y in c["quad"]],
                  "rank": c["rank"], "hand": c["hand"], "source": c["source"]}
                 for c in self.cards if not c["rejected"] and c["rank"] in RANKS]
        return {"image": image_name, "width": int(self.w), "height": int(self.h),
                "tags": sorted(self.tags), "cards": cards}


# ------------------------------------------------------------------ drawing

PANEL_W = 330
_HAND_COLOUR = {"dealer": (60, 60, 230), "player": (230, 150, 40)}


def display_scale(image_shape, max_w: int, max_h: int) -> float:
    h, w = image_shape[:2]
    return min(1.0, (max_w - PANEL_W) / w, max_h / h)


def render(bgr: np.ndarray, sess: LabelSession, cfg: Config, title: str = "",
           max_w: int = 1500, max_h: int = 880) -> np.ndarray:
    s = display_scale(bgr.shape, max_w, max_h)
    view = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr.copy()

    split_y = round(cfg.dealer_split_frac * bgr.shape[0] * s)
    cv2.line(view, (0, split_y), (view.shape[1], split_y), (120, 120, 120), 1, cv2.LINE_AA)

    for i, c in enumerate(sess.cards):
        pts = (c["quad"] * s).astype(np.int32).reshape(-1, 1, 2)
        if c["rejected"]:
            cv2.polylines(view, [pts], True, (110, 110, 110), 1, cv2.LINE_AA)
            continue
        is_cur = sess.mode == "rank" and i == sess.idx
        colour = (0, 255, 255) if is_cur else _HAND_COLOUR[c["hand"]]
        cv2.polylines(view, [pts], True, colour, 4 if is_cur else 2, cv2.LINE_AA)
        text = f"{c['rank'] or '?'} {c['hand'][0].upper()}"
        x, y = (c["quad"].mean(axis=0) * s).astype(int)
        cv2.rectangle(view, (x - 34, y - 22), (x + 34, y + 8), (0, 0, 0), -1)
        cv2.putText(view, text, (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    for (x, y) in sess.clicks:
        cv2.circle(view, (round(x * s), round(y * s)), 6, (0, 255, 0), -1)

    panel_h = max(view.shape[0], 720)
    canvas = np.full((panel_h, view.shape[1] + PANEL_W, 3), 30, np.uint8)
    canvas[:view.shape[0], :view.shape[1]] = view
    px = view.shape[1] + 14
    y = 28

    def put(text, colour=(230, 230, 230), scale=0.55, dy=24):
        nonlocal y
        cv2.putText(canvas, text, (px, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
        y += dy

    if title:
        put(title[:34], (255, 255, 255), 0.6, 30)
    put(f"mode: {sess.mode}", (0, 255, 255), 0.65, 30)

    cur = sess.current
    if cur is not None:
        card = warp_card(bgr, cur["quad"], 160, 240)
        canvas[y:y + 240, px:px + 160] = card
        y += 262
        put(f"hand: {cur['hand']}", _HAND_COLOUR[cur["hand"]], 0.6, 28)
    elif sess.mode == "review":
        n = sum(1 for c in sess.cards if not c["rejected"] and c["rank"])
        put(f"{n} cards labelled", dy=26)
        for i, t in enumerate(TAGS):
            on = t in sess.tags
            put(f"[{'x' if on else ' '}] {i + 1} {t}", (0, 220, 0) if on else (170, 170, 170))
        y += 8
    elif sess.mode == "manual":
        put(f"corner {len(sess.clicks) + 1} of 4", dy=30)

    y += 6
    for line in HELP[sess.mode]:
        put(line, (170, 170, 170), 0.5, 21)
    return canvas
