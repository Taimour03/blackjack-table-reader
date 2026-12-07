"""Helpers for the live webcam mode (tools/live.py).

A single frame is read exactly like a photo. What video adds is:

  steadiness  frames with motion (a hand dealing a card, motion blur) are
              skipped, because reading them gives garbage
  tracking    a card found near where a card was in the previous frames is
              treated as the same card
  voting      each tracked card keeps its last few rank readings and reports
              the most common one, so a single bad frame does not flip it

No window or camera code lives here, so it can be unit tested.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np


def small_gray(frame: np.ndarray, width: int = 160) -> np.ndarray:
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    g = cv2.resize(g, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (5, 5), 0)


def motion_score(prev_small, cur_small) -> float:
    """Fraction of (downsized) pixels that changed noticeably between frames."""
    if prev_small is None or prev_small.shape != cur_small.shape:
        return 1.0
    return float((cv2.absdiff(prev_small, cur_small) > 18).mean())


class SteadyDetector:
    """The scene counts as steady after `need` consecutive quiet frames."""

    def __init__(self, max_motion: float = 0.004, need: int = 3):
        self.max_motion, self.need = max_motion, need
        self.prev, self.quiet, self.score = None, 0, 1.0

    def update(self, frame: np.ndarray) -> bool:
        cur = small_gray(frame)
        self.score = motion_score(self.prev, cur)
        self.prev = cur
        self.quiet = self.quiet + 1 if self.score <= self.max_motion else 0
        return self.quiet >= self.need


@dataclass
class Track:
    quad: np.ndarray
    votes: deque
    missed: int = 0
    hits: int = 1
    last_conf: float = 0.0
    ident: int = 0

    @property
    def centroid(self) -> np.ndarray:
        return self.quad.mean(axis=0)

    @property
    def size(self) -> float:
        """Short side of the card in pixels."""
        q = self.quad
        return float(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1])))

    def voted(self):
        """(rank or None, share of the votes it got)."""
        ranks = [r for r in self.votes if r is not None]
        if not ranks:
            return None, 0.0
        counts = Counter(ranks)
        best = max(counts.values())
        # On a tie the most recent reading wins.
        winner = next(r for r in reversed(ranks) if counts[r] == best)
        return winner, best / len(self.votes)


@dataclass
class CardTracker:
    window: int = 9          # readings kept per card
    max_missed: int = 4      # steady frames a card may go unseen before it is dropped
    min_hits: int = 2        # frames a card must be seen before it is reported
    tracks: list = field(default_factory=list)
    _next_id: int = 0

    def update(self, readings) -> list:
        """readings: list of (quad, rank or None, confidence) for one steady frame.

        Returns the tracks that are currently confirmed.
        """
        unmatched = list(range(len(readings)))
        for t in self.tracks:
            best, best_d = None, 0.6 * max(t.size, 1.0)
            for i in unmatched:
                d = float(np.linalg.norm(readings[i][0].mean(axis=0) - t.centroid))
                if d < best_d:
                    best, best_d = i, d
            if best is None:
                t.missed += 1
                continue
            quad, rank, conf = readings[best]
            unmatched.remove(best)
            t.quad, t.missed, t.last_conf = quad, 0, conf
            t.hits += 1
            t.votes.append(rank)
        for i in unmatched:
            quad, rank, conf = readings[i]
            self.tracks.append(Track(quad, deque([rank], maxlen=self.window),
                                     last_conf=conf, ident=self._next_id))
            self._next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return self.confirmed()

    def confirmed(self) -> list:
        return [t for t in self.tracks if t.hits >= self.min_hits and t.missed == 0]

    def reset(self) -> None:
        self.tracks = []
