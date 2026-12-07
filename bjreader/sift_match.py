"""SIFT matching for the face cards (J, Q, K).

Reference cards come from the training photos. A query card is matched
against every reference with the ratio test, and the rank whose best
reference has the most good matches wins.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


class SiftFaceMatcher:
    def __init__(self, ratio: float = 0.75, min_matches: int = 8):
        self.ratio = ratio
        self.min_matches = min_matches
        self.refs = []                      # list of (rank, descriptors)
        self._sift = cv2.SIFT_create()
        self._bf = cv2.BFMatcher(cv2.NORM_L2)

    def describe(self, card: np.ndarray):
        """SIFT descriptors of the artwork in the middle of the card.

        The corner indices are masked out so this tests the artwork itself,
        not the rank letter that the other classifiers already use.
        """
        gray = _gray(card)
        h, w = gray.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        mask[int(0.08 * h):int(0.92 * h), int(0.20 * w):int(0.80 * w)] = 255
        _, des = self._sift.detectAndCompute(gray, mask)
        return des

    def fit(self, cards, ranks) -> "SiftFaceMatcher":
        self.refs = []
        for card, rank in zip(cards, ranks):
            des = self.describe(card)
            if des is not None and len(des) >= 2:
                self.refs.append((rank, des.astype(np.float32)))
        return self

    def match_counts(self, card: np.ndarray) -> dict:
        """Best good-match count per rank."""
        des = self.describe(card)
        counts = {}
        if des is None or len(des) < 2:
            return counts
        for rank, ref in self.refs:
            pairs = self._bf.knnMatch(des, ref, k=2)
            good = sum(1 for p in pairs
                       if len(p) == 2 and p[0].distance < self.ratio * p[1].distance)
            counts[rank] = max(counts.get(rank, 0), good)
        return counts

    def predict(self, card: np.ndarray):
        """Returns (rank or None, good match count, counts per rank)."""
        counts = self.match_counts(card)
        if not counts:
            return None, 0, counts
        rank = max(counts, key=counts.get)
        if counts[rank] < self.min_matches:
            return None, counts[rank], counts
        return rank, counts[rank], counts

    def save(self, path) -> None:
        arrays = {f"des_{i}": d for i, (_, d) in enumerate(self.refs)}
        np.savez_compressed(path, ranks=np.array([r for r, _ in self.refs]),
                            ratio=self.ratio, min_matches=self.min_matches, **arrays)

    @classmethod
    def load(cls, path) -> "SiftFaceMatcher":
        d = np.load(path, allow_pickle=False)
        m = cls(float(d["ratio"]), int(d["min_matches"]))
        m.refs = [(str(r), d[f"des_{i}"]) for i, r in enumerate(d["ranks"])]
        return m
