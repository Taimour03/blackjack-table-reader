"""Dataset layout, label files and the train/test split.

A workspace folder holds everything for one dataset:

    <ws>/raw/            photos
    <ws>/labels/         one JSON per photo (written by tools/label_tool.py)
    <ws>/split.json      which photos are train and which are test
    <ws>/config.json     optional overrides of bjreader.config.Config
    <ws>/derived/        crops and feature tables (rebuilt by tools/build_crops.py)
    <ws>/models/         trained classifiers
    <ws>/results/        evaluation output

Label file:

    {"image": "IMG_0042.jpg", "width": 4032, "height": 3024,
     "tags": ["glare"],
     "cards": [{"quad": [[x, y], [x, y], [x, y], [x, y]],
                "rank": "K", "hand": "dealer", "source": "auto"}]}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import HANDS, RANKS, TAGS

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Workspace:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)

    @property
    def raw(self) -> Path: return self.root / "raw"
    @property
    def labels(self) -> Path: return self.root / "labels"
    @property
    def split(self) -> Path: return self.root / "split.json"
    @property
    def derived(self) -> Path: return self.root / "derived"
    @property
    def models(self) -> Path: return self.root / "models"
    @property
    def results(self) -> Path: return self.root / "results"

    def images(self) -> list:
        if not self.raw.exists():
            return []
        return sorted(p for p in self.raw.iterdir() if p.suffix.lower() in IMAGE_EXT)

    def label_path(self, stem: str) -> Path:
        return self.labels / f"{stem}.json"

    def image_path(self, stem: str) -> Path | None:
        for p in self.images():
            if p.stem == stem:
                return p
        return None


def read_image(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"could not read image {path}")
    return img


def validate_label(label: dict) -> list:
    """Return a list of problems (empty if the label is fine)."""
    problems = []
    for t in label.get("tags", []):
        if t not in TAGS:
            problems.append(f"unknown tag {t!r}")
    for i, c in enumerate(label.get("cards", [])):
        if c.get("rank") not in RANKS:
            problems.append(f"card {i}: bad rank {c.get('rank')!r}")
        if c.get("hand") not in HANDS:
            problems.append(f"card {i}: bad hand {c.get('hand')!r}")
        q = np.asarray(c.get("quad", []), dtype=np.float64)
        if q.shape != (4, 2):
            problems.append(f"card {i}: quad must be 4 points")
    return problems


def save_label(ws: Workspace, stem: str, label: dict) -> None:
    problems = validate_label(label)
    if problems:
        raise ValueError(f"{stem}: " + "; ".join(problems))
    ws.labels.mkdir(parents=True, exist_ok=True)
    ws.label_path(stem).write_text(json.dumps(label, indent=1))


def load_label(ws: Workspace, stem: str) -> dict | None:
    p = ws.label_path(stem)
    return json.loads(p.read_text()) if p.exists() else None


def labelled_stems(ws: Workspace) -> list:
    return [p.stem for p in ws.images() if ws.label_path(p.stem).exists()]


def card_quad(card: dict) -> np.ndarray:
    return np.asarray(card["quad"], dtype=np.float32)


# ------------------------------------------------------------------ split

def make_split(stems, test_frac: float = 0.3, seed: int = 467) -> dict:
    """Random split BY PHOTO. Every crop from a photo lands on the same side,
    so the test set never shares a photo with the training set."""
    stems = sorted(stems)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(stems))
    n_test = max(1, round(test_frac * len(stems))) if len(stems) > 1 else 0
    test = sorted(stems[i] for i in order[:n_test])
    train = sorted(stems[i] for i in order[n_test:])
    return {"seed": seed, "test_frac": test_frac, "train": train, "test": test}


def load_split(ws: Workspace) -> dict:
    if not ws.split.exists():
        raise FileNotFoundError(f"{ws.split} not found. Run: python tools/make_split.py --ws {ws.root}")
    return json.loads(ws.split.read_text())


def rank_counts(ws: Workspace, stems) -> dict:
    counts = {r: 0 for r in RANKS}
    for s in stems:
        label = load_label(ws, s)
        for c in (label or {}).get("cards", []):
            counts[c["rank"]] += 1
    return counts
