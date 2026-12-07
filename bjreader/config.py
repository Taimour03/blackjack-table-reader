"""Central configuration.

Every tunable number in the pipeline lives here, so an experiment is fully
described by one Config (saved next to the results it produced).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
FACE_RANKS = ["J", "Q", "K"]
HANDS = ["dealer", "player"]
# Capture-condition tags used for the failure analysis in the report.
TAGS = ["glare", "steep", "overlap", "dim", "shadow", "far"]
FEATURE_GROUPS = ("hu", "shape", "fourier", "topology", "position")


@dataclass
class Config:
    # ---- Stage 1: segmentation (thresholding + morphology) ----
    work_long_side: int = 1600        # photos are resized to this before segmentation
    blur_ksize: int = 5               # Gaussian blur before thresholding (odd)
    cards_brighter: bool = True       # False if the surface is lighter than the cards
    tophat_correction: bool = False   # flatten uneven lighting with a top-hat first
    tophat_scale: float = 0.25        # background is estimated on a downsized copy
    tophat_ksize_frac: float = 0.45   # SE size / short image side (must exceed a card)
    open_ksize: int = 5               # opening removes specks and thin glints
    close_ksize: int = 7              # closing bridges small breaks in a card region
    min_area_frac: float = 0.003      # blob area limits as a fraction of the image
    max_area_frac: float = 0.40
    min_solidity: float = 0.92        # area / convex hull area (overlaps score low)
    min_rectangularity: float = 0.78  # area / minimum-area rectangle area
    max_aspect: float = 2.8           # long side / short side of that rectangle

    # ---- Stage 2: corners and perspective correction ----
    card_w: int = 200                 # rectified card size in pixels
    card_h: int = 300
    refine_corners: bool = True       # fit a line to each side and intersect them

    # ---- Stage 3: rank symbol crop ----
    corner_w_frac: float = 0.18       # corner window as a fraction of the card
    corner_h_frac: float = 0.30
    corner_inset_frac: float = 0.015  # skip the very edge of the card
    symbol_min_area_frac: float = 0.006   # of the corner window; smaller is noise
    rank_min_h_frac: float = 0.14     # a rank must be at least this tall (of window)
    min_contrast: int = 40            # below this the corner is washed out (glare)
    norm_size: int = 32               # CNN input size

    # ---- Stage 4: descriptors ----
    feature_groups: tuple = FEATURE_GROUPS
    hu_scaling: str = "root"          # "root" or "log", see features.hu_moments
    mask_norm_h: int = 64             # masks are resized to this height before measuring
    fd_points: int = 64               # boundary is resampled to this many points
    fd_count: int = 8                 # Fourier descriptor pairs kept

    # ---- Stage 6: hands ----
    hand_rule: str = "split_y"        # dealer cards sit above the split line
    dealer_split_frac: float = 0.5    # split line as a fraction of image height

    def to_dict(self) -> dict:
        d = asdict(self)
        d["feature_groups"] = list(self.feature_groups)
        return d

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in known}
        if "feature_groups" in clean:
            clean["feature_groups"] = tuple(clean["feature_groups"])
        return cls(**clean)

    @classmethod
    def load(cls, path) -> "Config":
        return cls.from_dict(json.loads(Path(path).read_text()))


def load_config(ws) -> Config:
    """Use <workspace>/config.json when it exists, otherwise the defaults."""
    p = Path(ws) / "config.json"
    return Config.load(p) if p.exists() else Config()
