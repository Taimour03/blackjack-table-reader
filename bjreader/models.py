"""One interface over the three rank classifiers, plus saving and loading.

Every model turns a RankSymbol into a score per rank (larger is better).
A card has two rank indices (top-left and bottom-right), so classify_card
uses whichever readable corner gives the more confident answer.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from .classifiers import BayesGaussianClassifier, MinDistanceClassifier, Standardizer
from .config import RANKS, Config
from .features import describe

MODEL_NAMES = ("mindist", "bayes", "cnn")


class ClassicalRankModel:
    def __init__(self, clf, scaler: Standardizer, cfg: Config, groups=None):
        self.clf, self.scaler = clf, scaler
        self.groups = tuple(groups or cfg.feature_groups)
        self.cfg = cfg
        self.name = clf.kind

    def features(self, symbol) -> np.ndarray:
        return describe(symbol.mask, self.cfg, self.groups)

    def scores(self, symbol):
        if not symbol.ok:
            return None
        x = self.scaler.transform(self.features(symbol)[None, :])
        return self.clf.decision(x)[0]

    def save(self, path) -> None:
        np.savez(path, kind=self.clf.kind, groups=np.array(self.groups),
                 mask_norm_h=self.cfg.mask_norm_h, fd_points=self.cfg.fd_points,
                 fd_count=self.cfg.fd_count, hu_scaling=self.cfg.hu_scaling,
                 **self.scaler.state(), **self.clf.state())

    @classmethod
    def load(cls, path, cfg: Config) -> "ClassicalRankModel":
        d = np.load(path, allow_pickle=False)
        kind = str(d["kind"])
        clf = (MinDistanceClassifier if kind == "mindist"
               else BayesGaussianClassifier).from_state(d)
        cfg = replace(cfg, mask_norm_h=int(d["mask_norm_h"]),
                      fd_points=int(d["fd_points"]), fd_count=int(d["fd_count"]),
                      hu_scaling=str(d["hu_scaling"]))
        return cls(clf, Standardizer.from_state(d), cfg, [str(g) for g in d["groups"]])


class CnnRankModel:
    name = "cnn"

    def __init__(self, net):
        self.net = net

    def scores(self, symbol):
        if not symbol.ok:
            return None
        from .cnn import cnn_log_probs
        return cnn_log_probs(self.net, symbol.norm[None])[0]

    def save(self, path) -> None:
        import torch
        torch.save({"state": self.net.state_dict(), "ranks": RANKS,
                    "size": self.net.size}, path)

    @classmethod
    def load(cls, path, cfg: Config) -> "CnnRankModel":
        from .cnn import RankNet, require_torch
        require_torch()
        import torch
        blob = torch.load(path, map_location="cpu")
        net = RankNet(len(RANKS), int(blob.get("size", cfg.norm_size)))
        net.load_state_dict(blob["state"])
        net.eval()
        return cls(net)


def model_path(models_dir, name: str) -> Path:
    return Path(models_dir) / ("cnn.pt" if name == "cnn" else f"{name}.npz")


def load_model(name: str, models_dir, cfg: Config):
    path = model_path(models_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train it first: python tools/train.py {name}")
    return CnnRankModel.load(path, cfg) if name == "cnn" else ClassicalRankModel.load(path, cfg)


def classify_card(model, symbols: dict, combine: str = "best"):
    """Returns (rank or None, confidence in 0..1, score vector or None).

    combine="best" trusts the corner whose winning score is highest. For the
    minimum distance classifier that is the corner lying closest to any class
    mean, so a corner ruined by glare (far from every class) is ignored.
    combine="mean" averages the corners instead.
    """
    valid = [s for s in (model.scores(sym) for sym in symbols.values()) if s is not None]
    if not valid:
        return None, 0.0, None
    stacked = np.vstack(valid)
    stacked = np.where(np.isfinite(stacked), stacked, -1e9)
    if combine == "mean":
        scores = stacked.mean(axis=0)
    else:
        scores = stacked[int(stacked.max(axis=1).argmax())]
    z = scores - scores.max()
    p = np.exp(z) / np.exp(z).sum()
    k = int(scores.argmax())
    return RANKS[k], float(p[k]), scores
