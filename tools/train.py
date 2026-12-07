#!/usr/bin/env python3
"""Train the rank classifiers on the TRAIN split only.

    python tools/train.py all --ws data
    python tools/train.py mindist bayes --groups hu,shape,fourier
    python tools/train.py bayes --cov pooled --shrinkage 0.1
    python tools/train.py cnn --epochs 80
    python tools/train.py sift

For the two classical classifiers it also prints a cross-validated accuracy
(folds are made by photo). Use that number, not the test set, when choosing
feature groups or settings.
"""
import argparse
import json

import cv2
import numpy as np

import _path  # noqa: F401
from bjreader.classifiers import (BayesGaussianClassifier, MinDistanceClassifier,
                                  Standardizer, group_kfold)
from bjreader.config import FACE_RANKS, FEATURE_GROUPS, RANKS, load_config
from bjreader.dataset import Workspace
from bjreader.models import ClassicalRankModel, CnnRankModel, model_path
from bjreader.sift_match import SiftFaceMatcher


def select_columns(data, groups) -> np.ndarray:
    lookup = {str(g): tuple(s) for g, s in zip(data["group_names"], data["group_slices"])}
    cols = []
    for g in groups:
        a, b = lookup[g]
        cols += list(range(a, b))
    return data["X"][:, cols]


def make_clf(kind: str, args):
    if kind == "mindist":
        return MinDistanceClassifier()
    return BayesGaussianClassifier(args.cov, args.shrinkage)


def cross_validate(kind, X, y, groups, args, k: int = 5) -> float:
    correct = total = 0
    for tr, va in group_kfold(groups, k, seed=467):
        sc = Standardizer().fit(X[tr])
        clf = make_clf(kind, args).fit(sc.transform(X[tr]), y[tr], len(RANKS))
        correct += int((clf.predict(sc.transform(X[va])) == y[va]).sum())
        total += len(va)
    return correct / max(1, total)


def train_classical(kind, data, groups, cfg, ws, args) -> dict:
    X, y = select_columns(data, groups), data["y"]
    cv = cross_validate(kind, X, y, data["groups"], args)
    sc = Standardizer().fit(X)
    clf = make_clf(kind, args).fit(sc.transform(X), y, len(RANKS))
    train_acc = float((clf.predict(sc.transform(X)) == y).mean())
    ClassicalRankModel(clf, sc, cfg, groups).save(model_path(ws.models, kind))
    extra = f"  cov={args.cov} shrinkage={args.shrinkage}" if kind == "bayes" else ""
    print(f"{kind:8s} features={X.shape[1]:2d} ({','.join(groups)}){extra}")
    print(f"         train accuracy {train_acc:.3f}   cross-validated accuracy {cv:.3f}")
    return {"train_acc": train_acc, "cv_acc": cv, "groups": list(groups)}


def train_cnn_model(data, ws, args):
    from bjreader.cnn import HAVE_TORCH, train_cnn
    if not HAVE_TORCH:
        print("cnn      skipped: PyTorch is not installed (pip install torch)")
        return None
    print(f"cnn      training on {len(data['y'])} crops for {args.epochs} epochs")
    net, history = train_cnn(data["norm"], data["y"], data["groups"], len(RANKS),
                             epochs=args.epochs)
    CnnRankModel(net).save(model_path(ws.models, "cnn"))
    best = max(h["val_acc"] for h in history)
    print(f"         best validation accuracy {best:.3f}")
    (ws.models / "cnn_history.json").write_text(json.dumps(history, indent=1))
    return {"val_acc": best, "epochs": args.epochs}


def train_sift(ws, args):
    cards, ranks = [], []
    for rank in FACE_RANKS:
        folder = ws.derived / "cards" / "train" / rank
        files = sorted(folder.glob("*.jpg")) if folder.exists() else []
        for f in files[:args.sift_refs]:
            cards.append(cv2.imread(str(f)))
            ranks.append(rank)
    if not cards:
        print("sift     skipped: no face cards in the training split")
        return None
    m = SiftFaceMatcher().fit(cards, ranks)
    m.save(ws.models / "sift_faces.npz")
    print(f"sift     {len(m.refs)} reference cards ({', '.join(f'{r}:{ranks.count(r)}' for r in FACE_RANKS)})")
    return {"refs": len(m.refs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("models", nargs="+", choices=["all", "mindist", "bayes", "cnn", "sift"])
    ap.add_argument("--ws", default="data")
    ap.add_argument("--groups", default="", help=f"comma separated, from {','.join(FEATURE_GROUPS)}")
    ap.add_argument("--cov", default="full", choices=["full", "pooled", "diag"])
    ap.add_argument("--shrinkage", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--sift-refs", type=int, default=12, help="reference cards per face rank")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    path = ws.derived / "train.npz"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python tools/build_crops.py --ws {ws.root}")
    data = np.load(path, allow_pickle=False)
    groups = tuple(g for g in args.groups.split(",") if g) or cfg.feature_groups
    wanted = ["mindist", "bayes", "cnn", "sift"] if "all" in args.models else args.models
    ws.models.mkdir(parents=True, exist_ok=True)

    counts = np.bincount(data["y"], minlength=len(RANKS))
    print(f"{len(data['y'])} training crops from {len(np.unique(data['groups']))} photos")
    if counts.min() < 10:
        print("note: some ranks have fewer than 10 crops: "
              + ", ".join(f"{r}:{c}" for r, c in zip(RANKS, counts) if c < 10))

    log = {}
    for name in wanted:
        if name in ("mindist", "bayes"):
            log[name] = train_classical(name, data, groups, cfg, ws, args)
        elif name == "cnn":
            log[name] = train_cnn_model(data, ws, args)
        elif name == "sift":
            log[name] = train_sift(ws, args)
    prev = {}
    log_path = ws.models / "train_log.json"
    if log_path.exists():
        prev = json.loads(log_path.read_text())
    prev.update({k: v for k, v in log.items() if v})
    log_path.write_text(json.dumps(prev, indent=1))
    print(f"models saved in {ws.models}")


if __name__ == "__main__":
    main()
