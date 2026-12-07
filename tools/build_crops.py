#!/usr/bin/env python3
"""Cut rank crops and compute descriptors from the LABELLED card outlines.

    python tools/build_crops.py --ws data

Uses the outline stored in each label (not a fresh detection), so classifier
training does not depend on how well the detector did. Writes, per split:

    <ws>/derived/<split>.npz           descriptors, CNN crops, labels, photo ids
    <ws>/derived/cards/<split>/<rank>/ rectified cards (SIFT references)
    <ws>/derived/montage_<split>.png   every rank crop, one row per rank

Look at the montage before training: a crop in the wrong row is a labelling
mistake, and an ugly crop shows where the corner extraction struggles.
"""
import argparse

import cv2
import numpy as np

import _path  # noqa: F401
from bjreader.config import FEATURE_GROUPS, RANKS, load_config
from bjreader.dataset import Workspace, card_quad, load_label, load_split, read_image
from bjreader.features import describe, feature_names
from bjreader.pipeline import read_card


def montage(norms, labels, per_row: int = 24, cell: int = 40) -> np.ndarray:
    rows = []
    for k, rank in enumerate(RANKS):
        row = np.full((cell, 60 + per_row * cell), 20, np.uint8)
        cv2.putText(row, rank, (6, cell - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2, cv2.LINE_AA)
        for j, img in enumerate([n for n, y in zip(norms, labels) if y == k][:per_row]):
            row[:, 60 + j * cell:60 + (j + 1) * cell] = cv2.resize(img, (cell, cell),
                                                                   interpolation=cv2.INTER_NEAREST)
        rows.append(row)
    return np.vstack(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    split = load_split(ws)
    names = feature_names(cfg, FEATURE_GROUPS)
    slices, start = {}, 0
    for g in FEATURE_GROUPS:
        n = len(feature_names(cfg, (g,)))
        slices[g] = (start, start + n)
        start += n

    for part in ("train", "test"):
        X, norms, y, groups, corners = [], [], [], [], []
        unreadable = {r: 0 for r in RANKS}
        n_cards = 0
        for stem in split[part]:
            label = load_label(ws, stem)
            path = ws.image_path(stem)
            if label is None or path is None:
                print(f"  warning: {stem} is in the split but has no photo or label")
                continue
            bgr = read_image(path)
            for i, card in enumerate(label["cards"]):
                n_cards += 1
                rank = card["rank"]
                warped, symbols = read_card(bgr, card_quad(card), cfg)
                out = ws.derived / "cards" / part / rank
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / f"{stem}_{i}.jpg"), warped)
                if not any(s.ok for s in symbols.values()):
                    unreadable[rank] += 1
                for corner, sym in symbols.items():
                    if not sym.ok:
                        continue
                    X.append(describe(sym.mask, cfg, FEATURE_GROUPS))
                    norms.append(sym.norm)
                    y.append(RANKS.index(rank))
                    groups.append(stem)
                    corners.append(corner)

        ws.derived.mkdir(parents=True, exist_ok=True)
        if not X:
            print(f"{part}: no readable rank crops")
            continue
        np.savez_compressed(
            ws.derived / f"{part}.npz",
            X=np.vstack(X), norm=np.stack(norms), y=np.array(y), groups=np.array(groups),
            corners=np.array(corners), feature_names=np.array(names),
            group_names=np.array(list(slices)), group_slices=np.array(list(slices.values())))
        cv2.imwrite(str(ws.derived / f"montage_{part}.png"), montage(norms, y))
        counts = np.bincount(y, minlength=len(RANKS))
        print(f"{part}: {n_cards} cards, {len(y)} rank crops")
        print("  crops per rank  " + " ".join(f"{r}:{c}" for r, c in zip(RANKS, counts)))
        bad = {r: c for r, c in unreadable.items() if c}
        if bad:
            print(f"  cards with no readable corner: {bad}")
    print(f"wrote {ws.derived}")


if __name__ == "__main__":
    main()
