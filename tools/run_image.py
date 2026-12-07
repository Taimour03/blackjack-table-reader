#!/usr/bin/env python3
"""Read one photo and print the hands and the recommended move.

    python tools/run_image.py photo.jpg --ws data --model bayes
    python tools/run_image.py photo.jpg --debug       also save the stage images

Without a trained model (or with --model none) it still runs the detection
stages, which is what you want while tuning the segmentation.
"""
import argparse
from pathlib import Path

import cv2

import _path  # noqa: F401
from bjreader.config import load_config
from bjreader.dataset import Workspace, read_image
from bjreader.hands import describe_total
from bjreader.models import load_model, model_path
from bjreader.pipeline import card_strip, debug_panels, draw_overlay, read_table


class NoModel:
    name = "none"

    def scores(self, symbol):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--ws", default="data")
    ap.add_argument("--model", default="bayes", choices=["mindist", "bayes", "cnn", "none"])
    ap.add_argument("--out", default="", help="annotated image path (default: <ws>/results/run/<name>_read.jpg)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    if args.model != "none" and model_path(ws.models, args.model).exists():
        model = load_model(args.model, ws.models, cfg)
    else:
        if args.model != "none":
            print(f"note: {args.model} is not trained yet, running detection only")
        model = NoModel()

    bgr = read_image(args.image)
    res = read_table(bgr, model, cfg)

    print(f"cards found: {len(res.cards)}")
    for c in res.cards:
        print(f"  {c.hand:6s} {c.rank or '?':>2s}  confidence {c.confidence:.2f}")
    print(f"dealer: {' '.join(r or '?' for r in res.dealer) or '-'}  = {describe_total([r for r in res.dealer if r])}")
    print(f"player: {' '.join(r or '?' for r in res.player) or '-'}  = {describe_total([r for r in res.player if r])}")
    print(f"move:   {res.recommendation.get('text', '-')}")
    for note in dict.fromkeys(res.notes):
        print(f"note: {note}")

    src = Path(args.image)
    out = Path(args.out) if args.out else ws.results / "run" / f"{src.stem}_read.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_overlay(bgr, res))
    print(f"wrote {out}")
    if args.debug:
        cv2.imwrite(str(out.with_name(src.stem + "_stages.jpg")), debug_panels(res))
        strip = card_strip(res, cfg)
        if strip is not None:
            cv2.imwrite(str(out.with_name(src.stem + "_cards.jpg")), strip)
        print(f"wrote stage images to {out.parent}")

if __name__ == "__main__":
    main()
