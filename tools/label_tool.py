#!/usr/bin/env python3
"""Label photos with the keyboard.

    python tools/label_tool.py --ws data

For each unlabelled photo the detector proposes the cards. The current card is
outlined in yellow and shown rectified on the right. Press its rank and the
tool moves to the next card. When every card has a rank you get a review
screen where you can tag the photo (glare, steep, ...) and save.

Options:
    --redo      label again from scratch, even if a label file exists
    --edit      open existing labels for correction
    --only X    only photos whose file name contains X
"""
import argparse

import cv2

import _path  # noqa: F401
from bjreader.config import load_config
from bjreader.dataset import Workspace, load_label, read_image, save_label
from bjreader.labeling import PANEL_W, LabelSession, display_scale, render
from bjreader.pipeline import detect_cards

WIN = "label tool"


def decode(k: int) -> str:
    if k == 27:
        return "esc"
    if k in (10, 13):
        return "enter"
    if k == 32:
        return "space"
    return chr(k).lower() if 0 < k < 128 else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data", help="workspace folder (default: data)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--edit", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--max-w", type=int, default=1500, help="window width in pixels")
    ap.add_argument("--max-h", type=int, default=880, help="window height in pixels")
    ap.add_argument("--autokeys", default="", help="for testing: comma separated keys to replay")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    images = [p for p in ws.images() if args.only in p.name]
    if not images:
        raise SystemExit(f"no photos found in {ws.raw}")
    todo = [p for p in images if args.redo or args.edit or not ws.label_path(p.stem).exists()]
    print(f"{len(images)} photos, {len(images) - len(todo)} already labelled, {len(todo)} to do")
    if not todo:
        return

    auto = [k for k in args.autokeys.split(",") if k]
    state = {"sess": None, "scale": 1.0, "view_w": 0}

    def on_mouse(event, x, y, flags, param):
        sess = state["sess"]
        if sess is None or x >= state["view_w"]:
            return
        ix, iy = x / state["scale"], y / state["scale"]
        if event == cv2.EVENT_LBUTTONDOWN:
            sess.click(ix, iy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            sess.right_click(ix, iy)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    saved = 0
    for n, path in enumerate(todo, 1):
        bgr = read_image(path)
        existing = load_label(ws, path.stem) if args.edit else None
        quads = [] if existing else [d.quad for d in detect_cards(bgr, cfg)[0]]
        sess = LabelSession(bgr.shape, quads, cfg, existing)
        state["sess"] = sess
        state["scale"] = display_scale(bgr.shape, args.max_w, args.max_h)
        state["view_w"] = round(bgr.shape[1] * state["scale"])
        title = f"{n}/{len(todo)}  {path.name}"

        while sess.result is None:
            cv2.imshow(WIN, render(bgr, sess, cfg, title, args.max_w, args.max_h))
            if auto:
                cv2.waitKey(30)
                ch = auto.pop(0)
            else:
                ch = decode(cv2.waitKey(30) & 0xFF)
            if ch:
                sess.key(ch)

        if sess.result == "save":
            label = sess.to_label(path.name)
            save_label(ws, path.stem, label)
            saved += 1
            print(f"  saved {path.stem}: " + " ".join(f"{c['rank']}{c['hand'][0]}" for c in label["cards"])
                  + (f"  tags={label['tags']}" if label["tags"] else ""))
        elif sess.result == "quit":
            break
        else:
            print(f"  skipped {path.stem}")

    cv2.destroyAllWindows()
    print(f"saved {saved} label files to {ws.labels}")


if __name__ == "__main__":
    main()
