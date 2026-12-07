#!/usr/bin/env python3
"""Read the table live from a webcam.

    python tools/live.py --ws data --model bayes
    python tools/live.py --camera 1 --width 1920 --height 1080
    python tools/live.py --camera clip.mp4          a video file works too
    python tools/live.py --model none               detection only, for setup

Keys (click the video window first):
    space / c   save the current clean frame to <ws>/raw/ (for the dataset)
    d           show or hide the segmentation stage view
    r           forget the tracked cards and start again
    p           pause
    q / esc     quit

Frames with motion in them are skipped. Each card's rank is the majority vote
of its last few readings. The saved stills are the raw camera frames, with no
overlay, so they can be labelled and used like any other photo.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import _path  # noqa: F401
from bjreader.config import load_config
from bjreader.dataset import Workspace
from bjreader.hands import assign_hand
from bjreader.live import CardTracker, SteadyDetector
from bjreader.models import classify_card, load_model, model_path
from bjreader.pipeline import (CardResult, TableResult, debug_panels, detect_cards,
                               draw_overlay, read_card, summarise_hands)

WIN = "blackjack reader (live)"
SMALL_CARD_PX = 150


class NoModel:
    name = "none"

    def scores(self, symbol):
        return None


def open_camera(source: str, width: int, height: int):
    cap = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(
            f"could not open camera {source!r}. Check that the webcam is passed through to "
            "the VM (ls /dev/video*), that no other program is using it, and try --camera 1.")
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def fit_to_screen(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    s = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def status_bar(view: np.ndarray, text: str, colour) -> None:
    h = view.shape[0]
    s = max(1.0, max(view.shape[:2]) / 1200.0)
    cv2.rectangle(view, (0, h - round(34 * s)), (view.shape[1], h), (0, 0, 0), -1)
    cv2.putText(view, text, (round(12 * s), h - round(10 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.65 * s, colour, max(1, round(1.6 * s)), cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data")
    ap.add_argument("--model", default="bayes", choices=["mindist", "bayes", "cnn", "none"])
    ap.add_argument("--camera", default="0", help="camera index, or a video file path")
    ap.add_argument("--width", type=int, default=1920, help="resolution to ask the camera for")
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--votes", type=int, default=9, help="readings kept per card for the vote")
    ap.add_argument("--max-motion", type=float, default=0.004,
                    help="fraction of changed pixels above which a frame is skipped")
    ap.add_argument("--max-w", type=int, default=1500, help="window size limit")
    ap.add_argument("--max-h", type=int, default=880)
    ap.add_argument("--record", default="", help="also write the annotated video to this file")
    ap.add_argument("--no-window", action="store_true", help="for testing: run without a display")
    ap.add_argument("--max-frames", type=int, default=0, help="for testing: stop after N frames")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    if args.model != "none" and model_path(ws.models, args.model).exists():
        model = load_model(args.model, ws.models, cfg)
    else:
        if args.model != "none":
            print(f"note: {args.model} is not trained yet, showing detection only")
        model = NoModel()

    cap = open_camera(args.camera, args.width, args.height)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("the camera opened but returned no frame")
    print(f"camera frame size: {frame.shape[1]} x {frame.shape[0]}")

    steady = SteadyDetector(args.max_motion)
    tracker = CardTracker(window=args.votes)
    writer = None
    show_stages = paused = False
    times = deque(maxlen=20)
    n_frames = n_read = n_saved = 0
    last = {"res": TableResult(), "summary": None, "small": None}
    if not args.no_window:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

    while ok:
        n_frames += 1
        is_steady = steady.update(frame)
        if is_steady and not paused:
            t0 = time.perf_counter()
            dets, seg = detect_cards(frame, cfg)
            readings = []
            for d in dets:
                _, symbols = read_card(frame, d.quad, cfg)
                rank, conf, _ = classify_card(model, symbols)
                readings.append((d.quad, rank, conf))
            tracks = tracker.update(readings)
            res = TableResult(seg=seg)
            h = frame.shape[0]
            for t in tracks:
                rank, share = t.voted()
                res.cards.append(CardResult(t.quad, None, {}, rank, share,
                                            assign_hand(t.centroid[1], h, cfg)))
            s = summarise_hands([(c.centroid, c.rank) for c in res.cards], h, cfg)
            res.dealer, res.player, res.recommendation = s["dealer"], s["player"], s["recommendation"]
            sizes = [t.size for t in tracks]
            last = {"res": res, "summary": s, "small": min(sizes) if sizes else None}
            times.append(time.perf_counter() - t0)
            n_read += 1

        view = draw_overlay(frame, last["res"])
        if show_stages and last["res"].seg is not None:
            view = debug_panels(last["res"])
        ms = 1000 * float(np.mean(times)) if times else 0.0
        if paused:
            text, colour = "paused (p to resume)", (0, 255, 255)
        elif not is_steady:
            text, colour = f"motion {100 * steady.score:.1f}%: waiting for a steady view", (0, 200, 255)
        elif last["small"] is not None and last["small"] < SMALL_CARD_PX:
            text, colour = (f"cards are only {last['small']:.0f} px wide: move the camera closer "
                            f"(aim for {SMALL_CARD_PX}+)"), (0, 140, 255)
        else:
            text, colour = f"steady   {ms:.0f} ms per read   saved {n_saved}", (120, 255, 120)
        status_bar(view, text, colour)

        if args.record and not show_stages:
            if writer is None:
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                         (view.shape[1], view.shape[0]))
            writer.write(view)

        key = ""
        if not args.no_window:
            cv2.imshow(WIN, fit_to_screen(view, args.max_w, args.max_h))
            k = cv2.waitKey(1) & 0xFF
            key = "esc" if k == 27 else "space" if k == 32 else chr(k).lower() if k < 128 else ""
        if key in ("q", "esc"):
            break
        if key in ("space", "c"):
            ws.raw.mkdir(parents=True, exist_ok=True)
            name = f"cam_{time.strftime('%Y%m%d_%H%M%S')}_{n_saved:03d}.jpg"
            cv2.imwrite(str(ws.raw / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_saved += 1
            print(f"saved {ws.raw / name}")
        elif key == "d":
            show_stages = not show_stages
        elif key == "r":
            tracker.reset()
            last = {"res": TableResult(), "summary": None, "small": None}
        elif key == "p":
            paused = not paused

        if args.max_frames and n_frames >= args.max_frames:
            break
        if not paused:
            ok, frame = cap.read()

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()
    s = last["summary"]
    print(f"{n_frames} frames, {n_read} read" + (f", {1000 * float(np.mean(times)):.0f} ms per read" if times else ""))
    if s:
        print(f"last reading: dealer {' '.join(r or '?' for r in s['dealer']) or '-'} ({s['dealer_total']})"
              f"   player {' '.join(r or '?' for r in s['player']) or '-'} ({s['player_total']})"
              f"   move: {s['recommendation'].get('text', '-')}")
    if n_saved:
        print(f"saved {n_saved} stills to {ws.raw}")


if __name__ == "__main__":
    main()
