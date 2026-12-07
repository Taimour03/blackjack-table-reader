#!/usr/bin/env python3
"""Score the whole pipeline on a split.

    python tools/evaluate.py --ws data --split test
    python tools/evaluate.py --ws data --split train --models bayes

Reports, and writes to <ws>/results/<split>/:

  card detection rate      labelled cards that the detector found (IoU >= 0.5)
  per-rank accuracy        for each classifier, with a confusion matrix
                             "labelled outlines": classifier in isolation
                             "end to end": on the cards the detector found
  hand-total accuracy      dealer and player totals against the labels
  SIFT face-card accuracy  J, Q, K only
  breakdown by tag         glare, steep, overlap, ...
  failures.csv + overlays  every missed card, false detection, wrong rank and
                           wrong total, for the failure analysis

Keep the test split for the final numbers. Tune on train (or use the
cross-validated accuracy printed by tools/train.py).
"""
from __future__ import annotations

import argparse
import csv
import json

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import _path  # noqa: F401,E402
from bjreader.config import FACE_RANKS, RANKS, load_config  # noqa: E402
from bjreader.dataset import Workspace, card_quad, load_label, load_split, read_image  # noqa: E402
from bjreader.geometry import quad_iou  # noqa: E402
from bjreader.models import MODEL_NAMES, classify_card, load_model, model_path  # noqa: E402
from bjreader.pipeline import (TableResult, CardResult, detect_cards, draw_overlay,  # noqa: E402
                               read_card, summarise_hands)
from bjreader.hands import assign_hand  # noqa: E402
from bjreader.sift_match import SiftFaceMatcher  # noqa: E402

UNREAD = len(RANKS)                    # extra confusion-matrix column: no rank produced
COLS = RANKS + ["none"]


def match_detections(gt_quads, det_quads, thresh: float = 0.5):
    """Greedy one-to-one matching by IoU. Returns {gt_index: det_index}."""
    pairs = sorted(((quad_iou(g, d), i, j) for i, g in enumerate(gt_quads)
                    for j, d in enumerate(det_quads)), reverse=True)
    match, used = {}, set()
    for iou, i, j in pairs:
        if iou < thresh:
            break
        if i in match or j in used:
            continue
        match[i] = j
        used.add(j)
    return match


def save_confusion(cm: np.ndarray, title: str, base) -> None:
    with open(f"{base}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + COLS)
        for r, row in zip(RANKS, cm):
            w.writerow([r] + [int(v) for v in row])
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(COLS)), COLS)
    ax.set_yticks(range(len(RANKS)), RANKS)
    ax.set_xlabel("predicted rank")
    ax.set_ylabel("true rank")
    ax.set_title(title)
    top = cm.max() if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > 0.5 * top else "black")
    fig.tight_layout()
    fig.savefig(f"{base}.png", dpi=150)
    plt.close(fig)


def per_rank(cm: np.ndarray) -> dict:
    out = {}
    for k, r in enumerate(RANKS):
        n = int(cm[k].sum())
        out[r] = {"n": n, "accuracy": float(cm[k, k] / n) if n else None}
    return out


def acc(cm: np.ndarray) -> float | None:
    return float(np.trace(cm[:, :len(RANKS)]) / cm.sum()) if cm.sum() else None


def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--models", nargs="*", default=list(MODEL_NAMES))
    ap.add_argument("--primary", default="", help="model used for the failure overlays")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    cfg = load_config(ws.root)
    stems = load_split(ws)[args.split]
    out = ws.results / args.split
    (out / "failures").mkdir(parents=True, exist_ok=True)
    for old in (out / "failures").glob("*.jpg"):
        old.unlink()

    models = {}
    for name in args.models:
        if not model_path(ws.models, name).exists():
            print(f"note: {name} has not been trained, skipping it")
            continue
        try:
            models[name] = load_model(name, ws.models, cfg)
        except RuntimeError as e:
            print(f"note: {name} skipped ({e})")
    if not models:
        raise SystemExit("no trained models found. Run: python tools/train.py all")
    primary = args.primary if args.primary in models else next(iter(models))
    sift = SiftFaceMatcher.load(ws.models / "sift_faces.npz") \
        if (ws.models / "sift_faces.npz").exists() else None

    nr = len(RANKS)
    cm_gt = {m: np.zeros((nr, nr + 1), int) for m in models}
    cm_e2e = {m: np.zeros((nr, nr + 1), int) for m in models}
    hands = {m: {"hands": 0, "correct": 0, "photos": 0, "photos_correct": 0,
                 "moves": 0, "moves_correct": 0} for m in models}
    det = {"gt": 0, "found": 0, "false": 0, "photos": 0, "photos_all_found": 0}
    rejected_reasons = {}
    sift_stats = {"face": 0, "face_correct": 0, "face_none": 0, "other": 0, "other_called_face": 0}
    tags = {}                                   # tag -> counters
    failures = []

    for stem in stems:
        label, path = load_label(ws, stem), ws.image_path(stem)
        if label is None or path is None:
            continue
        bgr = read_image(path)
        h = bgr.shape[0]
        gt = label["cards"]
        gt_quads = [card_quad(c) for c in gt]
        gt_ranks = [c["rank"] for c in gt]
        photo_tags = label.get("tags") or ["untagged"]

        dets, seg = detect_cards(bgr, cfg)
        match = match_detections(gt_quads, [d.quad for d in dets])
        found_dets = set(match.values())
        n_false = len(dets) - len(found_dets)
        det["gt"] += len(gt)
        det["found"] += len(match)
        det["false"] += n_false
        det["photos"] += 1
        det["photos_all_found"] += int(len(match) == len(gt) and n_false == 0)
        for b in seg.rejected:
            rejected_reasons[b.status] = rejected_reasons.get(b.status, 0) + 1
        photo_failed = False
        for i in range(len(gt)):
            if i not in match:
                failures.append([stem, "missed_card", f"{gt_ranks[i]} ({gt[i]['hand']})",
                                 " ".join(label.get("tags", []))])
                photo_failed = True
        for _ in range(n_false):
            failures.append([stem, "false_detection", "", " ".join(label.get("tags", []))])
            photo_failed = True

        # Classifier in isolation: labelled outlines.
        gt_reads = [read_card(bgr, q, cfg) for q in gt_quads]
        for m, model in models.items():
            for (warped, symbols), rank in zip(gt_reads, gt_ranks):
                pred, _, _ = classify_card(model, symbols)
                cm_gt[m][RANKS.index(rank), RANKS.index(pred) if pred else UNREAD] += 1

        # SIFT on the face cards (labelled outlines).
        if sift is not None:
            for (warped, _), rank in zip(gt_reads, gt_ranks):
                pred, _, _ = sift.predict(warped)
                if rank in FACE_RANKS:
                    sift_stats["face"] += 1
                    sift_stats["face_correct"] += int(pred == rank)
                    sift_stats["face_none"] += int(pred is None)
                else:
                    sift_stats["other"] += 1
                    sift_stats["other_called_face"] += int(pred is not None)

        # End to end: detected outlines, layout rule for the hands.
        det_reads = [read_card(bgr, d.quad, cfg) for d in dets]
        gt_summary = summarise_hands([(q.mean(axis=0), r) for q, r in zip(gt_quads, gt_ranks)],
                                     h, cfg, hands=[c["hand"] for c in gt])
        for m, model in models.items():
            preds = [classify_card(model, symbols) for _, symbols in det_reads]
            wrong = 0
            for i, j in match.items():
                pred = preds[j][0]
                cm_e2e[m][RANKS.index(gt_ranks[i]), RANKS.index(pred) if pred else UNREAD] += 1
                if pred != gt_ranks[i]:
                    wrong += 1
                    if m == primary:
                        failures.append([stem, "wrong_rank", f"{gt_ranks[i]} read as {pred or 'none'}",
                                         " ".join(label.get("tags", []))])
            summary = summarise_hands([(d.centroid, p[0]) for d, p in zip(dets, preds)], h, cfg)
            all_ok = True
            for hand in ("dealer", "player"):
                if not gt_summary[hand]:
                    continue
                ok = (summary[f"{hand}_total"] == gt_summary[f"{hand}_total"]
                      and len(summary[hand]) == len(gt_summary[hand]) and summary["complete"])
                hands[m]["hands"] += 1
                hands[m]["correct"] += int(ok)
                all_ok &= ok
                if not ok and m == primary:
                    failures.append([stem, "wrong_total",
                                     f"{hand}: {summary[f'{hand}_total']} vs true {gt_summary[f'{hand}_total']}",
                                     " ".join(label.get("tags", []))])
            hands[m]["photos"] += 1
            hands[m]["photos_correct"] += int(all_ok)
            if gt_summary["recommendation"].get("action"):
                hands[m]["moves"] += 1
                hands[m]["moves_correct"] += int(summary["recommendation"].get("action")
                                                 == gt_summary["recommendation"]["action"])
            if m == primary:
                photo_failed |= wrong > 0 or not all_ok
                for t in photo_tags:
                    c = tags.setdefault(t, {"photos": 0, "gt": 0, "found": 0, "read": 0,
                                            "read_correct": 0, "hands": 0, "hands_correct": 0})
                    c["photos"] += 1
                    c["gt"] += len(gt)
                    c["found"] += len(match)
                    c["read"] += len(match)
                    c["read_correct"] += len(match) - wrong
                if photo_failed:
                    res = TableResult(seg=seg)
                    for d, (warped, symbols), p in zip(dets, det_reads, preds):
                        res.cards.append(CardResult(d.quad, warped, symbols, p[0], p[1],
                                                    assign_hand(d.centroid[1], h, cfg)))
                    res.dealer, res.player = summary["dealer"], summary["player"]
                    res.recommendation = summary["recommendation"]
                    cv2.imwrite(str(out / "failures" / f"{stem}.jpg"), draw_overlay(bgr, res))

    # ------------------------------------------------------------ report
    summary = {
        "split": args.split, "photos": det["photos"], "primary_model": primary,
        "detection": {**det, "rate": det["found"] / det["gt"] if det["gt"] else None,
                      "rejected_regions": rejected_reasons},
        "models": {}, "tags": tags,
        "sift": sift_stats if sift is not None else None,
    }
    lines = [f"# Evaluation on the {args.split} split", "",
             f"Photos: {det['photos']}. Labelled cards: {det['gt']}.", "",
             "## Card detection", "",
             f"- Detection rate: {pct(summary['detection']['rate'])} ({det['found']} of {det['gt']})",
             f"- False detections: {det['false']}",
             f"- Photos with every card found and nothing extra: {det['photos_all_found']} of {det['photos']}"]
    if rejected_reasons:
        lines.append("- Regions rejected by the shape tests: "
                     + ", ".join(f"{k} x{v}" for k, v in sorted(rejected_reasons.items())))
    lines += ["", "## Rank classification and hand totals", "",
              "| Model | Rank accuracy, labelled outlines | Rank accuracy, end to end | "
              "Hand-total accuracy | Photos fully correct | Correct move |",
              "|---|---|---|---|---|---|"]
    for m in models:
        hs = hands[m]
        entry = {
            "rank_accuracy_labelled_outlines": acc(cm_gt[m]),
            "rank_accuracy_end_to_end": acc(cm_e2e[m]),
            "per_rank_labelled_outlines": per_rank(cm_gt[m]),
            "per_rank_end_to_end": per_rank(cm_e2e[m]),
            "hand_total_accuracy": hs["correct"] / hs["hands"] if hs["hands"] else None,
            "photos_fully_correct": hs["photos_correct"] / hs["photos"] if hs["photos"] else None,
            "move_accuracy": hs["moves_correct"] / hs["moves"] if hs["moves"] else None,
            "counts": hs,
        }
        summary["models"][m] = entry
        save_confusion(cm_gt[m], f"{m}: labelled outlines ({args.split})", out / f"confusion_{m}_labelled")
        save_confusion(cm_e2e[m], f"{m}: end to end ({args.split})", out / f"confusion_{m}_end_to_end")
        lines.append(f"| {m} | {pct(entry['rank_accuracy_labelled_outlines'])} | "
                     f"{pct(entry['rank_accuracy_end_to_end'])} | {pct(entry['hand_total_accuracy'])} | "
                     f"{pct(entry['photos_fully_correct'])} | {pct(entry['move_accuracy'])} |")
    lines += ["", "Hand totals use the detected cards and the layout rule, so a missed card, "
              "a wrong rank or a card on the wrong side of the split line all count as errors.", "",
              "## Per-rank accuracy (end to end)", "",
              "| Model | " + " | ".join(RANKS) + " |", "|---|" + "---|" * len(RANKS)]
    for m in models:
        pr = summary["models"][m]["per_rank_end_to_end"]
        lines.append(f"| {m} | " + " | ".join(pct(pr[r]["accuracy"]) for r in RANKS) + " |")
    if sift is not None:
        s = sift_stats
        lines += ["", "## SIFT matching on face cards", "",
                  f"- Face cards identified correctly: {s['face_correct']} of {s['face']}"
                  f" ({pct(s['face_correct'] / s['face'] if s['face'] else None)})",
                  f"- Face cards with too few matches to decide: {s['face_none']}",
                  f"- Number cards wrongly matched to a face card: {s['other_called_face']} of {s['other']}"]
    if tags:
        lines += ["", f"## Breakdown by capture condition ({primary})", "",
                  "| Tag | Photos | Detection rate | Rank accuracy on found cards |", "|---|---|---|---|"]
        for t, c in sorted(tags.items()):
            lines.append(f"| {t} | {c['photos']} | {pct(c['found'] / c['gt'] if c['gt'] else None)} | "
                         f"{pct(c['read_correct'] / c['read'] if c['read'] else None)} |")
    lines += ["", f"Failure list: failures.csv ({len(failures)} rows). "
              "Annotated photos of every failing case are in failures/."]

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    with open(out / "failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "failure", "detail", "tags"])
        w.writerows(failures)
    cfg.save(out / "config_used.json")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
