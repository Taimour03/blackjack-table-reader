#!/usr/bin/env python3
"""Split the labelled photos into train and test sets, by photo.

    python tools/make_split.py --ws data

Run this ONCE, before any tuning. The split is written to <ws>/split.json and
the tool refuses to overwrite it without --force, because re-drawing the test
set after looking at results would make the test numbers meaningless.
Photos labelled later can be added with --add-new (they go to train or test
at the same ratio, existing assignments are kept).
"""
import argparse
import json

import _path  # noqa: F401
from bjreader.config import RANKS
from bjreader.dataset import Workspace, labelled_stems, make_split, rank_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=467)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    ap.add_argument("--add-new", action="store_true", help="assign newly labelled photos only")
    args = ap.parse_args()

    ws = Workspace(args.ws)
    stems = labelled_stems(ws)
    if len(stems) < 2:
        raise SystemExit("need at least 2 labelled photos")

    if ws.split.exists() and args.add_new:
        split = json.loads(ws.split.read_text())
        known = set(split["train"]) | set(split["test"])
        new = [s for s in stems if s not in known]
        extra = make_split(new, split.get("test_frac", args.test_frac), args.seed + len(known)) \
            if len(new) > 1 else {"train": new, "test": []}
        split["train"] = sorted(split["train"] + extra["train"])
        split["test"] = sorted(split["test"] + extra["test"])
        print(f"added {len(new)} new photos")
    elif ws.split.exists() and not args.force:
        raise SystemExit(f"{ws.split} already exists. Use --add-new for new photos, "
                         "or --force to redraw the split (this invalidates earlier test results).")
    else:
        split = make_split(stems, args.test_frac, args.seed)

    ws.split.write_text(json.dumps(split, indent=1))
    print(f"train: {len(split['train'])} photos   test: {len(split['test'])} photos")
    tr, te = rank_counts(ws, split["train"]), rank_counts(ws, split["test"])
    print("cards per rank   " + " ".join(f"{r:>3}" for r in RANKS))
    print("  train          " + " ".join(f"{tr[r]:>3}" for r in RANKS))
    print("  test           " + " ".join(f"{te[r]:>3}" for r in RANKS))
    low = [r for r in RANKS if tr[r] < 10]
    if low:
        print(f"note: fewer than 10 training cards for {', '.join(low)}. Shoot more of these.")


if __name__ == "__main__":
    main()
