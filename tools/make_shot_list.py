#!/usr/bin/env python3
"""Write a shot list for the photo session, so the dataset is balanced.

    python tools/make_shot_list.py --n 150 --out docs/shot_list.csv

Each row is one photo: which cards to deal to the dealer and the player, and
the angle, distance, lighting and layout to shoot it with. Cards are dealt
from shuffled decks, so every rank shows up about equally often. About 60
percent of the photos are plain cases, and each of the rest has one hard
condition (steep, far, dim, shadow, glare, overlap), cycled so all six get
the same number of photos.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
PLAIN = {"angle": ["overhead", "about 30 deg tilt"], "distance": ["close", "medium"],
         "lighting": ["bright even"], "layout": ["separated"]}
# One hard condition per hard photo: (factor, level, tag to set when labelling)
HARD = [("angle", "about 50 deg tilt", "steep"), ("distance", "far", "far"),
        ("lighting", "dim room", "dim"), ("lighting", "side lamp (shadows)", "shadow"),
        ("lighting", "overhead lamp (glare)", "glare"),
        ("layout", "overlapping, corners visible", "overlap")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=467)
    ap.add_argument("--out", default="docs/shot_list.csv")
    ap.add_argument("--hard-frac", type=float, default=0.4,
                    help="fraction of photos with one hard condition (default 0.4)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    deck = []

    def draw(k: int) -> list:
        nonlocal deck
        if len(deck) < k:
            deck = [r + s for r in RANKS for s in SUITS]
            rng.shuffle(deck)
        hand, deck = deck[:k], deck[k:]
        return hand

    n_hard = round(args.hard_frac * args.n)
    hard_ids = set(rng.choice(args.n, n_hard, replace=False).tolist())
    rows, counts, k = [], {r: 0 for r in RANKS}, 0
    for i in range(args.n):
        dealer = draw(1 if rng.random() < 0.6 else 2)
        player = draw(int(rng.choice([2, 2, 3, 3, 4])))
        for c in dealer + player:
            counts[c[:-1]] += 1
        shot = {f: str(rng.choice(levels)) for f, levels in PLAIN.items()}
        tag = ""
        if i in hard_ids:
            factor, level, tag = HARD[k % len(HARD)]
            shot[factor] = level
            k += 1
        rows.append([f"{i + 1:03d}", " ".join(dealer), " ".join(player), shot["angle"],
                     shot["distance"], shot["lighting"], shot["layout"], tag])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["photo", "dealer_cards", "player_cards", "angle", "distance",
                    "lighting", "layout", "tags_to_set"])
        w.writerows(rows)
    total = sum(counts.values())
    print(f"wrote {out}: {args.n} photos ({n_hard} with a hard condition), {total} cards")
    print("cards per rank: " + "  ".join(f"{r}:{c}" for r, c in counts.items()))


if __name__ == "__main__":
    main()
