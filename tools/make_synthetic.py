#!/usr/bin/env python3
"""Generate fake table photos with known labels, for smoke-testing the code.

    python tools/make_synthetic.py --ws data_synth --n 40

These are drawn cards on a flat background. They exist so the whole workflow
(split, crops, training, evaluation) can be run and checked before any real
photos exist. Do NOT use them for the results in the report: the real dataset
is the one you photograph.
"""
import argparse
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _path  # noqa: F401
from bjreader.config import RANKS
from bjreader.dataset import Workspace, save_label

CW, CH = 400, 560
SUITS = {"S": ("\u2660", (20, 20, 20)), "H": ("\u2665", (200, 25, 35)),
         "D": ("\u2666", (200, 25, 35)), "C": ("\u2663", (20, 20, 20))}
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/",
             "/usr/share/fonts/TTF/", "/Library/Fonts/", "C:/Windows/Fonts/"]


def find_font(name: str = "DejaVuSans-Bold.ttf", size: int = 120):
    for d in FONT_DIRS:
        try:
            return ImageFont.truetype(d + name, size)
        except OSError:
            continue
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        raise SystemExit("DejaVu Sans Bold font not found (Ubuntu: sudo apt install fonts-dejavu-core)")


def glyph(text: str, colour, size, font) -> Image.Image:
    """Text rendered tight and stretched to exactly size = (w, h)."""
    tmp = Image.new("L", (600, 300), 0)
    ImageDraw.Draw(tmp).text((20, 20), text, font=font, fill=255)
    tmp = tmp.crop(tmp.getbbox()).resize(size, Image.LANCZOS)
    out = Image.new("RGBA", size, colour + (0,))
    out.putalpha(tmp)
    return out


def render_card(rank: str, suit: str, font) -> np.ndarray:
    sym, colour = SUITS[suit]
    card = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    d = ImageDraw.Draw(card)
    d.rounded_rectangle([0, 0, CW - 1, CH - 1], radius=26, fill=(250, 250, 246, 255),
                        outline=(205, 205, 200, 255), width=2)

    index = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    rank_img = glyph(rank, colour, (46 if rank == "10" else 34, 58), font)
    index.alpha_composite(rank_img, (14, 14))
    index.alpha_composite(glyph(sym, colour, (32, 34), font), (15, 84))
    card.alpha_composite(index)
    card.alpha_composite(index.rotate(180))

    if rank in ("J", "Q", "K"):
        rng = np.random.default_rng(100 + RANKS.index(rank) * 4 + list(SUITS).index(suit))
        x0, y0, x1, y1 = int(0.24 * CW), int(0.10 * CH), int(0.76 * CW), int(0.90 * CH)
        d.rectangle([x0, y0, x1, y1], outline=colour + (255,), width=4)
        palette = [(210, 170, 40), (40, 80, 170), (190, 40, 50), (30, 30, 30), (60, 140, 80)]
        for _ in range(16):
            pts = [(int(rng.integers(x0 + 8, x1 - 8)), int(rng.integers(y0 + 8, y1 - 8)))
                   for _ in range(3)]
            d.polygon(pts, fill=palette[int(rng.integers(len(palette)))] + (255,))
        for _ in range(10):
            a = (int(rng.integers(x0 + 8, x1 - 8)), int(rng.integers(y0 + 8, y1 - 8)))
            b = (int(rng.integers(x0 + 8, x1 - 8)), int(rng.integers(y0 + 8, y1 - 8)))
            d.line([a, b], fill=(20, 20, 20, 255), width=3)
        card.alpha_composite(glyph(rank, (250, 250, 246), (90, 120), font),
                             ((CW - 90) // 2, (CH - 120) // 2))
    else:
        n = 1 if rank == "A" else int(rank)
        size = (150, 160) if n == 1 else (62, 66)
        cols = 1 if n <= 3 else 2
        per_col = [n] if cols == 1 else [(n + 1) // 2, n // 2]
        xs = [0.5] if cols == 1 else [0.36, 0.64]
        pip = glyph(sym, colour, size, font)
        for cx, count in zip(xs, per_col):
            for k in range(count):
                cy = 0.5 if count == 1 else 0.18 + 0.64 * k / (count - 1)
                card.alpha_composite(pip, (int(cx * CW - size[0] / 2), int(cy * CH - size[1] / 2)))
    return np.array(card)                               # RGBA


def background(rng, w: int, h: int) -> np.ndarray:
    base = np.array([(45, 95, 50), (60, 60, 65), (95, 55, 40), (40, 45, 80)][int(rng.integers(4))],
                    np.float32)                         # B, G, R
    noise = cv2.GaussianBlur(rng.normal(0, 14, (h // 8, w // 8)).astype(np.float32), (0, 0), 3)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(base[None, None, :] + noise[..., None], 0, 255)


def make_scene(rng, deal, font, w: int = 1600, h: int = 1200, hard: str = ""):
    """deal = {"dealer": [(rank, suit), ...], "player": [...]}"""
    scene = background(rng, w, h)
    jitter = 0.14 if hard == "steep" else float(rng.uniform(0.02, 0.06))
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = src + np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], np.float32) * \
        rng.uniform(0.2, 1.0, (4, 2)).astype(np.float32) * np.array([w, h], np.float32) * jitter
    persp = cv2.getPerspectiveTransform(src, dst)

    cards = []
    for hand, row_y in (("dealer", 0.27), ("player", 0.73)):
        n = len(deal[hand])
        for k, (rank, suit) in enumerate(deal[hand]):
            scale = float(rng.uniform(0.44, 0.52)) * (0.7 if hard == "far" else 1.0)
            ang = np.deg2rad(float(rng.uniform(-22, 22)) + (90 if rng.random() < 0.15 else 0))
            cx = w * (0.5 + (k - (n - 1) / 2) * 0.215) + float(rng.uniform(-18, 18))
            cy = h * row_y + float(rng.uniform(-25, 25))
            c, s = np.cos(ang) * scale, np.sin(ang) * scale
            affine = np.array([[c, -s, cx - (c * CW / 2 - s * CH / 2)],
                               [s, c, cy - (s * CW / 2 + c * CH / 2)],
                               [0, 0, 1]])
            m = persp @ affine
            rgba = render_card(rank, suit, font)
            warped = cv2.warpPerspective(rgba, m, (w, h), flags=cv2.INTER_LINEAR)
            alpha = warped[..., 3:4].astype(np.float32) / 255.0
            scene = scene * (1 - alpha) + warped[..., 2::-1].astype(np.float32) * alpha
            corners = np.array([[0, 0], [CW, 0], [CW, CH], [0, CH]], np.float32).reshape(-1, 1, 2)
            quad = cv2.perspectiveTransform(corners, m).reshape(4, 2)
            cards.append({"quad": [[round(float(x), 1), round(float(y), 1)] for x, y in quad],
                          "rank": rank, "hand": hand, "source": "synthetic"})

    # Lighting gradient, optional glare, blur and sensor noise.
    gx = np.linspace(float(rng.uniform(0.72, 0.95)), float(rng.uniform(0.95, 1.08)), w, dtype=np.float32)
    scene = scene * gx[None, :, None]
    if hard == "dim":
        scene *= 0.55
    if hard == "glare":
        q = np.array(cards[int(rng.integers(len(cards)))]["quad"])
        centre = q[0] * 0.75 + q[2] * 0.25              # over the top-left index
        glare = np.zeros((h, w), np.float32)
        cv2.ellipse(glare, (int(centre[0]), int(centre[1])), (70, 45),
                    float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), 18)
        scene = scene + glare[..., None] * 230
    scene = cv2.GaussianBlur(scene, (0, 0), 0.9)
    scene = scene + rng.normal(0, 3.5, scene.shape)
    return np.clip(scene, 0, 255).astype(np.uint8), cards


def deal_stream(rng):
    """Endless shuffled decks, so every rank appears equally often."""
    while True:
        deck = [(r, s) for r in RANKS for s in SUITS]
        rng.shuffle(deck)
        yield from deck


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ws", default="data_synth")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hard-frac", type=float, default=0.2,
                    help="fraction of photos with glare, steep angle, dim light or far cards")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    font = find_font()
    ws = Workspace(args.ws)
    ws.raw.mkdir(parents=True, exist_ok=True)
    stream = deal_stream(rng)
    for i in range(args.n):
        deal = {"dealer": [next(stream) for _ in range(int(rng.integers(1, 3)))],
                "player": [next(stream) for _ in range(int(rng.integers(2, 5)))]}
        hard = str(rng.choice(["glare", "steep", "dim", "far"])) if rng.random() < args.hard_frac else ""
        img, cards = make_scene(rng, deal, font, hard=hard)
        stem = f"synth_{i:03d}"
        cv2.imwrite(str(ws.raw / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        save_label(ws, stem, {"image": f"{stem}.jpg", "width": img.shape[1], "height": img.shape[0],
                              "tags": [hard] if hard else [], "cards": cards})
    (ws.root / "README.txt").write_text(
        "Synthetic smoke-test data from tools/make_synthetic.py. Not for the report.\n")
    print(f"wrote {args.n} synthetic photos and labels to {ws.root}")


if __name__ == "__main__":
    main()
