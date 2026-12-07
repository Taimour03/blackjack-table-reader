import json

import cv2
import numpy as np
import pytest

from bjreader.config import Config
from bjreader.dataset import Workspace, make_split, save_label, validate_label
from bjreader.geometry import order_corners, quad_iou, warp_card
from bjreader.pipeline import detect_cards, read_card, summarise_hands

CFG = Config()


def rect_quad(cx, cy, w, h, deg):
    box = cv2.boxPoints(((cx, cy), (w, h), deg))
    return box.astype(np.float32)


@pytest.mark.parametrize("deg", [0, 20, 75, 90, 135, 200, 290])
def test_order_corners_is_portrait_and_clockwise(deg):
    q = order_corners(rect_quad(300, 300, 100, 150, deg))
    top = np.linalg.norm(q[1] - q[0])
    side = np.linalg.norm(q[2] - q[1])
    assert top < side                                   # short edge on top
    a, b = q[1] - q[0], q[2] - q[1]
    cross = a[0] * b[1] - a[1] * b[0]
    assert cross > 0                                    # clockwise on screen, so no mirror image


def test_quad_iou():
    a = rect_quad(100, 100, 60, 90, 0)
    assert quad_iou(a, a) == pytest.approx(1.0, abs=1e-3)
    assert quad_iou(a, rect_quad(100, 100, 60, 90, 180)) == pytest.approx(1.0, abs=1e-3)
    assert quad_iou(a, rect_quad(400, 400, 60, 90, 0)) == 0.0
    assert 0.3 < quad_iou(a, rect_quad(130, 100, 60, 90, 0)) < 0.4


def test_warp_puts_index_corner_top_left():
    """Draw a card with a dark mark in one corner (and its 180 degree twin),
    rotate it, and check the mark ends up top-left after rectification."""
    card = np.full((300, 200, 3), 245, np.uint8)
    cv2.rectangle(card, (12, 12), (30, 50), (0, 0, 0), -1)
    cv2.rectangle(card, (200 - 30, 300 - 50), (200 - 12, 300 - 12), (0, 0, 0), -1)
    for deg in (0, 35, 90, 160, 250):
        m = cv2.getRotationMatrix2D((100, 150), deg, 1.0)
        m[:, 2] += (300, 300)
        scene = cv2.warpAffine(card, m, (800, 800), borderValue=(40, 60, 40))
        corners = cv2.transform(np.array([[[0, 0], [200, 0], [200, 300], [0, 300]]], np.float32), m)[0]
        out = warp_card(scene, corners, 200, 300)
        assert out[12:50, 12:30].mean() < 60, deg
        assert out[12:50, 170:188].mean() > 200, deg


def test_split_is_by_photo_and_repeatable():
    stems = [f"img{i:03d}" for i in range(50)]
    a, b = make_split(stems), make_split(list(reversed(stems)))
    assert a == b
    assert not set(a["train"]) & set(a["test"])
    assert len(a["test"]) == 15 and len(a["train"]) == 35


def test_label_validation(tmp_path):
    good = {"image": "x.jpg", "tags": ["glare"],
            "cards": [{"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "rank": "10", "hand": "dealer"}]}
    assert validate_label(good) == []
    bad = json.loads(json.dumps(good))
    bad["cards"][0]["rank"] = "11"
    bad["tags"] = ["sparkly"]
    assert len(validate_label(bad)) == 2
    with pytest.raises(ValueError):
        save_label(Workspace(tmp_path), "x", bad)


def test_summarise_hands_uses_given_hands_or_layout_rule():
    cards = [(np.array([500.0, 100.0]), "K"), (np.array([300.0, 900.0]), "7"),
             (np.array([100.0, 900.0]), "9")]
    s = summarise_hands(cards, 1000, CFG)
    assert s["dealer"] == ["K"] and s["player"] == ["9", "7"]      # left to right
    assert (s["dealer_total"], s["player_total"]) == (10, 16)
    assert s["recommendation"]["action"] == "H"
    forced = summarise_hands(cards, 1000, CFG, hands=["player", "dealer", "player"])
    assert forced["dealer"] == ["7"] and forced["player_total"] == 19
    partial = summarise_hands([(np.array([0.0, 100.0]), None)], 1000, CFG)
    assert partial["complete"] is False


def test_synthetic_scene_end_to_end():
    synth = pytest.importorskip("make_synthetic")
    try:
        font = synth.find_font()
    except SystemExit:
        pytest.skip("DejaVu font not installed")
    rng = np.random.default_rng(3)
    deal = {"dealer": [("K", "S")], "player": [("10", "H"), ("6", "C"), ("9", "D")]}
    img, cards = synth.make_scene(rng, deal, font)
    dets, seg = detect_cards(img, CFG)
    assert len(dets) == 4 and not seg.rejected
    for c in cards:
        gt = np.array(c["quad"], np.float32)
        assert max(quad_iou(gt, d.quad) for d in dets) > 0.9
    for d in dets:
        _, symbols = read_card(img, d.quad, CFG)
        assert all(s.ok for s in symbols.values())
