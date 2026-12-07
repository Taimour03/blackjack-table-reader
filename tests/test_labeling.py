import numpy as np

from bjreader.config import Config
from bjreader.dataset import validate_label
from bjreader.labeling import LabelSession, render

CFG = Config()
SHAPE = (1000, 1500, 3)


def quad(cx, cy, w=100, h=150):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)


def new_session():
    return LabelSession(SHAPE, [quad(700, 200), quad(400, 800), quad(900, 800)], CFG)


def test_hands_default_from_layout_rule():
    s = new_session()
    assert [c["hand"] for c in s.cards] == ["dealer", "player", "player"]
    assert s.mode == "rank" and s.idx == 0


def test_label_all_cards_then_save():
    s = new_session()
    for k in ("k", "0", "7"):
        s.key(k)
    assert s.mode == "review"
    s.key("1")                       # tag: glare
    s.key("enter")
    assert s.result == "save"
    label = s.to_label("p.jpg")
    assert [c["rank"] for c in label["cards"]] == ["K", "10", "7"]
    assert label["tags"] == ["glare"]
    assert validate_label(label) == []


def test_reject_back_and_hand_toggle():
    s = new_session()
    s.key("x")                       # first detection is not a card
    assert s.idx == 1
    s.key("h")                       # player -> dealer
    s.key("a")
    s.key("b")                       # go back and redo the ace
    assert s.idx == 1 and s.cards[1]["rank"] is None
    s.key("9")
    s.key("q")
    label = s.to_label("p.jpg")
    assert [(c["rank"], c["hand"]) for c in label["cards"]] == [("9", "dealer"), ("Q", "player")]


def test_manual_card_and_click_to_relabel():
    s = new_session()
    for k in ("2", "3", "4"):
        s.key(k)
    s.key("m")
    assert s.mode == "manual"
    for p in [(100, 100), (200, 100), (200, 250), (100, 250)]:
        s.click(*p)
    assert s.mode == "rank" and len(s.cards) == 4 and s.cards[3]["source"] == "manual"
    s.key("j")
    assert s.mode == "review"
    s.click(400, 800)                # click the second card to relabel it
    assert s.mode == "rank" and s.idx == 1
    s.key("5")
    s.right_click(900, 800)          # swap the third card to the dealer
    label = s.to_label("p.jpg")
    assert [c["rank"] for c in label["cards"]] == ["2", "5", "4", "J"]
    assert label["cards"][2]["hand"] == "dealer"


def test_manual_cancel_and_undo():
    s = new_session()
    s.key("m")
    s.click(10, 10)
    s.click(20, 20)
    s.key("u")
    assert len(s.clicks) == 1
    s.key("m")
    assert s.mode == "rank" and s.clicks == []


def test_no_detections_goes_straight_to_review_and_skip():
    s = LabelSession(SHAPE, [], CFG)
    assert s.mode == "review"
    s.key("s")
    assert s.result == "skip"


def test_edit_existing_label():
    existing = {"tags": ["dim"], "cards": [{"quad": quad(700, 200).tolist(), "rank": "K",
                                            "hand": "dealer", "source": "auto"}]}
    s = LabelSession(SHAPE, [], CFG, existing)
    assert s.mode == "review" and s.tags == {"dim"}
    assert s.to_label("p.jpg")["cards"][0]["rank"] == "K"


def test_render_every_mode():
    img = np.full(SHAPE, 60, np.uint8)
    s = new_session()
    assert render(img, s, CFG, "1/1 p.jpg").shape[2] == 3
    s.key("m")
    s.click(10, 10)
    assert render(img, s, CFG).ndim == 3
    s.key("m")
    for k in ("2", "3", "4"):
        s.key(k)
    assert render(img, s, CFG).ndim == 3
