import numpy as np

from bjreader.live import CardTracker, SteadyDetector


def quad(cx, cy, w=160, h=240):
    return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                     [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.float32)


def test_majority_vote_survives_bad_frames():
    tr = CardTracker(window=7)
    for rank in ["6", "6", "5", "6", None, "6", "9"]:
        tracks = tr.update([(quad(400, 300), rank, 0.9)])
    assert len(tracks) == 1
    rank, share = tracks[0].voted()
    assert rank == "6" and abs(share - 4 / 7) < 1e-9


def test_card_needs_two_frames_and_follows_small_moves():
    tr = CardTracker()
    assert tr.update([(quad(400, 300), "K", 1.0)]) == []          # seen once: not confirmed yet
    tracks = tr.update([(quad(420, 310), "K", 1.0)])              # nudged a little
    assert len(tracks) == 1 and tracks[0].hits == 2
    assert len(tr.tracks) == 1                                    # same card, not a new one


def test_two_cards_stay_separate_and_a_removed_card_expires():
    tr = CardTracker(max_missed=2)
    for _ in range(3):
        tracks = tr.update([(quad(300, 300), "A", 1.0), (quad(700, 300), "9", 1.0)])
    assert sorted(t.voted()[0] for t in tracks) == ["9", "A"]
    for _ in range(3):
        tracks = tr.update([(quad(300, 300), "A", 1.0)])          # the 9 was picked up
    assert [t.voted()[0] for t in tracks] == ["A"]
    assert len(tr.tracks) == 1


def test_new_card_in_the_same_spot_takes_over_the_vote():
    tr = CardTracker(window=5)
    for _ in range(5):
        tr.update([(quad(300, 300), "4", 1.0)])
    for _ in range(3):
        tracks = tr.update([(quad(300, 300), "J", 1.0)])
    assert tracks[0].voted()[0] == "J"


def test_unread_cards_report_none_and_tie_goes_to_latest():
    tr = CardTracker()
    for _ in range(2):
        tracks = tr.update([(quad(300, 300), None, 0.0)])
    assert tracks[0].voted() == (None, 0.0)
    tr.reset()
    for rank in ["2", "3"]:
        tracks = tr.update([(quad(300, 300), rank, 1.0)])
    assert tracks[0].voted()[0] == "3"


def test_steady_detector():
    rng = np.random.default_rng(0)
    base = np.full((480, 640, 3), 70, np.uint8)
    base[100:300, 200:340] = 240

    def noisy(img):
        return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

    sd = SteadyDetector(need=3)
    assert [sd.update(noisy(base)) for _ in range(5)] == [False, False, False, True, True]
    moved = base.copy()
    moved[300:420, 380:560] = 200                                  # a hand enters
    assert sd.update(noisy(moved)) is False
    assert [sd.update(noisy(moved)) for _ in range(3)] == [False, False, True]
