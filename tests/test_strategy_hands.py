import pytest

from bjreader.hands import describe_total, hand_total
from bjreader.strategy import HARD, PAIRS, SOFT, recommend


@pytest.mark.parametrize("ranks,total,soft", [
    (["K", "7"], 17, False),
    (["A", "6"], 17, True),
    (["A", "6", "9"], 16, False),      # ace drops to 1
    (["A", "A"], 12, True),
    (["A", "A", "9"], 21, True),
    (["10", "J", "5"], 25, False),
    (["A", "K"], 21, True),
])
def test_hand_total(ranks, total, soft):
    assert hand_total(ranks) == (total, soft)


def test_describe_total():
    assert describe_total(["A", "K"]) == "21 (blackjack)"
    assert describe_total(["10", "9", "5"]) == "24 (bust)"
    assert describe_total(["A", "6"]) == "soft 17"
    assert describe_total([]) == "no cards"


@pytest.mark.parametrize("player,dealer,action", [
    (["10", "6"], "10", "H"),          # hard 16 v 10
    (["10", "6"], "6", "S"),
    (["9", "3"], "4", "S"),            # hard 12 v 4
    (["9", "3"], "3", "H"),
    (["6", "5"], "A", "H"),            # 11 v ace, dealer stands on soft 17
    (["6", "5"], "10", "D"),
    (["5", "4"], "2", "H"),            # 9 v 2
    (["5", "4"], "3", "D"),
    (["A", "7"], "9", "H"),            # soft 18
    (["A", "7"], "7", "S"),
    (["A", "7"], "5", "D"),
    (["A", "7"], "2", "S"),
    (["A", "2", "5"], "5", "S"),       # soft 18 with three cards cannot double
    (["A", "6"], "2", "H"),
    (["A", "6"], "3", "D"),
    (["A", "2", "4"], "4", "H"),       # soft 17 with three cards: double becomes hit
    (["8", "8"], "10", "P"),
    (["A", "A"], "A", "P"),
    (["10", "K"], "6", "S"),           # never split tens
    (["5", "5"], "9", "D"),            # fives play as hard 10
    (["9", "9"], "7", "S"),
    (["9", "9"], "8", "P"),
    (["4", "4"], "5", "P"),
    (["4", "4"], "4", "H"),
    (["2", "3", "4"], "5", "H"),       # hard 9 with three cards cannot double
    (["K", "Q", "2"], "5", None),      # bust
])
def test_recommend(player, dealer, action):
    assert recommend(player, dealer)["action"] == action


def test_blackjack_and_missing_cards():
    assert recommend(["A", "K"], "9")["text"] == "Blackjack"
    assert recommend([], "9")["action"] is None
    assert recommend(["9", "9"], None)["action"] is None


def test_single_card_hands_do_not_crash():
    # A lone ace is a soft 11, which has no row in the soft table.
    assert recommend(["A"], "9")["action"] == "H"
    assert recommend(["7"], "A")["action"] == "H"
    assert recommend(["A", "A", "A"], "6")["action"] in ("H", "S", "D")


def test_tables_are_complete():
    for table in (HARD, SOFT, PAIRS):
        for row in table.values():
            assert set(row) == {2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
            assert set(row.values()) <= {"H", "S", "D", "Ds", "P"}
