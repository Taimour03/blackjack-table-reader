"""Stage 7: basic strategy lookup.

Rules assumed (state these in the report, the chart changes with the rules):
  4 to 8 decks, dealer stands on soft 17, double on any two cards,
  double after split allowed, no surrender.

Action codes:
  H  hit        S  stand       P  split
  D  double if allowed, otherwise hit
  Ds double if allowed, otherwise stand
"""
from __future__ import annotations

from .hands import card_value, hand_total

ACTION_TEXT = {"H": "Hit", "S": "Stand", "D": "Double", "P": "Split"}
_UP = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]            # dealer upcard value, ace = 11


def _row(spec: str) -> dict:
    """'H H D D D H H H H H' -> {2: 'H', 3: 'H', ...} in dealer 2..A order."""
    parts = spec.split()
    assert len(parts) == 10, spec
    return dict(zip(_UP, parts))


HARD = {
    8:  _row("H H H H H H H H H H"),      # 8 or less
    9:  _row("H D D D D H H H H H"),
    10: _row("D D D D D D D D H H"),
    11: _row("D D D D D D D D D H"),
    12: _row("H H S S S H H H H H"),
    13: _row("S S S S S H H H H H"),
    14: _row("S S S S S H H H H H"),
    15: _row("S S S S S H H H H H"),
    16: _row("S S S S S H H H H H"),
    17: _row("S S S S S S S S S S"),      # 17 or more
}

SOFT = {
    13: _row("H H H D D H H H H H"),      # A,2
    14: _row("H H H D D H H H H H"),      # A,3
    15: _row("H H D D D H H H H H"),      # A,4
    16: _row("H H D D D H H H H H"),      # A,5
    17: _row("H D D D D H H H H H"),      # A,6
    18: _row("S Ds Ds Ds Ds S S H H H"),  # A,7
    19: _row("S S S S S S S S S S"),      # A,8
    20: _row("S S S S S S S S S S"),      # A,9
}

PAIRS = {
    2:  _row("P P P P P P H H H H"),
    3:  _row("P P P P P P H H H H"),
    4:  _row("H H H P P H H H H H"),
    5:  _row("D D D D D D D D H H"),      # never split fives: play as hard 10
    6:  _row("P P P P P H H H H H"),
    7:  _row("P P P P P P H H H H"),
    8:  _row("P P P P P P P P P P"),
    9:  _row("P P P P P S P P S S"),
    10: _row("S S S S S S S S S S"),
    11: _row("P P P P P P P P P P"),      # aces
}


def recommend(player_ranks, dealer_upcard) -> dict:
    """Recommended move for the player.

    Returns {"action": code or None, "text": str, "table": "hard"|"soft"|"pair"|None}.
    """
    if not player_ranks:
        return {"action": None, "text": "No player cards found", "table": None}
    if dealer_upcard is None:
        return {"action": None, "text": "No dealer upcard found", "table": None}

    total, soft = hand_total(player_ranks)
    two = len(player_ranks) == 2
    if total > 21:
        return {"action": None, "text": "Bust", "table": None}
    if two and total == 21:
        return {"action": "S", "text": "Blackjack", "table": None}

    up = card_value(dealer_upcard)
    if two and card_value(player_ranks[0]) == card_value(player_ranks[1]):
        code, table = PAIRS[card_value(player_ranks[0])][up], "pair"
    elif soft and 12 < total <= 20:
        code, table = SOFT[total][up], "soft"
    else:
        code, table = HARD[min(max(total, 8), 17)][up], "hard"

    if code == "Ds":
        code = "D" if two else "S"
    elif code == "D" and not two:
        code = "H"                                   # doubling needs exactly two cards
    return {"action": code, "text": ACTION_TEXT[code], "table": table}
