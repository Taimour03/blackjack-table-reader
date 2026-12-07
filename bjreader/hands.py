"""Stage 6: group cards into the dealer and player hands and total them."""
from __future__ import annotations

from .config import Config


def card_value(rank: str) -> int:
    if rank == "A":
        return 11
    if rank in ("J", "Q", "K", "10"):
        return 10
    return int(rank)


def hand_total(ranks) -> tuple:
    """Best blackjack total and whether it is soft (an ace still counts 11)."""
    total = sum(card_value(r) for r in ranks)
    aces = sum(1 for r in ranks if r == "A")
    while total > 21 and aces:
        total -= 10
        aces -= 1
    return total, aces > 0


def assign_hand(centroid_y: float, image_h: int, cfg: Config) -> str:
    """Layout rule: the dealer's cards lie above the split line."""
    if cfg.hand_rule != "split_y":
        raise ValueError(f"unknown hand_rule {cfg.hand_rule!r}")
    return "dealer" if centroid_y < cfg.dealer_split_frac * image_h else "player"


def describe_total(ranks) -> str:
    if not ranks:
        return "no cards"
    total, soft = hand_total(ranks)
    if total > 21:
        return f"{total} (bust)"
    if len(ranks) == 2 and total == 21:
        return "21 (blackjack)"
    return f"soft {total}" if soft else str(total)
