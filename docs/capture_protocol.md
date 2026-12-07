# Capture protocol

Target: about 150 photos, about 615 cards, every rank appearing about 47 times.

## Before the session

- One standard deck with normal corner indices. Use the same deck throughout.
- A plain, matte surface that is clearly darker than the cards (dark cloth or
  dark card stock). Avoid wood grain and glossy tables.
- Phone camera at its normal resolution, no flash, no portrait mode, no zoom.
- Print or open `docs/shot_list.csv`
  (regenerate with `python tools/make_shot_list.py`).

## Layout in every photo

- Dealer cards in the top half of the frame, player cards in the bottom half.
  The reader uses that split to tell the hands apart.
- Keep every card fully inside the frame with some surface visible all round.
- Each row of the shot list gives the exact cards to deal, so the ranks stay
  balanced. Deal them left to right in the order listed.

## Conditions to cover

| Factor | Plain levels | Hard level (tag) |
|---|---|---|
| Angle | overhead, about 30 degrees of tilt | about 50 degrees of tilt (`steep`) |
| Distance | close, medium | far (`far`) |
| Lighting | bright and even | dim room (`dim`), side lamp with shadows (`shadow`), overhead lamp with glare (`glare`) |
| Layout | separated | overlapping with the corner indices visible (`overlap`) |

With the default settings 90 of the 150 photos are plain cases and 60 have
exactly one hard condition, 10 photos for each of the six tags. One hard
condition at a time keeps the failure analysis clean: when a tagged photo
fails, the cause is known. Change the mix with `--hard-frac`.

## While labelling

Set the tags the shot list suggests (`glare`, `steep`, `overlap`, `dim`,
`shadow`, `far`). The evaluation breaks results down by tag, which is what
turns "it sometimes fails" into a failure analysis with numbers.

## Checks before leaving the photo session

- Run `python tools/run_image.py <photo> --model none --debug` on five or six
  photos from different conditions and look at the stage images.
- If detection fails on the plain cases, change the surface or lighting now.
  It is much cheaper than fixing it in software later.
