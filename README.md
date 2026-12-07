# Blackjack table reader

Reads a photo of a blackjack layout: finds the cards, identifies each rank,
totals the dealer and player hands, and recommends the basic strategy move.
EE 467 course project.

The photo plan is in [docs/capture_protocol.md](docs/capture_protocol.md).

## Setup

```
pip install -r requirements.txt
python -m pytest -q
```

PyTorch is only needed for the CNN. Everything else runs without it.
All tools are plain scripts, and the `bjreader` package imports fine in
Jupyter Lab if you prefer to explore a stage in a notebook.

## Try it before you have photos

```
python tools/make_synthetic.py --ws data_synth --n 40
python tools/make_split.py   --ws data_synth
python tools/build_crops.py  --ws data_synth
python tools/train.py all    --ws data_synth
python tools/evaluate.py     --ws data_synth --split test
python tools/run_image.py data_synth/raw/synth_000.jpg --ws data_synth --debug
```

The synthetic photos are drawn cards on a flat background. They prove the
code runs. They say nothing about accuracy on real photos and do not belong
in the report.

## Workflow with real photos

1. **Plan and shoot.** `python tools/make_shot_list.py` writes
   `docs/shot_list.csv`: 150 rows, each with the cards to deal and the angle,
   distance, lighting and layout. Put the photos in `data/raw/`.
2. **Check detection on a few photos first.**
   `python tools/run_image.py data/raw/IMG_0001.jpg --model none --debug`
   writes the stage images to `data/results/run/`. Fix the segmentation settings
   (see Tuning) before labelling, because the labelling tool starts from the
   detector's outlines.
3. **Label.** `python tools/label_tool.py --ws data`. The current card is
   outlined in yellow. Press its rank (`a`, `2` to `9`, `0` or `t` for ten,
   `j`, `q`, `k`). `h` swaps dealer and player, `x` rejects a false
   detection, `m` adds a missed card by clicking its four corners. On the
   review screen press `1` to `6` to tag the photo, then Enter to save.
   Labelling can be stopped and resumed. `--edit` reopens saved labels.
4. **Split once.** `python tools/make_split.py --ws data`
   (70 percent train, 30 percent test, by photo).
5. **Build crops.** `python tools/build_crops.py --ws data`, then open
   `data/derived/montage_train.png`. A crop in the wrong row is a labelling
   mistake.
6. **Train.** `python tools/train.py all --ws data`. Compare feature groups
   and Bayes settings with the cross-validated accuracy it prints:
   `python tools/train.py mindist bayes --groups hu,shape,fourier`.
7. **Evaluate.** Use `--split train` while developing and `--split test` for
   the numbers in the report. Output goes to `data/results/<split>/`:
   `summary.md`, confusion matrices (PNG and CSV), `failures.csv` and an
   annotated photo for every failing case.

## Live webcam mode

```
python tools/live.py --ws data --model bayes
python tools/live.py --model none        # detection only, to set up the camera
```

Press space or `c` to save the current frame into `data/raw/`, so the same
script collects webcam stills for the dataset. `d` toggles the segmentation
view, `r` resets the tracked cards, `p` pauses, `q` quits.

- Frames with motion (a hand in view, blur) are skipped. Each card reports
  the majority vote of its last 9 readings.
- The status line warns when cards are under 150 pixels wide. Below that the
  rank symbol is too small to read reliably.
- Classifiers trained on phone photos will do worse on webcam frames. Train
  on stills saved from the same webcam.
- If the camera does not open, check `ls /dev/video*` inside the VM. The
  webcam has to be passed through from the host.
- The report's numbers still come from `tools/evaluate.py` on labelled
  stills. The live view has no labels, so it is a demonstration only.

## Workspace layout

```
data/
  raw/           your photos
  labels/        one JSON per photo
  split.json     train and test photo lists
  config.json    optional overrides of bjreader/config.py
  derived/       crops, descriptor tables, montages (rebuilt any time)
  models/        trained classifiers
  results/       evaluation output
```

## Tuning

Create `data/config.json` with only the settings you change, for example:

```
{"cards_brighter": true, "tophat_correction": true, "close_ksize": 11}
```

| Symptom in the stage images | Setting to try |
|---|---|
| Uneven lighting, half the table thresholds as card | `tophat_correction: true` |
| Card broken into pieces by glare or shadow | larger `close_ksize` |
| Specks or reflections detected as regions | larger `open_ksize`, larger `min_area_frac` |
| Neighbouring cards merged | smaller `close_ksize` |
| Real cards rejected as `not_convex` or `not_rectangular` | lower `min_solidity`, `min_rectangularity` |
| Surface brighter than the cards | `cards_brighter: false` |
| Rank cut off, or suit included in the rank crop | `corner_w_frac`, `corner_h_frac` |
| Corner reported as `low_contrast` too often | lower `min_contrast` |

## Known limitations

- Overlapping cards are not separated. A merged region is rejected and
  listed as `not_convex`.
- A face-down card is treated like any other card and will be misread.
- The dealer and player are told apart only by the split line.
- A card seen at a very steep angle can have its long and short sides
  swapped, which puts the wrong corner in the rank window.
- Thresholds have only been checked on one webcam, one desk mat and one
  lighting setup.

## What has been verified

- 73 unit tests pass (strategy table, hand totals, descriptors, classifiers,
  geometry, labelling logic, live tracking, a synthetic scene end to end).
- The workflow above was run on my own webcam photos: 9 labelled photos
  (110 cards), split by photo into 6 training and 3 test photos. The results
  are in the report.
- The reported results use the minimum distance and Gaussian Bayes
  classifiers. The CNN (`bjreader/cnn.py`) and the SIFT matcher
  (`bjreader/sift_match.py`) are included but are not part of the reported
  results.
- Live mode was run on a 1920 x 1080 webcam. With a lit keyboard in view,
  `--max-motion 0.03` was needed before the view settled.
