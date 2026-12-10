# Data

`processed/` holds one compressed NumPy file per match half (`<match id>_<1st|2nd>.npz`, 16 MB in
total), so the code, tests and Colab run without the 52 GB raw download.

## Source and license

Processed from [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2)
(release v1.2; paper: [arXiv:2508.01802](https://arxiv.org/abs/2508.01802); code:
[AtomScott/SoccerTrack-v2](https://github.com/AtomScott/SoccerTrack-v2)), which is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These processed files are shared under the
same license. Please cite the SoccerTrack v2 paper when using them.

## What we changed

`scripts/prepare_data.py` reads the game-state annotations (`gsr/`), the ball track (`ball/`) and
the ball action events (`bas/`) and keeps, per half and per 25 fps frame:

- `positions` (frames, tracks, 2): each tracked player's pitch position in metres, NaN when absent;
- `team` and `goalkeeper` per track (from the annotation attributes);
- `ball` (frames, 2): the released ball track;
- `event_frames`: the frames of the half's ball action events, 0-based.

Everything else (video, bounding boxes, jersey numbers, event labels) is dropped. Windows, 5 Hz
sampling and the held ball are applied later, when the code loads these files.

## Splits

| Use | Matches |
|---|---|
| Train | 118575, 118576, 118577, 118578, 128058, 132877 (M3–M6, M8, M10) |
| Validation | 117092, 117093 (M1, M2) |
| Test | 128057, 132831 (M7, M9), scored once after every choice was frozen |

## Second dataset for the follow-up study (not in the repo)

The follow-up study in `results/followup/` also uses the DFL open tracking data: 7 matches of the
German Bundesliga and 2. Bundesliga at 25 fps with 1 cm positions, from Bassek et al., "An
integrated dataset of spatiotemporal and event data in elite soccer" (Scientific Data, 2025),
[doi:10.6084/m9.figshare.28196177](https://doi.org/10.6084/m9.figshare.28196177),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite that paper when using it.

It is not in the repo: the processed files are 101 MB. To rebuild them, download the match
information, event and position files of the 7 matches (2.6 GB) into `data/raw/dfl/`, then:

```bash
uv run python scripts/prepare_dfl.py         # data/processed/dfl/, positions as recorded
uv run python scripts/prepare_dfl.py --grid  # data/processed/dflgrid/, rounded to SoccerTrack's grid
```

Each half is saved with the same arrays as a SoccerTrack half. Players' names, shirt numbers and
everything else in the source are dropped, and referees are left out. Train on J03WMX, J03WOH,
J03WOY, J03WPY and J03WQQ; choose on J03WN1 and J03WR9 (`--data dfl` or `--data dfl-grid`). There
is no test split: every DFL number in the follow-up study is a validation score.

SoccerTrack v2 positions, in `processed/`, all lie on a grid of 1.05 m along the pitch and
0.68 m across it. The `--grid` version of the DFL data is rounded to the same grid, to measure
what the grid costs.
