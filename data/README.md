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
