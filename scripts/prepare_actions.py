"""Turn SoccerTrack v2's labelled ball events into the per-half action files the heads train on.

Each event in data/raw/bas/<match>/<match>_12_class_events.json has a class, a frame, the acting
team's side and a player id. The processed tracking files have no player ids, so
soccer_forecast.actions.label_half ties each event to a track column: every event votes for the
nearest player of the acting team, each track gets the id most of its events carry, and each
event is then labelled through that table.

Each half becomes data/processed/actions/<match>_<1st|2nd>.npz:
- frame: the event's 0-based frame, in order.
- kind: one of soccer_forecast.actions.ACTIONS, or OTHER for the ball going out.
- track: the acting player's column in the half's positions.
- sure: the labelled track is also the nearest player of the acting team.
- raw: the event's original class, as an index into soccer_forecast.actions.RAW_LABELS.
- stops: the event stops play (OUT or GOAL), so the ball's track up to the next event is only a
  line drawn to the restart, not play.
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from soccer_forecast.actions import ACTIONS, OTHER, RAW_LABELS, events_path, label_half
from soccer_forecast.data import TEST_MATCHES, TRAIN_MATCHES, VAL_MATCHES, load_half

HALVES = {"1": "1st", "2": "2nd"}  # the first character of gameTime, and the half's name
SPLITS = {"train": TRAIN_MATCHES, "validation": VAL_MATCHES, "test": TEST_MATCHES}


def main() -> None:
    """Label every match found in the raw folder and print how well events and tracks agree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    sure, total = collections.Counter(), collections.Counter()
    by_split = {split: collections.Counter() for split in SPLITS}
    for split, matches in SPLITS.items():
        for match in matches:
            path = args.raw_dir / "bas" / match / f"{match}_12_class_events.json"
            actions = json.loads(path.read_text())["actions"]
            for number, half_name in HALVES.items():
                in_half = [action for action in actions if action["gameTime"][0] == number]
                events = label_half(in_half, load_half(match, half_name))
                out = events_path(match, half_name)
                out.parent.mkdir(parents=True, exist_ok=True)
                unfinished = out.with_name("writing_" + out.name)
                np.savez_compressed(unfinished, **events)
                unfinished.replace(out)  # so a reader never finds half a file
                for raw, kind, is_sure in zip(events["raw"], events["kind"], events["sure"]):
                    total[RAW_LABELS[raw]] += 1
                    sure[RAW_LABELS[raw]] += bool(is_sure)
                    if kind != OTHER:
                        by_split[split][ACTIONS[kind]] += 1

    print(f"{sum(total.values())} events labelled. Share where the labelled player is also the "
          "nearest player of the acting team:")
    for label, count in total.most_common():
        print(f"  {label:26s} {count:6d}  {sure[label] / count:.1%}")
    print(f"  {'all':26s} {sum(total.values()):6d}  {sum(sure.values()) / sum(total.values()):.1%}")
    print("Actions by split:")
    for split, counts in by_split.items():
        print(f"  {split:10s} " + "  ".join(f"{name} {counts[name]}" for name in ACTIONS))


if __name__ == "__main__":
    main()
