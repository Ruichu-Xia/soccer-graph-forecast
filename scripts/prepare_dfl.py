"""Turn the DFL open tracking data into the per-half files the rest of the code reads.

Source: Bassek et al., "An integrated dataset of spatiotemporal and event data in elite soccer"
(Scientific Data, 2025): 7 matches of the German Bundesliga and 2. Bundesliga, 25 fps, CC BY 4.0.
Download the files listed at https://doi.org/10.6084/m9.figshare.28196177 into data/raw/dfl/.

Each half becomes data/processed/dfl/<match>_<1st|2nd>.npz with the same arrays as a SoccerTrack
half, so it loads under the match id "dfl/<match>":
- positions (frames, tracks, 2): each player's pitch position in metres from the centre spot,
  NaN when the player is not on the pitch. Referees are dropped.
- team: 0 for the team defending the left end in this half, 1 for the right.
- goalkeeper: the starting goalkeepers (substitute goalkeepers are not marked in the source).
- ball (frames, 2): the tracked ball. Unlike SoccerTrack's ball it is measured, not drawn
  between events, so it holds no information from the future.
- event_frames: frames of the ball events (passes, tackles, shots, set pieces and other touches),
  placed by their timestamps. The held ball stays where the tracked ball was at the latest one.

With --grid, every position is also rounded to SoccerTrack v2's grid, 1.05 m along the pitch and
0.68 m across it, and saved under data/processed/dflgrid/ (match id "dflgrid/<match>"). Comparing
the two versions shows how much of a forecast's error comes from the grid alone.
"""

import argparse
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

from soccer_forecast.data import FPS

HALVES = {"firstHalf": "1st", "secondHalf": "2nd"}
FRAME_SET = re.compile(r'<FrameSet GameSection="(\w+)" MatchId="[^"]+" TeamId="([^"]+)" '
                       r'PersonId="([^"]+)"')
FRAME = re.compile(r'<Frame N="(\d+)" T="([^"]+)" X="([-\d.]+)" Y="([-\d.]+)"')
# The outermost element of an event that involves the ball.
BALL_EVENTS = {"Play", "OtherBallAction", "TacklingGame", "BallClaiming", "BallDeflection",
               "ShotAtGoal", "ThrowIn", "FreeKick", "GoalKick", "CornerKick", "KickOff", "Penalty"}
MINUTE = 60 * FPS  # frames used to tell which end a team defends
SOCCERTRACK_GRID = np.array([1.05, 0.68], dtype=np.float32)  # metres: the pitch in 100 x 100 cells


def read_goalkeepers(path: Path) -> set[str]:
    """Return the ids of the players listed as goalkeepers ("TW") in the match information."""
    players = ET.parse(path).getroot().iter("Player")
    return {player.get("PersonId") for player in players if player.get("PlayingPosition") == "TW"}


def read_frame_sets(path: Path) -> dict[str, dict[tuple[str, str], dict]]:
    """Read every tracked object of each half: its frame numbers, positions and first timestamp.

    Returns {half: {(team id, person id): {"n": frame numbers, "xy": (frames, 2), "t0": time}}}.
    The file is read line by line, since it holds millions of frames.
    """
    halves = {name: {} for name in HALVES.values()}
    numbers, points, first_time, key = [], [], None, None
    with path.open() as file:
        for line in file:
            if line.startswith("<Frame "):
                n, time, x, y = FRAME.match(line).groups()
                if not numbers:
                    first_time = time
                numbers.append(int(n))
                points.append((float(x), float(y)))
            elif line.startswith("<FrameSet "):
                section, team, person = FRAME_SET.match(line).groups()
                key = (HALVES[section], team, person)
                numbers, points = [], []
            elif line.startswith("</FrameSet>"):
                halves[key[0]][key[1:]] = {
                    "n": np.array(numbers), "xy": np.array(points, dtype=np.float32),
                    "t0": datetime.fromisoformat(first_time),
                }
    return halves


def read_event_times(path: Path) -> list[datetime]:
    """Return the time of every event that involves the ball."""
    events = ET.parse(path).getroot().iter("Event")
    return [datetime.fromisoformat(event.get("EventTime")) for event in events
            if event[0].tag in BALL_EVENTS]


def build_half(frame_sets: dict, goalkeepers: set[str], event_times: list[datetime]) -> dict:
    """Arrange one half's objects into arrays indexed by frame, starting at the ball's first."""
    ball = frame_sets[next(key for key in frame_sets if key[0] == "BALL")]
    first, n_frames = ball["n"][0], ball["n"][-1] - ball["n"][0] + 1
    ball_xy = np.full((n_frames, 2), np.nan, dtype=np.float32)
    ball_xy[ball["n"] - first] = ball["xy"]

    players = sorted(key for key in frame_sets if key[0] not in ("BALL", "referee"))
    positions = np.full((n_frames, len(players), 2), np.nan, dtype=np.float32)
    for track, key in enumerate(players):
        inside = (frame_sets[key]["n"] >= first) & (frame_sets[key]["n"] < first + n_frames)
        positions[frame_sets[key]["n"][inside] - first, track] = frame_sets[key]["xy"][inside]

    # The team whose players stand further left in the first minute defends the left end.
    clubs = sorted({team for team, _ in players})
    club_of = np.array([clubs.index(team) for team, _ in players])
    mean_x = [np.nanmean(positions[:MINUTE, club_of == club, 0]) for club in range(len(clubs))]
    team = (club_of != int(np.argmin(mean_x))).astype(np.int8)

    seconds = np.array([(time - ball["t0"]).total_seconds() for time in event_times])
    event_frames = np.unique(np.round(seconds * FPS).astype(int))
    event_frames = event_frames[(event_frames >= 0) & (event_frames < n_frames)]
    return {
        "positions": positions,
        "team": team,
        "goalkeeper": np.array([person in goalkeepers for _, person in players]),
        "ball": ball_xy,
        "event_frames": event_frames,
    }


def main() -> None:
    """Convert every match found in the raw folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/dfl"))
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: data/processed/dfl, or data/processed/dflgrid with --grid")
    parser.add_argument("--grid", action="store_true",
                        help="round every position to SoccerTrack v2's 1.05 m by 0.68 m grid")
    args = parser.parse_args()
    args.out_dir = args.out_dir or Path("data/processed") / ("dflgrid" if args.grid else "dfl")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for positions_path in sorted(args.raw_dir.glob("DFL_04_03_positions_raw_observed_*.xml")):
        match = positions_path.stem.rsplit("DFL-MAT-", 1)[1]
        suffix = positions_path.name.split("observed_", 1)[1]
        goalkeepers = read_goalkeepers(args.raw_dir / f"DFL_02_01_matchinformation_{suffix}")
        event_times = read_event_times(args.raw_dir / f"DFL_03_02_events_raw_{suffix}")
        for half_name, frame_sets in read_frame_sets(positions_path).items():
            half = build_half(frame_sets, goalkeepers, event_times)
            if args.grid:
                for name in ("positions", "ball"):
                    half[name] = np.round(half[name] / SOCCERTRACK_GRID) * SOCCERTRACK_GRID
            np.savez_compressed(args.out_dir / f"{match}_{half_name}.npz", **half)
            present = np.isfinite(half["positions"][..., 0]).sum(axis=1)
            print(f"{match} {half_name}: {len(half['positions'])} frames, "
                  f"{half['positions'].shape[1]} tracks, {present.mean():.1f} players a frame, "
                  f"{len(half['event_frames'])} ball events, "
                  f"ball recorded {np.isfinite(half['ball'][:, 0]).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
