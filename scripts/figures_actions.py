"""Draw the action study's figure as a PNG in figures/actions/, from results/actions/.

It reads only the small score files that scripts/train_heads.py saves, so it runs without the
models or any training. Give another runs folder as the first argument to draw from it instead.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

RESULTS = Path("results/actions")
RUNS = RESULTS / "runs"
FIGURES = Path("figures/actions")
GRAPHS = {"0": "no other players", "8": "nearest 8 connected", "all": "everyone connected"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # checked for colour-blind separation
INK, RULE, GRID = "#191919", "#a3a3a3", "#e6e6e6"  # text, the rules' bars, grid lines
SERIES = {  # label: (run name for each graph, colour)
    "New outputs read from the positions-only model": ("heads_{k}", BLUE),
    "The same, also told the latest event": ("heads_{k}_touch", ORANGE),
    "Trained on positions and actions together, told the latest event": (
        "joint_{k}_touch_w01", AQUA),
}
PANELS = {  # title: where the panel's scores are in a run's metrics
    "Every moment with an action in the next 2 s": lambda scores: scores["who"],
    "Only moments right after a pass or cross": (
        lambda scores: scores["who_by_latest_event"]["after a pass or cross"]),
}
RULES = {"nearest_to_held_ball": "Rule: nearest to the held ball",
         "same_player_as_latest_event": "Rule: same player as the latest event",
         "rule_with_latest_event": "Rule: best guess from the latest event"}
TEAMS = [BLUE, ORANGE]  # the team defending the left end, then the right
WORDS = {"pass": "a pass", "cross": "a cross", "shot": "a shot", "take": "takes the ball",
         "win": "wins the ball"}
BAR = 0.27  # thickness of one bar, in units of the space between graph settings

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def seeds(runs: Path, name: str) -> list[dict]:
    """Return the scores of every seed of one run: the run itself and its _s1, _s2 repeats."""
    paths = [runs / name / "metrics.json", *sorted(runs.glob(f"{name}_s[0-9]/metrics.json"))]
    return [json.loads(path.read_text()) for path in paths if path.exists()]


def who_acts_next(runs: Path) -> None:
    """How often the next player on the ball is named correctly: simple rules, then the model.

    The rules are the same whatever the graph, so each gets one grey bar. The model gets one
    bar per version for each graph setting. A version with several seeds shows their mean.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), sharey=True)
    present = {label: spec for label, spec in SERIES.items()
               if any(seeds(runs, spec[0].format(k=k)) for k in GRAPHS)}
    offsets = (np.arange(len(present)) - (len(present) - 1) / 2) * BAR
    rule_rows = np.arange(len(RULES)) * 0.55
    graph_rows = rule_rows[-1] + 1.0 + np.arange(len(GRAPHS))
    for ax, (title, part) in zip(axes, PANELS.items()):
        rules = part(seeds(runs, "heads_all")[0])
        for row, key in zip(rule_rows, RULES):
            ax.barh(row, 100 * rules[key], height=BAR * 0.9, color=RULE)
            ax.text(100 * rules[key] + 1.2, row, f"{100 * rules[key]:.0f}", va="center",
                    fontsize=10, color=INK)
        for offset, (name, colour) in zip(offsets, present.values()):
            for row, k in zip(graph_rows, GRAPHS):
                scores = [100 * part(run)["top1"] for run in seeds(runs, name.format(k=k))]
                if scores:
                    ax.barh(row + offset, np.mean(scores), height=BAR * 0.9, color=colour)
                    ax.text(np.mean(scores) + 1.2, row + offset, f"{np.mean(scores):.0f}",
                            va="center", fontsize=10, color=INK)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Next player on the ball named correctly (%)")
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
    axes[0].set_yticks([*rule_rows, *graph_rows],
                       [*RULES.values(), *(f"Model, {name}" for name in GRAPHS.values())])
    axes[0].invert_yaxis()
    handles = [Rectangle((0, 0), 1, 1, color=colour) for _, colour in present.values()]
    axes[0].legend(handles, present.keys(), loc="lower left", bbox_to_anchor=(-0.01, 1.09))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "who_acts_next.png")
    plt.close(fig)
    print("wrote", FIGURES / "who_acts_next.png")


def draw_pitch(ax) -> None:
    """Draw a 105 x 68 m pitch with the halfway line, centre circle and penalty boxes."""
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, facecolor="#eef3ef", edgecolor="#b9c7be"))
    ax.plot([0, 0], [-34, 34], color="#b9c7be", linewidth=1)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor="#b9c7be"))
    for x in (-52.5, 52.5 - 16.5):
        ax.add_patch(Rectangle((x, -20.15), 16.5, 40.3, fill=False, edgecolor="#b9c7be"))
    ax.set_aspect("equal")
    ax.axis("off")


def points(path: list) -> np.ndarray:
    """Turn a list of positions into an array, NaN where a position is missing."""
    return np.array([[np.nan, np.nan] if p is None else p for p in path], dtype=float)


def draw_example(ax, example: dict) -> None:
    """Draw one moment: the players, who the model expects to act next, and who really does."""
    now, ball = np.array(example["now"]), np.array(example["ball"])
    actor = example["actor"]
    draw_pitch(ax)
    for player, position in enumerate(now):
        colour = TEAMS[example["team"][player]]
        history = points(example["history"][player])
        ax.plot(history[:, 0], history[:, 1], color=colour, alpha=0.45, linewidth=1.2, zorder=3)
        chance = example["chance"][player]
        if chance >= 0.05:  # a halo whose area grows with the chance, and the chance in figures
            ax.add_patch(Circle(position, 4.2 * chance**0.5, color=colour, alpha=0.25,
                                linewidth=0, zorder=2))
            ax.annotate(f"{chance:.0%}", position, xytext=(10, 9), textcoords="offset points",
                        fontsize=10, fontweight="bold", color=INK, zorder=7)
        ax.scatter(*position, s=70, color=colour, zorder=4, linewidth=1, edgecolor="white")
    ax.scatter(*now[actor], s=230, facecolor="none", edgecolor=INK, linewidth=2.2, zorder=5)
    real = points(example["real_ball"])
    ax.plot(*np.vstack([ball, real]).T, color=INK, linewidth=1.4, zorder=5)
    if "ball_forecast" in example:
        forecast = np.vstack([ball, example["ball_forecast"]])
        ax.plot(*forecast.T, color=AQUA, linewidth=2.2, linestyle=(0, (4, 2)), zorder=6)
    ax.scatter(*ball, s=34, color=INK, edgecolor="white", linewidth=1, zorder=8)
    # Show the ball and the real next player with room to spare, in the same shape every time.
    centre, apart = (ball + now[actor]) / 2, np.abs(ball - now[actor])
    half_width = max(27.0, apart[0] / 2 + 8, (apart[1] / 2 + 8) * 27 / 17)
    ax.set_xlim(centre[0] - half_width, centre[0] + half_width)
    ax.set_ylim(centre[1] - half_width * 17 / 27, centre[1] + half_width * 17 / 27)
    right = example["picked"] == actor
    ax.set_title(f"Real: {WORDS[example['what']]} in {example['when']:.1f} s.  "
                 f"Model: {'right player' if right else 'wrong player'}, "
                 f"{WORDS[example['what_picked']]} in {example['when_picked']:.1f} s",
                 fontsize=10.5)


def examples() -> None:
    """A few validation moments right after a pass, chosen by position in the list, not by hand."""
    path = RESULTS / "examples.json"
    if not path.exists():
        print("skipped the examples: run scripts/action_examples.py first")
        return
    data = json.loads(path.read_text())["examples"]
    columns = 2
    rows = (len(data) + 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(12.5, 4.25 * rows))
    for ax, example in zip(np.ravel(axes), data):
        draw_example(ax, example)
    for ax in np.ravel(axes)[len(data):]:
        ax.axis("off")
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=9, color=BLUE, label="team defending the left end"),
        Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE, label="team defending the right end"),
        Line2D([], [], marker="o", linestyle="", markersize=13, markerfacecolor="none",
               markeredgecolor=INK, markeredgewidth=2, label="the player who really acts next"),
        Line2D([], [], color=INK, linewidth=1.4, marker="o", markersize=5, markevery=[0],
               label="ball: where the model last saw it, and its real path over 2 s"),
        Line2D([], [], color=AQUA, linewidth=2.2, linestyle=(0, (4, 2)), label="ball: the model's forecast"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.text(0.5, -0.01, "Percentages: the model's chance that this player is the next to act on "
             "the ball (shown from 5%). Thin tails: the last 2 s.", ha="center", color=INK)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "examples.png")
    plt.close(fig)
    print("wrote", FIGURES / "examples.png")


if __name__ == "__main__":
    who_acts_next(Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS)
    examples()
