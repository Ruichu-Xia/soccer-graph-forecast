"""Draw the result figures for the blog post as PNGs in figures/, from the files in results/.

Reads only small committed files (run metrics, test scores, what-if and attention summaries),
so it runs without the data, the models, or any training.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

RESULTS = Path("results")
FIGURES = Path("figures")
FINAL = "hidden-size-128_rounds-3_aggregation-attention_loss-distance"
MEAN_BIG = "hidden-size-128_rounds-3_loss-distance"
KS = ["0", "2", "4", "8", "all"]
K_LABELS = ["none", "2", "4", "8", "everyone"]
BANDS = ["0-5", "5-10", "10-20", "20-40", "40-inf"]
BAND_LABELS = ["0–5", "5–10", "10–20", "20–40", "40+"]
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8b938e", "#111a15"
TEAM_COLORS = [BLUE, ORANGE]

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def seeds(version: str) -> list[float]:
    """Validation ADE of every seed of one version."""
    paths = sorted(RESULTS.glob(f"runs/{version}_seed-*/metrics.json"))
    assert paths, f"no runs for {version}"
    return [json.loads(p.read_text())["all"]["ade"] for p in paths]


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and standard deviation across seeds (0 for one seed)."""
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def test_ade(k: str, match: str = "all") -> list[float]:
    """Test ADE of the final model's 3 seeds at one graph size."""
    scores = json.loads((RESULTS / "scores_test.json").read_text())["scores"]
    values = [s[match]["ade"] for name, s in scores.items()
              if name.startswith(f"neighbors-{k}_ball-held_{FINAL}_seed-")]
    assert len(values) == 3, k
    return values


def legend_below(ax, columns: int) -> None:
    """Put the legend under the plot, where it cannot cover bars or labels."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=columns)


def save(fig, name: str) -> None:
    """Write one figure to figures/ and close it."""
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", FIGURES / name)


def test_vs_baselines() -> None:
    """Average error of the motion rules and the graph model, validation next to test."""
    val = json.loads((RESULTS / "scores_val.json").read_text())["scores"]
    test = json.loads((RESULTS / "scores_test.json").read_text())["scores"]
    rows = [("Stand still", val["stand still"]["all"]["ade"], test["stand still"]["all"]["ade"]),
            ("Keep moving", val["keep moving"]["all"]["ade"], test["keep moving"]["all"]["ade"]),
            ("Fitted straight line", val["fitted line"]["all"]["ade"],
             test["fitted line"]["all"]["ade"])]
    for label, k in [("Graph model, no other players", "0"), ("Graph model, everyone", "all")]:
        rows.append((label, mean_sd(seeds(f"neighbors-{k}_ball-held_{FINAL}"))[0],
                     float(np.mean(test_ade(k)))))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))[::-1]
    for offset, column, color, name in [(0.2, 1, GREEN, "validation (M1, M2)"),
                                        (-0.2, 2, BLUE, "test (M7, M9), scored once")]:
        values = [row[column] for row in rows]
        ax.barh(y + offset, values, height=0.38, color=color, label=name)
        for yi, v in zip(y, values):
            ax.text(v + 0.03, yi + offset, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.set_xlim(0, 2.6)
    ax.set_xlabel("average error over the next 2 s (m), lower is better")
    ax.set_title("The graph model beats simple motion rules, also on unseen matches")
    legend_below(ax, 2)
    save(fig, "test_vs_baselines.png")


def k_study() -> None:
    """Average error by how many nearest players each player is connected to."""
    first = [mean_sd(seeds(f"neighbors-{k}_ball-held")) for k in KS]
    final = [mean_sd(seeds(f"neighbors-{k}_ball-held_{FINAL}")) for k in KS]
    test = [mean_sd(test_ade(k)) for k in KS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(KS))
    for stats, color, style, name in [(first, GREY, "--", "first model, validation"),
                                      (final, GREEN, "-", "final model, validation"),
                                      (test, BLUE, "-", "final model, test")]:
        ax.errorbar(x, [m for m, _ in stats], yerr=[s for _, s in stats], color=color,
                    linestyle=style, marker="o", capsize=3, label=name)
    ax.set_xticks(x, K_LABELS)
    ax.set_xlabel("nearest players each player is connected to (k)")
    ax.set_ylabel("average error (m)")
    ax.set_title("Most of the gain comes from the nearest few players")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save(fig, "k_study.png")


def ablations() -> None:
    """Every change tried on the everyone graph, in order, and whether it was kept."""
    steps = [("First model", "neighbors-all_ball-held", INK),
             ("Distance loss (kept)", "neighbors-all_ball-held_loss-distance", BLUE),
             ("Six paths (dropped)", "neighbors-all_ball-held_paths-6_loss-distance", GREY),
             ("Bigger model (kept)", f"neighbors-all_ball-held_{MEAN_BIG}", BLUE),
             ("Mirror flip (dropped)", "neighbors-all_ball-held_loss-distance_mirror-True", GREY),
             ("Attention (kept)", f"neighbors-all_ball-held_{FINAL}", BLUE)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(steps))[::-1]
    start = mean_sd(seeds(steps[0][1]))[0]
    ax.axvline(start, color=GREY, linestyle="--", linewidth=1)
    for yi, (label, version, color) in zip(y, steps):
        values = seeds(version)
        mean, sd = mean_sd(values)
        ax.errorbar(mean, yi, xerr=sd or None, color=color, marker="o", markersize=9, capsize=3)
        seed_count = f"{len(values)} seed" + ("s" if len(values) > 1 else "")
        ax.text(mean + 0.003, yi + 0.18, f"{mean:.3f} ({seed_count})", fontsize=9)
    ax.set_yticks(y, [s[0] for s in steps])
    ax.set_xlabel("average error on validation, everyone graph (m), lower is better")
    ax.set_title("What we tried: each change kept only if validation error dropped")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "ablations.png")


def what_if(group: str, name: str, title: str, models: list) -> None:
    """Change in other players' forecasts when one player (or team) moves 1 m, by distance."""
    summary = json.loads((RESULTS / "what_if_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label, run, color, style in models:
        bands = summary[run][f"{group}_move-1"]["shift_cm_by_distance"]
        ax.plot(BAND_LABELS, [bands[b] for b in BANDS], color=color, linestyle=style,
                marker="o", label=label)
    ax.set_xlabel("distance from the moved player (m)" if group == "player"
                  else "distance from an opponent to the nearest moved player (m)")
    ax.set_ylabel("change in a forecast over 2 s (cm)")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save(fig, name)


def attention_by_distance() -> None:
    """Average attention a player gives each other player, by distance, in each message round."""
    weights = json.loads((RESULTS / "attention_weights.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for r, color in [("1", GREEN), ("2", ORANGE), ("3", BLUE)]:
        ax.plot(BAND_LABELS, [100 * w for w in weights["by_distance"][r]], color=color,
                marker="o", label=f"round {r}")
    ax.axhline(100 * weights["uniform"]["3"], color=GREY, linestyle="--",
               label=f"even share ({100 * weights['uniform']['3']:.1f}%)")
    ax.set_xlabel("distance between the two players (m)")
    ax.set_ylabel("attention per player (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("Attention starts broad and ends local")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save(fig, "attention_by_distance.png")


def draw_pitch(ax) -> None:
    """Draw a 105 × 68 m pitch with the halfway line, centre circle and penalty boxes."""
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, facecolor="#e4efe8", edgecolor="#b4cbbd"))
    ax.plot([0, 0], [-34, 34], color="#b4cbbd", linewidth=1)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, edgecolor="#b4cbbd"))
    for x in (-52.5, 52.5 - 16.5):
        ax.add_patch(Rectangle((x, -20.15), 16.5, 40.3, fill=False, edgecolor="#b4cbbd"))
    ax.set_xlim(-54, 54)
    ax.set_ylim(-35.5, 35.5)
    ax.set_aspect("equal")
    ax.axis("off")


def points(path: list) -> np.ndarray:
    """Turn a list of positions into an array, NaN where a position is missing."""
    return np.array([[np.nan, np.nan] if p[0] is None else p for p in path], dtype=float)


def draw_moment(ax, ex: dict, weights: dict[int, float]) -> None:
    """Draw every player's last 2 s and forecast, with line widths showing one player's attention."""
    now, receiver = points(ex["now"]), ex["receiver"]
    for sender, w in sorted(weights.items(), key=lambda item: item[1]):
        ax.plot(*zip(now[sender], now[receiver]), color=INK, alpha=0.5, linewidth=0.5 + 12 * w,
                solid_capstyle="round", zorder=2)
    for p, position in enumerate(now):
        color = TEAM_COLORS[ex["team"][p]]
        history, forecast = points(ex["history"][p]), points(ex["forecast"][p])
        ax.plot(history[:, 0], history[:, 1], color=color, alpha=0.5, linewidth=1.2, zorder=3)
        ax.plot(*np.vstack([position, forecast]).T, color=color, linestyle="--", linewidth=1.3,
                zorder=3)
        focus = p == receiver
        ax.scatter(*position, s=120 if focus else 60, color=color, zorder=4,
                   edgecolor=INK if focus else "white", linewidth=2.5 if focus else 1)
    ax.scatter(*points(ex["ball"])[-1], s=40, color=INK, edgecolor="white", zorder=5)


def attention_example() -> None:
    """One validation moment: how much attention the player nearest the ball gives each player."""
    ex = json.loads((RESULTS / "attention_example.json").read_text())
    now, receiver = points(ex["now"]), ex["receiver"]
    weights = {int(s): w for s, w in ex["weights"].items()}
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(13, 5.2), width_ratios=[1.45, 1])
    draw_pitch(full)
    draw_moment(full, ex, weights)
    draw_pitch(zoom)
    draw_moment(zoom, ex, weights)
    cx, cy = now[receiver]
    half_w, half_h = 14, 10  # metres shown around the player nearest the ball in the zoom
    zoom.set_xlim(cx - half_w, cx + half_w)
    zoom.set_ylim(cy - half_h, cy + half_h)
    zoom.add_patch(Rectangle((cx - half_w, cy - half_h), 2 * half_w, 2 * half_h, fill=False,
                             edgecolor=GREY, linewidth=1.5))
    full.add_patch(Rectangle((cx - half_w, cy - half_h), 2 * half_w, 2 * half_h, fill=False,
                             edgecolor=INK, linewidth=1.2, linestyle="--", zorder=6))
    top = sorted(weights, key=weights.get, reverse=True)[:3]
    for sender in top:
        zoom.annotate(f"{weights[sender]:.0%}", now[sender], xytext=(7, 7),
                      textcoords="offset points", fontweight="bold", zorder=6)
    zoom.annotate("nearest the ball", now[receiver], xytext=(-12, -18), textcoords="offset points",
                  fontweight="bold", ha="right", zorder=6)
    share = sum(weights[s] for s in top)
    full.set_title("One validation moment; line width = attention from the player nearest the ball")
    zoom.set_title(f"Zoom: the 3 players it watches most get {share:.0%} (even: {3 / len(weights):.0%})")
    save(fig, "attention_example.png")


def error_by_group() -> None:
    """Average error of the fitted line and the graph model by role, distance to ball, and speed."""
    table = json.loads((RESULTS / "subsets.json").read_text())
    runs = [n for n in next(iter(table.values())) if n != "share"]
    labels = {"fitted line": ("fitted straight line", GREY),
              f"neighbors-0_ball-held_{FINAL}_seed-0": ("graph, no other players", ORANGE),
              f"neighbors-all_ball-held_{FINAL}_seed-0": ("graph, everyone", BLUE)}
    groups = list(table)
    fig, ax = plt.subplots(figsize=(8, 6))
    y = np.arange(len(groups))[::-1]
    height = 0.8 / len(runs)
    for i, run in enumerate(runs):
        name, color = labels[run]
        ax.barh(y + 0.4 - (i + 0.5) * height, [table[g][run] for g in groups], height=height,
                color=color, label=name)
    names = [f"{g.replace('-inf', '+').replace('-', '–')} ({table[g]['share']:.0%})"
             for g in groups]
    ax.set_yticks(y, names)
    ax.set_xlabel("average error on validation (m); in brackets: share of all forecasts")
    ax.set_title("Error grows with speed and near the ball; the graph model helps everywhere")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    save(fig, "error_by_group.png")


def main() -> None:
    """Draw every result figure."""
    FIGURES.mkdir(exist_ok=True)
    test_vs_baselines()
    k_study()
    ablations()
    final_all, final_8 = (f"neighbors-{k}_ball-held_{FINAL}_seed-0" for k in ("all", "8"))
    first = [("first model, everyone", "neighbors-all_ball-held_seed-0", GREY, "--"),
             ("first model, nearest 8", "neighbors-8_ball-held_seed-0", ORANGE, "--")]
    final = [("final model, everyone", final_all, BLUE, "-"),
             ("final model, nearest 8", final_8, ORANGE, "-")]
    control = [("bigger mean model, everyone", f"neighbors-all_ball-held_{MEAN_BIG}_seed-0",
                GREEN, "-")]
    what_if("player", "what_if_player.png",
            "Move one player 1 m: with attention, nearby forecasts change most",
            first + control + final)
    what_if("team", "what_if_team.png", "Move a whole team 1 m: change in each opponent's forecast",
            first + final)
    attention_by_distance()
    attention_example()
    error_by_group()


if __name__ == "__main__":
    main()
