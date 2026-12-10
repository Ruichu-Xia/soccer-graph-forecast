"""Draw the follow-up study's figures as PNGs in figures/followup/, from results/followup/.

Like scripts/figures.py it reads only small saved files (run settings and scores, per-step
errors, scores on the second dataset), so it runs without the models or any training. Only the
picture of the position grid reads one processed match. A figure whose runs are missing is
skipped with a note.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
FOLLOWUP = RESULTS / "followup"
FIGURES = Path("figures") / "followup"
FINAL = "hidden-size-128_rounds-3_aggregation-attention_loss-distance"
NEW = (f"epochs-16_{FINAL}_mirror-True_observed-46_history-every-1_stride-5_schedule-cosine_"
       "velocity-inputs-True_swap-ends-True")  # the new final recipe, as it appears in run names
NEW_5S = NEW.replace("_history-every-1_", "_history-every-1_future-25_")  # trained for 5 s
KS = ["0", "2", "4", "8", "all"]
K_LABELS = ["none", "2", "4", "8", "everyone"]
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8b938e", "#111a15"

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def seeds(version: str) -> list[float]:
    """Validation ADE of every seed of one version, from the follow-up or the first runs."""
    paths = sorted(FOLLOWUP.glob(f"runs/{version}_seed-*/metrics.json"))
    paths = paths or sorted(RESULTS.glob(f"runs/{version}_seed-*/metrics.json"))
    return [json.loads(p.read_text())["all"]["ade"] for p in paths]


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and standard deviation across seeds (0 for one seed)."""
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def curve(versions: dict) -> tuple[list, list, list]:
    """Turn {x: version name} into x, mean and spread lists, leaving out versions with no run.

    A name starting with "first:" is read from the first study's runs only.
    """
    xs, means, sds = [], [], []
    for x, version in versions.items():
        if version.startswith("first:"):
            values = first_study(version.removeprefix("first:"))
        else:
            values = seeds(version)
        if values:
            mean, sd = mean_sd(values)
            xs.append(x), means.append(mean), sds.append(sd)
    return xs, means, sds


def save(fig, name: str) -> None:
    """Write one figure to figures/followup/ and close it."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", FIGURES / name)


def grid() -> None:
    """One running player's recorded position: a staircase that 5 Hz sampling blurs."""
    half = np.load(RESULTS.parent / "data/processed/117092_1st.npz")
    positions = half["positions"]  # (frames, tracks, 2), 25 fps
    frames = 60  # 2.4 s
    # The first stretch in which some player crosses exactly 5 cells one way: a steady jog.
    for start in range(0, len(positions) - frames, 25):
        x = positions[start:start + frames, :, 0]
        steps = np.diff(x, axis=0)
        changes = (steps != 0).sum(axis=0)
        steady = np.isfinite(x).all(axis=0) & (changes == 5) & ((steps >= 0).all(axis=0))
        if steady.any():
            track = int(np.flatnonzero(steady)[0])
            break
    x = positions[start:start + frames, track, 0]
    x = x - x[0]
    seconds = np.arange(frames) / 25
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.step(seconds, x, where="post", color=BLUE, label="every recorded frame (25 a second)")
    ax.plot(seconds[::5], x[::5], "o", color=ORANGE, label="what a 5 Hz history keeps")
    ax.set_yticks(np.arange(round(x.min() / 1.05), round(x.max() / 1.05) + 1) * 1.05)
    ax.grid(axis="y", alpha=0.4)
    ax.set_xlabel("seconds")
    ax.set_ylabel("position along the pitch (m), in 1.05 m cells")
    ax.set_title("Positions sit on a grid; the exact frame of each step says where in the cell")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save(fig, "grid.png")


def test_scores(path: Path, version: str, match: str = "all") -> list[float]:
    """Test ADE of every seed of one version in a saved scores file.

    The follow-up's 2- and 4-neighbour runs were scored in a second file, read here too.
    """
    scores = json.loads(path.read_text())["scores"]
    extras = path.with_name("scores_test_extras.json")
    if extras.exists():
        scores = {**scores, **json.loads(extras.read_text())["scores"]}
    return [s[match]["ade"] for name, s in scores.items() if name.startswith(f"{version}_seed-")]


def k_study() -> None:
    """Average error by graph size, first final model against the new one, validation and test."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(KS))
    for recipe, path, color, style, name in [
        (FINAL, None, GREY, "--", "first final model, validation"),
        (FINAL, RESULTS / "scores_test.json", GREY, ":", "first final model, test"),
        (NEW, None, GREEN, "-", "new final model, validation"),
        (NEW, FOLLOWUP / "scores_test.json", BLUE, "-", "new final model, test"),
    ]:
        xs, means, sds = [], [], []
        for xi, k in zip(x, KS):
            version = f"neighbors-{k}_ball-held_{recipe}"
            if path is None:
                values = first_study(version) if recipe == FINAL else seeds(version)
            else:
                values = test_scores(path, version)
            if values:
                mean, sd = mean_sd(values)
                xs.append(xi), means.append(mean), sds.append(sd)
        ax.errorbar(xs, means, yerr=sds, color=color, linestyle=style, marker="o", capsize=3,
                    label=name)
    ax.set_xticks(x, K_LABELS)
    ax.set_xlabel("nearest players each player is connected to (k)")
    ax.set_ylabel("average error over the next 2 s (m)")
    ax.set_title("Better at every graph size, and the nearest few still give most of the gain")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    save(fig, "k_study.png")


def test_vs_baselines() -> None:
    """The motion rules, the first final model and the new one, validation next to test."""
    val = json.loads((FOLLOWUP / "scores_val.json").read_text())["scores"]
    test = json.loads((FOLLOWUP / "scores_test.json").read_text())["scores"]
    rows = [(label, val[key]["all"]["ade"], test[key]["all"]["ade"]) for label, key in
            [("Stand still", "stand still"), ("Keep moving", "keep moving"),
             ("Fitted straight line", "fitted line")]]
    for label, k in [("First final model, no other players", "0"),
                     ("First final model, everyone", "all")]:
        version = f"neighbors-{k}_ball-held_{FINAL}"
        rows.append((label, float(np.mean(first_study(version))),
                     float(np.mean(test_scores(RESULTS / "scores_test.json", version)))))
    for label, k in [("New final model, no other players", "0"),
                     ("New final model, everyone", "all")]:
        version = f"neighbors-{k}_ball-held_{NEW}"
        rows.append((label, float(np.mean(seeds(version))),
                     float(np.mean(test_scores(FOLLOWUP / "scores_test.json", version)))))
    fig, ax = plt.subplots(figsize=(8, 5.2))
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
    ax.set_title("Reading every frame lowers error on unseen matches too")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    save(fig, "test_vs_baselines.png")


def lookback() -> None:
    """Validation error by how much history the model sees, at 5 Hz and with every frame."""
    def at_5hz(k: str) -> dict:
        """Runs of the first recipe by seconds of history, 0.2 s per sample."""
        names = {0.2 * n: f"neighbors-{k}_ball-held_{FINAL}_observed-{n}" for n in (1, 2, 5, 15, 20, 30)}
        names[2.0] = f"first:neighbors-{k}_ball-held_{FINAL}"
        return dict(sorted(names.items()))

    every_frame = {(n + 4) / 25: f"neighbors-all_ball-held_epochs-8_{FINAL}_observed-{n}_"
                   "history-every-1_stride-5_schedule-cosine" for n in (6, 21, 46, 96, 146)}
    dense_5hz = {2.0: f"neighbors-all_ball-held_epochs-8_{FINAL}_stride-5_schedule-cosine"}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    top = 1.5  # the shortest histories score far above this and are marked at the edge
    for versions, color, style, marker, name in [
        (at_5hz("0"), GREY, "--", "o", "5 Hz history, no other players"),
        (at_5hz("all"), GREEN, "-", "o", "5 Hz history, everyone"),
        (dense_5hz, GREEN, "", "s", "5 Hz history, everyone, quick-test recipe"),
        (every_frame, BLUE, "-", "s", "every frame (25 fps), everyone, quick-test recipe"),
    ]:
        xs, means, sds = curve(versions)
        if xs:
            ax.errorbar(xs, means, yerr=sds, color=color, linestyle=style, marker=marker,
                        capsize=3, label=name)
            for x, mean in zip(xs, means):
                if mean > top:  # off the chart: say where the point is
                    ax.annotate(f"{mean:.2f} m ↑", (x, top), textcoords="offset points",
                                xytext=(6, -14), color=color, fontsize=9)
    ax.set_ylim(1.0, top)
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.4, 1, 2, 3, 4, 6], ["0.2", "0.4", "1", "2", "3", "4", "6"])
    ax.minorticks_off()
    ax.set_xlabel("history the model sees (s)")
    ax.set_ylabel("average error over the next 2 s (m)")
    ax.set_title("History beyond 2 s adds little; every frame of it adds a lot")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
    save(fig, "lookback.png")


def horizon() -> None:
    """Error at each step ahead, up to 5 s, against physics and against no graph."""
    path = FOLLOWUP / "error_by_step.json"
    if not path.exists():
        print("skipped horizon.png: no", path)
        return
    curves = json.loads(path.read_text())["error_by_step"]
    lines = [("stand still", "Stand still", GREY, ":"), ("keep moving", "Keep moving", GREY, "--"),
             ("fitted line", "Fitted straight line", GREY, "-"),
             (f"neighbors-0_ball-held_{FINAL}_future-25", "First recipe, no other players", ORANGE, "-"),
             (f"neighbors-all_ball-held_{FINAL}_future-25", "First recipe, everyone", GREEN, "-")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.3, 1])
    for key, name, color, style in lines:
        if key in curves:
            seconds = 0.2 * np.arange(1, len(curves[key]) + 1)
            left.plot(seconds, curves[key], color=color, linestyle=style, label=name)
    for k, name, style in [("0", "New recipe, no other players", "--"),
                           ("all", "New recipe, everyone", "--")]:
        key = f"neighbors-{k}_ball-held_{NEW_5S}"
        if key in curves:
            seconds = 0.2 * np.arange(1, len(curves[key]) + 1)
            left.plot(seconds, curves[key], color=ORANGE if k == "0" else GREEN, linestyle=style,
                      label=name)
    left.set_xlabel("seconds ahead")
    left.set_ylabel("error at that moment (m)")
    left.set_title("Error grows with how far ahead the forecast looks")
    left.grid(axis="y", alpha=0.3)
    left.legend(fontsize=8.5)

    line = curves.get("fitted line")
    for recipe, style, name in [(f"{FINAL}_future-25", "-", "first recipe"),
                                (NEW_5S, "--", "new recipe")]:
        alone = curves.get(f"neighbors-0_ball-held_{recipe}")
        everyone = curves.get(f"neighbors-all_ball-held_{recipe}")
        if not (alone and everyone and line):
            continue
        seconds = 0.2 * np.arange(1, len(everyone) + 1)
        below_line = 100 * (1 - np.array(everyone) / np.array(line[:len(everyone)]))
        from_graph = 100 * (1 - np.array(everyone) / np.array(alone))
        after = seconds >= 1  # the first steps are centimetres apart and their ratio is noise
        right.plot(seconds[after], below_line[after], color=GREEN, linestyle=style,
                   label=f"{name}: everyone vs fitted line")
        right.plot(seconds[after], from_graph[after], color=ORANGE, linestyle=style,
                   label=f"{name}: everyone vs no other players")
    if line:
        right.set_xlabel("seconds ahead")
        right.set_ylabel("error removed (%)")
        right.set_ylim(0, None)
        right.set_title("The lead over physics keeps growing")
        right.grid(axis="y", alpha=0.3)
        right.legend(fontsize=9)
    save(fig, "horizon.png")


def first_study(version: str) -> list[float]:
    """Validation ADE of every seed of a version trained in the first study."""
    paths = sorted(RESULTS.glob(f"runs/{version}_seed-*/metrics.json"))
    return [json.loads(p.read_text())["all"]["ade"] for p in paths]


def dots(rows: list[tuple[str, list[float], str]], reference: float, title: str, name: str,
         xlabel: str) -> None:
    """Draw one dot per row with its spread across seeds, first row on top.

    Rows without a run are left out. The dashed line marks the reference value.
    """
    rows = [row for row in rows if row[1]]
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (_, values, color) in zip(y, rows):
        mean, sd = mean_sd(values)
        ax.errorbar(mean, yi, xerr=sd, color=color, marker="o", markersize=9, capsize=3)
        count = f"{len(values)} seed" + ("s" if len(values) > 1 else "")
        ax.annotate(f"{mean:.3f} ({count})", (mean, yi), textcoords="offset points",
                    xytext=(9, 7), fontsize=9)
    ax.axvline(reference, color=GREY, linestyle="--", linewidth=1)
    ax.set_yticks(y, [row[0] for row in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.margins(x=0.12)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    save(fig, name)


def improvements() -> None:
    """Each change to data and training, added one at a time on the everyone graph."""
    pre = "neighbors-all_ball-held"
    fine = "observed-46_history-every-1_stride-5_schedule-cosine"
    final = first_study(f"{pre}_{FINAL}")
    rows = [
        ("First study's final model", final, INK),
        ("Only change: every frame of the 2 s history (25 fps)",
         seeds(f"{pre}_{FINAL}_observed-46_history-every-1"), ORANGE),
        ("+ learning rate lowered along a cosine", seeds(f"{pre}_{FINAL}_schedule-cosine"), GREY),
        ("+ a training window every 0.2 s, not every 1 s",
         seeds(f"{pre}_epochs-8_{FINAL}_stride-5_schedule-cosine"), BLUE),
        ("+ every frame of the 2 s history (25 fps)", seeds(f"{pre}_epochs-8_{FINAL}_{fine}"), BLUE),
        ("+ each frame's movement as an input",
         seeds(f"{pre}_epochs-8_{FINAL}_{fine}_velocity-inputs-True"), BLUE),
        ("+ twice the training and flipped pitches: new final model",
         seeds(f"{pre}_epochs-16_{FINAL}_mirror-True_{fine}_velocity-inputs-True_swap-ends-True"),
         GREEN),
        ("+ 5 Bundesliga matches rounded to the grid, as extra data",
         seeds(f"{pre}_epochs-16_{FINAL}_mirror-True_{fine}_velocity-inputs-True_swap-ends-True"
               "_data-both-grid"), ORANGE),
        ("+ 4 s of history instead of 2 s",
         seeds(f"{pre}_epochs-16_{FINAL}_mirror-True_observed-96_history-every-1_stride-5_"
               "schedule-cosine_velocity-inputs-True_swap-ends-True_data-both-grid"), ORANGE),
    ]
    dots(rows, float(np.mean(final)), "Reading every frame of the history is the largest gain",
         "improvements.png", "average error on validation, everyone graph (m), lower is better")


def layers() -> None:
    """Our message layer against ready-made PyG layers, same data and training."""
    pre = "neighbors-all_ball-held_epochs-8_hidden-size-128_rounds-3"
    post = "observed-46_history-every-1_stride-5_schedule-cosine"
    ours = seeds(f"{pre}_aggregation-attention_loss-distance_{post}")
    rows = [
        ("No other players", seeds(f"neighbors-0_ball-held_epochs-8_{FINAL}_{post}"), INK),
        ("SAGEConv: mean of states, no edge inputs", seeds(f"{pre}_loss-distance_{post}_layer-sage"),
         GREY),
        ("GINEConv: sum, edge inputs added to states",
         seeds(f"{pre}_loss-distance_{post}_layer-gine"), GREY),
        ("GATv2Conv: attention, 4 heads", seeds(f"{pre}_loss-distance_{post}_layer-gatv2_heads-4"),
         GREY),
        ("TransformerConv: attention, 4 heads",
         seeds(f"{pre}_loss-distance_{post}_layer-transformer_heads-4"), GREY),
        ("Ours: mean of messages", seeds(f"{pre}_loss-distance_{post}"), BLUE),
        ("Ours: attention over messages", ours, GREEN),
    ]
    if not ours:
        print("skipped layers.png: no runs")
        return
    dots(rows, float(np.mean(ours)), "Attention matters more than which layer provides it",
         "layers.png", "average error on validation, everyone graph (m), lower is better")


def datasets() -> None:
    """The same model on SoccerTrack, on DFL, and on DFL rounded to SoccerTrack's grid."""
    path = FOLLOWUP / "datasets.json"
    if not path.exists():
        print("skipped datasets.png: no", path)
        return
    table = json.loads(path.read_text())
    groups = list(table)  # dataset names, in order
    series = [("Fitted straight line", GREY), ("Trained on SoccerTrack, no other players", "#f3b49a"),
              ("Trained on SoccerTrack, everyone", ORANGE),
              ("Trained on this data, no other players", "#9cc3ee"),
              ("Trained on this data, everyone", BLUE)]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    width = 0.16
    for i, (name, color) in enumerate(series):
        values = [table[group].get(name) for group in groups]
        x = np.arange(len(groups)) + (i - 2) * width
        kept = [(xi, v) for xi, v in zip(x, values) if v is not None]
        ax.bar([xi for xi, _ in kept], [v for _, v in kept], width=width, color=color, label=name)
        for xi, v in kept:
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylabel("average error over the next 2 s (m)")
    ax.set_title("The position grid, not the league, separates the two datasets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    save(fig, "datasets.png")


def main() -> None:
    """Draw every follow-up figure."""
    grid()
    test_vs_baselines()
    k_study()
    lookback()
    horizon()
    improvements()
    layers()
    datasets()


if __name__ == "__main__":
    main()
