"""Make the blog post's pictures that are not charts: two code outputs and two equations.

- blog/images/graph_output.png: what one moment looks like as a PyG graph, printed.
- blog/images/training_log.png: the first and last epochs of the final model's training log.
- blog/images/eq_update.png and eq_attention.png: the message-passing update and its attention.

The code outputs are real: the graph is built from a validation match here, and the log is read
from the saved run. They are drawn as text so they stay sharp at Medium's full width.
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from torch_geometric.loader import DataLoader

from soccer_forecast.graphs import load_graphs

OUT = Path("blog/images")
RUN = Path("results/followup/runs") / (
    "neighbors-all_ball-held_epochs-16_hidden-size-128_rounds-3_aggregation-attention_"
    "loss-distance_mirror-True_observed-46_history-every-1_stride-5_schedule-cosine_"
    "velocity-inputs-True_swap-ends-True_seed-0")
WIDTH, MARGIN, SIZE = 1400, 36, 23  # pixels; SIZE is the font size
INK, MUTED, PAPER, SHADE = "#1b1f23", "#6a737d", "#ffffff", "#f3f4f6"


def cell(code: str, output: str, path: Path) -> None:
    """Draw a notebook-style cell: the code on a grey band, its printed output below."""
    mono = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), SIZE)
    line = SIZE + 11
    code_lines, out_lines = code.split("\n"), output.split("\n")
    height = 3 * MARGIN + line * (len(code_lines) + len(out_lines)) + 26
    image = Image.new("RGB", (WIDTH, height), PAPER)
    draw = ImageDraw.Draw(image)
    band = MARGIN + line * len(code_lines) + 22
    draw.rounded_rectangle([MARGIN // 2, MARGIN // 2, WIDTH - MARGIN // 2, band], 10, fill=SHADE)
    y = MARGIN
    for text in code_lines:
        draw.text((MARGIN, y), text, font=mono, fill=INK)
        y += line
    y = band + MARGIN // 2 + 8
    for text in out_lines:
        draw.text((MARGIN, y), text, font=mono, fill=MUTED if text.startswith("...") else INK)
        y += line
    image.save(path)
    print("wrote", path, image.size)


def wrapped(text: str, width: int = 92) -> str:
    """Break a long printed line at commas, the way a narrow notebook cell would."""
    return "\n".join(textwrap.wrap(text, width, subsequent_indent="     "))


def equation(tex: str, path: Path) -> None:
    """Render one display equation on white, at twice the size it will be shown."""
    fig = plt.figure(figsize=(12.2, 1.5))
    fig.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=30, color=INK)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    """Build the graphs once, print them, and draw the four pictures."""
    OUT.mkdir(parents=True, exist_ok=True)
    graphs = load_graphs(["117093"], k=8, hold_ball=True, n_observed=46, history_every=1)
    graph = graphs[1200]
    batch = next(iter(DataLoader(graphs, batch_size=128)))
    senders, receivers = graph.edge_index[:, :8].tolist()
    cell("graph = to_graph(window, k=8)   # one moment, 8 nearest players\n"
         "print(graph)\n"
         "print(graph.edge_index[:, :8])  # who sends to whom\n"
         "print(next(iter(DataLoader(graphs, batch_size=128))))",
         "\n".join([wrapped(str(graph)), f"tensor([{senders},", f"        {receivers}])",
                    wrapped(str(batch))]),
         OUT / "graph_output.png")

    log = (RUN / "log.txt").read_text().strip().split("\n")
    cell("!python scripts/train.py --neighbors all --aggregation attention \\\n"
         "    --observed 46 --history-every 1 --epochs 16 --schedule cosine ...",
         "\n".join([*log[:3], "...", *log[-2:]]), OUT / "training_log.png")

    equation(r"h_i' \;=\; h_i + \mathrm{Update}\left(h_i,\ \sum_{j \in \mathcal{N}(i)} "
             r"w_{ji}\,\mathrm{Message}(h_i,\,h_j,\,e_{ji})\right)", OUT / "eq_update.png")
    equation(r"w_{ji} \;=\; \mathrm{softmax}_{j \in \mathcal{N}(i)}\left(a^{\top}\,"
             r"\mathrm{LeakyReLU}\left(W\,[\,h_i \,\Vert\, h_j \,\Vert\, e_{ji}\,]\right)\right)",
             OUT / "eq_attention.png")


if __name__ == "__main__":
    main()
