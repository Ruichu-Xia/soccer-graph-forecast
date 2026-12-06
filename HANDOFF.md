# Handoff

**Forecasting Soccer Player Movement with Graph Neural Networks**: How many players does a forecast need, and who reacts when one player moves?

Status on Dec 5, 2026. Due Dec 10: a Medium blog post (50 points), a Colab notebook (25), and
the Medium account name (5). The research is done: every choice is frozen and the test matches
were scored once. Nothing graded is written yet.

## Start here: two visual guides

Open these in a browser after cloning; GitHub shows `.html` files as source.

- [`handoff/handoff.html`](handoff/handoff.html): the whole project step by step. It covers why
  each part exists, the results with every figure, how the repo fits together, the rubric gaps,
  and a day-by-day plan.
- [`handoff/blueprint.html`](handoff/blueprint.html): what strong past CS224W posts and Colabs
  look like, with a section-by-section plan for our post (word budgets, figures, snippets) and a
  cell-by-cell plan for the Colab. It also has Medium's rules for drafts, GIFs and code,
  references to cite, and a checklist to finish with.
- [`handoff/research/`](handoff/research/): the notes behind the blueprint. The Colab outline and
  past notebooks' pitfalls are in `colab_examples.md`; Medium mechanics are in
  `exemplar_blogs_and_medium.md`.

Both pages are snapshots from Dec 5, 2026. The numbers in them come from `results/`.

## What we found

1. **The graph model beats physics on unseen matches.** Test ADE 1.417 m against 1.690 m for a
   damped straight line fitted to the last second (16% lower; 21% on validation). Match M9 is
   harder for every method, but the model wins on both test matches.
2. **A forecast mostly needs the nearest players.** Connecting each player to its 8 nearest gives 91% of
   the gain from connecting every player on validation, 88% on test. Far players add a little (0.013 m).
3. **Who reacts when one player moves.** Move one player 1 m: with attention, forecasts within 5 m change 5.0×
   more than at 20–40 m, and teammates react more than opponents (0.85 vs 0.64 cm). A mean model
   of the same size reacts evenly (1.1×), like a crowd. Attention learns this on its own: in its
   last round the nearest player gets 23% of a player's attention (even share: 4.8%).
4. **What we tried.** Distance loss, a bigger model, and attention each lowered validation error
   (1.209 → 1.156 m) and were kept. Six forecast paths and mirror-flipped training did not help.
   Forecasts stay cautious: they cover about 84% of the distance players really travel.

Not claimed: real cause and effect (the what-if probes the model, not the players), other
leagues, or accuracy beyond 2 s. The test matches are used up: do not tune anything on them.

## Where things are

| What | Where |
|---|---|
| Code | `src/soccer_forecast/` (package), `scripts/` (one script per job), `tests/` |
| Data | `data/processed/`; source, license and changes in `data/README.md` |
| Numbers | `results/`: every run's `config.json` and `metrics.json`, final checkpoints, test scores, what-if, attention and subset summaries |
| Figures | `figures/*.png` for the post (`scripts/figures.py`), diagram sources in `figures/diagrams/`, `figures/viewer.gif` |
| How to run | `README.md` |
| Visual guides and research notes | `handoff/` (see the top of this file) |
| Colab notebook | `notebooks/soccer_player_forecasting.ipynb` |

Final runs are named
`neighbors-<k>_ball-held_hidden-size-128_rounds-3_aggregation-attention_loss-distance_seed-<s>`.

## What is left for the grade

| Rubric item | Points | We have | To do |
|---|---:|---|---|
| Motivation, data and task | 10 | The question, the data pipeline, related-work notes | Write it; open with the what-if question |
| Model explanation | 10 | A reason for every component; model and graph diagrams | Map each design choice to the problem |
| Insights and results | 10 | Ablations, mean vs attention, explainability (attention, what-if), error by subset, test | Select and explain; one takeaway per chart |
| Figures | 10 | 12 PNGs (8 charts, 4 diagrams) and a GIF in `figures/` | Captions; a screenshot of code output |
| PyG snippets | 10 | Clean code: edges, `Data`, `MessagePassing` with softmax, `Batch` | Pick and explain 3 to 4 snippets |
| Colab code | 15 | `notebooks/soccer_player_forecasting.ipynb`: runs end to end in about 100 s on a laptop CPU and reproduces every saved score | Make the repo public; run it once in a fresh Colab runtime and save it there |
| Colab docs | 10 | A markdown cell before every code cell, a docstring on every function | Add the blog link to the title cell |
| Medium account name | 5 | Nothing | Create the account; submit its name |

## Plan to Dec 10

The blog post and the Colab are independent and similar in size, so they split well between two
people. Both reuse `figures/`.

- **Blog post.** Hook (who reacts when one player moves, with the GIF) → data and task → from players to a graph
  (snippets: `nearest_neighbor_edges`, `to_graph`) → the model (`PlayerMessages`) → does it work
  (test chart, error by group) → how many other players a forecast needs (k study) → what we tried (ablations) →
  who reacts when one player moves (`influence`, what-if and attention charts) → limits → links.
- **Colab.** Drafted and tested: `notebooks/soccer_player_forecasting.ipynb`.
  - **What it does:** installs PyG, clones this repo for data and checkpoints, and builds every
    step inline (moments, graphs, baselines, model, training). It trains for 3 epochs to show
    learning, then loads our checkpoints strictly. It asserts that the recomputed validation and
    test scores match the saved ones, rebuilds the results tables, and runs the what-if and
    attention analyses on samples.
  - **What is left:**
    1. Make the repo public; the clone in section 2 needs it.
    2. Optionally set `REPO_REF` to a release tag.
    3. Open the notebook from its Colab badge, run Runtime → Run all, and save the notebook with
       its outputs.
    4. Share it with "anyone with the link" and add the blog link to its title cell.
  - **Runtime:** expect a few minutes on Colab's free CPU (measured 100 s on an M1 Max CPU).
  - **Editing:** edit the notebook directly. The script that generated it is not in the repo.
- **Before submitting.** Run the Colab top to bottom in a fresh runtime; check every number in
  the post against `results/`.

Optional: a what-if on a test match (about 1.5 h per team probe, several hours per player probe).
