# What an excellent CS224W project Colab looks like

Notes from opening the real notebooks behind strong past CS224W projects, plus the course's own
guidance. Written 2026-12-05 for our Colab, which is due 2026-12-10.

## Scope and caveats

- The Fall 2026 project handout lists all six projects below under "Examples of good projects".
  That list judges the whole project, which is mostly the blog. **We do not know any project's
  Colab score.** Each judgment below is ours, made against the 15 + 10 point rubric.
- How we accessed them: medium.com returned a Cloudflare challenge, so we read each post from its
  Wayback Machine snapshot (2025-10-02 for the stock, newswire and water posts; 2026-10-19 for
  the others). We took the notebook link from the post, then downloaded the raw `.ipynb` with
  `drive.google.com/uc?export=download&id=<id>` or `raw.githubusercontent.com`. Counts come from
  parsing the JSON. "Comment lines" counts only full-line `#` comments.
- Readable: 5 of 6 projects (8 project notebooks), plus 3 reference Colabs (two from PyG, one
  CS224W homework). Unreadable: Code Similarity, whose Drive file now returns 404.

## Key takeaways

1. **The course points to PyG's Colab page as its examples of good Colabs.** The handout says
   "See here for examples of good Google Colabs" and links to
   `pytorch-geometric.readthedocs.io/en/latest/notes/colabs.html`. That page lists PyG's
   official tutorial Colabs and the CS224W Medium tutorials. Those notebooks share a style: a
   title, short prose before every code cell, one section per stage of the pipeline, and
   figures shown inline.
2. **None of the past notebooks would earn full marks for both code and documentation.** Each is
   strong on one side:
   - graphE2G has the best documentation: 54 markdown cells, a sentence before almost every code
     cell, a constants section, and an architecture diagram.
   - Stock DGT has the best reproducibility design: one notebook, data and checkpoints in one
     public GitHub repo, a "skip training, load checkpoints" path, and a results table computed
     by code that matches the corrected blog.
   - The Particle notebook (with the GNS notebook it adapts) has the best tutorial flow and the
   best visualization: an HTML5 animation of predicted vs real rollout.
3. **Docstrings are almost absent everywhere** (0–6 per notebook). The rubric names "class/function
   descriptions" explicitly, so this is the cheapest place for us to beat every example.
4. **Most of these notebooks no longer run in a fresh runtime.** Causes we observed: install URLs
   pinned to old torch wheels, data on a student GCS bucket (now 403), a GitHub data path that
   moved (404), a deleted Drive file (404), private Drive paths, an interactive wandb login, and
   a 3-hour training cell in the Run-all path.
5. **Results often disagree with the blog.** Water and Particle print numbers the blog does not
   report, and Stock keeps a stale heading that contradicts its own table. Only graphE2G and the
   corrected Stock notebook reproduce the blog's headline numbers.

## Official guidance

From the Fall 2026 handout (section 4.4) and the rubric document, both linked from
`web.stanford.edu/class/cs224w/projects.html`:

- The Colab must include:
  - a high-level summary of what the code is about and what the task is;
  - all the code to reproduce the blog's results, including data preprocessing, the model
    definition, and the train and evaluation pipeline;
  - detailed comments on what each cell does.
- Colab, 25 points:
  - code correctness and design, 15 points;
  - documentation (class and function descriptions, comments in code), 10 points.
- The blog must link "your Google Colab that can be used to reproduce your results".
- The handout requires the dataset to be public. Our processed data is CC BY 4.0, inherited from
  SoccerTrack v2, so hosting it on GitHub is fine.
- The course's own homework Colab (Colab 4, Autumn 2026) has a title, a "Device" markdown cell
  ("We recommend using a GPU…"), then "Installation", numbered sections, and comments in its
  code. Its install cell pins `torch==2.7.0`.

## Per-notebook notes

### 1. Stock Market Forecasting with Differential Graph Transformer

- **URL and access.** `colab.research.google.com/drive/1giTiIwPRgwgwhSAhqp1rz37m48asWQQj`,
  downloaded through `drive.google.com/uc`. Data repo: `github.com/AlienKevin/sp500` (192 MB).
- **Cells.** 44: 18 markdown, 26 code. All 26 code cells were saved with their outputs. The
  notebook metadata says it ran on a T4 GPU.
- **Sections.**
  1. Install Dependencies
  2. Dataset Construction: Download Dataset, then EDA subsections whose headings state claims
     ("Global Mutual Information Captures Shared Trends Well"…), then Construct Temporal PyG
     Dataset
  3. Differential Graph Transformer
  4. GRU Baseline
  5. Driver
  6. Evaluation on Price Regression with RMSE and MAE
  7. Training
  8. Results…
  9. Visualize Results
- **Data and setup.** `%pip install torch_geometric torch pandas wandb` (wrapped in `%%capture`),
  then a Drive mount, then `!git clone` of the 192 MB repo (S&P 500 CSV, precomputed correlation
  matrices, trained weights), moved into the Drive folder. Setup takes a few minutes. Two PyG
  Temporal classes are pasted into the notebook "because the library has dependency issues with
  PyG". That is a sensible fix, and the comment explains it.
- **Training.** It can do both. A training cell does a grid of 9 configurations × 2 learning
  rates for 100 epochs each; the markdown says it takes "3 hours on a T4" and that you may skip it
  because checkpoints are already downloaded. The evaluation cells then reload the checkpoints
  with `torch.load(..., weights_only=True)`.
- **Model code.** Plain `nn.Module` classes: `RMSNorm`, `MultiheadDiffAttn` (adapted from
  Microsoft's reference implementation, with credit), `FeedForward`, `Attention`, `DGT`, `GRU`,
  and `Driver`. PyG supplies only `to_dense_adj` and the `Data` snapshots. There is a one-line
  `#` comment above most classes and functions, but only 3 of 77 definitions have docstrings,
  and those 3 are copied code. There are 80 comment lines in 897 lines of code. The seed is fixed
  at 42. The device is chosen automatically (cuda, then mps, then cpu).
- **Visualizations.** Six figures: four EDA plots of correlated stocks and two plots of
  predicted vs real AAPL price. These are the same figures as in the blog.
- **Results.** A test table built by code from the checkpoints, sorted by RMSE. Dual MI is best
  (RMSE 0.260), which matches the blog's Jan 2025 correction. The blog's original "Takeaway 2"
  (local MI is best) and the notebook headings "Results Show Local Mutual Information Performs
  the Best" were never updated, so they contradict the table.
- **Fresh runtime.**
  - `drive.mount` requires interactive authorization.
  - Cell 2 calls `shutil.rmtree` before `shutil` is imported. That raises `NameError` whenever
    the Drive folder already exists in a new session. The cell also deletes a folder in the
    user's Drive.
  - The training cell is in the Run-all path, with `track_with_wandb = True`, so Run-all prompts
    for a wandb login and then trains for about 3 hours.
  - `natsort` is imported but never installed (we did not verify whether Colab preinstalls it).
- **Rubric judgment.** Strong on code and design: one end-to-end notebook, a clean set of
  configurations, checkpoints, results generated by code, and figures that match the blog.
  Points lost:
  - no title or summary cell (the first cell is "# Install Dependencies");
  - almost no docstrings;
  - many code cells without a markdown explanation;
  - stale headings;
  - the Drive and wandb side effects;
  - training that cannot be turned off.

### 2. graphE2G: Linking Genes and Their Regulatory Elements

- **URL and access.** `colab.research.google.com/drive/1bNIWmfjucDMIip3ojp3n-4BnA3yNF_O4`, via
  `drive.google.com/uc`.
- **Cells.** 95: 54 markdown, 41 code. Outputs are saved for 10 cells.
- **Sections.**
  1. Title, plus a summary paragraph (it still says "Medium post (link TBD)")
  2. Device ("Please run this notebook on a CPU")
  3. Package installation
  4. Package imports
  5. Misc notebook-wide setup (seed, plot style)
  6. Constants
  7. Data download
  8. Data processing (one subsection per source)
  9. Graph construction (Explanation, then Code)
  10. Graph exploration
  11. Dataset split (Explanation, then Code)
  12. GNN layer definitions (Block 1, 2, 3, with an embedded architecture diagram)
  13. Training & Evaluation
  14. "That's a wrap!"
- **Data and setup.** Installs `torch-scatter`, `torch-sparse` and `torch-geometric` from
  version-specific wheel URLs (code copied from CS224W homework), then DeepSNAP from git, then
  `pysam`. Data comes from GitHub raw (CRISPRi TSV) and two Dropbox links: a Hi-C zip of
  **2.55 GB**, plus an ATAC file. Each download is skipped if the file already exists. Setup takes
  several minutes or more, mostly the Hi-C download and unzip.
- **Training.** From scratch on CPU: 500 full-batch epochs; the best model is kept with
  `copy.deepcopy`. The notebook does not state the runtime, and the training cell's output was not
  saved.
- **Model code.** `HeteroGNNConv(pyg_nn.MessagePassing)` with `message_and_aggregate` and
  `update`, `HeteroGNNConvWrapper(HeteroConv)`, and `HeteroGNN`. They credit code adapted from
  CS224W Colab 5. There are no docstrings at all (0 of 23); comments instead (142 comment lines in
  770). A constants cell puts a comment on every constant, and a markdown note explains a DeepSNAP
  limitation, with links.
- **Visualizations.** A node-type and message-type distribution plot, and a precision-recall
  curve for train, val and test against a distance baseline.
- **Results.** Prints "train 0.724, val 0.509, test 0.468" AUPRC, which **matches the blog**
  (0.72 / 0.51 / 0.47).
- **Fresh runtime.** As of today the CRISPRi GitHub raw URL returns **404**, so the data cell
  fails. DeepSNAP is unmaintained, and the wheel-URL install pattern assumes Colab's torch has
  matching wheels. There are also deprecation warnings (seaborn `ci=`, pandas
  `SettingWithCopy`).
- **Rubric judgment.** Best documentation of the set: a sentence or two before nearly every code
  cell, an "Explanation" and "Code" pair for each hard step, and every constant explained.
  Points lost:
  - no docstrings;
  - fragile external data;
  - the "link TBD" placeholder;
  - no saved training output.

### 3. Predicting Water Quality in Unmonitored Networks with RGCNs

- **URL and access.** The post links a Drive folder
  (`drive/folders/1ZilDe1-CsAcOclmduJzL4ZrcZhrqSAxa`). We listed it through
  `drive.google.com/embeddedfolderview`. It holds `rgcn.ipynb`, `data generator.ipynb` and a
  `cs224wdatasets/` folder of 469 `.pkl` graphs. Both notebooks came through `drive.google.com/uc`.
- **rgcn.ipynb.** 26 cells: 8 markdown, 18 code.
  - Sections: Data Preprocessing (convert to PyG; plot two random graphs; collect features for
    standardization), then Baseline Models (Simple GCN; RGCN), then Our Model (RGCN with edge
    features and Transformer), then a metric comparison plot.
  - It was **executed locally on Windows**: the outputs show `C:\Users\…\miniforge3`, and the
    kernelspec metadata says Python 2.7.6. There is no install cell. It reads
    `./cs224wdatasets`, which the user must copy over from Drive by hand.
  - Model: `RGCNConv` plus a custom `MessagePassing` with edge attention, and a Transformer
    feature extractor. Only 3 of 29 definitions have docstrings.
- **data generator.ipynb.** 9 cells with **0 markdown**. One code cell is 588 lines.
  - The install cell runs `pip install torch-scatter -f $scatter_src` with `scatter_src`
    undefined, and its saved output is pip's "-f option requires 1 argument" error.
  - The last cell's saved output is an `AttributeError`: `geopandas.datasets` was removed in
    GeoPandas 1.0.
- **Results vs blog.** The blog reports MSE 0.0068, MAE 0.0408, R² 0.9916. The notebook prints
  Test MSE 0.0107, MAE 0.0273, R² 0.9790 (and val MSE 0.0095). **They do not match.**
- **Correctness bug.** `best_model_state = model.state_dict()` saves references, not a copy, so
  later optimizer steps overwrite it in place. The "best" model it reloads is really the last
  epoch's.
- **Rubric judgment.** Weak Colab, despite a good blog: split across two notebooks, not run in
  Colab, manual data steps, an error left in the outputs, numbers that differ from the blog,
  sparse documentation, and a best-model bug.

### 4. Tracing Historical Political Leaning in Newspapers with GNNs

- **URL and access.** The post links `github.com/poonamsahoo/newswire-graphs` rather than a
  Colab. We read it through the GitHub API and `raw.githubusercontent.com`.
- **Structure.** **13 notebooks** in DATA, HOMOGNN, HETEROGNN and EVAL. The README describes each
  one, which is good. Example: `HETEROGNN/[FIN] hetero_train.ipynb` has 19 cells (3 markdown, 16
  code), PyTorch Lightning models, and `HeteroConv` over `GATConv` and `SAGEConv`.
- **Data and setup.** Every notebook mounts Drive and reads private paths such as
  `karsen_redo/HETEROGNN/{topic}_{decade}…_hetgraph.pt` under
  `/content/drive/MyDrive/cs224w_project`. Some cells run bare `pip install torch`. Most outputs
  were cleared.
- **Documentation.** There is a markdown summary at the top of each notebook, and a description
  string above each class. That string sits *before* the `class` line, so it is not a docstring.
  The model's `__init__` reads a global `data` variable.
- **Rubric judgment.** It cannot be reproduced from a fresh runtime, there is no single Colab,
  and the hidden globals hurt the design. The README layout is the one thing worth copying.

### 5. Learning Complex Dynamics of Particle Interactions through a Social Dynamics Lens

- **URL and access.** We found the post URL
  (`…/learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8`)
  in the Wayback CDX index. Its Colab is
  `colab.research.google.com/drive/15Al6Gavlrn5jJL_dA15nbD4-zUEz9BP4`, which is adapted from the
  earlier CS224W project "Simulating Complex Physics with Graph Networks: Step by Step"
  (`…/drive/1hirUfPgLU35QCSQSZ7T2lZMyFMOaK_OF`). We downloaded both.
- **Cells.** 43: 23 markdown, 20 code. The GNS template has 39 cells: 21 markdown, 18 code.
- **Sections.**
  1. Title
  2. Overview: authors, credit to the source Colab, dataset link, "run all cells in each section
     sequentially"
  3. Device ("We recommend using a GPU")
  4. Setup: print the torch and CUDA versions, then install matching wheels
  5. Dataset: what `metadata.json` holds, in prose
  6. Data Preprocessing: One Step Dataset, Rollout Dataset, then visualize a graph
  7. GNN Model: helper MLP; layers SIN, GAT and EGAT; the full GNN with a `gnn_type` switch
  8. Training: evaluation helpers, the training loop, "takes roughly 1 hour… skip and load
     checkpoint", the train cell, and a loss plot
  9. Load our checkpoint ("Do not run this block if you trained")
  10. Visualization
  11. Conclusion
- **Data and setup.** `!pip install torch-cluster/scatter/sparse -f
  https://data.pyg.org/whl/torch-1.13.1+cu116.html`, then `torch-geometric`. Data and
  checkpoints come from a student-owned GCS bucket with `!wget`.
- **Model code.** `pyg.data.Dataset` subclasses (`OneStepDataset`, `RolloutDataset`) and
  `pyg.nn.MessagePassing` subclasses that override `message` and `aggregate`. Only 5 of 42
  definitions have docstrings (38 comment lines in 582). `.cuda()` is hard-coded.
- **Visualizations.** A graph snapshot, train and val loss curves, and a **side-by-side rollout
  animation of ground truth vs prediction** (`FuncAnimation` → `HTML(anim.to_html5_video())`).
- **Results vs blog.** The blog reports SIN after 4 epochs: one-step MSE 9.96e-09 and rollout MSE
  0.049. The notebook's `params` set `epoch: 1`, and the saved outputs show only one-step eval
  losses, with no rollout MSE. **Not reproduced in the notebook.**
- **Fresh runtime.** As of today the bucket URLs return **403 and 404**, so the data and
  checkpoint cells fail. The saved outputs even show 403s from a *different* bucket than the code
  now points to, which means the outputs are stale. The cu116 wheels will not match Colab's
  current torch.
- **Rubric judgment.** Best tutorial structure and best visualization, and a sensible
  skip-training path. It now loses heavily on correctness: the notebook cannot run, does not
  reproduce the blog's numbers, and has few docstrings.

### 6. Code Similarity Using Graph Neural Networks

The Colab link (`…/drive/1-dOxWFYQSGy-6_airHcHHIE1xHE42rYA`) returns Drive **404**, and Wayback has
no copy. Unreadable. Lesson: a Drive link can disappear. Keep a copy of the notebook in the GitHub
repo.

### Reference Colabs (style only)

- **PyG "Introduction: Hands-on GNNs"** (Drive `1h3-vJGRVloF5zStxL5I0rSy4ZUPNsjy8`): 17 cells, 9
  markdown and 8 code, with 43 inline images. The first cell installs packages and defines plot
  helpers. Each code cell is followed by prose that interprets its output.
- **PyG "Link Prediction on MovieLens"** (`1xpzn1Nvai1ygd_P5Yambc_oe4VBPK_ZT`): 24 cells, 11
  markdown and 13 code. There is one section per pipeline stage: graph creation, splits, loaders,
  model, training, evaluation. This is the cleanest section template we saw.
- **CS224W Colab 4 (Aut 2026)**: 21 cells, 13 markdown and 8 code. Device and Installation come
  first, then numbered sections, and the code has many comments.

## Summary table

| Notebook | Cells (md/code) | Docstrings | Comment lines / code lines | Fresh-runtime status today | Results match blog |
|---|---|---|---|---|---|
| Stock DGT | 44 (18/26) | 3 / 77 | 80 / 897 | Mostly works; Drive mount, wandb prompt, 3 h training in Run-all | Yes (corrected blog); headings stale |
| graphE2G | 95 (54/41) | 0 / 23 | 142 / 770 | Breaks: CRISPRi URL 404; 2.55 GB download | Yes |
| Water rgcn | 26 (8/18) | 3 / 29 | 106 / 818 | Breaks: no installs, manual data, run on Windows | No |
| Water data generator | 9 (0/9) | 4 / 7 | 93 / 575 | Breaks: bad pip cell, GeoPandas error | n/a |
| Newswire (1 of 13) | 19 (3/16) | 2 / 13 | 52 / 345 | Breaks: private Drive paths | Not checkable |
| Particle | 43 (23/20) | 5 / 42 | 38 / 582 | Breaks: GCS 403, old wheels | No |
| Code Similarity | — | — | — | Notebook gone (404) | — |

## What earns full marks, and what loses points

Our reading of the rubric, applied to what we saw.

**Code correctness and design (15 points):**

- Earns it:
  - one notebook that runs top to bottom with Runtime → Run all in a fresh runtime;
  - the numbers printed in the notebook are the blog's numbers;
  - a clear pipeline split into data, graph, model, training, evaluation and analysis;
  - functions that take their inputs as arguments rather than globals;
  - baselines scored with the same code;
  - seeds fixed;
  - best-model selection on validation, with the test split scored once.
- Loses points:
  - cells that fail (dead links, version-pinned wheels, interactive logins);
  - hidden global state;
  - results that differ from the blog;
  - training that cannot be skipped;
  - code split across many notebooks or private Drive paths;
  - silent bugs (state_dict aliasing).

**Documentation (10 points):**

- Earns it:
  - a title and summary cell (task, graph, model, headline result, how to run, runtime);
  - a markdown cell before every code cell, saying what the cell does and why;
  - a docstring on every class and function;
  - comments on shapes and on the reasoning behind non-obvious steps;
  - constants explained with units;
  - credit for adapted code.
- Loses points:
  - no top-level summary (Stock);
  - docstrings missing (all of them);
  - walls of code with no markdown (Water generator);
  - placeholders ("link TBD");
  - stale headings.

## Installing PyG on Colab now

From the official PyG installation page (docs 2.9.0, read 2026-12-05):

- "From PyG 2.3 onwards, you can install and use PyG without any external library required
  except for PyTorch": `pip install torch_geometric`. The docs say pyg-lib, torch-scatter and
  torch-sparse are "fully optional for basic usage", and recommend starting with the minimal
  install.
- Optional extensions need wheels that match both the torch and the CUDA version: `pip install
  pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html`.
  Wheels exist for torch 1.13 through 2.12. torch-cluster and torch-spline-conv were folded into
  pyg-lib ≥ 0.6.0. Conda packages are discontinued for torch > 2.5. PyG supports Python 3.10–3.14.
- PyPI today: torch_geometric **2.8.1** is the latest release (2026-10-12); torch is 2.15.0.
- Colab's runtime-version FAQ lists runtime 2026.10 as Ubuntu 24.04, **Python 3.13.18, PyTorch
  2.11.0, numpy 2.1.3**. The current default may be that version or newer.

**What this means for us** (we checked our code):

- `src/` and `scripts/` import only `MessagePassing`, `utils.softmax`, `utils.scatter`,
  `utils.degree`, `Data`, `Batch` and `DataLoader`.
- In PyG 2.8.1, `utils.scatter` falls back to `torch.scatter_reduce` when torch_scatter is
  missing, and `softmax` only needs pyg_lib on its CSR path.
- Our `pyproject.toml` already runs without any extensions.

So the install cell should be:

```python
# Install PyG only. Colab already has torch, numpy and matplotlib; extensions are not needed.
%pip install -q torch_geometric==2.8.1
```

- **Do not `pip install` our package or `uv sync` in Colab.** `pyproject.toml` pins
  `torch==2.14.1` and `numpy>=2.5.4` and requires Python ≥ 3.13. pip would replace Colab's torch
  (a GB-sized download, with a risk of mismatched CUDA libraries) and numpy (which forces a runtime
  restart).
- Use Colab's preinstalled torch, and print the versions so graders can see them. Our checkpoints
  are saved as state_dicts and loaded with `map_location="cpu"`. That should load under torch
  2.11, but **verify it in a fresh Colab**.

## Recommended skeleton for our notebook

Goals:

- One notebook, stored in the repo (for example `notebooks/soccer_forecast.ipynb`).
- Opened from `colab.research.google.com/github/<owner>/<repo>/blob/<tag>/notebooks/…`, so the
  link stays put and matches the GitHub tag.
- Run-all finishes on a free Colab runtime without a GPU, in about 10–15 min (a target; measure
  it).
- It is submitted with all outputs saved.

Runtime figures below are **estimates, to be measured in a fresh runtime**; replace them with
measured values before submitting.

| # | Section (markdown heading) | Cells | What it does | Est. runtime |
|---|---|---|---|---|
| 0 | Title and summary | md | Title, authors, links to the blog and the GitHub tag. One paragraph: from the last 2 s of all players and the ball, forecast each player's position 2 s ahead; players are graph nodes, edges link nearest players (or all of them), and messages carry relative position and velocity. Headline result. "How to run" with total runtime, and a note that a GPU is not needed. | — |
| 1 | Setup | md + 3 code | (a) `%pip install -q torch_geometric==2.8.1`. (b) Imports; print the Python, torch, PyG and CUDA versions; `device = "cuda" if available else "cpu"`. (c) `set_seed(0)` (`random`, `numpy`, `torch`), plus one config cell: constants with units (25 fps, 5 Hz sampling, 2 s past and 2 s future, the match splits) and the flags `TRAIN_FULL = False`, `RUN_PREPROCESSING = False`. | ~30 s |
| 2 | Data | md + 2–3 code | Describe SoccerTrack v2, its license and citation, and what the processed `.npz` files hold; show the split table. Download the 16 MB processed data from the GitHub tag (with a checksum or a file-count assert). Load one half and plot one frame on a pitch. | ~10 s |
| 2b | Preprocessing (raw to processed) | md + 2 code | The real `prepare_data` functions (`read_tracks`, `read_ball`, `read_event_frames`), shown and documented. Gated by `RUN_PREPROCESSING`, because each raw half is a 2.5 GB JSON on a gated HF dataset that needs a login. The markdown says this. | skipped (minutes if run) |
| 3 | Windows | md + 1–2 code | `window_starts` and `cut_window`: 2 s past to 2 s future, sampled at 5 Hz. Print window counts per split and the array shapes. | measure |
| 4 | Graph construction | md + 2 code | Nodes, features, edges (k nearest or all) and edge features. Formulas go in the markdown as plain text. `nearest_neighbor_edges` and `to_graph` return `Data`. Print one `Data`, and draw its edges on the pitch. | measure |
| 5 | Baselines | md + 1 code | `stand_still`, `keep_moving`, `fitted_line`, explained as things the GNN must beat. | measure |
| 6 | Model | md + 3 code | Message-passing equations, then `PlayerMessages(MessagePassing)` (with GATv2-style attention aggregation), then `Forecaster`, then the loss (distance loss; for multiple paths, only the best path is updated). Docstrings and shape comments; print the parameter count. | seconds |
| 7 | Metrics | md + 1 code | Define the error metrics and the travel ratio in plain text; `score` and `score_matches`. | seconds |
| 8 | Training | md + 2 code | The `train_one_epoch` and `train` loop: Adam, best-on-validation saved with `torch.save` or `deepcopy`, not a bare `state_dict()`. A **quick demo**: 1 epoch on a subset, printing loss and val error (~1–3 min). The full run is gated by `TRAIN_FULL`, and the markdown says "~1 h on an M1 Max GPU; Colab time not measured". | ~1–3 min |
| 9 | Load trained models | md + 1 code | Download `model.pt` and `config.json` for the runs the blog uses. Load each with `load_state_dict(..., strict=True)`. Assert that recomputed validation scores match `metrics.json` within a tolerance; this proves the inline model *is* the trained model. | measure |
| 10 | Results | md + 2–3 code | The validation table: baselines vs graph sizes vs ball versions, as mean ± std over 3 seeds. Then the test table, scored once, with a markdown note on that protocol. Then error vs horizon, and error by player group. Each caption names the blog table or figure it reproduces. | measure |
| 11 | Visualization | md + 2 code | One window on the pitch: past tracks, real future and forecast. A short animation of real players with forecast "ghosts" (`FuncAnimation` → `HTML(anim.to_jshtml())`, which needs no ffmpeg). | ~30 s |
| 12 | Attention and what-if | md + 2 code | Attention weights for one player. Move one player 1 m and show whose forecasts change. | measure |
| 13 | Conclusion | md | Findings in 3–5 bullets, limitations, one short data note about the ball track (no section), references, and credits for adapted code. | — |

If evaluating every run is slow, recompute the headline runs in the notebook, and load the stored
`metrics.json` for the rest of the sweep behind a `RECOMPUTE_ALL` flag. Say so in the markdown.

### Conventions

- A **markdown cell before every code cell**: one or two sentences on what the cell does and why,
  plus a runtime note when it takes more than a few seconds.
- **The first line of every code cell is a comment** saying what it does. The handout asks for
  "detailed comments of what each cell does".
- **A docstring on every class and function**, inside the definition: purpose, plus inputs and
  outputs with tensor shapes where they matter (for example "`positions`: (players, 10, 2)
  metres"). This follows our repo rule, and no past example did it.
- **Inline comments** for reasoning and shapes, not restatements of the code.
- **Keep the core code in the notebook**: graph construction, the `MessagePassing` layer, the
  model, the loss, training and metrics. Graders must see how the GNN is implemented. Pull only
  data and checkpoints from GitHub, not hidden code. Strict checkpoint loading (row 9) catches any
  drift between the notebook and the repo.
- **Seeds** are set in one place. Note in the markdown that MPS, CUDA and CPU can differ in the
  last digits, and state the tolerance we use.
- **Headings mirror the blog's sections**, so a reader can move between the two. Write result
  headings only after the final numbers exist.
- **Credit** adapted code and the dataset (SoccerTrack v2 paper, CC BY 4.0).

### Pitfalls to avoid (each one seen in a past notebook)

1. **Wheel URLs pinned to old torch versions** (Particle: `torch-1.13.1+cu116`). Install only
   `torch_geometric==2.8.1`.
2. **Undefined variables in the install cell** (Water: `-f $scatter_src`).
3. **Data on personal buckets, Dropbox, Drive, or moving GitHub paths** (Particle GCS 403,
   graphE2G GitHub 404, Code-Similarity Drive 404). Host data and checkpoints in our public repo
   at a fixed tag, and test the link in an incognito window.
4. **`drive.mount`, private Drive paths, deleting Drive folders** (Stock, Newswire). Mount
   nothing.
5. **Interactive logins** (Stock: wandb on by default; our raw data is a gated HF dataset). Keep
   them out of the default path.
6. **A long training run in the Run-all path** (Stock: 3 h). Gate it behind a flag; keep a short
   demo.
7. **Printed numbers that differ from the blog, or stale headings** (Water, Particle, Stock).
   Copy every blog number from the final notebook output.
8. **Hidden globals** (Newswire's model reads global `data`; GNS `train` reads global
   `valid_dataset`). Pass everything as arguments.
9. **Keeping the best model with `model.state_dict()`** (Water). Use `copy.deepcopy` or save to
   disk.
10. **Running locally and submitting the result as a Colab** (Water: Windows paths, Python 2
    metadata). Do the final run in a fresh Colab runtime, then save with outputs. Do not clear the
    outputs (Newswire).
11. **Many notebooks** (Newswire: 13). Submit one.
12. **No summary cell** (Stock). Cell 0 is the title and summary.
13. **Deprecated or unmaintained dependencies** (DeepSNAP, `geopandas.datasets`, seaborn
    `ci=`). Use only torch, PyG, numpy and matplotlib.
14. **`.cuda()` hard-coded** (Particle). Select the device in one variable, and load checkpoints
    with `map_location="cpu"` (our checkpoints were saved from MPS).
15. **Installing our package in Colab** (our pins would replace torch and numpy). Do not.
16. **A description string placed above the `class` line** (Newswire). It is not a docstring.

### Checklist before submitting

- [ ] In a new incognito session, open the Colab link → Runtime → "Disconnect and delete
      runtime" → Run all. It finishes with no errors, within the stated time, on the default
      runtime.
- [ ] Every number and figure in the blog appears in the notebook output, and the two agree.
- [ ] The notebook is saved with its outputs, and the share setting is "Anyone with the link can
      view" (or the link is a `colab…/github/…` URL to a public repo at a tag).
- [ ] Every function and class has a docstring, and every code cell has a markdown cell before it
      and a comment on its first line.
- [ ] Versions are printed, and only `torch_geometric==2.8.1` is installed.
- [ ] No Drive mount, no logins, no placeholders ("TBD").

## Sources

- Fall 2026 project handout:
  `docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ` (exported as text and HTML)
- Rubric: `docs.google.com/document/d/1ge_KFb3BxPFRYFKUy5WrUjRLrgOHEGQxzMYxts_mpS0`
- Both are linked from `web.stanford.edu/class/cs224w/projects.html`.
- PyG Colab list ("See here" in the handout): `pytorch-geometric.readthedocs.io/en/latest/notes/colabs.html`
- PyG installation: `pytorch-geometric.readthedocs.io/en/latest/install/installation.html`
- PyG source (2.8.1): `torch_geometric/utils/_scatter.py` and `_softmax.py` on GitHub
- Colab runtime versions: `research.google.com/colaboratory/runtime-version-faq.html`
- Posts, read through `web.archive.org` snapshots of `medium.com/stanford-cs224w/<slug>`:
  - `stock-market-forecasting-with-differential-graph-transformer-62d095ebc821`
  - `tracing-historical-political-leaning-in-newspapers-with-gnns-948b253dee9d`
  - `predicting-water-quality-in-unmonitored-networks-with-rgcns-c72fdd177f0d`
  - `code-similarity-using-graph-neural-networks-1e58aa21bd92`
  - `graphe2g-linking-genes-and-their-regulatory-elements-using-graph-neural-networks-a307c29341bf`
  - `learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8`
- Notebooks: the Drive IDs and GitHub paths are given in each section above.
