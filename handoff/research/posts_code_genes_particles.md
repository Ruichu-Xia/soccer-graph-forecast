# Study notes: three CS224W blog posts (code similarity, graphE2G, particle dynamics)

Purpose: learn what makes strong CS224W Medium posts so we can model our soccer-forecast post and Colab on them. Each section below covers one post. Post 3 (particle dynamics) is closest to our topic, so it gets the deepest treatment and a short "relevance to us" list. A cross-post comparison table is at the end.

## Sources and method

- All three normal Medium URLs returned HTTP 403 to automated fetches on 2026-12-05. Every note below comes from the Wayback Machine captures of 2025-09-25 (`20250925004124` for posts 1 and 3, `20250925004223` for post 2), reached through `https://web.archive.org/web/2025/<url>`. I also used the authors' own linked Colab notebooks where Google Drive served them. I used no other mirror.
- I parsed the archived HTML myself (headings, paragraphs, figures, captions, code blocks, links), not a summary.
- Images: the archive served all 10 code-similarity images (the AST picture came back as a blank placeholder), 4 of 30 particle images, and none of the 23 graphE2G images. The Wayback image endpoint then started refusing requests. For images I could not open, the figure type comes from the caption, the surrounding text, the file extension (`.gif`, `.png`, `.jpeg`), and the pixel size.
- Word counts: "Medium" is the `wordCount` and reading time in the page metadata. "Prose" is my count of headings, paragraphs, list items, and captions, without code and references.
- "Strict-grader judgment" is my opinion against the rubric in our brief. Everything else is what the post or notebook shows.

---

## 1. Code Similarity Using Graph Neural Networks

URL: https://medium.com/stanford-cs224w/code-similarity-using-graph-neural-networks-1e58aa21bd92

### Metadata

| Item | Value |
|---|---|
| Medium author account | Abhay Singhal (`@abhay_singhal`) |
| Team in byline | Abhay Singhal, Suhas Chundi, Patrick Donohue (3 people) |
| Byline sentence (exact) | "By Abhay Singhal, Suhas Chundi, and Patrick Donohue as part of the Stanford CS224W course project." |
| Published | Apr 21, 2023 (last edited May 15, 2023) |
| Medium reading time | 9 min (Medium count: 2,047 words) |
| My counts | About 1,370 prose words, 406 code words, 278 reference words. 10 figures, 2 with captions. 5 code blocks. 0 GIFs. |

The byline is a plain paragraph right under the title. The next line is the Colab link: "The code and documentation for this project are available at <Colab URL>".

### Section outline

The "headings" are bold paragraphs, not Medium H2/H3 headings, so the post has no real navigable structure.

1. **Introduction**: Code similarity matters for search, plagiarism detection, completion, and refinement. Programs that look different can do the same thing. Pre-trained models (CodeBERT, IntelliCode) dominate; graph methods are rare. The task: given a code segment, retrieve the most semantically similar ones.
2. **Background**: code2vec (AST paths, no GNN), MISIM (GCN with careful features), CodeBERT (125M parameters, 250 h of training). The team will try "more complicated" GNNs.
3. **Data**: CodeXGLUE's POJ-104 (32K C++ segments, "split across 64 problems"). Preprocessing: Clang → AST → NetworkX → PyG `Data`. A leaderboard table of MAP@R scores follows.
4. **Evaluation Metric**: MAP@R with R = 499, explained in words, then a code snippet that computes it.
5. **Implementation**: A `GNNStack` (conv layers, SAGPooling, MLP, mean pool) with switchable conv type.
6. **GraphSAGE**: Formula image, then three result panels for embedding sizes 400, 128, and 96. The text says the model shows "high bias AND high variance".
7. **GAT**: Formula images, a result panel, then two hypotheses for failure: (1) permutation-invariant aggregation ignores AST child order, shown with two C++ loops in swapped order; (2) AST nodes lack literals and operators, shown with an AST image.
8. **OrderGNN**: A custom `MessagePassing` layer with `LSTMAggregation` (order-sensitive). Memory limits batch size to ≤ 24. It beats GraphSAGE and GAT on loss, validation error, and MAP@R.
9. **Future work**: Two bullets: a memory-light order-sensitive aggregator, and MISIM's CASS tree instead of the AST.
10. **Conclusion**: They did not reach industry models but "significantly outperformed" code2vec. OrderGNN was best.
11. **References**: 10 entries.

### Hook, data, and task

- Hook (paragraphs 1–2): a concrete list of applications, then a crisp tension: "two programs with different syntactic structures can still be semantically similar (e.g. bogosort and quicksort)". The second paragraph places GNNs against BERT-style code models and claims the graph route is under-explored. It reads as a motivation for students, not a story.
- Dataset: one paragraph on CodeXGLUE and POJ-104 (counts given). Preprocessing is one sentence (Clang AST → NetworkX → PyG `Data`). Node features are never described. The code reveals a 210-dimensional input (`nn.Linear(210, hidden_dim)`), probably a one-hot of AST node kinds.
- Task: graph-level embedding plus retrieval by cosine similarity. The training loss is never stated anywhere in the post.

### Model explanation

- Graph: one AST per program. Nodes are syntax constructs (function, loop, declaration). Edges are parent–child links. No figure shows the AST-to-graph pipeline.
- Equations: 3 images that match the PyG documentation's rendered formulas (uncredited):

  ```text
  SAGEConv:  x'_i = W_1 x_i + W_2 · mean_{j ∈ N(i)} x_j
  GATConv:   x'_i = α_ii Θ x_i + Σ_{j ∈ N(i)} α_ij Θ x_j
  α_ij = exp(LeakyReLU(aᵀ [Θx_i ‖ Θx_j])) / Σ_{k ∈ N(i) ∪ {i}} exp(LeakyReLU(aᵀ [Θx_i ‖ Θx_k]))
  ```

  (x_i is node i's feature vector, N(i) its neighbors, W, Θ, a learned weights, ‖ concatenation.) I viewed the SAGEConv and attention-coefficient images; the GATConv layer image (640×118) is inferred from context.
- Diagrams: none. There is no architecture diagram and no pipeline figure.
- The best explanatory moment is in prose: the swapped-loop example shows why permutation invariance hurts on ordered ASTs, and that motivates `LSTMAggregation`.

### Figures (10 total, 2 captioned)

| # | Type | Caption | Origin |
|---|---|---|---|
| 1 | Table as image: CodeXGLUE leaderboard MAP@R (code2vec 1.98 … CodeBERT 82.67) | "Figure: MAP@R scores from current models on POJ-104" | Borrowed, source not named |
| 2 | Equation image (SAGEConv) | none | PyG docs, uncredited |
| 3–5 | Results charts: 3-panel matplotlib (Losses, Validation Errors, MAPARS) for embedding sizes 400/128/96 | none; which size is which is left to order | Authors |
| 6–7 | Equation images (GATConv, attention coefficient) | none | PyG docs, uncredited |
| 8 | Results chart: GAT 3-panel | none | Authors |
| 9 | AST visualization of a training program (blank in the archive) | none | Probably authors |
| 10 | Results chart: OrderGNN 3-panel | "Figure comment: These plots were taken following 50 epochs of training" | Authors |

The plots have no axis labels. "Validation Errors" is never defined. On my reading, the OrderGNN panel's x-axis runs to 100, which does not match its "50 epochs" caption.

### Code snippets (5 Medium code blocks, plain text, no syntax highlighting, no gists)

| # | Content | Length | PyG features | How it is explained |
|---|---|---|---|---|
| 1 | `mapar()` metric | 27 lines | none (NumPy/torch) | Preceded by the MAP@R definition; a comment credits MISIM |
| 2 | `GNNStack` model | 45 lines | `pyg.nn.SAGEConv`/`GATConv` (typed `SageConv`, a bug), `SAGPooling`, `global_mean_pool`, `data.batch` | One sentence before and one after ("we tested GraphSAGE, GAT, and OrderGNN") |
| 3–4 | Two one-line C++ `for` loops in swapped order | 1 line each | none | Used as a counterexample; very effective |
| 5 | `OrderGNN(MessagePassing)` | 42 lines | `MessagePassing.propagate/message/aggregate`, `aggr.LSTMAggregation`, `torch_scatter.scatter` fallback | Explained before (why order matters) and after (RAM limit); code comments are sparse |

Bug visible in snippet 5: `pyg.utils.add_self_loops(edge_index)` returns new tensors that are discarded, so self-loops are never added.

### Results and analysis

- Baselines: the borrowed leaderboard only. None are rerun under the same protocol.
- Metric: MAP@R, defined and coded. Split and protocol: not stated (train, validation, or test? which problems?).
- Architecture comparison: GraphSAGE vs GAT vs OrderGNN, presented only as training-curve panels. No final number, no table of the team's results. From the panels I could open, MAP@R swings between about 0.02 and 0.19 for GraphSAGE, stays at or below about 0.06 for GAT, and swings between about 0.1 and 0.3 for OrderGNN. The leaderboard's NCC baseline is 39.95%.
- Ablation: embedding size (400/128/96) for GraphSAGE; curves only.
- Error analysis: two hypotheses in prose (order invariance, missing literals). Only the first gets an experiment (OrderGNN).
- Explainability, subsets, qualitative retrieval examples: none.

### Novelty claimed

"To date there has not been significant implementation of graph based machine learning implementations" for code similarity. The post's own Background then cites MISIM-GNN at 82.45 MAP@R. The concrete novelty is an order-sensitive aggregator (LSTM) for AST children.

### Links and references

- Colab: https://colab.research.google.com/drive/1-dOxWFYQSGy-6_airHcHHIE1xHE42rYA?usp=sharing (the Drive export returned HTTP 404 on 2026-12-05, so I could not inspect it).
- GitHub: none.
- References: numbered [1]–[10] at the end. None are cited inline in the text. [5] is just "Heterogeneous graphsage (hinsage)." and [10] is truncated after the author list.

### Ending

Future work has two bullets (memory-light order-sensitive aggregation; CASS tree). The conclusion is honest that they fall short of industry models, but it gives no numbers.

### Strict-grader judgment

Earns points:
1. The swapped-loop counterexample ties a graph-ML property (permutation invariance) to a domain failure and motivates a model change. That is genuine insight.
2. Reasonable PyG variety in a few snippets: built-in convs, `SAGPooling`, `global_mean_pool`, a custom `MessagePassing` with `LSTMAggregation`.
3. External context: a leaderboard table, plus MAP@R explained and implemented.

Weaknesses:
1. Results are weak and hard to read: uncaptioned, unlabeled training curves, no final test numbers, no table, no stated loss or split. Insights and figures would score low.
2. Thin presentation: no diagrams, no GIFs, no inline citations, bugs in snippets, and a Colab that is no longer retrievable. This is the weakest of the three by our rubric.

---

## 2. graphE2G: Linking Genes and Their Regulatory Elements Using Graph Neural Networks

URL: https://medium.com/stanford-cs224w/graphe2g-linking-genes-and-their-regulatory-elements-using-graph-neural-networks-a307c29341bf

### Metadata

| Item | Value |
|---|---|
| Medium author account | Valeh Valiollah Pour Amiri (`@amirivaleh`) |
| Team in byline | Valeh Valiollah Pour Amiri, Tony Zeng, Garyk Brixi (3 people) |
| Byline sentence (exact) | "By Valeh Valiollah Pour Amiri, Tony Zeng, and Garyk Brixi as part of the Stanford CS224W course project" (no final period) |
| Published | Oct 2, 2024 (last edited Oct 9, 2024). The Colab cites "CS224W Colab 5 (Fall 2023)", so it is a Fall 2023 project. |
| Medium reading time | 20 min (Medium count: 4,536 words) |
| My counts | About 4,330 prose words, 114 code words, 204 reference words. 23 figures, 13 with captions. 4 code blocks. 2 GIFs. |

### Section outline (real H2/H3 headings)

Untitled opening: Hook paragraph, BioRender hero figure, "Here is the entirety of our code:" with a Colab link card (title "graphE2G.ipynb").

1. **Biology Background** (H2): Opens with "👉 Note: … If you already have this background feel free to skip this section."
   - **The Genome** (H3): DNA, nucleotides, chromosomes; gene expression compared to "compiling code into an executable".
   - **Cell Types** (H3): A recipe-book analogy (🥚🍝🍕🍔): same DNA, different cells.
   - **Gene Regulation** (H3): 2% coding vs 98% non-coding; the regulatory genome as "the cook".
   - **Cracking the Regulatory Code** (H3): Enhancers, the many-to-many gene–enhancer relation, and a 3D cube figure (genes × enhancers × cell types).
   - **State Of The Art** (H3): Knock-out experiments cannot cover the combinatorics; ABC [1] and ENCODE-rE2G [2].
2. **GNN Background** (H2): G = (V, E), permutation equivariance, message passing with Hamilton's figure [3], k-hop growth, node/edge/graph tasks with gene examples.
3. **graphE2G** (H2):
   - **Task Definition** (H3): Hi-C contact and linear distance as relations, ATAC accessibility as a node feature, and link prediction of enhancer → gene regulation.
   - **Dataset** (H3): The CRISPRi benchmark of Gschwind et al. [2], with ATAC-seq [4] and Hi-C from ENCODE [5].
   - **Our Graph** (H3): Heterogeneous, multi-edged, directed, weighted; message-type terminology; reverse edges; edge-weight equations; schema figures.
   - **Model** (H3): Architecture diagrams, the bilinear head, a GIF of hetero message passing, GraphSAGE-style equations, and three code snippets.
   - **Results** (H3): Why AUPRC, the model-selection protocol, and the hyperparameter findings (feature scaling, dropout, hidden size).
   - **Performance of the final model** (H3): PR curves against baselines and comparison with ABC.
4. **Conclusion & Next steps** (H2): Four future-work bullets, a plug for CS224W lectures, "thank you for reading!"
5. **References** (H2): 7 entries.

### Hook, data, and task

- Hook: "Our genome is highly regulated. 98% of our genome is made of elements that dictate to the other 2% when, where, and how they should be activated." One statistic, one mystery (the "regulatory code"), and one sentence proposing GNNs, all in a 4-sentence paragraph. The code link comes before any background.
- Onboarding: the longest domain primer of the three (5 H3 subsections). It uses analogies (compiling code, recipe book, ball of wool for open/closed DNA), emoji, and an explicit skip note. It is written for readers who know ML but not biology, which matches the course audience.
- Dataset (quantitative): 10,411 element–gene pairs tested by CRISPRi in K562 cells; 472 positives and 9,938 negatives (these sum to 10,410). Training labels: 193 positives and 4,163 negatives. Node feature: ATAC-seq counts. Edges: Hi-C contact frequency plus linear-distance edges.
- Task: binary link prediction on (element, regulation, gene) edges.

### Model explanation

- Graph: 2 node types (gene, element); 3 edge types (🚦 regulation, ➰ Hi-C, 📏 distance). Directed, with reverse edges added for the symmetric relations. Each edge type gets a weight: regulation = 1, Hi-C = a Hi-C-score formula, distance = 1 / ln(distance). The post defines "message type" (src_type, edge_type, dst_type) against "message", and explains multigraph and directedness, all before any model.
- Equations: 7 equation images (edge weights ×2, bilinear edge probability, GraphSAGE-style aggregation, update, cross-message-type sum, ABC score). Message-type-specific terms are colored red, and the text says so. The images are captioned ("GraphSAGE-based update rule", etc.).
- Diagrams: a staged architecture series. An overview (with BN) is followed by the same overview with the prediction head, then a version with the GNN block expanded. In between is a 700×700 GIF that steps through the per-message-type operations for one node ("right click and save the image if you want to view each slide separately").

### Figures (23 total, 13 captioned)

| Group | Count | Types | Captions | Origin |
|---|---|---|---|---|
| Hero | 1 | Biology diagram (genomic architecture) | Yes, credits BioRender template | Authors, adapted |
| Biology primer | 5 | Chromosome GIF (700×350), gene-expression diagram, 2%/98% chart, 3D regulation cube, small accessibility image | None | Unclear, none credited |
| GNN primer | 1 | Message-passing schematic | Yes, "From W.L. Hamilton's Graph Representation Learning [3]" | Borrowed, credited |
| Graph schema | 2 | Heterogeneous graph schema; node/edge-type schematic | None (text explains) | Authors |
| Equations | 7 | Equation images, red-highlighted terms | 5 of 7 captioned | Authors |
| Architecture | 4 | 3 block diagrams + 1 animated GIF of hetero message passing | 3 of 4 | Authors |
| Results | 3 | Hyperparameter importance + per-run AUPRC curves; feature distributions; precision–recall curves | All 3, detailed | Authors |

The caption of the hyperparameter figure describes importance "calculated as the feature importance values from a random forest model with the hyperparameters as inputs". That is how Weights & Biases' parameter-importance panel works, so the figure is probably a sweep-dashboard screenshot. This is inferred; the post does not name the tool.

### Code snippets (4 Medium code blocks, plain text)

The post first names the three classes and their roles in prose (`HeteroGNNConv` → `HeteroGNNConvWrapper` → `HeteroGNN`). It then walks through them with numbered emoji labels:

| # | Content | Length | PyG features | Explanation |
|---|---|---|---|---|
| 1 | `HeteroGNNConv.__init__` ("1️⃣ Init") | 6 lines | `pyg_nn.MessagePassing` subclass | After: maps each `Linear` to the W in the equations; source/destination dims differ per type |
| 2 | `forward` + `message_and_aggregate` ("2️⃣ Message passing") | 10 lines | `propagate`, `message_and_aggregate` with `torch_sparse.matmul(..., reduce="mean")` | After: the sparse adjacency holds edge weights, so the mean is weighted |
| 3 | `update` ("3️⃣ Update") | 5 lines | `update` hook | After: "This exactly mirrors the update equation we showed earlier" |
| 4 | `HeteroGNNConvWrapper.forward` | 17 lines | Loop over message types, sum per destination type | After: describes both loops; `aggregate` is omitted "for brevity" |

`HeteroGNN` is described but not shown ("can be found in our Colab"). The graph is built with DeepSNAP's `HeteroGraph` (from NetworkX `MultiDiGraph`), not PyG `HeteroData`, `HeteroConv`, or `to_hetero`, so modern PyG heterogeneous APIs do not appear. Every snippet is followed by its own explanation, which is the pattern our rubric rewards.

### Results and analysis

- Metric and protocol: AUPRC, justified by imbalance (~500 positives vs ~10,000 negatives; AUROC and accuracy rejected). The model and its hyperparameters were selected on validation AUPRC, and the post states that "the test set was not used for model selection". The Colab shows a 40/30/30 split of the CRISPRi pairs (`SPLIT_RATIO = [0.4, 0.3, 0.3]`), seed 42, hidden size 8, dropout 0.8, lr 0.003, 500 epochs.
- Final result: AUPRC 0.72 train, 0.51 validation, 0.47 test. The Colab output reproduces this exactly: "train 0.724, val 0.509, test 0.468".
- Baselines: prevalence predictor 0.04; 1/distance 0.42 (a strong, domain-standard baseline); ABC 0.55 from the literature, with an honest caveat (different accessibility assay, different split). In the Colab, the 1/distance curve is computed over all CRISPRi pairs, not the test split, so baseline and model are not scored on the same set.
- Ablations or hyperparameter analysis (text plus one composite figure):
  - Feature scaling: validation AUPRC ~0.2 → ~0.5, with the training AUPRC ~0.8 to show the overfit.
  - Dropout: ~80% after the first conv layer helped; without it, validation AUPRC was ≤ ~0.3.
  - Hidden dim 8 was best; L1 and L2 had minor effects.
- Not done: no architecture comparison (no homogeneous GNN, no GAT), no edge-type ablation (for example, without Hi-C edges), no explainability, no per-subset error analysis, single split and seed.

### Novelty claimed

graphE2G: modeling enhancer–gene regulation as link prediction on a heterogeneous, weighted multigraph that fuses Hi-C contact, linear distance, and ATAC accessibility. The claimed advantage is extensibility: "relatively easy to incorporate additional node features and edge types". It does not claim to beat ABC.

### Links and references

- Colab: https://colab.research.google.com/drive/1bNIWmfjucDMIip3ojp3n-4BnA3yNF_O4 (link card near the top; retrieved and inspected: 95 cells, 54 markdown, 41 code, about 870 code lines; emoji section headers; seed fixed; link-split explanation with diagrams; the notebook's own link to the post still says "(link TBD)").
- GitHub: no team repo; it links the benchmark repo https://github.com/EngreitzLab/CRISPR_comparison.
- Other links: Wikipedia for Hi-C, ATAC-seq, RNA-seq, and the genetic code; the CS224W YouTube playlist and course site.
- References: numbered [1]–[7], full bibliographic entries with DOI/arXiv links, cited inline as [n] (11 inline citations).

### Ending

"Conclusion & Next steps": an enthusiastic one-paragraph reflection, then four future-work bullets (gene expression features, transcriptional-similarity edges, paired ATAC/RNA-seq, attention-based blocks). It closes with a CS224W plug and "thank you for reading!" Limitations appear earlier, in Results (simple features; not comparable to ABC).

### Strict-grader judgment

Earns points:
1. Best motivation and data explanation of the three. A statistic hook, a layered domain primer for non-biologists, exact dataset counts, and a careful walk through a non-trivial heterogeneous graph (terminology, directedness, weights, schema figures).
2. Model explanation by progressive disclosure: block diagram → GIF of hetero message passing → color-coded equations → code split into init/message/update, each explained right after and tied back to the equation.
3. Sound evaluation framing: a metric justified by class imbalance, a stated selection protocol with an untouched test set, two baselines including a strong domain one, honest SOTA context, and a Colab that reproduces the reported numbers exactly.

Weaknesses:
1. Little GNN-specific analysis: no architecture comparison, no edge-type ablation (the obvious graph question), no explainability, one split and one seed, and the distance baseline is not scored on the test split.
2. Long (20 min, about 4,300 words, with roughly a third on biology before any GNN content). The PyG coverage is narrow (4 short snippets, DeepSNAP + `torch_sparse` instead of PyG hetero APIs, top-level model omitted). There are small errors (the head is applied to "gene" and "message" node types; "element E can have a regulation-based edge to element G").

---

## 3. Learning Complex Dynamics of Particle Interactions through a Social Dynamics Lens

URL: https://medium.com/stanford-cs224w/learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8 (found by web search restricted to medium.com)

### Metadata

| Item | Value |
|---|---|
| Medium author account | "CS224W - Learning Particle Interactions" (`@cs224w.ssn`), a team account named after the project |
| Team in byline | Nitish Gudapati, Shashvat Jayakrishnan, Shreya Agrawal (3 people) |
| Byline sentence (exact) | "By Nitish Gudapati, Shashvat Jayakrishnan, and Shreya Agrawal as part of the Stanford CS224W course project." It is set as an H2 subtitle under the title, and each name links to the author's Medium profile. |
| Published | Apr 13, 2023 (last edited May 18, 2023) |
| Medium reading time | 16 min (Medium count: 3,584 words) |
| My counts | About 2,730 prose words, 639 code words, 286 reference words. 30 figures, 13 with captions. 3 code blocks. 9 confirmed `.gif` files (8 authored rollouts + 1 borrowed). |

### Section outline

1. **Overview** (H2): Particle/mesh simulations are costly (SPH sloshing in LNG tanks takes weeks on a cluster [1]). Hero figure. Particles are framed as individuals in a social setting [5]: nodes are particles, edges are interactions. A borrowed GNS GIF, then the dataset (WaterDrop [2]) and credit to the CS224W GNS tutorial Colab.
   - **What's in a GNN?** (H3): Borrowed CS224W slide (message + aggregation), a "GNN layer steps" image, then k-hop receptive field and over-smoothing.
   - **Why not traditional ML techniques?** (H3): MLPs need parametric features; a pipeline comparison figure ("Image by Author"); CNNs need grids; GNNs are permutation-invariant over unstructured data.
2. **Implementation details** (H2):
   - **Dataset** (H3): WaterDropSmall infographic; 100 training trajectories, 5 validation, 1000 steps, about 1/3 of 2000 particles sampled; node and edge features; acceleration targets with Euler integration.
   - **One-Step (Training) vs. Rollout (Evaluation)** (H3): Train on one-step accelerations; evaluate by feeding predictions back. Diagram.
   - **Training and validation Loss** (H3): One-step MSE on accelerations; rollout MSE on positions.
   - **Pre- and Post-processing** (H3): Pre-processor (window = 5, radius graph, relative features only), Processor (GNN, "where the magic happens!"), Post-processor (Euler integration; rebuild the graph each step).
   - **Why predict accelerations and not displacement?** (H3): They considered TGN-style edge prediction and tried GIN on displacements; it fits training but fails on unseen data. Figure.
   - **We tested these Processors (so that you don't have to :D)** (H3): (1) SIN with equations and code; (2) GAT with a diagram and code; (3) EdgeGAT with an equation, a borrowed step-by-step figure, a diagram, and code.
3. **Results** (H2):
   - **(1) SIN processor** (H3): Loss curve; one-step MSE 9.96e-09; rollout MSE 0.049; rollout GIF.
   - **(2) GAT processor** (H3): (a) vanilla, (b) GAT + MLP; a loss curve and a GIF each.
   - **(3) Edge-GAT processor** (H3): Three variants (raw features with no attention F in the last layer, GIN-style head compression, MLP head compression); a loss curve and a GIF each. "Clearly" the MLP-compression variant is best.
   - **(4) Bonus experiment — varying the target** (H3): A diagram of 2-dim vs two 4-dim target designs (acceleration + displacement), then a loss curve and a GIF for each.
4. **Conclusion** (H2): SIN is "(to an extent) expressive enough". GAT particles act like non-interacting "ping-pong balls"; EdgeGAT learns interactions "with attractive forces — although not as one would expect from water particles". It claims social-dynamics methods "can be transferred … almost seamlessly".
   - **Colab Code** (H3): Link.
5. **References** (H2): 11 entries.

### Hook, data, and task

- Hook: the first paragraph is cost-driven (simulation is slow and needs expertise; weeks of cluster time for 3 h of sloshing). Paragraph 2 brings the twist: interacting particles as social dynamics, citing Aldous [5]. Paragraph 3 states the contribution: compare GNN processors on WaterDrop. It is a clear three-step funnel, though the "social" angle is only an analogy (see weaknesses).
- Dataset (quantitative): a custom infographic shaped like a water drop summarizes 100 trajectories, 1000 steps per trajectory, particles sampled from 2000, 14-dim node features (last 5 velocities = 10 dims, distances to 4 walls = 4 dims), and 3-dim edge features (2-dim displacement + distance). One figure carries the whole data card.
- Task: predict particle trajectories from initial conditions. Concretely, the model predicts per-particle 2D acceleration at each step and integrates it to positions.
- Loss definitions appear as inline code text (`torch.nn.MSELoss(ground truth particle accelerations, predicted particle accelerations)`), not as math.

### How they handle time and rollouts (closest to our 2 s forecast)

- History as features: a fixed window of the last 6 positions gives 5 velocities as node features. Absolute positions are dropped "to better model spatial invariance". In the Colab, velocities and accelerations are normalized by dataset statistics.
- Dynamic graph: the graph is rebuilt at every step with `pyg.nn.radius_graph` at the dataset's connectivity radius, self-loops included. The post says post-processed positions "re-generate the graph".
- Target: one-step acceleration (a = v_next − v_last). Displacement targets were tested and generalized poorly. A bonus experiment adds displacement as extra target dims (4-dim output).
- Training: one-step MSE on normalized acceleration. The Colab also adds random-walk noise to input trajectories (`noise_std = 3e-4`, from DeepMind's GNS). The blog never mentions this.
- Evaluation: an autoregressive rollout over the whole validation trajectory (about 994 steps for 1000 frames) using semi-implicit Euler integration:

  ```text
  v_{t+1} = v_t + a_t
  x_{t+1} = x_t + v_{t+1}
  ```

  (x is position, v velocity, a predicted acceleration, all per particle, with time step absorbed into units.) Rollout MSE averages squared position error over particles and time.
- Not shown: error as a function of horizon, error accumulation curves, or any test split beyond the 5 validation trajectories.

### How they visualize trajectories

- GIFs are the main results medium. Each processor variant gets a 600×300 side-by-side animation: "Ground truth" on the left, "Prediction" on the right, particles as dots in the box, produced by matplotlib `FuncAnimation` (the Colab's `visualize_pair`). There are 8 authored rollout GIFs (SIN, GAT, GAT + MLP, EGAT a/b/c, bonus a/b). A borrowed DeepMind GNS GIF also appears near the top.
- Static figures: 8 matplotlib loss curves (train vs validation, titled "Loss"), each placed just before its GIF.
- What is missing: no trace lines, no per-particle error coloring, no overlay of predicted on true positions, and no drawn radius graph. The Colab plots the radius graph of one data point; the post does not.

### How they explain message passing between agents

1. A borrowed CS224W 2021 slide of one GNN layer (message generation + neighbor aggregation), credited, plus an uncredited image of the layer steps.
2. A prose paragraph: one layer = 1-hop, k layers = k-hop, with over-smoothing as the risk of depth.
3. Per-processor: a SIN equation image (message, distance-weighted aggregation, update), GAT and EdgeGAT block diagrams (authored), and EdgeGAT's step-by-step graph figure borrowed from [10].
4. Code-level: the SIN snippet's comments map each PyG hook to its role ("'message' computes the message for each (source, destination) node pair", "'aggregate' aggregates the neighbor messages").
5. Interpretation in physical terms, from the GIFs only: GAT particles behave "akin to ping-pong balls" (no mutual interaction); EdgeGAT shows "attractive forces". EGAT stores attention weights (`get_attn`, `self.attn_weights`), but no attention map appears in the post.

Inline math uses Unicode in prose: "w_i,j = MLP(||rᵢ-rⱼ||)" and "w_i,j ⊙ MSG_i,j, where ⊙ denotes element-wise multiplication". The 3 block equations are images.

### What-if or counterfactual analysis

None. The nearest things are diagnostic target ablations: displacement vs acceleration (tested to decide whether edge prediction via displacements is viable), and 2-dim vs 4-dim targets. No experiment perturbs one particle or the graph and measures the response. Our "move one player, see whose forecasts change" probe has no counterpart in any of the three posts.

### Figures (30 total, 13 captioned)

| Group | Count | Types | Captions | Origin |
|---|---|---|---|---|
| Opening | 2 | Hero illustration (JPEG); DeepMind GNS GIF | Both | Hero uncredited; GIF credited to DeepMind's GitHub |
| GNN primer | 3 | CS224W layer slide; layer-steps image; "training pipeline for different ML techniques" diagram | 2 of 3 | Slide borrowed and credited; pipeline "Image by Author"; steps image uncredited |
| Data and setup | 2 | WaterDropSmall infographic; one-step vs rollout diagram | Both | Authors |
| Target probe | 1 | GIN displacement prediction (600×300, likely an animation; format unconfirmed) | Yes | Authors |
| Model | 5 | SIN equation image; GAT diagram; EdgeGAT equation image; EdgeGAT step-by-step; EdgeGAT diagram | 3 of 5 | Step-by-step borrowed from [10], credited; rest authors |
| Results | 16 | 8 loss curves + 8 rollout GIFs | 2 of 16 (SIN only) | Authors |
| Bonus | 1 | Diagram of three target architectures | Yes, long and explanatory | Authors |

### Code snippets (3 Medium code blocks, plain text)

| # | Content | Length | PyG features | Explanation |
|---|---|---|---|---|
| 1 | `SchInteractionNetwork(pyg.nn.MessagePassing)` | 32 lines | `propagate` with tuple `x=(x, x)` and extra kwargs, `message(x_i, x_j, ...)`, custom `aggregate` with `torch_scatter.scatter` weighted by `node_dist`, residual node and edge updates | Before: a long paragraph on the IN + SchNet motivation. Inline comments on each method. After: a paragraph on the MLP-weight variant they tried |
| 2 | `GatNetwork(pyg.nn.MessagePassing)` | 48 lines | Multi-head attention by hand: `pyg.utils.softmax(alpha, index/ptr)`, `node_dim=0`, `message(x_j, alpha_j, alpha_i, index, ptr, size_i)` | Before: the motivation and a diagram. After: says it is based on the CS224W homework and ignores edge features. The attention is per channel (`att_l * x_l` is not summed over features), unlike standard GAT, and the post does not mention this |
| 3 | `EGAT(pyg.nn.MessagePassing)` | 76 lines | Edge-feature attention: concatenate [x_i, f_ij, x_j] → MLP → LeakyReLU → `softmax`; returns new node and edge features and optional attention weights | Before: the motivation (GAT ignores edge features), an equation, a borrowed figure, and a diagram. Inline shape comments (`# shape [E,H*C]`). No prose after |

All three are custom `MessagePassing` subclasses, so the post shows the PyG extension API well. It does not show `Data`, loaders, or `radius_graph` in the post; they live in the Colab.

### Results and analysis

- Baselines: none outside their own processors. They do not compare against a constant-velocity extrapolation or against the original GNS results.
- Metrics: one-step MSE (accelerations) and rollout MSE (positions). Numbers are given only for SIN: one-step MSE 9.96e-09 and rollout MSE 0.049 on validation, after 4 epochs. Every other variant is judged from curves and GIFs ("Clearly, EdgeGAT with an MLP … is the best-performing one").
- Protocol: 100 training and 5 validation trajectories; no test set. Training budgets differ (SIN 4 epochs; all EGAT variants 3 layers, 1 epoch; the Colab default is 10 message-passing layers).
- Architecture comparison: SIN vs GAT vs GAT + MLP vs EGAT ×3. This is the richest comparison of the three posts, but it is only qualitative.
- Ablations: target parameterization (displacement vs acceleration; 2-dim vs 4-dim) and the weight form in SIN (MLP vs raw distance, reported "comparable" with no numbers).
- Explainability: physical interpretation of the rollouts only. Subset analysis: none.

### Novelty claimed

A "non-traditional approach": viewing particle interactions through a social-dynamics lens. Concretely:
- SIN, a new name for InteractionNetwork with SchNet-style distance-weighted aggregation.
- Using EdgeGAT as a physics processor.
- A comparison of processors on WaterDrop.

The conclusion claims they "demonstrated that graph-based learning algorithms designed specifically for one domain of application can be transferred to another use case almost seamlessly".

### Links and references

- Colab (theirs): https://colab.research.google.com/drive/15Al6Gavlrn5jJL_dA15nbD4-zUEz9BP4?usp=sharing. Retrieved and inspected: 43 cells (23 markdown, 20 code, about 670 code lines). It downloads WaterDropSmall from a GCS bucket and lets you pick the processor with a `gnn_type` string. Pretrained checkpoints exist for SIN, GAT, and EGAT, with a "skip training and load the checkpoint" path (1 epoch is about 1 h on Colab). It ends with the side-by-side rollout video. It pins `torch-1.13.1+cu116` wheels, which likely no longer install on current Colab (not tested).
- Colab they adapted: https://colab.research.google.com/drive/1hirUfPgLU35QCSQSZ7T2lZMyFMOaK_OF?usp=sharing (the CS224W "Simulating Complex Physics with Graph Networks" tutorial).
- GitHub: no team repo; it links https://github.com/deepmind/deepmind-research/tree/master/learning_to_simulate as a figure source.
- References: numbered [1]–[11], mixed formats, some with DOIs, cited inline as [n] (15 inline citations). [8] (GATv2, Brody et al.) is listed but never cited or used.

### Ending

The conclusion restates the findings (SIN adequate; GAT non-interacting; EdgeGAT learns attraction), then the social-dynamics transfer claim, then the Colab link. There are no limitations and no future-work section.

### Strict-grader judgment

Earns points:
1. Strong figures for dynamics. Each variant has an authored side-by-side GIF of ground truth vs prediction, plus a clear one-step-vs-rollout diagram and a one-image data infographic. This is the "GIFs > images > text" tip in practice.
2. Strong PyG content. There are three substantial custom `MessagePassing` layers, with comments, that build in sequence (distance weighting → attention → edge-aware attention). There is also a well-motivated set of processor comparisons and target ablations.
3. Reproducible Colab with low friction: pretrained checkpoints per processor, a skip-training path, and the same visualization code as the post.

Weaknesses:
1. Weak quantitative results. Only SIN has numbers. "Best" variants are picked by eye from uncaptioned curves and GIFs, under unequal training budgets, with 5 validation trajectories, no test set, no baseline, and no table. Insights and results would lose most of their points here.
2. The framing and the details do not hold up. The "social dynamics lens" names no social-dynamics method beyond standard GNNs, so the transfer claim is unsupported. SIN weights each message by distance, which gives farther neighbors more weight, the opposite of the stated intuition that "particles closer to each other" matter more. A timestamp feature is promised "as we'll discuss further" and never discussed. Training noise is used but unexplained. 17 of 30 figures have no caption.

### Relevance to our soccer post

- Copy: side-by-side "ground truth | forecast" GIFs on the pitch, a one-figure data card (like the WaterDrop infographic), and a simple diagram contrasting what is predicted with what is fed back. Our direct 2 s multi-step forecast differs from their one-step-plus-integration rollout. A figure should make that difference explicit.
- Copy: build up custom `MessagePassing` code across variants, with comments mapping `message`/`aggregate`/`update` to the equations, and explain each snippet right after it (graphE2G does this best).
- Beat them on numbers: one table with every graph variant (no edges, k nearest, everyone, + attention) under the same budget and split, with a constant-velocity baseline, test-split scores, and captions on every figure.
- Show the graph itself: draw the k-nearest and everyone edges on a pitch frame. The particle post left its radius graph in the Colab.
- Our what-if probe and attention aggregation have no counterpart in these three posts, so they can be the distinctive "explainability" section. Keep motivation and implementation consistent; for example, attention or distance weighting should do what the text says it does.
- Byline and account: use the exact course byline. Post 3 shows that a team Medium account named after the project is acceptable.

---

## Cross-post comparison

| Post | Words / read time | Figures (captioned) | GIFs | Code snippets | Analysis types | Colab link |
|---|---|---|---|---|---|---|
| 1. Code similarity | 2,047 Medium (about 1,370 prose) / 9 min | 10 (2) | 0 | 5 blocks: 3 Python (27, 45, 42 lines) + 2 one-line C++ examples | Architecture comparison (SAGE, GAT, OrderGNN) as curves only; embedding-size sweep; failure hypotheses; borrowed leaderboard | Yes (not retrievable on 2026-12-05) |
| 2. graphE2G | 4,536 Medium (about 4,330 prose) / 20 min | 23 (13) | 2 | 4 blocks (6, 10, 5, 17 lines) | Hyperparameter importance; feature-scaling and dropout ablations; PR curves vs 2 baselines; SOTA context; untouched test set | Yes (reproduces reported AUPRC) |
| 3. Particle dynamics | 3,584 Medium (about 2,730 prose) / 16 min | 30 (13) | 9 confirmed (8 authored) | 3 blocks (32, 48, 76 lines) | 6-variant processor comparison (qualitative); target ablations; rollout GIFs; numbers for SIN only | Yes (pretrained checkpoints) |
