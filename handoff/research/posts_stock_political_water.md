# Study notes: three CS224W blog posts (stock, political leaning, water quality)

Purpose: learn what makes strong CS224W Medium posts so we can model our soccer-forecast post and Colab on them. Each section below covers one post. A short cross-post comparison is at the end.

## Sources and method

- All three normal Medium URLs returned HTTP 403 to automated fetches on 2026-12-05. Every note below comes from the Wayback Machine capture `20251002202454` (2025-10-02) of each post, reached through `https://web.archive.org/web/2025/<url>`, plus the authors' own linked materials (Colab or Drive notebooks and GitHub repositories).
- I read the archived HTML, not a summary. Image contents come from the archived image files where the archive had them:
  - Stock: 15 of 18 images seen. Fig. 2, Fig. 6, and the loss equation were not retrieved.
  - Political: 18 of 25 seen. Tables 2, 3, and 5 (RF Labor), Fig. 2 (the loss curve), and three t-SNE panels were not retrieved.
  - Water: none of 24 seen.

  For images I could not see, I rely on the caption, the surrounding text, the image dimensions, and the authors' notebooks.
- Word counts are my own count of the archived article body: headings, paragraphs, and list items. They exclude captions, code, and references. Medium's reading time also counts images, so it runs higher than words alone suggest.
- "Strict-grader judgment" is my opinion against the course rubric. Everything else is what the post says or shows, or what the linked notebooks contain.

---

## 1. Stock Market Forecasting with Differential Graph Transformer

URL: https://medium.com/stanford-cs224w/stock-market-forecasting-with-differential-graph-transformer-62d095ebc821

### Metadata

| Item | Value |
|---|---|
| Medium author account | Kevin Xiang Li (`@kevinxli`) |
| Team in byline | Xiang Li, Farzad Pourbabaee (2 people) |
| Byline sentence (exact) | "Stanford CS 224W (Machine Learning with Graphs) course project by Xiang Li and Farzad Pourbabaee" |
| Published | Jan 3, 2025. An "Edit (Jan 19, 2025)" section was added later. |
| Medium reading time | 19 min |
| My counts | About 3,530 prose words, 184 caption words, 383 reference words. 18 images. 2 code blocks (about 112 non-blank lines). |

The byline does not use the course's suggested "By X, Y as part of the Stanford CS224W course project" form, but it serves the same purpose.

### Section outline

Untitled opening (2 paragraphs): Most fund managers fail to beat the S&P 500. The post proposes a graph transformer that updates stock correlation graphs on the fly.

1. **Stocks Have Shared Trends** (H2): Stocks co-move, as Fig. 1 shows (AAPL, DFS, TSLA). Prior work treats each stock alone. Fig. 2 shows a correlation graph of 10 stocks near AAPL.
2. **Statistical Correlation Graphs are Preferred for Their Ease of Construction and Timeliness** (H2): This section compares three kinds of stock graph: corporate-relational, textual, and statistical. It covers Pearson vs mutual information (MI), and why thresholding dense correlation graphs throws away information.
   - **Global Correlation Graphs are Easy to Construct but Have Trouble Capture Changing Market Dynamics** (H3): Yin et al. 2021 used a GCN+GRU on one fixed, thresholded Pearson graph.
   - **Combination of Local and Global Correlation Graphs Better Captures Market Dynamics at Multiple resolutions** (H3): Ma et al. 2024 combined multi-scale correlation graphs in a Multi-GCN.
   - **Learnable Dynamic Graphs Allow for More Flexibility in Interstock Relations** (H3): Tian et al. 2023 learned the graph with sparse top-k self-attention.
3. **Differential Graph Transformer as a Unifying Framework for Stock Market Forecasting** (H2): Thresholds are ad hoc, so the post proposes DGT, which edits a dense prior graph with differential attention. Fig. 3 is borrowed.
   - **Problem statement** (H3): Given prices P ∈ R^(T×N) and a correlation matrix A ∈ R^(N×N), predict p_(T+1).
   - **Input Projection Fuses Price with Stock and Time Information** (H3): One equation. Each price is projected to d dimensions, then stock and time embeddings are added.
   - **Temporal Attention Encodes Temporal Dependencies Between Stocks** (H3): Each stock gets a causal, decoder-only transformer over time. One equation.
   - **Differential Attention Learns to Cancel Attention Noise and Focus on Relevant Parts of the Context** (H3): Explains Differential Transformer (Ye et al. 2024): the difference of two softmax maps. One equation.
   - **Differential Graph Attention Extends Differential Attention to Condition on a Graph** (H3): The prior A multiplies the first softmax map. One equation and code snippet 1.
   - **Putting it All Together into a Differential Graph Transformer** (H3): Output projection, teacher forcing, the L2 loss, and the RMSE/MAE definitions (three equation images).
4. **Construction of the S&P500 Dataset: A Realistic Benchmark for Stock Forecasting** (H2): 10 years of daily closes, 64-day chunks, and an 80/10/10 chronological split.
   - **Exploratory Data Analysis on S&P500 Confirms Mutual Information as the Better Correlation Measure** (H3): Four line charts compare MI and Pearson top-3 neighbors of AAPL, globally and locally.
   - **PyG Temporal Comes in Handy for Constructing a Temporal Graph Dataset for S&P500** (H3): A four-bullet API explanation, then code snippet 2.
5. **Experiments on S&P500 Shows Superiority of Differential Attention Conditioned on Graph Priors** (H2): Setup and the results table (Fig. 7).
   - **Takeaway 1: DGT without spatial attention outperforms GRU, showcasing the power of temporal attention** (H3)
   - **Takeaway 2: DGTs conditioned on local correlations outperform fully dynamic DGT and DGT without spatial attention** (H3)
   - **Takeaway 3: DGTs conditioned on dual correlations can achieve competitive performance but are sensitive to type of correlation** (H3)
   - **Visualization of Model Predictions on Test Set** (H3): Figs. 8–9 plot predicted vs real AAPL prices. A Colab link card follows.
6. **Edit (Jan 19, 2025)** (H2): A reader found `reshape`/`view` used where `permute` was needed, which corrupted the transformer inputs. The authors fixed it, reran everything, and posted a new results table. Dual MI is now best.
7. **References** (H2): 16 entries.

Pattern: almost every heading is a full-sentence claim ("X is easy to construct but has trouble…"). Skimming the headings alone gives the argument.

### Hook, data, and task

- **Hook.** Paragraph 1 opens with a hard number: "57% of all active large-cap U.S. equity managers underperformed the S&P 500" (SPIVA 2024 mid-year; 60% in 2023). Paragraph 2 is an abstract. It names three reasons the problem is hard (non-linearity, short- and long-term temporal dependencies, relationships between stocks), states the contribution (DGT, "learns to update stock correlation graphs on-the-fly"), and gives the headline result ("significantly outperforms baselines… correlation priors help generalize"). The first H2 shows a chart (Fig. 1) within the first screen.
- **Dataset.** S&P 500 daily close prices from Oct 31, 2014 to Oct 2, 2024: 2,496 trading days from Yahoo Finance. The post justifies the choice: the index covers about 80% of US market capitalization. The number of stocks N is never stated.
- **Preprocessing.** The series is split into 64-day chunks, each about one fiscal quarter. The first 80% of chunks (31 quarters, about 8 years) are for training, the next 10% (4 quarters) for validation, and the last 10% (the final year) for test. Prices are z-score normalized with training statistics. The post explains why the split is chronological and non-overlapping.
- **Task.** Next-day price regression for all stocks, given the past 64 days. The post gives the dataset section after the model section, which is unusual. A reader meets the model before knowing what N or T is.

### Model explanation

- **Graph construction.**
  - Nodes are stocks. The graph is fully connected.
  - Edge weights are Pearson correlation or mutual information between price series, computed over one of three scopes:
    - global: the whole training period
    - local: the previous 64-day chunk
    - dual: one attention head gets the global graph and another gets the local one
  - "Fully dynamic" means passing the identity matrix as A.
  - Node input = a linear projection of the price at each time step, plus a learnable stock embedding and a learnable time embedding.
  - The graph enters as a dense N×N prior that multiplies an attention map. It is not sparse message passing.
- **Equations.** Seven equation images, all typeset in LaTeX and screenshotted, with no captions:
  1. input projection
  2. temporal causal attention block (Q, K, V, mask M, multi-head, FFN with LayerNorm)
  3. differential attention: DiffAttn(X) = (softmax(Q₁K₁ᵀ/√d) − λ·softmax(Q₂K₂ᵀ/√d))·V, with λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init
  4. differential graph attention: head_t(h) = (softmax(Q_t1 K_t1ᵀ/√(d/H)) ⊙ A_t(h) − λ·softmax(Q_t2 K_t2ᵀ/√(d/H)))·V, followed by multi-head concat and FFN with RMSNorm
  5. output projection
  6. L2 loss
  7. RMSE and MAE

  Inline math in the prose is plain text with underscores and carets ("R^(T ×N)", "p_(T +1)", "W_Q", "λ_init"). Every symbol is defined in the sentence after the equation.
- **Diagrams.** Only one, Fig. 3, and it is borrowed: a spatio-temporal correlation diagram, credited "illustration courtesy of [Zheng et al., 2019]" (GMAN). There is no original architecture diagram for DGT.
- **Explanation strategy.** The post walks through related work in order (global graph → multi-scale graphs → learned graph). Each step names the limitation that the next step fixes. DGT is then presented as the fix for the last limitation (ad hoc sparsification). Before adapting differential attention to graphs, the post explains it on its own.

### Figures

18 images, no GIFs. 10 have captions.

| # | Label | Type | Caption | Made by |
|---|---|---|---|---|
| 1 | Fig. 1 | Data chart: line plot of AAPL, DFS, TSLA prices 2015–2025 | Yes | Authors (matplotlib) |
| 2 | Fig. 2 | Graph visualization: correlation graph of 10 stocks near AAPL; distance and edge color encode correlation | Yes | Authors (image not retrieved; described from caption and text) |
| 3 | Fig. 3 | Concept diagram: nodes 1–3 over time with spatial and temporal correlation edges | Yes, credited | Borrowed from GMAN [Zheng et al., 2019] |
| 4–10 | none | 7 LaTeX equation images | No | Authors |
| 11–14 | Figs. 4, 5, "5", 6 | Data charts: AAPL plus its top-3 MI or Pearson neighbors, global and local | Yes | Authors |
| 15 | Fig. 7 | Results table as an image (bold best, underlined second best) | Yes | Authors |
| 16–17 | Figs. 8–9 | Results charts: predicted vs real normalized AAPL price over about 250 test days | Yes | Authors |
| 18 | none | Corrected results table: a screenshot of a pandas DataFrame from Colab (code-output screenshot) | No | Authors |

Figure numbering is broken: "Figure 5" labels two different charts (global Pearson and local MI).

### Code snippets

Two native Medium code blocks (plain monospace, no syntax highlighting). There are no gists and no code images.

1. **`MultiheadDiffAttn.forward`**: about 43 non-blank lines, pure PyTorch, adapted from Microsoft UniLM's differential-attention module. It projects to Q/K/V, computes two softmax maps, computes λ, and then runs the key line `attn_weights[:, :, 0] * (1 if A is None else A) - lambda_full * attn_weights[:, :, 1]`. The authors tried to bold that line's comment with literal `**…**`, which Medium shows as asterisks.
   - Explanation: one sentence before the block ("reference implementation… adopted from… UniLM. We only show the forward() function for brevity"), plus step comments inside the code. The equation just above the block is the real explanation. Code and equation line up one to one.
2. **`SP500CorrelationsDatasetLoader`**: about 69 non-blank lines. It builds a PyG Temporal `StaticGraphTemporalSignal` (global prior) or `DynamicGraphTemporalSignal` (local prior) from fully connected edge lists, flattened correlation matrices as edge weights, and 64-day feature windows with next-day targets.
   - Explanation: a four-bullet list before the code describes what each of the four methods returns (`_get_edges`, `_get_edge_weights`, `_get_targets_and_features`, `get_dataset`). This is the best-explained snippet of the three posts.

PyG features shown: only `torch_geometric_temporal.signal` dataset classes. There is no `torch_geometric` layer, no `MessagePassing`, and no `Data` object. The model itself is dense PyTorch attention.

### Results and analysis

- **Baselines.**
  - GRU (no relations between stocks)
  - DGT without spatial attention (temporal attention only)
  - fully dynamic DGT (identity prior)
- **Variants.** {Pearson, MI} × {global, local, dual}, giving 6 graph-conditioned DGTs.
- **Metrics and protocol.**
  - RMSE and MAE on z-normalized next-day prices over the last year.
  - The Colab picks each model's learning rate from {0.01, 0.1} by validation RMSE: one Adam run of 100 epochs per learning rate.
  - One seed. No error bars.
- **Original results (Fig. 7, test RMSE / MAE):**

  | Model | RMSE | MAE |
  |---|---|---|
  | GRU | 3.117 | 0.408 |
  | DGT, MI dual | 1.602 | 0.217 |
  | DGT, Pearson global | 1.524 | 0.248 |
  | DGT, no spatial attention | 1.449 | 0.249 |
  | DGT, fully dynamic | 1.277 | 0.229 |
  | DGT, MI global | 1.270 | 0.178 |
  | DGT, Pearson local | 0.957 | 0.197 |
  | DGT, Pearson dual | 0.741 | **0.116** |
  | DGT, MI local | **0.700** | 0.136 |

  The text says local MI "reduces the Test RMSE by 45% compared to fully dynamic DGT and 51% compared to DGT without spatial attention."
- **Corrected results (Edit, Jan 19, 2025):**
  - Dual MI is best: RMSE 0.260, MAE 0.099. Next come Pearson local (0.294, 0.087), Pearson dual (0.297, 0.157), and MI local (0.324, 0.134).
  - DGT without spatial attention scores 0.433. Fully dynamic DGT scores 1.474, now much worse than no spatial attention. GRU is unchanged at 3.117.
  - The authors say the three takeaways "are still generally valid, only the absolute ranking changed slightly." Takeaway 3's claim, that dual MI is unstable, is reversed.
- **Analysis types present.**
  - Architecture comparison: GRU vs transformer.
  - Ablations: spatial attention on or off, prior type, prior scope, and learned vs prior graph.
  - EDA that motivates the design: four plots justify preferring MI.
  - Qualitative test-set predictions: Figs. 8–9.
- **Missing.**
  - No naive persistence baseline (predict yesterday's price). Figs. 8–9 look like lagged copies of the real series, so this baseline matters.
  - No attention-map or learned-graph visualization, even though "learns to update correlation graphs" is the main claim.
  - No breakdown by sector or market regime. Only AAPL is shown.
  - No variance across seeds.
- **Presentation.** Two table images, three "Takeaway N" H3 headings each followed by one paragraph, and two prediction charts.

### Novelty claims

- "We propose a novel graph transformer architecture called Differential Graph Transformer that learns to update stock correlation graphs on-the-fly."
- It adapts differential attention (Ye et al., Oct 2024, only months old at the time) to take a graph prior.
- It unifies global, local, multi-scale, and fully dynamic graphs in one model, with no thresholding.

### Links and references

- **Colab** (link card after Figs. 8–9): `https://colab.research.google.com/drive/1giTiIwPRgwgwhSAhqp1rz37m48asWQQj?usp=sharing`
- **GitHub:** none linked in the post. The Edit section says the new notebook and weights went "to GitHub" without a link. The Colab clones `https://github.com/AlienKevin/sp500` (prices CSV, MI and Pearson matrices, model weights; last push Jan 19, 2025).
- **Colab contents** (downloaded copy):
  - 44 cells: 18 Markdown (161 words in total) and 26 code (about 1,030 lines). 6 image outputs.
  - The Markdown headings repeat the post's claim-style headings.
  - Pretrained checkpoints let a reader skip training ("Training took 3 hours on a T4"). Weights & Biases logging is optional.
  - One Markdown heading still says "Local Mutual Information Performs the Best," which the fix made stale.
- **References.**
  - Author-year in brackets, e.g. "[Patel et al., 2024]", or "Yin et al. [2021]" inline. This does not follow the course's [1] style.
  - 16 entries, alphabetical, with DOIs and URLs. Two (Hou et al. 2021; Kenett et al. 2014) are never cited in the text.

### Ending

- There is no conclusion, limitations, or future-work section. The post ends with the prediction charts, the Colab card, the erratum, and the references.
- The takeaways live only in the three "Takeaway N" headings.
- The erratum is candid. It credits the reader who found the bug, explains it (wrong tensor transposition), and shows the new table.

### Strict-grader judgment

Earns the most points:

1. **Motivation and model explanation (data/task and model rows).** The related-work progression (global → multi-scale → learned graph) turns each prior limitation into a design requirement, so DGT reads as necessary, not arbitrary. Every component has a LaTeX equation with symbols defined right after it. Snippet 1 maps onto the key equation line for line.
2. **Clean ablation grid tied to takeaways (insights row).** Two measures × three scopes, plus no-spatial, fully dynamic, and GRU, give nine rows in one table. Each numbered takeaway heading cites rows from it. EDA plots set up the MI vs Pearson question before the experiment answers it.
3. **Readability and reproducibility.** Claim-style headings make the argument skimmable. The Colab is runnable, with downloadable checkpoints. The public erratum with rerun results earns trust.

Weaknesses:

1. **Little PyG or GNN code.** The model is dense PyTorch attention over an N×N matrix. The only PyG content is PyG Temporal's dataset classes. Two snippets, neither showing message passing or a PyG layer, is thin for the 10-point code row.
2. **Gaps in evaluation and figures.**
   - No persistence baseline, no seeds or error bars, and no visualization of the learned attention graph.
   - The erratum reversed one takeaway, which shows how fragile a single-run ranking is.
   - Figures: the one diagram is borrowed, there are no GIFs, 7 of 18 images are uncaptioned equations, and figure numbers are duplicated.
   - At 19 min, the post is about twice the 10-minute target.

---

## 2. Tracing Historical Political Leaning in Newspapers with GNNs

URL: https://medium.com/stanford-cs224w/tracing-historical-political-leaning-in-newspapers-with-gnns-948b253dee9d

### Metadata

| Item | Value |
|---|---|
| Medium author account | Amy Guan (`@newsire`) |
| Team in byline | Amy Guan, Poonam Sahoo, Karsen Wahal (3 people) |
| Byline sentence (exact) | "By Amy Guan, Poonam Sahoo, Karsen Wahal for Stanford’s CS 224W course project" |
| Published | Jan 3, 2025 |
| Medium reading time | 24 min |
| My counts | About 4,710 prose words, 205 caption words, 166 reference words. 25 images. 2 code blocks (about 166 non-blank lines). |

### Section outline

1. **Introduction** (H2): Media-bias studies focus on language, but which stories a paper chooses to run may say more about its politics. Two research questions as bullets (can GNNs identify leaning? can they find clusters, and how did clusters change over time?). Then a roadmap.
2. **Dataset and Preprocessing** (H2)
   - **Data Source** (H3): the Harvard Dell-lab Newswire dataset, 2.7M public-domain wire articles from 1878–1977, with an explanation of how wire services worked. Three political topics; the 1960s for most analysis, and Civil Rights for 1920–1970.
   - **Data Preprocessing** (H3) has two bold run-in subheads:
     - "Article Embeddings": DistilBERT embeddings of article text.
     - "Pseudo-Ground Truth Labels": county-level presidential vote via the Google geocoder and Dave Leip's Atlas. Available for the 1960s only; 71% Democratic.
3. **Methodology** (H2): Two steps: unsupervised graph representation learning, then ideology classification and clustering on the embeddings.
4. **Representation Learning** (H2)
   - **Baseline** (H3): outlet metadata as features (Table 1).
   - **Graphical Neural Network (GNN) Representation Learning** (H3) has run-in subheads:
     - "Constructing the Graph" (Fig. 1)
     - "Article Node Features" (Table 2)
     - "Newspaper Node Features" (Table 3)
     - "Homogeneous Graph Details" and "Heterogeneous Graph Details", with node, edge, and feature counts
   - **Homogeneous GNN Models** (H3): a 2-layer GCNConv or GATConv with a bilinear link decoder and negative sampling. BCE loss equation, training settings, code snippet 1.
   - **Heterogeneous GNN Models** (H3): HeteroConv with GATConv or SAGEConv, BatchNorm, link loss plus a feature-contrastive KL loss. Two equations, grid search, code snippet 2.
5. **Political Ideology Detection** (H2)
   - **Model** (H3): logistic regression (LR) and random forest (RF) on embeddings; 70–20–10 split over outlets; grid search.
   - **Evaluation** (H3): ROC-AUC because of class imbalance, plus weighted F1. Models are selected by validation ROC-AUC.
6. **Results: Labor, Immigration, and Employment (1960–1970)** (H2): training-loss plot (Fig. 2), Tables 4 (LR) and 5 (RF), one paragraph per model family.
7. **Results: Civil Rights (1960–1970)** (H2): Tables "5" (LR; the number is reused) and 6 (RF).
8. **Results: Macroeconomics (1960–1970)** (H2): Tables 7 (LR) and 8 (RF).
9. **Takeaways: Topics and Models** (H2): ROC plots (Figs. 3–4). The authors admit "it is not immediately clear whether the graph mechanism provides a distinct advantage over metadata itself"; heterogeneous models beat homogeneous ones.
10. **Newspaper Embedding Political Trends** (H2): t-SNE plus HDBSCAN on the newspaper embeddings.
    - **1960s Embeddings Topic Analysis** (H3): four 3-D t-SNE panels (Fig. 5), centroid-distance statistics, and cluster and outlier counts by topic.
11. **Civil Rights Cross-Decade Topic Analysis** (H2): t-SNE for the 1920s–1950s (Fig. 6) and cross-decade clustering metrics (Table 9). The 1960s stand out as anomalous.
12. **Future Work** (H2): three paragraphs.
13. **Code** (H2): GitHub link.
14. **References** (H2): [1]–[9].

### Hook, data, and task

- **Hook.** Paragraph 1 makes a contrarian claim: what matters "is not the language itself, but the selection of which stories to publish." Paragraph 2 turns that into two bullet-point research questions. Paragraph 3 is a roadmap: homogeneous and heterogeneous graphs → embeddings → classify → cluster → ablation. The hook has no figure and no number. Its strength is the conceptual twist (story selection as a graph signal).
- **Dataset.** Concrete and well justified:
  - 2.7M articles from 1878–1977.
  - It explains that "agencies such as AP or Reuters would produce a story, which other newspapers would then republish in identical form." That one sentence explains why newspaper–article edges exist.
  - Why this dataset: recent (NeurIPS 2024, on Hugging Face since June 2024) and rich in relations.
  - Topic filter: "Labor, Immigration and Employment", "Civil Rights", and "Macroeconomics".
- **Preprocessing.**
  - Drop rows without wire coordinates.
  - DistilBERT article embeddings, with a two-sentence explanation of DistilBERT.
  - Pseudo-labels: each newspaper gets the presidential vote of its county. Alaska and Louisiana are missing. Labels exist only for the 1960s and are 71% Democratic. Stating the imbalance up front sets up the later metric choice.
- **Task.** Unsupervised link prediction to learn newspaper embeddings, then a downstream binary classification (Democratic vs Republican county) with LR or RF, then clustering.

### Model explanation

- **Graph construction.**
  - Bipartite graph. Nodes are newspapers and articles. An edge means "this newspaper published this article."
  - One graph per topic-decade.
  - Homogeneous version: all nodes are one type. PCA brings features to 50 dimensions. For Labor in the 1960s: 15,167 nodes and 472,830 edges.
  - Heterogeneous version: `HeteroData` with 635 newspaper nodes (29 features, mostly topic shares) and 14,532 article nodes (771 features, mostly the 768-dimensional embedding). Edge types are `published_in` and `publishes`; 472,830 edges.
  - No edge features.
  - Article and newspaper features are listed in Tables 2–3.
- **Equations.** Three LaTeX images, no captions:
  - BCE link loss with a bilinear score: L = −Σ over (i,j) ∈ E of log σ(zᵢᵀ W zⱼ), minus Σ over (i,j) ∈ E⁻ of log(1 − σ(zᵢᵀ W zⱼ)). E is the observed edges and E⁻ the sampled negatives.
  - KL contrastive loss between softmaxed embedding similarities and feature similarities with temperature τ
  - total loss L = L_link + α·L_contrastive

  Inline symbols use Unicode subscripts (zᵢ, zⱼ). Some render poorly: "and is the sigmoid function" lost its σ, and the contrastive equation mixes "Semb" with "S_feat".
- **Diagrams.** One, Fig. 1, "Visual Representation of Graphical Structure": a clean flowchart-style bipartite diagram. Three newspaper nodes are linked to four article nodes, with side boxes listing the features of each node type. There is no architecture or pipeline diagram.
- **Why these layers.** One paragraph each: GCN aggregates local structure; GAT "account[s] for the fact that articles may influence newspapers to varying degrees"; GraphSAGE suits the bipartite structure. Readers who don't know graph ML get a short reason for each layer, not a derivation.

### Figures

25 images, no GIFs. 16 captions (equations and the first three panels of each 4-panel grid are uncaptioned). No borrowed figures; all appear to be by the authors.

| # | Label | Type | Caption |
|---|---|---|---|
| 1 | Table 1 | Table as image: baseline metadata features | Yes |
| 2 | Fig. 1 | Diagram: bipartite newspaper–article graph with feature boxes | Yes |
| 3–4 | Tables 2–3 | Tables as images: article and newspaper node features | Yes |
| 5–7 | none | 3 LaTeX equation images | No |
| 8 | Fig. 2 | Results chart: HetGNN training-loss curve, with hyperparameters in the caption | Yes |
| 9–14 | Tables 4, 5, "5", 6, 7, 8 | Result tables as images. Columns: model, hyperparameter dict in code font, val F1, val AUC-ROC, test F1, test AUC-ROC. | Yes ("Table 5" used twice) |
| 15–16 | Figs. 3–4 | Results charts: ROC curves for LR and RF on Labor | Yes |
| 17–20 | Fig. 5 | Embedding visualization: four static 3-D t-SNE scatters (Dem blue, Rep red); the panel I checked has placeholder axis labels "X Label"/"Y Label" | Last panel only |
| 21–24 | Fig. 6 | Embedding visualization: four t-SNE panels for the 1920s–1950s | Last panel only |
| 25 | Table 9 | Table as image: cross-decade clustering metrics | Yes |

10 of 25 images are tables, and 3 more are equations. The static 3-D t-SNE plots would work better as rotating GIFs.

### Code snippets

Two native Medium code blocks (no highlighting), both long.

1. **`LinkPredictionGNN(pl.LightningModule)`**: about 54 non-blank lines. It has a module docstring and two `GCNConv` layers (a comment says to swap in `GATConv`). It uses a `torch.nn.Bilinear` decoder, `negative_sampling(edge_index, num_nodes=…, num_neg_samples=…)`, and BCE-with-logits on positive and negative edges.
   - Explanation: the two paragraphs before the block give the architecture, loss equation, optimizer, and early stopping. Inside the code are a docstring and step comments. There is no walkthrough afterward.
2. **`HeteroGNN(pl.LightningModule)`**: about 112 non-blank lines.
   - It builds `HeteroConv({('article','published_in','newspaper'): GATConv((-1, -1), hidden, add_self_loops=False), ('newspaper','publishes','article'): GATConv(...)}, aggr='sum')`.
   - It applies per-type BatchNorm and ReLU, then per-type `Linear` heads.
   - It calls `negative_sampling` with a bipartite `num_nodes=(num_article, num_newspaper)`.
   - It computes cosine-similarity link scores and the KL feature-contrastive loss.
   - Explanation: the preceding paragraphs and two equations, plus docstrings and comments.

PyG features shown:

- `GCNConv`, `GATConv` with lazy `(-1, -1)` input sizes, and `HeteroConv` with a per-edge-type dictionary.
- `x_dict` / `edge_index_dict`.
- `torch_geometric.utils.negative_sampling`, both homogeneous and bipartite.
- `SAGEConv` and `HeteroData` are named in the text only.

The rubric rewards exactly this kind of content: heterogeneous graphs, specific conv layers, and utilities.

Problems a careful grader may spot in snippet 2:

- `self.feature_proj` reads a global `data`.
- `init_weights` is defined but never called, and it uses `lin_l`/`lin_r`, attributes that `SAGEConv` has but `GATConv` lacks.
- Cosine similarity, bounded in [−1, 1], is fed to BCE-with-logits.
- Lightning boilerplate (`self.losses`, `print`, `self.log`) takes up space.

### Results and analysis

- **Baseline.** The same LR and RF classifiers on outlet metadata only.
- **Compared models.** Homogeneous GCN, homogeneous GAT, heterogeneous SAGE, and heterogeneous GAT embeddings, each with LR and RF, on 3 topics. That is 24 model rows plus 6 baseline rows across six tables.
- **Protocol.**
  - One 70/20/10 split over outlets. With about 635 outlets, the test set is about 64 outlets.
  - Hyperparameters are chosen by validation ROC-AUC.
  - No seeds or confidence intervals.
- **Key numbers** (test AUC-ROC / F1; from the text, plus Table 4 and Civil Rights Table "5", the two result tables I could read):

  | Topic, classifier | Baseline | Best graph model |
  |---|---|---|
  | Labor, LR | 0.491 / 0.680 | Hetero SAGE 0.755 / 0.730 (Table 4). The text names Hetero GAT, 0.748 / 0.730, "the overall best"; it has the higher validation AUC. Homo GCN 0.729. |
  | Labor, RF | 0.740 | Homo GAT 0.740 (Hetero GAT drops to 0.491) |
  | Civil Rights, LR | 0.698 / 0.700 | Hetero SAGE 0.710 / 0.750 (Hetero GAT val 0.734 → test 0.651) |
  | Civil Rights, RF | 0.724 | About baseline |
  | Macro, LR | 0.608 / 0.610 | Hetero GAT 0.724 / 0.820 (Homo GAT 0.443) |
  | Macro, RF | 0.659 / 0.680 | Homo GCN 0.625 / 0.700 (Hetero GAT 0.492) |

- **Authors' conclusion.** Graph embeddings help with LR but not clearly with RF. Heterogeneous models beat homogeneous ones overall. GAT is unstable and is "overfitting" in several cases. Graph structure "may not be as critical" for this task. The post states this negative result honestly.
- **Analysis types present.**
  - Architecture comparisons: GCN vs GAT vs SAGE, and homogeneous vs heterogeneous.
  - Baseline comparison.
  - Classifier comparison: LR vs RF.
  - Subset analysis: 3 topics, and 5 decades for Civil Rights.
  - ROC curves.
  - Embedding visualization (t-SNE).
  - Clustering, with numbers:
    - Max distance from centroid: Labor 29.67, Macro 72.68, Civil Rights 65.14. Mean distance: 7.48, 10.97, 8.90.
    - HDBSCAN: Labor 6 clusters and 94 outliers; Macro 6 and 85; Civil Rights 9 and 130.
    - Texas and Ohio dominate the most Republican clusters.
  - Cross-decade trend (Table 9):

    | Decade | Avg radius | Max radius | Clusters | Outliers |
    |---|---|---|---|---|
    | 1920s | 5.42 | 15.13 | 4 | 6 |
    | 1930s | 7.58 | 30.07 | 3 | 10 |
    | 1940s | 7.02 | 25.16 | 2 | 0 |
    | 1950s | 6.04 | 21.90 | 2 | 2 |
    | 1960s | 8.90 | 65.14 | 9 | 130 |

    The 1960s are read as "divided and turbulent." Clusters × average cluster size + outliers gives the number of newspapers per decade: about 337, 334, 368, 485, and 623. The 1960s graph has nearly twice as many outlets, which the post does not control for.
  - Training-loss curve as a sanity check.
- **Presentation.** Almost all text: one paragraph per table row group, repeating numbers already in the tables. There is no single summary chart across topics and models.
- **Inconsistency between the ROC plots and the tables.** The ROC curves (Figs. 3–4) have only one or two interior vertices. The repo's `EVAL/[FIN] eval_hetero.ipynb` computes `roc_auc_score` from `predict_proba` but plots `roc_curve(y_test, y_test_pred)` from hard 0/1 predictions. So the plotted curves do not match the AUCs in the tables. For example, the Fig. 3 baseline curve implies an AUC of about 0.56, while Table 4 says 0.491.

### Novelty claims

- They do not claim a new architecture. The novelty is the application and framing:
  - Use the story-selection graph (who ran which wire article) instead of language to infer leaning.
  - Apply GNNs to a dataset that had only just been released (Newswire, NeurIPS 2024).
  - Combine link prediction with a feature-contrastive loss for heterogeneous graphs.
  - Track embedding structure across decades.

### Links and references

- **Colab:** none. The "Code" section links GitHub only: `https://github.com/poonamsahoo/newswire-graphs`.
- **The repository** holds 12 notebooks in `DATA/`, `HOMOGNN/`, `HETEROGNN/`, and `EVAL/`. The README explains each notebook. Nine of the 12 mount a personal Google Drive (for example `/content/drive/MyDrive/cs224w_project`), so a reader cannot run them end to end as-is.
- **References** are numbered [1]–[9], matching the course style. They are cited in the text as [1], [5], and so on. [6] (PyG heterogeneous docs) is never cited in the text. One citation is by name only ("Lyu and Luo (2022)").

### Ending

- **Future Work** has three paragraphs:
  1. Richer features (income, demographics, circulation) and better labels than county vote.
  2. Method upgrades: harder or adversarial negative sampling, and tensor or neural-tensor decoders.
  3. More decades and topics, dynamic GNNs instead of one graph per decade, and modern or social-media news.
- Limitations appear inside Future Work ("ground-truth labels… are approximations") and in the takeaways (no clear gain over metadata).
- There is no closing summary. The post ends with Code and References.

### Strict-grader judgment

Earns the most points:

1. **Insight breadth (insights row).** The post covers every sub-item the rubric lists:
   - architecture comparisons: GCN vs GAT vs SAGE, homogeneous vs heterogeneous
   - a baseline
   - performance on subsets: 3 topics and 5 decades
   - explainability-style embedding analysis: t-SNE, HDBSCAN, and dispersion numbers

   It also reports a negative result honestly.
2. **Motivation and data explanation (data/task row).** The story-selection idea is crisp. The wire-service sentence explains the edges. The pseudo-label construction is creative and documented, including its 71% imbalance, which justifies the ROC-AUC and weighted-F1 choice.
3. **PyG content (code row).** `HeteroConv` with per-relation `GATConv((-1,-1))`, `x_dict`/`edge_index_dict`, and bipartite `negative_sampling` are the heterogeneous-graph features graders look for. References use the course's [n] style.

Weaknesses:

1. **Figures are mostly tables and the analysis is a narrated table dump.**
   - 10 of 25 images are tables as images, 3 more are equations, and the 8 t-SNE panels are static 3-D plots with placeholder axis labels.
   - There is no pipeline diagram and no GIF, and "Table 5" is used twice.
   - Six result tables are each narrated row by row instead of summarized in one chart.
   - The ROC plots contradict the tabled AUCs.
2. **Weak evidence and length.**
   - One split with about 64 test outlets, no variance, and AUCs swinging from 0.44 to 0.76 make most comparisons noise-level. The authors half-admit this.
   - At 24 min, the post is 2.4× the target.
   - The code blocks run 54 and 112 lines with Lightning boilerplate and apparent bugs.
   - There is no Colab, so the reproduction path is weak.

---

## 3. Predicting Water Quality in Unmonitored Networks with RGCNs

URL: https://medium.com/stanford-cs224w/predicting-water-quality-in-unmonitored-networks-with-rgcns-c72fdd177f0d

### Metadata

| Item | Value |
|---|---|
| Medium author account | Tianyi Chen (`@chentim.sh`) |
| Team in byline | Tim Chen, Zhenyu Zhang, Shuojia Fu (3 people) |
| Byline sentence (exact) | "By Tim Chen, Zhenyu Zhang, and Shuojia Fu for the Stanford CS224W course project" |
| Published | Jan 3, 2025 |
| Medium reading time | 21 min |
| My counts | About 3,880 prose words, 69 caption words, 240 reference words. 24 images. 9 code blocks (about 114 non-blank lines). |

### Section outline

1. **Introduction** (H2): A borrowed map of the Bay Area water system comes first. Then the stakes: sensors are costly, so endpoints go unmonitored. The gap: prior RNN, LSTM, and CNN work forecasts in time, not space. Why GNNs: water flows one way through pipes, so a node's pollutant level tracks its neighbors'. The data problem and its fix: EPANET simulation plus a custom network generator. Public-health value.
2. **Dataset** (H2)
   - **Synthetic Data Generation Logic and Real-World Similarities** (H3): two sample generated networks. Run-in subheads "Node and Edge Generation" (snippets 1–2) and "Pipe and Pump Assignment" (snippet 3).
   - **Simulation Framework: WNTR** (H3): bullets on what the EPA's WNTR library simulates. Snippet 4 (one line) sets a chemical tracer.
   - **How We Use WNTR for Simulation** (H3): only networks that simulate without errors are kept.
   - **Features and Labels** (H3): node series, edge series, and the label.
3. **Data Preprocessing** (H2): 24-hour windows with a 25th-hour label (snippet 5), StandardScaler, PyG `Data` tensors of shape (N, 4, 24) and (E, 4, 24), and a split by whole graph.
4. **Baseline Models** (H2). The section opens with "All images used in this part are from Stanford CS224W course slides."
   - **GNNs Introduction** (H3): run-in subheads Message Passing, Aggregation, Layer Connectivity, Graph Augmentation, and Learning Objective. Four equations and two slide figures.
   - **The GCN Implementation** (H3): the GCN equation, a 2-layer GCN on flattened 96-dimensional inputs, snippet 6, and a walkthrough paragraph.
   - **The RGCN Implementation** (H3): an RGCN figure and equation, the six relation types, snippet 7, and a walkthrough.
5. **Final Model: Attention-based RGCN with Edge Features and Transformer Encoder** (H2)
   - **Methodology** (H3) has three run-in subheads:
     - "Transformer Encoder for Nodes and Edges": a diagram, numbered steps with positional-encoding and attention equations, and snippet 8.
     - "Attention-based RGCN": three equations and snippet 9.
     - "Putting it Altogether": a pipeline diagram; BatchNorm, ReLU, skip connections, and a linear head.
   - **Experiments / Results** (H3) has five run-in subheads:
     - Dataset: 70/15/15 split, PyG `DataLoader` with batch 32.
     - Hyperparameters: a table image.
     - Training Configuration: AdamW and ReduceLROnPlateau; the MSE, MAE, and R² equations.
     - Results: a table image and a bar chart.
     - Loss function: a loss-history chart.
6. **Conclusion** (H2): four paragraphs that restate the problem, method, headline numbers, and baselines. Future work is "request… real work [sic] water quality data."
   - **Colabs** (H3): a Google Drive folder card.
   - **References** (H3): [1]–[11].

### Hook, data, and task

- **Hook.** The post opens with an image: the SFPUC Bay Area water-system map, credited with a source URL.
  - Paragraph 1 gives the stakes, citing [9]–[11]: sensors are expensive, which leaves "unmonitored sites, particularly those at the endpoints of the network, vulnerable."
  - Paragraph 2 names the gap. Prior models do "temporal extrapolation"; "few studies have explored the spatial interconnections." It then explains why the problem is a graph: water "flows unidirectionally through pipes and pumps," so "pollutants at one node are closely related to those of its neighbors."
  - Paragraph 3 admits early that real data is not public. It frames simulation as a surrogate and a stepping stone toward requesting real data.
  - This is the clearest "why a graph?" argument of the three posts.
- **Dataset.**
  - A custom generator builds networks:
    - Reservoirs, tanks, and junctions get random elevations and coordinates.
    - Edges form a DAG: each node links to its up to 3 nearest lower-elevation nodes.
    - An edge becomes a pipe if the elevation drop is at least a threshold, and a pump otherwise.
  - The EPA's WNTR library simulates hydraulics and a CHEMICAL tracer, and networks that fail simulation are dropped.
  - The post never states how many graphs there are or how big they are. The shared notebook loads 466 graphs.
- **Preprocessing.**
  - A random 24-hour window per graph.
  - Node features: demand, head, pressure, quality. Edge features: flowrate, velocity, headloss, quality. 24 steps each.
  - Label: node quality at hour 25.
  - StandardScaler on features and labels.
  - The split is by whole graph, and the post explains why.
- **Task.** Node-level regression of the next-hour chemical concentration.
  - Each node's own 24-hour quality history is an input, including at nodes the introduction calls "unmonitored."
  - Neither the post nor the notebook masks any node. The notebook's node input stacks `quality_hist` with the other three series, and there is no masking code.
  - So the experiment tests one-step forecasting at monitored nodes, not the spatial extrapolation promised in the title.

### Model explanation

- **Graph construction.**
  - Nodes are reservoirs, tanks, and junctions. Directed edges are pipes and pumps, running downhill.
  - There are six relation types, written as (source type, target type, link type) and listed explicitly: (Tank, Tank, Pipe), (Junction, Junction, Pipe), (Reservoir, Junction, Pipe), (Junction, Junction, Pump), (Reservoir, Tank, Pipe), (Tank, Junction, Pipe).
  - Node and edge features are multivariate time series.
  - The relation-typed graph is what motivates RGCN over GCN. This is a good example of matching the model to the graph.
- **Equations.** Twelve equation images, none captioned:
  1. GNN message
  2. linear message
  3. aggregation
  4. learning objective
  5. GCN layer
  6. RGCN layer
  7. sinusoidal positional encoding
  8. scaled dot-product attention
  9. attention score with node and edge terms
  10. relation-specific transform
  11. attention-weighted aggregation
  12. MSE, MAE, and R²

  The six in the Baseline Models section (message through RGCN) come from the CS224W slides, per the section note. Inline math uses Unicode sub- and superscripts (hᵤˡ⁻¹, eᵤᵥ, Wᵣ, Qᵣ, Kᵣ, Eᵣ).
- **Diagrams.** Five non-data diagrams:
  - "A General GNN Framework" and "A Typical GNN Layer…": CS224W slides, credited.
  - "RGCN Framework, where each relation type has their own weight matrix": in the slide-credited section, so from the slides per that note.
  - "Our Transformer Encoder for input data before applying the RGCN model".
  - "The RGCN Pipeline": the authors' end-to-end diagram.

  (These images were not in the archive. Types come from captions and context.)
- **Explanation strategy.** The model is built up in steps, a ladder:
  1. GNN basics (message, aggregate, layers, augmentation, objective)
  2. GCN baseline
  3. RGCN baseline
  4. the final model, which adds a transformer encoder, edge-feature attention, and skip connections

  Each step follows the same order: equation, then code, then a paragraph walking through the forward pass layer by layer. This suits readers who don't know graph ML. The cost is about 600 words of re-taught course material.

### Figures

24 images, no GIFs, 10 captions, no figure numbers. None of the 24 images were in the Wayback capture; the archive returned 404 for every size I tried. Types come from captions, surrounding text, image dimensions, and the shared notebook. The Results bar chart and the loss-history chart match the notebook's output figures in layout and aspect ratio (3.08 and 3.61).

| # | Caption or context | Type | Caption | Made by |
|---|---|---|---|---|
| 1 | "Bay Area Water System Map. Source: sfpuc.gov…" | Borrowed map (hook image) | Yes, credited | SFPUC |
| 2–3 | "Samples of our Generated Graphs" | Graph visualization, two panels | One caption for both | Authors |
| 4 | "A General GNN Framework" | Concept diagram | Yes | CS224W slides |
| 5–7 | none | Equation images (message, linear message, aggregation) | No | CS224W slides |
| 8 | "A Typical GNN Layer includes common modern deep learning modules" | Concept diagram | Yes | CS224W slides |
| 9–10 | none | Equation images (objective, GCN) | No | Slides, per section note |
| 11 | "RGCN Framework, where each relation type has their own weight matrix" | Concept diagram | Yes | CS224W slides, per section note |
| 12 | none | RGCN equation | No | CS224W slides, per section note |
| 13 | "Our Transformer Encoder for input data…" | Architecture diagram | Yes | Unclear |
| 14–18 | none | Five equation images (PE, attention, attention score, transform, aggregation) | No | Authors |
| 19 | "The RGCN Pipeline" | Architecture or pipeline diagram | Yes | Authors |
| 20 | none | Hyperparameter table as image | No | Authors |
| 21 | none | Metrics equation image | No | Authors |
| 22 | "Evaluation Metrics for Validation and Test Sets" | Results table as image (one thin row, 700×69) | Yes | Authors |
| 23 | "Validation and Test Metrics Comparison" | Results bar chart: MSE, MAE, R² for 3 models, val and test | Yes | Authors |
| 24 | "Loss History for the 3 Models" | Results chart: train and val loss per epoch, 3 panels | Yes | Authors |

Captions are short labels ("The RGCN Pipeline") rather than takeaways. Four of the 12 non-equation images are borrowed (the map and three slide figures), or five if the transformer diagram is too.

### Code snippets

Nine native Medium code blocks (no highlighting), all short: 1–22 lines each, about 114 non-blank lines in total. Boilerplate `__init__` methods are cut to `...`.

1. Junction generation, 8 lines: `wn.add_junction(name, elevation=…, coordinates=…)` (WNTR).
2. `build_dag`, 11 lines: links each node to its nearest lower-elevation nodes.
3. Pipe or pump assignment, 4 lines.
4. One line: `wn.options.quality = wntr.network.options.QualityOptions('CHEMICAL')`.
5. Feature and label extraction, 22 lines: pandas series to per-node `*_hist` lists. As shown, it would not run: it unpacks `G.edges(data=True, keys=True)` into three names.
6. `SimpleGCN.forward`, 17 lines: conv → BatchNorm → ReLU → dropout, twice, then a linear head. Shape comments like `# [N, hidden_dim1]`.
7. `SimpleRGCN.forward`, 16 lines: `self.conv1(x, edge_index, edge_type)`.
8. `TransformerFeatureExtractor`, 17 lines: pure PyTorch `nn.TransformerEncoder` with mean pooling.
9. `RGCNWithEdgeAttention(MessagePassing).message`, 18 lines:
   - per-edge relation weights `self.weight[edge_type]` applied with `torch.bmm`
   - GAT-style attention terms for source, target, and edge features
   - `F.leaky_relu`, then `torch_geometric.utils.softmax(alpha, index)`
   - multi-head messages
   - shape comments on every line

How they are explained:

- Snippets 6 and 7 are followed by a paragraph that walks through the forward pass layer by layer.
- Snippet 9 is preceded by its three equations, so code and math match term for term.
- Snippets 1–5 are introduced with one sentence each.

PyG features shown or described:

- a custom `MessagePassing.message` with the `index` argument and PyG `softmax`
- `edge_type` for relational convolution
- `Data` objects (text)
- `DataLoader` batching many graphs as one disjoint graph, explained in prose
- The layer constructors (`GCNConv`, `RGCNConv`) are elided, so the PyG class names never appear in the code shown.

### Results and analysis

- **Baselines.** A 2-layer GCN and a 2-layer RGCN on flattened node features. The post says "4×24=964", a typo for 96.
- **Final model.** Transformer encoders for node and edge series, plus an attention-based RGCN with edge features and skip connections.
- **Protocol.**
  - 70/15/15 split by whole graph.
  - Batch 32.
  - AdamW, lr 1e-3, ReduceLROnPlateau (factor 0.5, patience 5).
  - MSE, MAE, and R² on standardized labels, for validation and test.
  - One run. No seeds or variance.
- **Headline (text).** Test MSE 0.0068, MAE 0.0408, R² 0.9916. RGCN beats GCN, and the final model beats RGCN. The post does not quote the baseline numbers in the text; they appear only in the image table and bar chart.
- **Shared notebook outputs.** The saved outputs in `rgcn.ipynb` give test MSE / MAE / R² of:
  - GCN: 0.377 / 0.185 / 0.721
  - RGCN: 0.087 / 0.062 / 0.909
  - final model: 0.0107 / 0.0273 / 0.979

  So the notebook as shared does not reproduce the post's headline numbers, though the ranking is the same.
- **Analysis types present.** A three-model comparison (bar chart) and the training dynamics of each model, discussed in one paragraph.
- **Missing.**
  - No ablation: the transformer encoder, edge features, and edge-aware attention were all added at once.
  - No persistence baseline. With each node's own quality history as input, predicting the last value may explain much of R² ≈ 0.99.
  - No masked-node test of the "unmonitored" claim.
  - No breakdown by subset (node type, distance from a source, network size).
  - No attention visualization.
  - No qualitative network map of predicted vs true values.
- **Presentation.** One thin table image, one grouped bar chart, one loss chart, and two paragraphs of prose.

### Novelty claims

- An application gap: spatial extrapolation of water quality with GNNs, where "few studies" exist.
- A synthetic generator for water-distribution networks coupled to WNTR simulation, offered as a surrogate dataset.
- An attention-based RGCN that uses edge features (inspired by GAT [7] and the Heterogeneous Graph Transformer [6]), fed by transformer temporal encoders.

### Links and references

- **"Colabs":** a Drive folder card titled "RGCN Colabs", at `https://drive.google.com/drive/folders/1ZilDe1-CsAcOclmduJzL4ZrcZhrqSAxa?usp=sharing`.
- **Folder contents:**
  - `data generator.ipynb`: 9 code cells, no Markdown, about 650 lines.
  - `rgcn.ipynb`: 26 cells. 8 one-line Markdown headings (51 words in total) and 18 code cells (about 1,060 lines). The final model sits in one 408-line cell.
  - A third item returned 404.
  - The saved outputs show the model notebook was run on a local Windows machine, not in Colab.
- **GitHub:** none.
- **References** are numbered [1]–[11] and all cited in the text, in the course's style. Formatting is sloppy: stray ", ," after first authors, and "Attention Is All You Need" dated 2023.

### Ending

- The Conclusion has four paragraphs:
  1. problem recap
  2. method and headline numbers
  3. baseline comparison
  4. one sentence of future work: test on real data
- There is no limitations discussion. The synthetic-to-real gap and the monitored-vs-unmonitored mismatch are not acknowledged.
- The Colab link comes after the conclusion.

### Strict-grader judgment

Earns the most points:

1. **Motivation and data explanation (data/task row).**
   - The public-health stakes are concrete, the gap is named, and "water flows one way, so neighbors matter" is a one-sentence answer to "why a graph?"
   - The post is honest that the data is synthetic and has a plan for that.
   - The generator is explained with three tiny code snippets, and the graph-level split is justified.
2. **Model ladder and fit (model row).** GNN basics → GCN → RGCN → attention RGCN. The six relation types are enumerated, so the reason to use RGCN is visible. Each step follows equation → code → walkthrough.
3. **Code row.** Nine short, focused snippets with shape comments and elided boilerplate. They include a custom `MessagePassing.message` with relation-specific weights and edge-feature attention, the most "PyG-native" code of the three posts.

Weaknesses:

1. **The experiment does not test the headline claim, and the evidence is thin.**
   - The inputs include each node's own quality history, and no node is masked.
   - There is no persistence baseline, no ablation of the three bundled changes, and no breakdown by subset or explainability.
   - The shared notebook's numbers differ from the post's.
   - A strict grader would mark the insights row down heavily.
2. **Figures and length.**
   - Four or five of the 12 non-equation images are borrowed (map and course slides), and so are 6 of the 12 equations.
   - 12 uncaptioned equation images, results as table images, no figure numbers, label-style captions, and no GIF.
   - About 600 words re-teach GNN basics from the course slides.
   - The dataset size is missing from the post.
   - At 21 min, the post is twice the target.

---

## Cross-post comparison

| Post | Words / read time | Figures (images) | GIFs | Code snippets | Analysis types | Colab link |
|---|---|---|---|---|---|---|
| Stock (DGT) | About 3,530 / 19 min | 18 (10 captioned; 7 equation images; 1 borrowed diagram; 2 table images) | 0 | 2 blocks, about 112 lines (PyTorch attention; PyG Temporal dataset) | Ablation grid (prior type × scope, spatial on/off, learned vs prior), architecture comparison (GRU vs transformer), EDA, qualitative test predictions, erratum with rerun | Yes (Colab, with checkpoints) |
| Political leaning | About 4,710 / 24 min | 25 (16 captioned; 10 table images; 3 equation images; 8 t-SNE panels) | 0 | 2 blocks, about 166 lines (GCNConv, GATConv, HeteroConv, negative_sampling) | Baseline, architecture comparisons (GCN/GAT/SAGE, homogeneous/heterogeneous), classifier comparison, subsets by topic and decade, ROC, t-SNE embeddings, HDBSCAN clustering | No (GitHub only) |
| Water quality | About 3,880 / 21 min | 24 (10 captioned; 12 equation images; 4–5 borrowed figures plus 6 slide equations) | 0 | 9 blocks, about 114 lines (custom MessagePassing, RGCN, WNTR) | Two baselines (GCN, RGCN) vs final model, loss curves | Yes (Drive folder of notebooks) |

Patterns worth copying, and gaps none of them fill:

- **Length.** All three posts run 19–24 min, against a 10-min target. Medium's rule is 265 words per minute, counting code and references, plus 12 s for the first image, one second less for each image after, and 3 s from the tenth on. This rule reproduces all three posts' reading times within 1 min (19.7, 24.5, 20.5 vs 19, 24, 21). With about 15 images, a 10-min post is about 2,250 words, including code and references.
- **GIFs.** No post uses a GIF, and none has original, numbered, fully captioned figures throughout. An animated forecast of player trajectories, plus our own architecture diagram, would beat all three on the figure row.
- **Openings.** Stock opens with a hard statistic and a chart. Water opens with an image and a clear "why a graph" sentence. Use both: a number and a picture in the first screen.
- **Headings.** Stock's claim-style headings ("Takeaway 2: …") let a skimmer get the results from the headings alone.
- **Code style.** Water's pattern (equation, then a short snippet with shape comments and elided `__init__`, then a walkthrough paragraph) is the clearest. Political's `HeteroConv` and water's custom `MessagePassing` are the kinds of PyG features to show.
- **Trivial baseline.** Stock and water skip the naive persistence baseline a reader would ask for. Political's metadata-only baseline is what exposes how small its graph gain is. We should include constant velocity, report seeds or intervals, and test exactly the claim the introduction makes.
- **Summary chart.** Political narrates six tables row by row. One summary chart plus one short paragraph would cover more ground in less space.
