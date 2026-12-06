# Closest and featured CS224W blog posts

Research notes, 2026-12-05. These notes cover four questions: which CS224W Medium posts are closest to our topic, how the three closest are built, which posts the course and PyG chose as their best, and what prior work exists on sports tracking and "what-if" analysis.

## How the posts were read

- Medium returns HTTP 403 to automated fetches at the normal URL. Medium's RSS feed was not used.
- When a direct fetch failed, the post was read from a Wayback Machine snapshot. Each analyzed post lists its snapshot URL.
- Figure, code, and section counts come from the paragraph data embedded in each snapshot (paragraph type IMG, IFRAME/gist, PRE, H3/H4). Reading time is the value Medium displays. Word counts are approximate and exclude code blocks.
- Three posts have no Wayback snapshot: NFL pass rush, Premier League transfers, and "(Message) Pass Complete for a Touchdown!". For these, only search-result snippets were available. Every fact about them is marked **(snippet only)**.
- Medium shows the date the course published the post, not the date it was written. Most Fall 2024 posts carry the same batch date, 2025-01-03.
- The course has a second publication for one cohort: https://medium.com/stanford-cs224w-fall-2023-course-projects. It was not searched exhaustively.

## Q1. Posts closest to our topic

Searches covered soccer, football, basketball, NBA, NFL, hockey, tennis, esports, multi-agent and pedestrian trajectory forecasting, spatiotemporal graphs, physics and particle simulation, traffic, and swarm or flocking dynamics. These searches found **no** CS224W post on soccer tracking data, pedestrian trajectories, autonomous-driving motion forecasting, or flocking.

| # | Post | Date | Why it is close | Read |
|---|------|------|-----------------|------|
| 1 | [Simulating Complex Physics with Graph Networks: Step by Step](https://medium.com/stanford-cs224w/simulating-complex-physics-with-graph-networks-step-by-step-177354cb9b05) | 2022-01-26 | Rolls out the future positions of many interacting entities with message passing. Featured on PyG.org. | Full (Wayback) |
| 2 | [Predicting Los Angeles Traffic with Graph Neural Networks](https://medium.com/stanford-cs224w/predicting-los-angeles-traffic-with-graph-neural-networks-52652bc643b1) | 2022-01-16 | Multi-step spatiotemporal forecasting with GATConv plus an RNN, close to our GRU + GATv2 design. Featured on PyG.org. | Full (Wayback) |
| 3 | [Locomotion Reconstruction with the Heterogeneous Graph Transformer](https://medium.com/stanford-cs224w/locomotion-reconstruction-with-the-heterogeneous-graph-transformer-522302384d26) | 2023-05-15 | Motion-capture tracking data on a spatiotemporal graph, with an animated comparison of predictions and ground truth. Featured on PyG.org. | Full (Wayback) |
| 4 | [Graph Neural Network-based Simulator: predicting particulate and fluid systems](https://medium.com/stanford-cs224w/graph-neural-network-based-simulator-predicting-particulate-and-fluid-systems-08ed0a20b28d) | 2025-01-03 | The most recent trajectory-rollout post. Ablates the aggregator: sum, mean, max, and graph transformer. | Full (Wayback) |
| 5 | [How to Analyze Interacting Systems Using Graph Neural Networks](https://medium.com/stanford-cs224w/how-to-analyze-interacting-systems-using-graph-neural-networks-940da9f9c013) | 2022-01-16 | Infers which agents interact by learning to forecast trajectories (NRI). Uses 7 GIFs. | Full (Wayback) |
| 6 | [Leveraging Graph Neural Networks to predict NFL Players Pass Rush](https://medium.com/stanford-cs224w/leveraging-graph-neural-networks-to-predict-nfl-players-pass-rush-d8db86b515b8) | Not verified | The closest domain match: player tracking, a 22-node fully connected graph per play, and GAT. | Snippet only |
| 7 | [Graphsketball: NBA meets Graph ML](https://medium.com/stanford-cs224w/graphsketball-nba-meets-graph-ml-cf5b67b7d46c) | 2024-12-13 | Not tracking data, but includes a roster-level what-if: move a player to another team and re-predict. | Full (Wayback) |
| 8 | [Here We Go! Predicting Transfer Market Valuations of Premier League Footballers](https://medium.com/stanford-cs224w/here-we-go-predicting-transfer-market-valuations-of-premier-league-footballers-1774131946ff) | Not verified | The only soccer post found. It uses season stats with GraphSAGE, not tracking data. Search snippets name different authors. | Snippet only |
| 9 | [Learning Complex Dynamics of Particle Interactions through a Social Dynamics Lens](https://medium.com/stanford-cs224w/learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8) | — | Listed only, because another researcher covers it. It appears on both the course list of good projects and PyG.org. | Not analyzed |

Other posts found but not analyzed:
- Physics or simulation: [Learning Mesh-Based Flow Simulations on Graph Networks](https://medium.com/stanford-cs224w/learning-mesh-based-flow-simulations-on-graph-networks-44983679cf2d) (MeshGraphNets).
- Other sports: [(Message) Pass Complete for a Touchdown!](https://medium.com/stanford-cs224w/message-pass-complete-for-a-touchdown-2973a0b20260) (NFL; content not verified), and a CS224W project on a personal account, [Using Graph Neural Networks for pass prediction in the NFL](https://medium.com/@janjures/using-graph-neural-networks-for-pass-prediction-in-the-nfl-0b2133e68031) (snippets: intended-receiver prediction compared with expert picks).
- Spatiotemporal forecasting:
  - [Traffic Forecasting with Directed GNNs](https://medium.com/stanford-cs224w/traffic-forecasting-with-directed-gnns-608da078e1a1)
  - [Graphing the Skies (flight delays, ST-GNN)](https://medium.com/stanford-cs224w/graphing-the-skies-timely-flight-delay-prediction-using-spatio-temporal-gnns-879854f204ed)
  - [Travel demand forecasting with ST-GNNs](https://medium.com/stanford-cs224w/revolutionizing-travel-demand-forecasting-with-spatial-temporal-graph-neural-networks-c7a208eef7ba)
  - [Predicting Evolution of Dynamic Graphs (STGCN, PyG-Temporal)](https://medium.com/stanford-cs224w/predicting-evolution-of-dynamic-graphs-7688eca1daf8)
  - [Stock Market Forecasting with Differential Graph Transformer](https://medium.com/stanford-cs224w/stock-market-forecasting-with-differential-graph-transformer-62d095ebc821) (one of the course's picks; see Q3)

## Q2. The three most relevant posts in detail

The top three are the three readable posts closest to our task and architecture. All three are also on PyG.org, so they show what the PyG team chooses to promote. The NFL post is the closest by domain but could not be read, so it is summarized in Q2.4 from snippets.

### Q2.1 Simulating Complex Physics with Graph Networks: Step by Step

- **Authors:** Haochen Shi, Peng Chen, Shiyu Li. Published 2022-01-26. 9 min read, about 1,870 words.
- **URL:** https://medium.com/stanford-cs224w/simulating-complex-physics-with-graph-networks-step-by-step-177354cb9b05
- **Snapshot read:** https://web.archive.org/web/20251110043745/https://medium.com/stanford-cs224w/simulating-complex-physics-with-graph-networks-step-by-step-177354cb9b05
- **Outline:**
  1. Overview, with an embedded YouTube teaser of the DeepMind paper.
  2. Why not a traditional physics simulator?
  3. Why is a GNN a good choice? Covers input to a GNN, permutation equivariance, and the structure of a GNN layer, then maps message passing onto particle interactions point by point.
  4. Dataset (DeepMind WaterDrop).
  5. Task settings: inputs are the last 5 velocities plus particle type; the target is acceleration, integrated with the Euler method.
  6. Loss and metric: MSE on acceleration and MSE on position.
  7. Structure of the GNS: encoder (radius-R edges, relative displacement as the edge feature), processor (Interaction Network layers), decoder, and the full model.
  8. Operation modes: one-step versus rollout.
  9. Key features: spatial-invariance bias, noise for robustness, one model for many materials.
  10. Results, Colab, conclusion, and references [1]–[3].
- **Figures: 12 images plus 1 video embed.**
  - 2 GIFs: a WaterDrop trajectory from the dataset, and ground truth (left) beside the prediction (right).
  - 3 training curves: train and validation loss, one-step MSE, and rollout MSE.
  - 2 equations rendered as images.
  - 4 diagrams: structured versus unstructured data (from the course slides), the steps of a GNN layer, message passing inside a layer, and one-step versus rollout.
  - 1 credited photo (Taichi).
- **Code: 5 GitHub gist embeds.** The gist bodies are not in the snapshot; their titles are MessagePassing.py, message.py, aggregate.py, forward.py, and one untitled full-model gist. Together they show a `torch_geometric.nn.MessagePassing` subclass (an InteractionNetwork), split into message, aggregate (sum), and update or forward steps.
- **Analyses:** This is a reproduction of DeepMind's GNS. It reports test one-step MSE 3.04e-9 and rollout MSE 1.42e-2 and compares them with the paper in words only. It explains the unstable rollout MSE through chaotic dynamics. It has no baseline, ablation, explainability, or per-subset analysis.
- **Links:** Colab https://colab.research.google.com/drive/1hirUfPgLU35QCSQSZ7T2lZMyFMOaK_OF. No GitHub link.
- **Recognition:** Listed on PyG.org as "Simulating a complex dynamic system" under "Simulations and Physics". Also one of the 10 posts on the publication archive page in the October 2024 snapshot.
- **Worth copying:**
  - The GIF of ground truth beside the prediction. Our version: the same pitch animated twice, true 2 s paths against predicted paths.
  - The "Why a GNN?" section that maps each part of message passing to physical interactions. Ours would map them to players reacting to nearby players.
  - The one-step versus rollout diagram. Ours would be a timeline from the observed window to the 2 s horizon.
  - Code split into small snippets that follow the MessagePassing steps one by one.
- **Where we are already stronger:** We use real tracking data rather than a simulation. We score baselines on the validation and test splits, run ablations (attention aggregation, graph type), and break error down by player group (subsets). We also have a what-if probe; this post has no analysis beyond reproduction.

### Q2.2 Predicting Los Angeles Traffic with Graph Neural Networks

- **Authors:** Julie Wang, Amelia Woodward, Tracy Cai. Published 2022-01-16. 14 min read, about 2,900 words.
- **URL:** https://medium.com/stanford-cs224w/predicting-los-angeles-traffic-with-graph-neural-networks-52652bc643b1
- **Snapshot read:** https://web.archive.org/web/20250710153110/https://medium.com/stanford-cs224w/predicting-los-angeles-traffic-with-graph-neural-networks-52652bc643b1
- **Outline:**
  1. Motivation, with the GitHub and Colab links at the very top.
  2. Dataset: PeMSD7, 228 sensors, 5-minute bins. One graph per time step, with distance-thresholded edges and self loops.
  3. The ST-GAT model: task definition (F past steps → H future steps), then the phases.
  4. speed2vec preprocessing: a "TOY EXAMPLE" box, a "CODE EXAMPLE" box, and a PyG InMemoryDataset tutorial.
  5. Model and training: GAT, multi-head attention, the GATConv call, an LSTM section, a tensor-dimension diagram, a second toy example, the full ST_GAT class, and the MSE loss. Split: 34/5/5 days.
  6. Evaluation: MAE, MAPE, RMSE. Shows the paper's table, then their own table.
  7. Prediction plots at 1, 60, and 150 epochs, showing underfitting, the best model, and overfitting.
  8. Future work and references [1]–[3].
- **Figures: 38 images, no GIFs.**
  - About 19 equations rendered as images.
  - 7 diagrams: 2 toy examples, 3 architecture figures credited to Zhang et al., a tensor-shape diagram, and a toy prediction.
  - 3 tables: the paper's results, and their own results shown twice.
  - 3 training curves.
  - 3 line plots of predicted against true speed.
  - 1 multi-head illustration and 2 credited photos.
- **Code: 6 gist embeds,** each titled as an excerpt from a named repository file:
  - speed2vec sliding window (dataloader.py)
  - `TrafficDataset(InMemoryDataset)`, with raw_file_names, processed_file_names, download, and process building one `Data` per time step (dataloader.py)
  - a short GATConv call, 8 heads averaged with `concat=False`, plus dropout (gat_conv_brief.py)
  - the LSTM block (st_gat.py)
  - the full ST_GAT class (st_gat.py)
  - the metrics (trainer.py)
- **Analyses:** Reproduces ST-GAT and compares with the paper's reported numbers for the 45-minute horizon. Diagnoses underfitting and overfitting from the epoch plots. No baseline of its own, no ablation, no architecture comparison, no explainability, no subsets.
- **Links:**
  - GitHub: https://github.com/jswang/stgat_traffic_prediction
  - Colab: https://colab.research.google.com/drive/1NUIQDgj9NXDqtPN_9k_YxKhJN43p3Gho
- **Recognition:** Listed on PyG.org as "Predicting Traffic Patterns" under "Traffic". Also on the October 2024 archive list.
- **Worth copying:**
  - Callout boxes that work through windowing on a tiny example. Ours: past window → 2 s horizon at our frame rate.
  - A tensor-shape diagram such as [H, batch, N]. Ours: [players, time, features].
  - Snippets that explain each argument they set, for example why `concat=False`.
  - Colab and GitHub links in the first screen.
  - Their architecture order, GAT then LSTM, is the reverse of ours, GRU then GATv2. We should say why we encode each player first and let players interact second.
- **Where we are already stronger:** We have baselines, ablations, and per-group error, and our attention is GATv2 rather than GAT. Their only comparison is with the original paper's numbers.

### Q2.3 Locomotion Reconstruction with the Heterogeneous Graph Transformer

- **Authors:** Yiwen Dong, Samuel Hunter, Jin Liu. Published 2023-05-15. 14 min read, about 2,970 words.
- **URL:** https://medium.com/stanford-cs224w/locomotion-reconstruction-with-the-heterogeneous-graph-transformer-522302384d26
- **Snapshot read:** https://web.archive.org/web/20261019214906/https://medium.com/stanford-cs224w/locomotion-reconstruction-with-the-heterogeneous-graph-transformer-522302384d26
- **Outline:**
  1. A results preview figure, then a summary.
  2. Motion-capture dataset: 22 participants, 16 markers, Vicon.
  3. Preprocessing: split by leg and gait cycle, positions relative to the pelvis, resampled to 100 steps. Result: 5,153 cycles.
  4. Modeling locomotion as a graph: 800 nodes (8 markers × 100 steps), with spatial (bone) edges and temporal edges. Missing nodes are initialized with feature propagation.
  5. Batching.
  6. Background on HGT: mutual attention, message passing, aggregation.
  7. The HGT model, training (MSE), and the evaluation metric (MPJPE in mm).
  8. Hyperparameter search with Ray Tune, then further training for 14,000 epochs.
  9. Results, Colab, and references [1]–[15].
- **Figures: 22 images.**
  - Results:
    - Predicted against ground-truth 3D markers, which the text describes as animated. The file format is not visible in the snapshot.
    - A pipeline-stage comparison: observed, then feature propagation, then HGT, then ground truth. It is also reused as the opening preview.
    - Predictions at 0, 50, 200, and 14,000 epochs.
    - A training curve.
  - Data: a lab photo, a photo with an ankle-trajectory plot, 2 CSV screenshots, and a dataframe screenshot.
  - Graphs: a spatiotemporal graph diagram, a heterogeneous graph diagram, a screenshot of a PyG batch printout, and an HGT diagram credited to the paper.
  - Equations and settings: 4 HGT equation images, an architecture diagram, the MSE and MPJPE definitions, and a screenshot of the best configuration.
- **Code: 6 code blocks.**
  - `transforms.FeaturePropagation`, run on separate spatial and temporal homogeneous graphs
  - building a `HeteroData`
  - an HGT model using `HGTConv` with a per-node-type `Linear` ModuleDict and `metadata`
  - a training loop over `loader.DataLoader` mini-batches of HeteroData
  - a test loop computing MPJPE
  - Ray Tune `tune.Tuner` setup
- **Analyses:**
  - A hyperparameter search.
  - A visual comparison of feature propagation alone against HGT, noting that propagation alone is not smooth over time.
  - Test MPJPE of 4.1987 mm.
  - No numeric baseline, no ablation table, no subset analysis.
- **Links:**
  - Colab: https://colab.research.google.com/drive/18jfPEoYKTO0L7KQpTLoo7UAwkQzheJUz
  - Preprocessing notebook on Google Drive: https://drive.google.com/file/d/1Wf-DGamiHw21NA2Dq0Y8FG26-YL48mqW/view
- **Recognition:** Listed on PyG.org as "Locomotion Reconstruction" under "Biology".
- **Worth copying:**
  - Open with an animated result before any text.
  - A metric in physical units, defined as an equation and justified against RMSE. Ours: ADE and FDE in meters.
  - A screenshot of a PyG `Data` or `Batch` printout. The rubric explicitly lists "screenshots of code outputs".
  - The pipeline-stage figure. Ours: observed → constant-velocity baseline → GNN → truth, on the pitch.
  - Explaining why each graph edge type exists. Ours: why k-nearest versus fully connected.
- **Where we are already stronger:** Quantitative baselines and ablations, per-group error, and an explainability probe. This post shows only the HGT result, with no numeric comparison.

### Q2.4 Runners-up

- **GNS for particulate and fluid systems (2025-01-03).**
  - Authors: Yuke Wu, Yiwen Zhang, Daniel Zhou. 14 min read, about 2,770 words.
  - Snapshot read: https://web.archive.org/web/20251026094836/https://medium.com/stanford-cs224w/graph-neural-network-based-simulator-predicting-particulate-and-fluid-systems-08ed0a20b28d
  - Figures: 19.
    - 1 GIF of the dataset.
    - 4 training-loss plots, one per aggregator.
    - 4 test rollout renders at 640×480; the format is not confirmed.
    - About 9 equation images.
  - Code: 5 blocks: random-walk input noise, building an MLP, `InteractionNetwork(MessagePassing)` with `aggr='add'`, and the decoder.
  - Main analysis: an aggregator ablation of sum, mean, max, and a custom multi-head attention. The ranking is max < sum < transformer < mean (lower is better). It is shown only as images, with no number table.
  - Links:
    - GitHub: https://github.com/LeonardZ0731/gns_attention
    - Colab: https://colab.research.google.com/drive/1G2uEStj3of6zDIGacf03OnEM2usj4crV
  - For us: the closest precedent for our attention-versus-sum ablation. We should report ours as a table with numbers.
- **How to Analyze Interacting Systems Using GNNs (NRI, 2022-01-16).**
  - Author: Mohammad Aljubran. 8 min read.
  - Snapshot read: https://web.archive.org/web/20220116024327/https://medium.com/stanford-cs224w/how-to-analyze-interacting-systems-using-graph-neural-networks-940da9f9c013
  - 14 images, 7 of them GIFs: ball trajectories, a forecast rollout, and learned adjacency matrices. 1 PyG GCN gist.
  - Reports 88.5% test accuracy at recovering which balls are joined by springs.
  - For us: GIFs of the learned interaction structure are a good model for showing our what-if result, that is, which players' forecasts changed.
- **NFL pass rush (snippet only; date not verified).**
  - Authors: Yves Robin Bischofberger, Max Piasevoli, Basant Khalil.
  - Data: NFL Big Data Bowl 2023, 8,557 plays.
  - Graph: one fully connected 22-node graph per play.
  - Models: a feed-forward baseline compared with GCN, GraphSAGE, and GAT.
  - Results: GAT was best, with 97.3% accuracy and AUC 0.989. GCN predicted no pass rush on centered coordinates. A 2-layer GAT never predicted a pass rush, but a 1-layer GAT did.
  - The post was on the publication's "Trending" list in the December 2025 homepage snapshot. Its figures, code, and Colab could not be checked.
  - For us: the closest by domain, and its value is an architecture comparison with a non-graph baseline.
- **Graphsketball (2024-12-13).**
  - Author: Josfran (Medium handle). 12 min read.
  - Snapshot read: https://web.archive.org/web/20250607154455/https://medium.com/stanford-cs224w/graphsketball-nba-meets-graph-ml-cf5b67b7d46c
  - Method: a GCN on player-season graphs. Comparisons: a one-tier against a two-tier model, and a random-forest baseline.
  - What-if: it moves every NBA player to the Warriors, re-predicts win %, and searches over trades.
  - 11 images. Its 5 code-styled blocks are text output, not PyG code, so it shows no PyG snippets at all.
  - GitHub: https://github.com/tnguyen2002/graphsketball
  - For us: a CS224W precedent for a counterfactual "move a player" probe, at roster level rather than position level.

## Q3. Posts featured by PyG or the course

### Q3.1 PyG.org "Blogs and Tutorials"

Page: https://pyg.org/blogs-and-tutorials. The live site timed out, so this list comes from the snapshot at https://web.archive.org/web/20251216051315/https://pyg.org//blogs-and-tutorials. All 28 entries are stanford-cs224w Medium posts. Headings are PyG's own:

- **Recommendations:**
  - [PyG Movie Recommender](https://medium.com/stanford-cs224w/recommender-systems-with-gnns-in-pyg-d8301178e377)
  - [Session-based recommender](https://medium.com/stanford-cs224w/buy-this-session-based-recommendation-using-sr-gnn-d3415e393722)
  - [Song Recommender](https://medium.com/stanford-cs224w/spotify-track-neural-recommender-system-51d266e31e16)
  - [Recipe Curations](https://medium.com/stanford-cs224w/whats-cooking-using-gnns-to-redefine-culinary-boundaries-1184319653c3)
- **Biology:**
  - [Disease Diagnosis](https://medium.com/stanford-cs224w/using-gnns-and-protein-expression-networks-to-predict-alzheimers-disease-diagnosis-72c229efeb49)
  - [Link Prediction in drug interactions](https://medium.com/stanford-cs224w/gnn-based-link-prediction-in-drug-drug-interaction-networks-c0e2136e4a72)
  - [Disease-Gene Interactions](https://medium.com/stanford-cs224w/disease-gene-interactions-with-graph-neural-networks-and-graph-autoencoders-bfae2c28f5ec)
  - [Predicting Protein Conformation Landscape](https://medium.com/stanford-cs224w/gnns-and-atomic-coordinates-predicting-a-proteins-conformational-landscape-d6efaecb8293)
  - [Locomotion Reconstruction](https://medium.com/stanford-cs224w/locomotion-reconstruction-with-the-heterogeneous-graph-transformer-522302384d26)
  - [Protein-protein Interactions](https://medium.com/stanford-cs224w/bert2mult-predicting-a-priori-protein-protein-interactions-with-graph-neural-networks-and-f257c8b575a0)
  - [Particle Interactions](https://medium.com/stanford-cs224w/learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8)
- **Computer Vision:**
  - [VQA](https://medium.com/stanford-cs224w/graphs-are-all-you-need-generating-multimodal-representations-for-vqa-744a8a1ad448)
  - [Visual Navigation](https://medium.com/stanford-cs224w/amazegnn-a-maze-clustering-gnn-f89529be3c2d)
- **Finance:**
  - [Fraud detection with GAT](https://medium.com/stanford-cs224w/fraud-detection-with-gat-edac49bda1a0)
  - [Illegal transactions](https://medium.com/stanford-cs224w/illegal-bitcoin-transactions-not-on-graph-mls-watch-23a76c6c5b98)
  - [Generic fraud detection](https://medium.com/stanford-cs224w/from-one-line-to-fully-customized-a-three-level-introduction-to-graph-ml-fraud-detection-with-89badd2cd2a3)
- **Traffic:**
  - [Predicting Traffic Patterns](https://medium.com/stanford-cs224w/predicting-los-angeles-traffic-with-graph-neural-networks-52652bc643b1)
  - [Traveling Salesman](https://medium.com/stanford-cs224w/tackling-the-traveling-salesman-problem-with-graph-neural-networks-b86ef4300c6e)
- **Language Models:** [Wikipedia navigation paths](https://medium.com/stanford-cs224w/wikinet-an-experiment-in-recurrent-graph-neural-networks-3f149676fbf3)
- **Simulations and Physics:** [Simulating a complex dynamic system](https://medium.com/stanford-cs224w/simulating-complex-physics-with-graph-networks-step-by-step-177354cb9b05)
- **Knowledge Graphs:** [Knowledge Graph Embeddings](https://medium.com/stanford-cs224w/introducing-distmult-and-complex-for-pytorch-geometric-6f40974223d0)
- **Social Graphs:**
  - [Fraud Detection in Social Graphs](https://medium.com/stanford-cs224w/fraudulent-activity-recognition-in-graph-networks-f60dc724feea)
  - [Fake News Detection](https://medium.com/stanford-cs224w/spread-no-more-twitter-fake-news-detection-with-gnn-b90ec6c41828)
- **AI CoPilot:**
  - [Augmenting Notes](https://medium.com/stanford-cs224w/augmenting-your-notes-using-graph-neural-networks-e61f0898033a)
  - [Proving Theorems](https://medium.com/stanford-cs224w/automated-theorem-proving-with-graph-neural-networks-49c091024f81)
  - [Knowledge Tracing](https://medium.com/stanford-cs224w/graph-neural-networks-for-knowledge-tracing-ef31fdaa5f00)
- **PyG Mechanics:**
  - [Explainability Primer](https://medium.com/stanford-cs224w/a-primer-on-explainers-explanations-and-their-metrics-in-pyg-or-how-to-explain-explanations-bb32acd9ada6)
  - [Data Loaders](https://medium.com/stanford-cs224w/a-tour-of-pygs-data-loaders-9f2384e48f8f)

### Q3.2 The course's "Examples of good projects"

Source: Fall 2026 project instructions, section 1.2, for the real-world application type. The instructions are linked from https://web.stanford.edu/class/cs224w/projects.html as https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit.

- [Stock Market Forecasting with Differential Graph Transformer](https://medium.com/stanford-cs224w/stock-market-forecasting-with-differential-graph-transformer-62d095ebc821)
- [Tracing Historical Political Leaning in Newspapers with GNNs](https://medium.com/stanford-cs224w/tracing-historical-political-leaning-in-newspapers-with-gnns-948b253dee9d)
- [Predicting Water Quality in Unmonitored Networks with RGCNs](https://medium.com/stanford-cs224w/predicting-water-quality-in-unmonitored-networks-with-rgcns-c72fdd177f0d)
- [Code Similarity Using Graph Neural Networks](https://medium.com/stanford-cs224w/code-similarity-using-graph-neural-networks-1e58aa21bd92)
- [graphE2G](https://medium.com/stanford-cs224w-fall-2023-course-projects/graphe2g-linking-genes-and-their-regulatory-elements-using-graph-neural-networks-a307c29341bf)
- [Spread No More: Twitter Fake News Detection with GNN](https://medium.com/stanford-cs224w/spread-no-more-twitter-fake-news-detection-with-gnn-b90ec6c41828)
- [Learning Complex Dynamics of Particle Interactions through a Social Dynamics Lens](https://medium.com/stanford-cs224w/learning-complex-dynamics-of-particle-interactions-through-a-social-dynamics-lens-f24f05a9ea8)
- [Automated Theorem Proving with GNNs](https://medium.com/stanford-cs224w/automated-theorem-proving-with-graph-neural-networks-49c091024f81)
- [Augmenting Your Notes Using GNNs](https://medium.com/stanford-cs224w/augmenting-your-notes-using-graph-neural-networks-e61f0898033a)
- [Re-Mix and Match!](https://medium.com/stanford-cs224w/re-mix-and-match-829b187139b0)
- [Fraudulent Activity Recognition in Graph Networks](https://medium.com/stanford-cs224w/fraudulent-activity-recognition-in-graph-networks-f60dc724feea)
- [Traffic Signal Control Using Decentralized MARL via Graph Modeling](https://medium.com/stanford-cs224w/traffic-signal-control-using-decentralized-marl-via-graph-modeling-436c9666630d)
- [Spotify Track Neural Recommender System](https://medium.com/stanford-cs224w/spotify-track-neural-recommender-system-51d266e31e16)
- [RingSAGE](https://medium.com/stanford-cs224w/gnns-for-molecule-regression-a704d61de396)

Six posts are on both lists: Spread No More, Particle Interactions, Theorem Proving, Augmenting Notes, Fraudulent Activity Recognition, and Spotify Recommender.

### Q3.3 Other signals

- The PyG docs page [Colab Notebooks and Video Tutorials](https://pytorch-geometric.readthedocs.io/en/latest/get_started/colabs.html) links the whole publication. It describes the posts as "fully realized with PyG" and says each one links to a Colab.
- The course instructions make two promises about promotion:
  - "We will also publish the best blog posts at PyG.org"
  - "work with the PyG team to select blog posts of interest to publish at PyG.org and on our social media."
- The instructions also give extra credit for a post "that we choose to feature on the PyG website".
- The publication's navigation has "Featured Tutorials" and "By Task" subpages, but they have no Wayback snapshot and could not be read.
- No PyG social-media posts about specific CS224W blogs could be verified.

### Q3.4 What the featured posts have in common

This is based on the five posts read in full: the three PyG-featured posts in Q2 plus two course picks, Stock (19 min, 18 images, 2 large code blocks) and MARL traffic signals (21 min, 20 images, 15 code blocks).

- **Byline and links:** the byline "By X, Y, Z as part of the Stanford CS224W course project", and a Colab link in every post (usually a GitHub link too).
- **Graph construction stated explicitly:** what a node is, what an edge is, and why, almost always with a diagram of the graph.
- **Step-by-step teaching:** the domain is mapped onto message passing before any code. Equations appear as images, each followed by a plain-language explanation.
- **PyG code at every pipeline stage:** dataset, then layer, then model, then train and evaluate, with 5–15 snippets in total.
- **Many figures with captions:** 12–38 per post. Where the task involves motion, there is an animation comparing prediction and ground truth (physics, locomotion, NRI).
- **Numbered references and length:** references are numbered [1], [2], and posts run about 10–20 minutes. The course asks for about 10 minutes.
- **Analysis depth has risen.** The 2022 PyG-featured posts are mostly reproductions with no ablation. The Fall 2024 course picks add baselines and variants with headings that state the takeaway ("Takeaway 1: DGT without spatial attention outperforms GRU"). They also compare against a centralized DCRNN with per-node heatmaps.

The current rubric gives 10/10 for "Insights + results" only for "multiple well-executed analyses": ablations, architecture comparisons, explainability, and subsets. So copy the older posts' presentation, not their thin analysis.

## Q4. Sports tracking in CS224W or PyG, and what-if references

### Q4.1 Sports tracking data in CS224W posts or PyG tutorials

- **CS224W posts: only American football.**
  - The NFL pass-rush post uses Big Data Bowl 2023 data **(snippet only)**.
  - The CS224W-tagged NFL pass-prediction post is on a personal account.
  - "(Message) Pass Complete for a Touchdown!" is about the NFL; its content was not verified.
- **No soccer tracking post found.** The CS224W soccer post (Premier League transfers) and Graphsketball both use season statistics.
- **No official PyG tutorial found on sports tracking.** The closest is third-party:
  - [unravelsports](https://github.com/UnravelSports/unravelsports) by Joris Bekkers converts soccer tracking data (via kloppy) and NFL Big Data Bowl data into graphs for PyG or Spektral. Its README names notebooks `0_quick_start_guide_pyg.ipynb` and `1_kloppy_gnn_train_pyg.ipynb`.
  - It is the code behind Bekkers & Sahasrabudhe, [A Graph Neural Network deep-dive into successful counterattacks](https://arxiv.org/abs/2411.17450).
- **No GNN trajectory-forecasting work on SoccerTrack v2 found.** Dataset paper: https://arxiv.org/abs/2508.01802. A CS224W post on soccer tracking with PyG appears to be new.

### Q4.2 What-if references to cite as [n]

1. **Wang, Veličković, et al., "TacticAI: an AI assistant for football tactics," Nature Communications, 2024.**
   - What it does: a GNN over corner-kick player graphs that predicts the receiver and the chance of a shot, and suggests player position and velocity adjustments that raise or lower shot probability. It is a generative what-if over player positions.
   - Why it fits us:
     - It uses **GATv2** layers (8 heads).
     - It builds in horizontal and vertical **reflection** symmetry, which matches our mirror-flip augmentation.
   - Links: https://www.nature.com/articles/s41467-024-45965-x (arXiv: https://arxiv.org/abs/2310.10553). GATv2 and the reflection views were checked in the arXiv HTML.
2. **Yeh, Schwing, Huang, Murphy, "Diverse Generation for Multi-Agent Sports Games," CVPR 2019.**
   - What it does: GNN + VRNN multi-agent trajectory forecasting on basketball and soccer, invariant to player ordering.
   - Its project page says the model performs conditional prediction "which lets us answer counterfactual questions", for example how players would move if a pass went to a different teammate.
   - Link: https://openaccess.thecvf.com/content_CVPR_2019/html/Yeh_Diverse_Generation_for_Multi-Agent_Sports_Games_CVPR_2019_paper.html
3. **Le, Carr, Yue, Lucey, "Data-Driven Ghosting using Deep Imitation Learning," MIT Sloan SSAC 2017.**
   - What it does: generates "ghost" league-average defenders from soccer tracking data, to compare with what the real defenders did. This is the original counterfactual positioning idea in soccer. It is not a GNN.
   - Links: https://www.statsperform.com/resource/data-driven-ghosting-using-deep-imitation-learning/ (Caltech record: https://authors.library.caltech.edu/records/74xh3-ysx85)
4. **Omidshafiei et al., "Multiagent off-screen behavior prediction in football," Scientific Reports 12, 2022.**
   - What it does: graph networks plus variational LSTMs predict the positions of off-camera players from the players on screen (DeepMind and Liverpool FC).
   - Why it fits us: a close GNN precedent for predicting player positions from the other players.
   - Link: https://www.nature.com/articles/s41598-022-12547-0

Optional extras:
- Bekkers & Sahasrabudhe (counterattack GNN on soccer tracking, with open code): https://arxiv.org/abs/2411.17450
- Kipf et al., Neural Relational Inference (2018), the basis of the CS224W NRI post: https://arxiv.org/abs/1802.04687
- Stöckl et al., "Making Offensive Play Predictable – Using a Graph Convolutional Network to Understand Defensive Performance in Soccer" (MIT Sloan 2021; only the Sloan page was checked): https://www.sloansportsconference.com/research-papers/making-offensive-play-predictable-using-a-graph-convolutional-network-to-understand-defensive-performance-in-soccer

## Concrete takeaways for our post

1. **Open with an animated pitch:** true against predicted 2 s paths for all players. Add a second GIF for the what-if, with the moved player highlighted and the changed forecasts colored. Every motion post the graders promote uses an animation, and the course tips say "Gifs > Images > Text".
2. **Add a "Why a GNN?" paragraph** that maps message passing onto players reacting to neighbors, as the physics post does. Say why we run the GRU before the GATv2 layer, the opposite order from ST-GAT.
3. **Follow the pipeline in snippet order:**
   - `Data` construction with `knn_graph` or a fully connected `edge_index`
   - the GATv2 layer
   - the model's forward pass
   - the loss and metric
   - a screenshot of a batch printout

   Explain each argument we set.
4. **Put the analysis in tables with stated takeaways:**
   - baselines, including a constant-velocity baseline
   - ablations: attention against sum, k-nearest against fully connected, with and without flip augmentation
   - per-group error (subsets)
   - the what-if probe (explainability)

   This combination is what the rubric rewards, and the PyG-featured 2022 posts lack it.
5. **Cite TacticAI** for GATv2 with pitch symmetry, and **Yeh et al. / ghosting** for counterfactual sports analysis. Mention Graphsketball as an earlier CS224W what-if at roster level, and state that ours works at the level of player positions.
