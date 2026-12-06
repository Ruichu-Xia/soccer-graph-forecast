# Exemplar ML blog posts and Medium mechanics

Research notes for the CS224W final blog post (due 2026-12-10). Researched 2026-12-05.

How the sources were read:

- Author sites were fetched directly (peterbloem.nl, tkipf.github.io).
- Twitter/X Engineering, Towards Data Science (TDS), and the Medium help center returned 403 to direct fetches. They were read through public Wayback Machine snapshots, with the dates given below.
- No paywall-bypass mirror was used.

Labels used below:

- **[Official]**: Medium help center or the Medium blog.
- **[3rd party]**: any other site.
- **[Measured]**: counted from the page HTML.
- **[Estimate]**: my own calculation or judgment.

## 1. The "read this article carefully" link

This link is resolved from the handout, not guessed. The course handout (Google Doc, Section 4.3) still contains it inside a Google redirect. The destination is <https://towardsdatascience.com/questions-96667b06af5>.

That URL is the TDS contributor guide **"Write for Towards Data Science"** by TDS Editors:

- It was first published 2016-10-22.
- The Medium-era version says "last updated March 2023" and "21 min read".
- Since TDS left Medium, the page has a WordPress version dated 2025-02-27.
- I read the Wayback snapshots from 2023-05-02 and 2026-10-19.

Its advice, condensed (numbers follow the guide):

1. **Is this a story that needs telling?** Don't re-explain a concept that many others have explained unless you have a new angle.
2. **State your message up front.** A "snappy introduction" answers three questions: *What is your novel idea? Why should we care? How are you going to prove your point?* Then "keep calling back to the central message and give us a solid conclusion."
3. **Persuade the reader** ("on the internet, nobody knows you are a dog"). Show that the subject matters, that there is a gap, that you have the answer, and that your solution works, with "a logical progression of ideas and evidence." Address counter-arguments. For a tutorial, say why people need the tool and why your approach is better.
4. **Write a short title and a longer, insightful subtitle.** No all-caps. On Medium, format the subtitle with the small "T".
5. **Write a valuable, well-scoped post.**
   - Decide what the topic is and what it isn't.
   - Plan the structure, with visible section headings.
   - Use clear, action-driven verbs, proofread, and mind the transitions.
   - **Include your own images, graphs, and GIFs.** Use a diagram or flowchart for a pipeline, and use "graphs, drawings, or gifs" for an abstract algorithm.
6. **Display code and equations well.**
   - Code: no screenshots of code. The Medium-era guide says to use "Medium's native code blocks & inline code" or to "Embed GitHub gists".
   - Equations: "Embed.fun is a great option. Alternatively, you can use Unicode characters and upload an image of the resulting equation."
   - "When you include code or an equation … explain it and add some context around it so readers of all levels can follow along."
7. **Check facts.** Give the source of every non-obvious fact and every dataset.
8. **Write a conclusion that recaps the key points and isn't promotional.** No requests for claps and no call-to-action buttons. References use the format `[X] N. Name, Title (Year), Source`, for example: `[1] A. Pesah, A. Wehenkel and G. Louppe, Recurrent Machines for Likelihood-Free Inference (2018), NeurIPS 2018 Workshop on Meta-Learning`.
9. **Use precise tags.**
10. **Use a strong featured image.** "Make at least one graph truly unique."
    - Credit every image. Use "Image by author" for your own, and "Image by Author, inspired by [source link]" for adapted ones.
    - Never use images found online without permission.
11. **Data provenance and licence.** Link the dataset and credit its owner at first mention.
12. **Originality.** Cite and quote anything that isn't yours.
13. **Get feedback from a friend before submitting.**
14. **Complete your author profile.** Use your real name, a photo, and a bio.
15. **Reflect** on what value the post brings, and to whom.

On long posts, the guide suggests a table of contents, high-quality images, and lots of white space: "a long text doesn't have to be a wall of text."

**Most relevant to us:** points 2, 5 (own visuals), 6 (code and equation display, with explanation), 8 (reference format), 10 (image credits), and 13 (feedback).

**The handout's own tips** (same document, Sections 4.3 and 6):

- Open with the byline line.
- Cover the application domain, the dataset (source and preprocessing), and the results.
- Cite as [1], [2].
- Explain each graph ML technique step by step.
- Assume readers know ML, deep learning, and PyTorch, but not graph ML.
- Include PyG/PyTorch snippets.
- Use GIFs, images, videos, and flowcharts. Avoid text-heavy posts.
- Credit image sources, and prefer your own figures.
- Link a Colab.
- Do not criticize research or research organizations.
- Aim for a post that is fun, easy for novices, and about 10 minutes to read.

The handout's example of reference style is Bronstein's "Geometric foundations of deep learning" on TDS.

## 2. The four exemplars

### At a glance [Measured unless marked]

| | Bloem, *Transformers from scratch* (2019) | Kipf, *Graph Convolutional Networks* (2016) | Chamberlain, Rowbottom, Bronstein, *GNNs as Neural Diffusion PDEs* (2021) | Rossi, Bronstein, *Deep learning on dynamic graphs* (TGN, 2021) |
|---|---|---|---|---|
| Prose words | ~7,400 (+131 code lines) | ~1,870 body + ~440 aside and footnotes | ~1,550 body + ~860 numbered notes | ~1,700 body + ~470 footnotes |
| Medium-style read time [Estimate, §3.7] | ~30 min | ~9 min | ~10 min (the TDS header says 14 min) | ~9.5 min |
| Visuals | 14 SVG diagrams (13 schematics, 1 plot); 7 captioned | 3 images + 1 MP4 training video; all captioned | 5 images, all captioned (some with multi-sentence or bulleted captions); the TDS copy adds a captioned header image | 9 numbered, captioned figures + 2 equation images |
| Display equations | ~10 (MathJax, colour-coded indices) | 4 (MathJax) | 8, all in plain Unicode | 2 (as images) + inline Unicode (sᵢ(t), t₁…t₈) |
| Code | 14 PyTorch blocks: 1–12 lines each except one of 20 and one of 40; median ~6 lines; full code in a repo | None inline; repo link + BibTeX | None | None |
| References | [1]–[4] list + dated corrections log | Inline author-year links + 5 footnotes | [1]–[18] numbered notes, many explanatory | Superscript footnotes ¹–⁶ |

### 2.1 Peter Bloem, "Transformers from scratch"

Source: <http://peterbloem.nl/blog/transformers>, fetched directly. Dated 18 Aug 2019, with corrections through 2024.

- **Hook.** There is no story. Three sentences give the *what* ("Transformers are a very exciting family of machine learning architectures"), the *gap* (good tutorials exist, but architectures have become simpler), and the *promise*: "explain directly how modern transformers work, and why, without some of the historical baggage." Next come the prerequisites (neural nets and backprop, with links to lectures). It also says that the PyTorch examples "can also be safely skipped."
- **Intuition before math.**
  - The post first gives the *simplest working version* of the core operation: a weighted average, then a dot product, then a softmax. That is three small display equations and one diagram, ending with "And that's the basic operation of self attention."
  - A whole subsection, "Understanding why self-attention works", then builds intuition from an outside analogy. In movie recommendation, the dot product of user and movie features scores the match, and learned features turn out to be meaningful. The analogy is tied back to a concrete sentence ("the cat walks on the street").
  - Complications come one at a time, each motivated by a problem: queries/keys/values, scaling, then multi-head (motivated by "mary gave roses to susan").
  - History is deferred to its own section, "Historical baggage" ("We'll explain where the name comes from later").
- **Figures.** There are 14 flat SVG diagrams in one consistent style, one per concept. Half are captioned; the rest are anchored by the sentence around them. There is no animation.
- **Equations.** About 10 display equations. The index letters are colour-coded the same way in every equation (i is red, j is green), so the reader can track query versus key. Symbols are defined in the sentence before or after each equation.
- **Code.** The section opens: "What I cannot create, I do not understand, as Feynman said."
  - Each equation becomes one or two lines of PyTorch with a shape comment ("assume we have some tensor x with size (b, t, k)").
  - A one-line recap follows: "That's all. Two matrix multiplications and one softmax gives us a basic self-attention."
  - The longer module is split into chunks with prose between them, and the full code is in a linked repo.
- **Length.** About 7,400 words, so it models technique, not length.
- **Useful quote for our sparse vs full graph framing.** From the sparse-transformer section: "We take our input as a collection of units (words, characters, pixels in an image, nodes in a graph) and we specify, through the sparsity of the attention matrix, which units we believe to be related."
- **Three techniques to copy:**
  1. **Simplest working version first, then one fix at a time,** each fix motivated by a concrete failure.
  2. **Map each equation to a line of code,** with tensor shapes in comments, then recap in one sentence.
  3. **Keep one visual vocabulary.** The same colour or letter means the same role in equations, diagrams, and code.

### 2.2 Thomas Kipf, "Graph Convolutional Networks"

Source: <https://tkipf.github.io/graph-convolutional-networks/>, fetched directly. Dated 30 Sep 2016.

- **Hook.** A captioned schematic of a multi-layer GCN sits above the text. The opening sentence lists familiar graph data: "social networks, knowledge graphs, protein-interaction networks, the World Wide Web". It then states the gap: "very little attention has been devoted to the generalization of neural network models to such structured datasets."
  - Next comes the scope (two papers and a critic's post), with the disclosure "(disclaimer: I'm the first author)".
  - Then a 4-bullet **Outline**, plus a skip-ahead line: "If you're already familiar with GCNs …, you might want to jump directly to Embedding the karate club network."
- **Intuition before math.**
  - Part I states the generic layer in words and shapes: H^(l+1) = f(H^(l), A), with X of size N×D and adjacency A.
  - Part II starts from the naive rule σ(A·H·W) and names two limitations in plain words. First, a node ignores its own features, which is fixed by adding self-loops (Â = A + I). Second, A is unnormalized, so it changes the feature scale; this is fixed by degree normalization ("averaging"), then by symmetric normalization. That reaches the paper's rule.
  - Part III shows a **surprising result first**: an *untrained* 3-layer GCN with random weights already separates the karate-club communities. It asks "How is it possible…?" and then explains via the Weisfeiler-Lehman algorithm, written as a 3-step list, not code.
  - Part IV trains with one label per class and shows a video.
- **Figures.** Four visuals: a schematic, the input graph coloured by community, a 2-D embedding scatter, and an MP4 of the latent space over 300 training iterations with labelled nodes highlighted. Every visual has a full-sentence caption, and the alt text equals the caption.
- **Equations.** Four display equations, with symbols defined right after. The Laplacian and complexity details go into footnotes ("I'm simplifying things here").
- **Code.** None inline. The end links the GitHub repo and gives a BibTeX block.
- **Length.** About 1,870 body words, about 9 minutes in Medium terms. This is the closest length model.
- **Ending.** A forward-looking conclusion, thanks, and "A note on completeness" (what was left out and why). Then the citation, the code link, and a fair reply to a critic. The course forbids criticizing research, so copy the completeness note, not the rebuttal.
- **Three techniques to copy:**
  1. **Outline plus a skip-ahead pointer** for readers who know the basics.
  2. **Derive the final rule from the naive rule by fixing named limitations.** This is the cleanest way to teach message passing to ML readers.
  3. **A tiny demo with a striking visual,** shown as a surprise and then explained (an untrained embedding, then a training video).

### 2.3 Chamberlain, Rowbottom, Bronstein, "Graph Neural Networks as Neural Diffusion PDEs"

The course links the TDS copy (<https://towardsdatascience.com/graph-neural-networks-as-neural-diffusion-pdes-8571b8c0c774>). In the 2024-07-18 snapshot it is a **member-only story**: 14 min read, dated Jun 18 2021, and only the opening is visible. I read the full text from the authors' own Twitter Engineering copy (2021-07-23; Wayback 2023-12-10). It has the same text plus a Twitter-specific first paragraph.

- **Header (TDS).**
  - Kicker: "Thoughts and Theory, Rethinking GNNs".
  - The subtitle is the thesis in one sentence: "GNNs are intimately related to differential equations governing information diffusion on graphs. Thinking of GNNs as PDEs leads to a new broad class of GNNs that are able to address … depth, oversmoothing, bottlenecks, and graph rewiring."
  - First line: "This blog post was co-authored with Ben Chamberlain and James Rowbottom, and is based on our paper …". This is a precedent for the CS224W byline line.
- **Hook.** A historical story: "In March 1701, the Philosophical Transactions of the Royal Society published an anonymous note in Latin…". It leads into Newton's law of cooling. On TDS it opens with an image of the 1701 page and a long, storytelling caption.
- **Intuition before math.**
  - It starts from physical intuition (heat flows from hot to cold), giving the heat equation `ẋ = aΔx`.
  - A figure contrasts Newton's global law with Fourier's local law.
  - An image-processing example follows: Perona–Malik edge-preserving diffusion on a Newton portrait (original, Gaussian blur, adaptive).
  - Only then comes "Diffusion equations on graphs": "The equation looks identical". It defines the graph gradient as edge differences and the divergence as node sums.
  - Discretization comes next: explicit Euler equals a GNN layer, then implicit schemes, then Runge–Kutta. The payoff is that the explicit scheme "has the form of a Graph Attention Network, where our diffusivity plays the role of attention."
- **Figures.** Five in the Twitter copy:
  - a Newton vs Fourier diagram;
  - an image-filtering triptych;
  - a diagram of three discretization schemes;
  - discrete layers vs continuous time;
  - Laplacian stencils as "graph rewiring".

  The captions explain rather than label, and the first one is a bulleted mini-lesson.
- **Equations.** Eight display equations, all in plain Unicode, which renders on Medium. Examples:

  ```text
  Ẋ(t) = div(A(X(t)) ∇X(t))
  X(k+1) = [(1 − τ)I + τA(X(k))] X(k) = Q(k) X(k)
  (∇X)ᵤᵥ = xᵥ − xᵤ
  ```

  Equations are followed by a "Where:" bullet list that defines each symbol (X(t) is the n×d node-feature matrix, and so on). The rigor goes into 18 numbered notes.
- **Code.** None.
- **Three techniques to copy:**
  1. **Bridge from an analogy the reader already has** (heat diffusion), then say "on graphs the equation looks identical."
  2. **Use Unicode math that survives Medium,** each equation followed by a "Where:" list of symbols.
  3. **Put rigor in numbered notes,** such as definitions, caveats, and related work, so the main line stays short. The notes use the [n] style the course requires.

### 2.4 Rossi and Bronstein, "Deep learning on dynamic graphs" (Temporal Graph Networks)

The course URL (<https://blog.twitter.com/engineering/en_us/topics/insights/2021/temporal-graph-networks>) now redirects to blog.x.com, which returns 403. I read it through Wayback (2024-04-16). It was published 2021-01-25. An earlier 2020 TDS version exists (listed on Rossi's site); I did not read it.

- **Hook.** One sentence of problem and one of promise: "Many real-world problems involving networks of transactions, social interactions, and engagements are dynamic and can be modeled as graphs where nodes and edges appear over time. In this post, we describe Temporal Graph Networks, a generic framework for deep learning on dynamic graphs." A "Background" section follows: GNNs are booming but mostly static, and dynamic behaviour carries insight.
- **Intuition before math.**
  - **A running real-world example.** On Twitter, joining creates a new node, a follow creates a new edge, and a profile change updates a node (Figs. 1–2). The task is posed as a question: "What is the probability of having an edge between two nodes i and j at time t?" (Fig. 3).
  - Components arrive one at a time, each tied to familiar ML. Memory is "analogous to the hidden state of a recurrent neural network". The message function is "similar to the messages computed in message-passing graph neural networks". The memory updater is "usually implemented as an RNN".
  - **Problem, then fix.** The "staleness problem" is told through "imagine a person staying off Twitter for a few months", which motivates aggregating over neighbours.
  - A subtle training issue is raised as the reader's own question: "you may be wondering how the memory-related modules … are trained". It is answered with a numbered flow diagram.
- **Figures.** Nine numbered, captioned figures. Eight are diagrams (example graph, event timeline, encoder–decoder, message function, memory update, temporal neighbourhood, batch flow, training flow). The ninth is a results plot of accuracy vs time for TGN variants and baselines.
  - The flow diagrams carry **step numbers that the prose cites**, as in "used to predict the batch interactions and compute the loss (2, 3)".
- **Equations.** The two core equations appear to be images, placed right after "edge features:" and "implemented as an RNN:" (2 uncaptioned images). Inline math uses Unicode (sᵢ(t), t₁ to t₈, t⁻).
- **Results.** One plot, then the ablation boiled down to three plain-language takeaways ("First, the memory is important… Second… Third…").
- **Code.** None. The post links the paper.
- **Three techniques to copy:**
  1. **One running example carried through every module,** so the reader always has something concrete.
  2. **Numbered pipeline diagrams whose step numbers the prose cites.**
  3. **Present results as plot, then ablation, then numbered plain-language takeaways.**

### 2.5 Patterns across all four

- **Openings** are 1–3 sentences: real domain, then gap, then promise. Two put a figure before any text (Kipf, and GRAND on TDS).
- **Every post follows the same order:** simplest version, then a named limitation, then the fix, then the final form.
- **Visual density** [Estimate]: one visual per ~190 words (TGN), ~310 words (GRAND), ~470 words (Kipf), and ~530 words (Bloem). The course wants "the more visualization, the better", so match TGN: about 12–15 visuals for about 2,200 words.
- **Equations** are few (2–10), symbols are defined immediately, and heavy math goes into notes.
- **Code:** only Bloem has code, and his style is the template for PyG snippets. Snippets are short and aligned with the equations, carry shape comments, have prose before and after, and the full code is linked (for us, the Colab).
- **Animation:** none of the GNN exemplars uses a GIF, and only Kipf has a video. Our post can beat them on animation (course: "Gifs > Images > Text").

## 3. Medium mechanics

### 3.1 Code

- **Native code block [Official].** On a new line, click "+" then "{ }", or type three backticks. For inline code, use single backticks. Syntax highlighting arrived 2022-11-10, and blocks "adapt to the dark mode setting on your reader's device." Sources: help "Using code blocks and inline code" (snapshot 2026-04-24) and Medium blog "Code blocks with syntax highlighting" (2022-11-10). The help page does not document a language picker, so check in the editor.
- **GitHub gists [Official].** Paste the gist URL on its own line and press Enter (Embed.ly). "Embedding with the embed code is not supported." "Your embed will become interactive once you publish your story." (help "Using embeds", updated 2026-11-11). [3rd party] Appending `?file=<name>` embeds one file of a multi-file gist.
- **Rendering [Measured; CSS of a Medium page archived 2025-05]:**
  - The new code blocks use 14 px Source Code Pro with 32 px padding.
  - They use `white-space: pre` with `overflow-x: auto`, so **long lines scroll sideways instead of wrapping.**
  - The text column is 680 px wide, so about **70 characters** are visible on desktop before scrolling [Estimate]; a phone shows far fewer.
- **Readable snippet length [Estimate, from the exemplars].** Bloem's 14 blocks have a median of about 6 lines, and only two exceed 12 lines (20 and 40). Aim for ≤15 lines per snippet (hard cap ~25) and ≤70 characters per line, with one concept per snippet and everything else in the Colab.
- **Recommendation.** Use native code blocks: they render in the unpublished draft, are copyable, and have no external dependency. Use a gist only for a long listing, and test it in the shared draft.
- **Screenshots.** TDS says never screenshot *code*. The rubric's "code-output screenshots" means screenshots of *outputs*, such as a printed `Data(...)` object, a training log, or a model summary.

### 3.2 GIFs and video

- **GIF support [Official].** "The editor supports images up to 25MB in the .JPG, .JPEG, .GIF, and .PNG formats." (help "Using images", snapshots 2023-12-03 and 2026-10-17.)
- **History [3rd party, 2015].** Medium once capped GIFs at 3 MB and served them re-encoded as MP4, which blurred them. The author reports Medium fixed the issues on 2015-07-15. Current re-encoding behaviour is unverified.
- **GIF recommendation [Estimate].** ≤ ~8 MB each, loops of ≤ ~10 s at 10–15 fps, 1,200–1,400 px wide, with flat colours (they compress well). Check playback in the shared draft on desktop and phone.
- **Video.** There is no video upload. Paste a YouTube or Vimeo URL on its own line and press Enter (Embed.ly) [Official mechanism].
  - Medium says embeds become interactive only after publishing [Official].
  - An older Medium embed guide says videos "will not play until after you publish" [seen only as a search snippet].
  - **The graders see an unpublished draft, so every essential animation must be a GIF.** A YouTube link can only be a supplement.

### 3.3 Math

- **[Official]** "Medium does not natively support writing mathematical expressions, but you can use an embed, such as embed.fun, to add LaTeX math formulas" (help "Using the story editor", updated 2026-11-11).
  - Superscript works **for numbers only** (type `6^7`).
  - Footnotes are not supported; use superscript numbers and a list at the end.
- **TDS** suggests Embed.fun, Unicode characters, or an image of the equation.
- **The exemplars:** GRAND writes everything in Unicode; TGN uses equation images plus Unicode subscripts.
- **Recommendation [Estimate]:**
  - Use Unicode for inline math (hᵢ, 𝒩(i), Σ, ∈, →, √). Few letters have Unicode subscripts, so write h_i where none exists.
  - Use rendered PNGs for the 2–4 key display equations (about body-text size, 2× resolution, white background), with the plain-text equation as alt text.
  - Avoid embed.fun in a draft: it is an embed, and embeds are only interactive after publishing.

### 3.4 Images: captions, width, alt text, grids, tables

- **Width [Official].** "Your image must be at least 1192px wide for all placement options to appear." [Measured CSS] The text column is at most 680 px, and the wide placement is at most 1192 px. Export figures ≥1,200 px wide, with fonts large enough to read at 680 px.
- **Captions [Official].** Select the image and type. "The option to italicize text is not supported for image captions."
- **Alt text [Official].** Click the image, then the "Alt text" button.
  - Creators Hub (2021): you can skip alt text only if the caption already describes the image.
  - Put the most important information first.
  - For a complex chart, give a short identifying sentence, then the key information.
- **Grids [Official].** Select several images at upload and they form a grid, ordered by filename. This is good for side-by-side comparisons such as sparse vs full graphs.
- **Tables.** Medium has no native table. Its help lists "Tables: Airtable" as an embed [Official], but embeds are risky in a draft. Use an image of the table with alt text, or a small table in a code block [Estimate].
- **Credits.** Caption "Image by author" (TDS); the course asks you to credit sources and make your own figures.

### 3.5 Structure features [Official, help "Using the story editor"]

- The "T" icons set the title, subtitle, kicker, and **two heading levels** (large T for a header, small T for a subheader).
- Start lists with `* ` or `1. `. Numbered lists cannot continue across images or section breaks.
- On the web, select text to see its word count. Use this to size the read time (§3.7).
- References: number them [1], [2] in the text, then list them at the end in the TDS format (§1, point 8).

### 3.6 Draft sharing [Official, help "Sharing drafts and getting feedback", snapshot 2026-05-17]

- **Steps:** open the draft in edit mode, click "⋯" (top right), choose **Share draft link**, and copy the URL.
- **Who can see it:** "Your draft is available to anyone logged in to a Medium account who has the URL; it is not locked or private."
  - Readers can leave private notes on highlighted text. Only the author, or the publication's editors, can edit.
  - A 2023 help page says: "Drafts are private, but any Medium user can read your draft if you share the URL with them."
  - A third-party claim that no account is needed contradicts the 2026 help text. **Assume graders must be logged in.**
- **Never press Publish.** "Posts on Medium cannot be reverted back to draft status" (help, 2023 snapshot), and the handout says "Do NOT publish your blog without our review." An *unlisted* story is still published, so it is not a draft.
- **Feedback:** use draft notes from a friend (TDS point 13).

### 3.7 Reading time

- **[Official, 2026-05 snapshot]:** "Read time is based on the average reading speed of an adult (roughly 265 WPM). We take the total word count of a post and translate it into minutes, with an adjustment made for images."
- **[Official, Medium blog "Read Time and You", 2014]:** "12 seconds for the first image, 11 for the second, and minus an additional second for each subsequent image. Any images after the tenth image are counted at three seconds." The blog said 275 WPM at the time.

```text
T ≈ W / 265 + S / 60
S = Σ_{i=1..n} max(13 − i, 3)   (seconds; S = 75 + 3·(n − 10) for n ≥ 10)
```

Here T is the read time in minutes, W is the word count, and n is the number of images (GIFs count as images). Whether code-block words and embeds count is not documented.

Sizing for a 10-minute read [Estimate]:

| Images n | Image time | Words W for 10 min |
|---|---|---|
| 10 | 1.25 min | ~2,320 |
| 15 | 1.50 min | ~2,250 |
| 20 | 1.75 min | ~2,190 |

**Target about 2,000–2,300 words (code included) and 12–18 visuals.** Then check the number Medium shows on the draft.

### 3.8 Five-minute smoke test before writing [Estimate]

Make a throwaway draft containing:

- one native code block with a long line;
- one ~6 MB GIF;
- one PNG equation and one Unicode equation;
- one gist and one YouTube link;
- one image ≥1192 px set to wide.

Share the draft link and open it on desktop and phone, logged into a *second* Medium account in a private window. Keep only what renders.

## 4. One-page checklist (ordered by impact on the rubric)

Rubric rows: **M** motivation and data/task, **E** model explanation, **R** insights and results, **F** figures, **C** PyG code. Items that serve several rows come first.

1. **(M F R) Open with the payoff.** Put an animated GIF of a real play with forecast vs actual 2-s paths in the first screen. Follow it with 2–3 sentences: domain, gap, promise (TDS: novel idea, why care, how you'll prove it).
2. **(E F C) Explain the model as a ladder.** Go from the simplest version (no other players), to a sparse graph, to a fully connected graph, to attention. Name the failure that motivates each rung. Each rung gets one diagram, at most one equation, and one short PyG snippet (Bloem, Kipf).
3. **(F) Give every figure a full-sentence caption that states the takeaway,** plus "Image by author". Add alt text wherever the caption doesn't describe the image.
4. **(F) Show variety, about one visual per 150–200 words (12–18 total):**
   - the teaser GIF;
   - a task input/output diagram;
   - a graph-construction grid (sparse vs full);
   - a pipeline flowchart with numbered steps cited in the prose (TGN);
   - an attention visual;
   - results plots;
   - a what-if GIF;
   - one code-*output* screenshot.
5. **(C) PyG snippets.**
   - Use native code blocks: ≤15 lines (cap ~25), ≤70 characters per line.
   - Add shape comments, e.g. `# x: [num_players, features]`.
   - Put one sentence before each snippet (what it does) and one after (what it outputs).
   - Map equation terms to code lines (Bloem), and link the Colab for the rest.
6. **(R) Results.**
   - State each finding as a sentence before its plot.
   - Show baselines and the sparse vs full vs attention ablation.
   - End with numbered plain-language takeaways (TGN).
   - Add an honest "what we left out and the limits" note (Kipf's "note on completeness").
7. **(M) Data and task.**
   - Give the dataset source and licence, credited at first mention.
   - Describe the preprocessing and the train/val/test split.
   - State the exact task (2 s in, 2 s out, every player) in one figure plus a short paragraph.
8. **(E) One running example** (a specific play or player) carried through the whole post, the way TGN uses "a person staying off Twitter."
9. **(E) Readers know PyTorch, not graphs.**
   - Describe message passing as "each player updates its state from its neighbours' states."
   - Tie each part to familiar layers (TGN: "analogous to the hidden state of an RNN").
   - Bridge from an everyday analogy first (GRAND).
10. **(E) Equations.**
    - Use at most ~4 display equations, as Unicode or PNG.
    - Define every symbol immediately with a "Where:" list (GRAND).
    - Push derivations into numbered notes.
11. **(format) Header and navigation.**
    - Write a title plus a subtitle that states the thesis.
    - Make the first line "By X, Y as part of the Stanford CS224W course project."
    - Add an outline with a skip-ahead line (Kipf) and visible headings.
12. **(format) Length.** About 2,000–2,300 words including code, plus 12–18 visuals, is about 10 minutes; check the read time Medium shows.
13. **(format) References and tone.**
    - Cite [1], [2] in the text, with a list at the end in TDS format.
    - Credit images and data, and link the Colab.
    - Don't criticize research or organizations.
    - End with a recap, not a pitch.
14. **(mechanics) Draft safety.**
    - Keep GIFs ≤ ~8 MB and figures ≥1,200 px wide.
    - Put nothing essential in embeds (YouTube, gists, embed.fun), because the draft is never published.
    - Run the smoke test (§3.8) and never press Publish.
15. **(quality) Review before submitting.** Get a friend's notes through the draft link, proofread, and read it aloud to check the transitions.

## Sources

- CS224W handout (Google Doc `1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ`), Sections 4.3 and 6: link targets and tips.
- TDS Editors, "Write for Towards Data Science" — <https://towardsdatascience.com/questions-96667b06af5>. Wayback 2023-05-02 (Medium era, "last updated March 2023") and 2026-10-19 (WordPress era).
- P. Bloem, "Transformers from scratch" (2019) — <http://peterbloem.nl/blog/transformers>
- T. Kipf, "Graph Convolutional Networks" (2016) — <https://tkipf.github.io/graph-convolutional-networks/>
- B. Chamberlain, J. Rowbottom, M. Bronstein, "Graph Neural Networks as Neural Diffusion PDEs" (2021):
  - TDS copy (member-only; Wayback 2024-07-18): <https://towardsdatascience.com/graph-neural-networks-as-neural-diffusion-pdes-8571b8c0c774>
  - Twitter Engineering copy (Wayback 2023-12-10): <https://blog.twitter.com/engineering/en_us/topics/insights/2021/graph-neural-networks-as-neural-diffusion-pdes>
- E. Rossi, M. Bronstein, "Deep learning on dynamic graphs" (2021), Twitter Engineering (Wayback 2024-04-16): <https://blog.twitter.com/engineering/en_us/topics/insights/2021/temporal-graph-networks>
- Medium help center, all read via Wayback:
  - "Read time" (2026-05-26): <https://help.medium.com/hc/en-us/articles/214991667-Read-time>
  - "Sharing drafts and getting feedback" (2026-05-17): <https://help.medium.com/hc/en-us/articles/215564177>
  - "Types of stories on Medium" (2023-05-30): <https://help.medium.com/hc/en-us/articles/214874698>
  - "Using images" (2023-12-03, 2026-10-17): <https://help.medium.com/hc/en-us/articles/215679797>
  - "Using embeds" (updated 2026-11-11): <https://help.medium.com/hc/en-us/articles/214981378>
  - "Using code blocks and inline code" (2026-04-24): <https://help.medium.com/hc/en-us/articles/35756844492439>
  - "Using the story editor" (updated 2026-11-11): <https://help.medium.com/hc/en-us/articles/215194537>
- Medium blog, all read via Wayback:
  - "Read Time and You" (2014): <https://medium.com/blog/read-time-and-you-bc2048ab620c>
  - A. Benzer, "Code blocks with syntax highlighting" (2022-11-10): <https://blog.medium.com/code-blocks-with-syntax-highlighting-53343df53c4f>
- P. Shen, "Writing Alt-Text for Your Stories", Creators Hub (2021), via Wayback: <https://medium.com/creators-hub/writing-alt-text-for-your-stories-3a07e5cc46a8>
- M. Jan, "About GIFs on Medium" (2015) [3rd party, historical], via Wayback: <https://medium.com/@retronator/about-the-gifs-on-medium-7b5d3ae7d593>
