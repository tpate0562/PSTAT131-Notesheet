# Slide Set 7 — Unsupervised Learning: K-means Clustering, Hierarchical Clustering, PCA

- **Source:** `source/slides/Slide Set 7 - Unsupervised Learning K-Means Hierarchical Clustering.pdf`
- **What it is:** PSTAT 131/231 lecture slides, Week 10 (post-midterm). Image-only PDF; every slide was rendered
  (`work/render/slides7/p001.png` ... `p070.png`) and looked at. Three sub-decks in one file:
  (1) K-means clustering [S7.1–S7.18], (2) Hierarchical clustering [S7.19–S7.44], (3) PCA [S7.45–S7.70].
  Figures mostly from ISLR Ch. 10/12 (Unsupervised Learning).
- **Slide count:** 70
- **Main topics:**
  - Supervised vs unsupervised learning; clustering vs classification; uses of clustering
  - K-means: partition notation $C_1,\dots,C_K$, within-cluster variation $W(C_k)$, objective, Algorithm 10.1 (Lloyd's algorithm), local optima / multiple random starts
  - Hierarchical clustering: agglomerative (bottom-up) vs divisive (top-down), worked 9-point example and dendrogram, cutting the dendrogram, Algorithm 12.3, linkage (single, complete, average; centroid)
  - Practical issues: standardization, choosing $K$, dissimilarity measure, linkage, where to cut
  - PCA: dimension reduction, first/second PC as normalized linear combinations (loadings, scores), maximizing variance, USArrests biplot, scaling, PVE and cumulative PVE, scree plot/elbow, SVD, eigenfaces

---

# Part 1 — K-means clustering [S7.1–S7.18]

## Introduction: supervised vs unsupervised [S7.1–S7.5]

### [S7.1] Title
- "Unsupervised Learning: K-means clustering", PSTAT 131/231.

### [S7.2] "The (supervised) road so far"
- **Methods** box, split in two:
  - **Non-parametric method** (orange box): **K-NN regression**, **K-NN classifier**, **Decision trees**, **Bagging**,
    **Random Forests**, **Boosting trees**.
  - **Parametric method** (green box): **Linear regression (least-squares)**, **Logistic regression**, **LDA/QDA**;
    **Extensions**: Subset selection, Regularization methods, Generalized additive model.
- **Evaluation** box: Training/test, Bias-variance tradeoff, Cross-validation, Bootstrap.
- Color code: blue = regression methods, red/orange = classification methods, magenta = both (trees/ensembles).
- Everything so far is **supervised** (there is a response $Y$).

### [S7.3] Supervised vs unsupervised — same data, two views
- Left plot "**Supervised (response known)**": scatter of $x_1$ (x-axis, −2.5 to 7.5) vs $x_2$ (y-axis, 0 to 9), points
  colored **red / green / blue** (three classes). The data are written as a label vector (red, green, red, …, blue)
  next to the feature matrix with rows (0.5, 0.5), (2.5, −0.5), (−2.4, −2.2), …, (5.0, 5.7).
- Right plot "**Unsupervised (response not known)**": the **same** points, all black; only the feature matrix
  (0.5, 0.5), (2.5, −0.5), (−2.4, −2.2), …, (5.0, 5.7) is available — no labels.
- Takeaway: in unsupervised learning we only observe the features $X_1,\dots,X_p$; there is no response to predict.
  Visually there appear to be two groups (a lower-left blob and an upper-right blob), even though the true labels had
  three classes (red and green overlap) — clustering finds structure, not necessarily the true classes.

### [S7.4] Supervised vs. Unsupervised Learning (cartoon, Dataiku)
- Left (supervised): two labeled classes (circles and triangles) separated by a curved **decision boundary**.
- Right (unsupervised): unlabeled points (all circles) grouped into **two ellipses (clusters)**.

### [S7.5] Unsupervised learning — the data matrix
- The data are only the $n\times p$ matrix
  $$\begin{pmatrix} x_{11}, x_{12},\dots,x_{1p}\\ x_{21},x_{22},\dots,x_{2p}\\ x_{31},x_{32},\dots,x_{3p}\\ \vdots\\ x_{n1},x_{n2},\dots,x_{np}\end{pmatrix}$$
  with row 3 highlighted: each **row is an observation** ($x_i=(x_{i1},\dots,x_{ip})$), each column a feature.
  $x_{ij}$ = value of feature $j$ for observation $i$. No $y_i$.
- Goal: discover interesting things about the measurements (subgroups among observations or variables; informative
  visualizations). Harder than supervised learning: more subjective, no simple goal like prediction, and **no way to
  check our work** (no response to validate against, e.g. no test error).

## Clustering [S7.6–S7.8]

### [S7.6] Clustering
- "The task of dividing data into different groups (clusters) so that …" (observations within each group are quite
  similar to each other, while observations in different groups are quite different from each other).
- Must define what "similar"/"different" means — often a domain-specific consideration.
- **Main uses include:**
  - **Pre-processing before supervised learning** (e.g. use cluster membership as a feature).
  - **Summarizing** (describe large data by a few groups/prototypes).
  - **Discovery** (find unknown subgroups, e.g. subtypes of cancer from gene expression; market segmentation).

### [S7.7] Clustering ≠ classification
- In **classification**, groups (classes) are **known** (labels observed in the training data).
- In **clustering**, groups (clusters) are **unknown** (no labels; we try to discover them).

### [S7.8] Two famous clustering approaches
- **K-means**: partition the observations into a **pre-specified number of clusters** $K$ (boxed; "Today's focus").
- **Hierarchical clustering**: we **do not know how many clusters we want**; produces a tree-like representation
  (dendrogram) that shows the clusterings for every number of clusters from 1 to $n$ at once.

## K-means: definition and objective [S7.9–S7.12]

### [S7.9] K-means clustering with K = 2, 3, 4 (ISLR Fig. 10.5/12.7)
- Three panels of the same simulated 2-D data set (150 observations), colored by K-means cluster assignment:
  - **K=2**: upper group (blue) and lower group (orange).
  - **K=3**: upper group (green); lower group split into left (blue) and right (orange).
  - **K=4**: upper (blue); lower split into left (green), right (pink), and a few scattered points between/above (orange).
- Note: the colors are **arbitrary labels** — cluster numbering has no meaning (the clusters are unordered). The user
  must choose $K$; K-means will always return exactly $K$ clusters, whether or not that many really exist.

### [S7.10] Notation: clusters as sets of observation indices
- Let $C_1, C_2,\dots,C_K$ denote **observation indices** in each cluster, satisfying two properties:
  1. $C_1\cup C_2\cup\dots\cup C_K=\{1,2,\dots,n\}$ — each observation belongs to **at least one** of the $K$ clusters.
  2. $C_j\cap C_k=\varnothing$ for all $j\ne k$ — the clusters are **non-overlapping**: no observation belongs to more
     than one cluster.
- So $\{C_k\}$ is a **partition** of the observations (hard clustering). If observation $i$ is in cluster $k$, $i\in C_k$.
- Example plot (9 numbered points in 2-D, x from −7 to 2, y from −2 to 5):
  - $C_1=\{1,6,7\}$ (green; lower left: 7 at ≈(−7, 0.2), 6 at ≈(−6.5, 0.6), 1 at ≈(−4.9, 1.5)).
  - $C_2=\{2,3,5,9\}$ (orange; upper right: 2 ≈(−1.2, 3.6), 3 ≈(0.2, 3.8), 5 ≈(0.7, 4.4), 9 ≈(1.3, 3.9)).
  - $C_3=\{4,8\}$ (pink; lower right: 8 ≈(−1.4, −0.6), 4 ≈(−0.4, −0.6)).
  - $|C_1|=3$, $|C_2|=4$, $|C_3|=2$; total $n=9$.

### [S7.11] K-means objective: minimize total within-cluster variation
- "**A clustering is good if the within-cluster variation is as small as possible.**"
  $$\min_{C_1,C_2,\dots,C_K}\left\{\sum_{k=1}^{K}W(C_k)\right\}$$
  - $W(C_k)$ (blue box) = **within-cluster variation** of cluster $C_k$: "**the amount by which the observations within
    $C_k$ differ from each other**".
- Definition using squared Euclidean distance:
  $$W(C_k)=\frac{1}{|C_k|}\sum_{i,i'\in C_k}\ \sum_{j=1}^{p}(x_{ij}-x_{i'j})^2$$
  - $|C_k|$ = number of observations in cluster $k$.
  - $\sum_{i,i'\in C_k}$ (orange box) = "**sum over all pairs**" of observations in cluster $k$.
  - $\sum_{j=1}^p(x_{ij}-x_{i'j})^2$ (red box) = "**the squared Euclidean distance between $i$-th observation and
    $i'$-th observation**".
  - So $W(C_k)$ = sum of all pairwise squared Euclidean distances in cluster $k$, divided by the cluster size.
- Plot: same 9-point example; arrows among points 1, 6, 7 in $C_1$ illustrate pairwise distances being summed.
- This is a very hard problem: there are almost $K^n$ ways to partition $n$ observations into $K$ clusters, so we can't
  search them all → need an algorithm that finds a local optimum.

### [S7.12] Equivalent form using cluster means (centroids)
$$\min_{C_1,\dots,C_K}\left\{\sum_{k=1}^{K}\frac{1}{|C_k|}\sum_{i,i'\in C_k}\sum_{j=1}^{p}(x_{ij}-x_{i'j})^2\right\}
=\min_{C_1,\dots,C_K}\left\{\sum_{k=1}^{K}2\sum_{i\in C_k}\sum_{j=1}^{p}(x_{ij}-\bar x_{kj})^2\right\}$$
- $\bar x_{kj}=\frac{1}{|C_k|}\sum_{i\in C_k}x_{ij}$ (blue box) = "**the mean for feature $j$ in cluster $C_k$**"; the
  vector $(\bar x_{k1},\dots,\bar x_{kp})$ is the **centroid** of cluster $k$.
- The red-boxed term $2\sum_{i\in C_k}\sum_j(x_{ij}-\bar x_{kj})^2$ = "**within cluster variation**": (twice) the sum of
  squared Euclidean distances from each observation to its cluster centroid.
- Identity (ISLR eq. 10.12/12.18): $\frac{1}{|C_k|}\sum_{i,i'\in C_k}\sum_j(x_{ij}-x_{i'j})^2=2\sum_{i\in C_k}\sum_j(x_{ij}-\bar x_{kj})^2$.
  (Here $\sum_{i,i'}$ runs over ordered pairs.)
- Plot: the 4 orange points of $C_2$ with a red centroid dot in their middle and arrows from each point to the centroid.
- Takeaway: minimizing total within-cluster variation = minimizing the total squared distance of points to their own
  cluster's centroid (= the within-cluster sum of squares, `tot.withinss` in R's `kmeans()`).

## The K-means algorithm [S7.13–S7.18]

### [S7.13] Algorithm 10.1 — K-Means Clustering (verbatim, with slide annotations)
1. Randomly assign a number, from 1 to $K$, to each of the observations. These serve as initial cluster assignments
   for the observations.
2. Iterate until **the cluster assignments stop changing** (red box):
   - (a) For each of the $K$ clusters, compute the cluster *centroid*. The $k$th cluster centroid is the vector of the
     $p$ feature means for the observations in the $k$th cluster. — annotation: "**minimize over cluster centers**"
     (for fixed assignments, the mean is the point minimizing the sum of squared deviations).
   - (b) Assign each observation to the cluster whose centroid is closest (where *closest* is defined using Euclidean
     distance). — annotation: "**minimize over current $C_1, C_2,\dots,C_K$**" (for fixed centroids, assigning each point
     to its nearest centroid minimizes the objective).
- Why it works: by the identity in [S7.12], each of steps 2(a) and 2(b) can only **decrease (never increase)** the
  objective $\sum_k W(C_k)$. So the algorithm keeps improving until the result no longer changes → it reaches a
  **local optimum** (not necessarily the global optimum).
- Centroid formula: $\bar x_k=(\bar x_{k1},\dots,\bar x_{kp})$, $\bar x_{kj}=\frac{1}{|C_k|}\sum_{i\in C_k}x_{ij}$.
- Assignment rule: $i\to\arg\min_k\ \|x_i-\bar x_k\|^2=\arg\min_k\sum_{j=1}^p(x_{ij}-\bar x_{kj})^2$.

### [S7.14] K-means in action, K = 3 (ISLR Fig. 10.6/12.8)
- Six panels on the same 2-D data (≈150 points):
  - **Data**: raw (black) points — an upper cluster and a larger lower cloud.
  - **Step 1**: each observation randomly assigned to one of 3 clusters (orange, green, pink) — colors are thoroughly
    mixed.
  - **Iteration 1, Step 2a**: centroids computed (large circles); because assignments were random, the three centroids
    are almost on top of each other near the center of the data.
  - **Iteration 1, Step 2b**: each point reassigned to the nearest centroid → points are now colored by region (upper =
    orange, lower-left = pink, lower-right = green), though centroids are still clustered in the middle.
  - **Iteration 2, Step 2a**: new centroids computed — they move apart into the three groups (orange top, pink lower-left,
    green lower-right).
  - **Final Results**: after iterating until no change (10 iterations in ISLR), the three clusters are well separated
    with centroids at their centers.

### [S7.15] Properties of k-means clustering
- Same six-panel figure as [S7.14] under the title "Properties of $k$-means clustering". Properties (ISLR):
  - The algorithm is guaranteed to decrease the objective at each step → converges, but only to a **local** optimum.
  - Results **depend on the initial (random) cluster assignment** in Step 1 → run the algorithm **multiple times from
    different random initial configurations** and pick the solution with the smallest objective.
  - Must pre-specify $K$; uses Euclidean distance and means (sensitive to scaling of features and to outliers);
    produces a hard, non-nested partition (every point in exactly one cluster).

### [S7.16] Initial cluster assignment (ISLR Fig. 10.7/12.9)
- K-means with $K=3$ run **six times** on the same data, each with a different random Step-1 assignment. Above each panel
  is the value of the objective $\sum_k W(C_k)$ at convergence:
  - Top row: **320.9** (grey), **235.8** (red), **235.8** (red).
  - Bottom row: **235.8** (red), **235.8** (red), **310.9** (grey).
- Three different local optima were found; four runs reached the best value **235.8** (the same clustering, but with
  different color labels — labels are arbitrary). The 320.9 run splits the upper group into orange/green and leaves the
  whole lower cloud pink; the 310.9 run is also poor.
- Takeaway: **run K-means several times with different random starts and keep the run with the lowest objective**
  (R: `kmeans(x, centers = K, nstart = 20)`; `set.seed()` for reproducibility). The best value is highlighted in red.

### [S7.17] One use case: Lloyd's algorithm (vector quantization / image compression)
- K-means is also called **Lloyd's algorithm** (from signal processing). Three versions of a grayscale portrait
  (the ESL Fig. 14.9 vector-quantization example):
  - **Original** image.
  - **K = 200**: pixel blocks replaced by the nearest of 200 cluster centroids ("code vectors") — looks almost identical
    to the original but needs far less storage.
  - **K = 4**: only 4 centroids → strong posterization (essentially black/white/two greys), but still recognizable.
- Takeaway: replacing each data point by its cluster centroid is a form of **compression/summarization**; larger $K$ →
  more faithful but less compression.

### [S7.18] Recap
- Repeat of the K=2, K=3, K=4 panels from [S7.9]: K-means partitions observations into exactly $K$ (user-chosen)
  clusters; different $K$ give different partitions, and there is no built-in way to know the "right" $K$.

---

# Part 2 — Hierarchical clustering [S7.19–S7.44]

### [S7.19] Title
- "Unsupervised Learning: Hierarchical clustering", PSTAT 131/231.

### [S7.20] What a dendrogram is
- Left: a large **dendrogram** (ISLR-style, y-axis = height 0 to ~10.5) built from ~45 observations; leaves (green) at
  the bottom; the tree has two main branches fusing at height ≈10.5; lower fusions at ≈7 (right half), ≈4, ≈3, ≈2, etc.
- Middle (blue box): six points in a plane labeled **A, B** (upper left, close together), **C** (middle), **D** (upper
  right), **E, F** (lower right, close together).
- Right: the corresponding **Dendrogram**: leaves A B C D E F; first E–F fuse (lowest), A–B fuse; then D joins {E,F};
  then C joins {D,E,F}; finally {A,B} joins {C,D,E,F} at the top.
- How to read a dendrogram:
  - Each **leaf** = one observation. Moving up, leaves fuse into **branches**; branches fuse with leaves or other branches.
  - The **height of a fusion** (vertical axis) indicates **how different** the two groups being fused are:
    observations that fuse near the bottom are similar; those that fuse near the top are quite different.
  - Similarity of two observations is judged by the height at which their branches **first fuse**, **not** by their
    horizontal proximity along the x-axis (the left-right order of leaves is arbitrary — branches can be swiveled).
  - Advantage over K-means: no need to pre-specify the number of clusters; one dendrogram gives clusterings for every
    number of clusters (obtained by **cutting** at different heights).

### [S7.21] Two types of hierarchical clustering
- **Agglomerative** (bold on slide — the one covered and most common):
  - **Bottom-up**: start with each observation as its own cluster (leaves).
  - **Merge smallest dissimilarity**: at each step fuse the two clusters that are least dissimilar (most similar).
  - **End with one group** (the trunk / root containing all $n$ observations).
- **Divisive**:
  - **Top-down**: start with all observations in one cluster.
  - **Split largest dissimilarity**: at each step split a cluster where dissimilarity is largest.
  - **End when one group per data point**.
- The dendrogram is built from the leaves up in agglomerative clustering (hence bottom-up).

## Worked agglomerative example with 9 observations [S7.22–S7.36]

### [S7.22] An example — the data
- Data: $n=9$ observations, $p=2$ features: matrix $\begin{pmatrix}x_{11},x_{12}\\ x_{21},x_{22}\\ \vdots\\ x_{91},x_{92}\end{pmatrix}$.
- Scatterplot ($X_1$ horizontal −1.5 to 1.3, $X_2$ vertical −1.6 to 0.9), approximate positions:
  1 ≈ (−0.6, −1.0); 2 ≈ (0.0, −0.83); 3 ≈ (−1.5, −0.35); 4 ≈ (−1.35, −1.55); 5 ≈ (1.18, −0.27);
  6 ≈ (−0.93, −1.15); 7 ≈ (1.32, 0.0); 8 ≈ (0.62, −0.23); 9 ≈ (−0.05, 0.88).
- Start: every observation is its own cluster: $\{1\},\{2\},\{3\},\{4\},\{5\},\{6\},\{7\},\{8\},\{9\}$ (9 clusters).
- (ISLR Fig. 10.10/12.12 example; uses Euclidean distance and **complete linkage**.)

### [S7.23]–[S7.30] Step-by-step fusions (each slide highlights the newly fused cluster in red on the scatterplot)
| Slide | Clusters after the step | # clusters | What fused |
|---|---|---|---|
| [S7.22] | {1},{2},{3},{4},{5},{6},{7},{8},{9} | 9 | start |
| [S7.23] | {1},{2},{3},{4},**{5,7}**,{6},{8},{9} | 8 | 5 and 7 (closest pair) |
| [S7.24] | **{1,6}**,{2},{3},{4},{5,7},{8},{9} | 7 | 1 and 6 |
| [S7.25] | {1,6},{2},{3},{4},**{5,7,8}**,{9} | 6 | 8 joins {5,7} |
| [S7.26] | **{1,4,6}**,{2},{3},{5,7,8},{9} | 5 | 4 joins {1,6} |
| [S7.27] | **{1,3,4,6}**,{2},{5,7,8},{9} | 4 | 3 joins {1,4,6} |
| [S7.28] | {1,3,4,6},**{2,5,7,8}**,{9} | 3 | 2 joins {5,7,8} |
| [S7.29] | {1,3,4,6},**{2,5,7,8,9}** | 2 | 9 joins {2,5,7,8} |
| [S7.30] | **{1,2,3,4,5,6,7,8,9}** | 1 | the two remaining clusters fuse |
- Each step fuses exactly two clusters, so there are $n-1=8$ fusions; the number of clusters goes $9\to8\to\dots\to1$.
- On the plots the fused groups are drawn as shaded rectangles (blue = earlier clusters, red = the cluster formed at
  this step). E.g. [S7.29]: blue box {1,3,4,6} lower left, red box {2,5,7,8,9} on the right; [S7.30]: everything red.

### [S7.31]–[S7.36] Building the dendrogram alongside the fusion sequence
- Each of these slides shows (left) the full fusion sequence list, (middle) the **dendrogram**, (right) the scatterplot,
  with an orange box highlighting the current step in both the list and the dendrogram:
  - [S7.31]: {5,7} highlighted — the lowest fusion in the dendrogram is 5–7.
  - [S7.32]: {1,6} highlighted — leaves 1 and 6 fuse (almost as low as 5–7).
  - [S7.33]: {5,7,8} highlighted — 8 joins 5–7.
  - [S7.34]: {1,4,6} highlighted — 4 joins 1–6.
  - [S7.35]: {1,3,4,6} highlighted — 3 joins {1,4,6} (left main branch complete).
  - [S7.36]: {1,2,3,4,5,6,7,8,9} highlighted — the whole dendrogram (orange box around it).
- Dendrogram structure (leaf order left→right: 3, 4, 1, 6, 9, 2, 8, 5, 7):
  - Left branch: 3 | (4 | (1, 6)). Right branch: 9 | (2 | (8 | (5, 7))). Top fusion joins the two branches.
  - Fusion heights increase as you go up: (5,7) and (1,6) lowest; then 8 to (5,7); 4 to (1,6); 3; 2; 9; then the root.
- Interpretation trap (ISLR): 9 and 2 are adjacent horizontally in the dendrogram, but 9 is **no more similar to 2 than
  to 8, 5, 7** — 9 fuses with the whole group {2,5,7,8} at a single height. Similarity is read from the **height of the
  first fusion**, not the horizontal position.

## Choosing the number of clusters: cutting the dendrogram [S7.37–S7.38]

### [S7.37] Number of clusters
- The 9-point dendrogram with a **horizontal green line** (a cut) drawn just below the fusion of 2 with {5,7,8}. The cut
  crosses 4 vertical branches → **4 clusters**: $\{1,3,4,6\}$ (blue box), $\{2\}$ (orange), $\{5,7,8\}$ (pink box),
  $\{9\}$ (dark red). The scatterplot colors the same four groups (blue rectangle lower left with 3, 4, 6, 1; 2 alone;
  pink rectangle with 8, 5, 7; 9 alone at top).
- Rule: **cutting the dendrogram horizontally at a given height**; the distinct sets of observations beneath the cut are
  the clusters. The number of vertical lines the cut intersects = number of clusters. Height of the cut plays the role of
  $K$ in K-means: lower cut → more clusters; higher cut → fewer clusters. Cut at the very top → 1 cluster; at the bottom
  (height 0) → $n$ clusters.
- One dendrogram can give **any number of clusters** from 1 to $n$. Often the number of clusters is chosen by eye from
  the dendrogram (e.g. look for a big jump in fusion heights).
- R: `cutree(hc, k = 4)` (cut to get k clusters) or `cutree(hc, h = height)`.

### [S7.38] Cutting the 45-observation dendrogram (ISLR Fig. 10.9/12.11)
- Three copies of the dendrogram from [S7.20] (y-axis height 0–10.5; complete linkage, Euclidean distance):
  - **Left**: the full dendrogram, all leaves green (no cut).
  - **Center**: dashed cut at height **9** → crosses 2 branches → **2 clusters** (leaves colored pink on the left branch,
    green on the right).
  - **Right**: dashed cut at height **5** → crosses 3 branches → **3 clusters** (pink, yellow, green).
- Takeaway: one dendrogram yields different numbers of clusters depending on the cut height; the clusterings are
  **nested** (the 3-cluster solution is obtained by splitting one of the 2 clusters).
- Caveat (ISLR): "hierarchical" assumes nested structure, which may be unrealistic (e.g. best 2 groups split by gender,
  best 3 groups by nationality — not nested); then hierarchical clustering can give worse results than K-means for a given
  number of clusters.

## Algorithm and linkage [S7.39–S7.43]

### [S7.39] Algorithm 12.3 — Hierarchical Clustering (verbatim, ISLR 2nd ed.)
1. Begin with $n$ observations and a measure (such as Euclidean distance) of all the $\binom{n}{2}=n(n-1)/2$ pairwise
   dissimilarities. Treat each observation as its own cluster.
2. For $i=n, n-1,\dots,2$:
   - (a) Examine all pairwise inter-cluster dissimilarities among the $i$ clusters and identify the pair of clusters that
     are least dissimilar (that is, most similar). Fuse these two clusters. The dissimilarity between these two clusters
     indicates the height in the dendrogram at which the fusion should be placed.
   - (b) Compute the new pairwise inter-cluster dissimilarities among the $i-1$ remaining clusters.
- E.g. $n=9$: $\binom92=36$ pairwise dissimilarities initially; 8 fusions.

### [S7.40] Linkage
- **Pairwise dissimilarity** between two observations (Euclidean distance):
  $$d_{ij}=\|X_i-X_j\|_2=\sqrt{\sum_{k=1}^{p}(x_{ik}-x_{jk})^2}$$
- **Linkage — cluster dissimilarity** $d(G,H)$: how to define the dissimilarity between two **groups** of observations
  $G$ and $H$ (needed once clusters contain more than one point, e.g. after {5,7} is formed, how far is {5,7} from 8?).
- Plot: the 9 points with {5,7,8} shaded red, {1,6} shaded blue, others blue singletons — e.g. what is
  $d(\{5,7,8\},\{2\})$? Different linkages give different answers (and possibly different dendrograms).

### [S7.41] Single linkage
- Table text (ISLR Table 12.3): "**Single** — Minimal intercluster dissimilarity. Compute all pairwise dissimilarities
  between the observations in cluster A and the observations in cluster B, and record the *smallest* of these
  dissimilarities. Single linkage can result in extended, trailing clusters in which single observations are fused
  one-at-a-time."
  $$d_{\text{single}}(G,H)=\min_{i\in G,\,j\in H} d_{ij}$$
- Right plot: two groups (blue lower-left, red upper-right) with a single line segment joining the **closest blue–red
  pair** (the nearest neighbors across the groups).
- Left: "Single Linkage" dendrogram (green) — **unbalanced, trailing**: long chain of observations joining one at a time
  ("chaining").

### [S7.42] Complete linkage
- Table text: "**Complete** — Maximal intercluster dissimilarity. Compute all pairwise dissimilarities between the
  observations in cluster A and the observations in cluster B, and record the *largest* of these dissimilarities."
  $$d_{\text{complete}}(G,H)=\max_{i\in G,\,j\in H} d_{ij}$$
- Right plot: a single long line joining the **farthest blue–red pair** (lower-left blue point to upper-right red point).
- Left: "Complete Linkage" dendrogram (blue) — **balanced**, compact clusters.

### [S7.43] Average linkage
- Table text: "**Average** — Mean intercluster dissimilarity. Compute all pairwise dissimilarities between the
  observations in cluster A and the observations in cluster B, and record the *average* of these dissimilarities."
  $$d_{\text{average}}(G,H)=\frac{1}{|G|\cdot|H|}\sum_{i\in G,\,j\in H} d_{ij}$$
  ($|G|,|H|$ = number of observations in each group; the sum runs over all $|G||H|$ cross pairs.)
- Right plot: lines from one red point to **every** blue point (illustrating that all cross-pair distances are averaged).
- Left: "Average Linkage" dendrogram (orange) — fairly balanced (between single and complete).
- Additional linkage (ISLR Table 12.3, not on these slides): **Centroid** — dissimilarity between the centroid (mean
  vector) of cluster A and the centroid of cluster B; can produce undesirable **inversions** (two clusters fuse at a height
  *below* either individual cluster in the dendrogram).
- ISLR guidance: **average and complete linkage are generally preferred over single linkage** because they tend to yield
  more balanced dendrograms; centroid linkage is used in genomics but suffers from inversions.
- R: `hclust(dist(x), method = "complete" | "average" | "single" | "centroid")`.

## Practical considerations [S7.44]

### [S7.44] Practical considerations in clustering
- **Should data be standardized?** (e.g. scale each variable to standard deviation one). Variables measured on different
  scales / with very different variances dominate Euclidean distances; scaling gives each variable equal importance.
  Whether to scale depends on the application. (ISLR online-shopping example: items bought frequently (socks) vs rarely
  (computers); scaling changes which items drive the clustering.)
- **In $k$-means, what value of $k$?** — must be chosen (no objective rule; e.g. elbow in within-cluster SS, domain
  knowledge). Note: within-cluster variation always decreases as $K$ increases, so it cannot be minimized over $K$ directly.
- **In hierarchical:**
  - **What dissimilarity measure?** (Euclidean vs e.g. correlation-based distance — two observations are similar if their
    features are highly correlated, even if far apart in Euclidean distance; focuses on shapes of profiles rather than
    magnitudes.)
  - **What linkage?** (single, complete, average, centroid).
  - **Where to cut?** (the dendrogram height → number of clusters).
- Each choice can strongly affect results; in practice try several choices and look for patterns that consistently
  emerge. Clustering is not robust to perturbations of the data (clustering subsets may give very different results) and
  forces every observation into a cluster (outliers can distort clusters). Report results as a starting point for
  hypotheses, not absolute truth.

---

# Part 3 — PCA: Principal Components Analysis [S7.45–S7.70]

### [S7.45] Title
- "PCA: Principal Components Analysis", PSTAT 131/231. (Another unsupervised method: no response; used for
  visualization, data exploration, and as pre-processing — e.g. principal components regression.)

## Dimension reduction and the idea of PCA [S7.46–S7.47]

### [S7.46] Dimension reduction
- Map the $n\times p$ data matrix $\mathbf X$ (entries $x_{ij}$; "**$p$ features in $\mathbf X$**", last column boxed)
  to an $n\times d$ matrix $\mathbf Z$ (entries $z_{ij}$; "**$d$ features in $\mathbf Z$**"), with **$p \gg d$** (orange box)
  — "**dimension reduction**" (arrow).
- Each observation keeps a row ($n$ unchanged); the number of columns (features) drops from $p$ to $d$.

### [S7.47] PCA: find a low-dimensional representation of the dataset
- Left: $\mathbf X$ with row 2 boxed (one observation $x_{21},\dots,x_{2p}$); its columns are the **original features
  $X_1, X_2,\dots,X_p$** (pink box).
- Right: $\mathbf Z$; its columns are the **principal components $Z_1, Z_2,\dots,Z_d$** (green box) (slide spells it
  "principle").
- "**PCA finds a small number of dimensions that are as interesting as possible**" (orange box), where "interesting"
  (blue box) = "**The amount that the observations vary along each dimension**" (i.e. variance).
- "**Each of the principal components is a linear combination of the original features**" (blue box) →
  "**linear dimension reduction**".
- ISLR framing: each of the $n$ observations lives in $p$-dimensional space, but not all dimensions are equally
  interesting; PCA seeks dimensions along which the observations vary the most.

## The first principal component [S7.48–S7.53]

### [S7.48] First PC — notation (the second subscript is the PC index)
$$z_{i1}=\phi_{11}x_{i1}+\phi_{21}x_{i2}+\dots+\phi_{p1}x_{ip}$$
- The boxed "1" in $z_{i1}$ and in each $\phi_{j1}$: "**1 indicates the first PC**".
- $z_{i1}$ = value (score) of the first PC for observation $i$; $x_{ij}$ = feature $j$ of observation $i$.

### [S7.49] First PC — the first subscript of $\phi$ is the feature index
- Same formula; the boxed first subscripts of $\phi_{11},\phi_{21},\dots,\phi_{p1}$ and the second subscripts of
  $x_{i1},x_{i2},\dots,x_{ip}$: "**indices of the original features**".
- So $\phi_{j1}$ = weight on feature $j$ in PC 1. General: $\phi_{jm}$ = loading of feature $j$ on PC $m$.

### [S7.50] First PC — scores and loadings
- The first column of $\mathbf Z$, $(z_{11},z_{21},\dots,z_{n1})^T$ (green box) = "**scores of the first PC**".
- The coefficients $\phi_{11},\phi_{21},\dots,\phi_{p1}$ (blue boxes) = "**Loadings of the first PC**" (orange box).
  "**Computing the first PC is equivalent to finding $\phi_{11},\phi_{21},\dots,\phi_{p1}$**".
- Loading vector $\phi_1=(\phi_{11},\phi_{21},\dots,\phi_{p1})^T$ defines a **direction** in feature space along which
  the data vary the most; the scores are the projections of the $n$ data points onto this direction.

### [S7.51] First PC — the optimization problem
$$\max_{\phi_{11},\dots,\phi_{p1}}\left\{\frac{1}{n}\sum_{i=1}^{n}\Big(\underbrace{\sum_{j=1}^{p}\phi_{j1}x_{ij}}_{z_{i1}}\Big)^2\right\}\quad\text{s.t.}\quad\sum_{j=1}^{p}\phi_{j1}^2=1$$
- The inner sum (blue box) is $z_{i1}$, the score of observation $i$.
- Assumes each column of $\mathbf X$ has been **centered to have mean zero** (then $\frac1n\sum_i z_{i1}=0$ too).

### [S7.52] First PC — what is being maximized
- The blue-boxed objective $\frac1n\sum_{i=1}^n\big(\sum_j\phi_{j1}x_{ij}\big)^2=\frac1n\sum_i z_{i1}^2$ =
  "**sample variance: the amount that the observations vary along the first PC**" (since the $z_{i1}$ have mean 0).
- So PC1 = the normalized linear combination of the features with the **largest sample variance**.

### [S7.53] First PC — the constraint
- $\sum_{j=1}^{p}\phi_{j1}^2=1$ (orange box) = "**constraint on the loadings**" (the loading vector has unit length,
  $\|\phi_1\|_2=1$ — "normalized").
- Why needed: without it, making the loadings arbitrarily large in absolute value would make the variance arbitrarily
  large.
- Solved via an eigen-decomposition / singular value decomposition (SVD) of $\mathbf X$ (see [S7.65]). The loading
  vector is unique **up to a sign flip** (flipping all signs gives the same direction).

## The second principal component [S7.54]

### [S7.54] The second PC
$$z_{i2}=\phi_{12}x_{i1}+\phi_{22}x_{i2}+\dots+\phi_{p2}x_{ip}$$
- The second column of $\mathbf Z$, $(z_{12},\dots,z_{n2})^T$ (green box) = "**scores of the second PC**".
- $\phi_{12},\phi_{22},\dots,\phi_{p2}$ (blue boxes) = "**Loadings of the second PC**"; "**Computing the second PC is
  equivalent to finding $\phi_{12},\phi_{22},\dots,\phi_{p2}$**".
- Definition (ISLR): PC2 is the linear combination of $X_1,\dots,X_p$ that has **maximal variance out of all linear
  combinations that are uncorrelated with $Z_1$**. Constraining $Z_2$ to be uncorrelated with $Z_1$ is equivalent to
  constraining the direction $\phi_2$ to be **orthogonal (perpendicular) to $\phi_1$**; also $\sum_j\phi_{j2}^2=1$.
- In general: the $m$-th PC has max variance subject to unit length and orthogonality to all previous PCs. There are at
  most $\min(n-1,p)$ distinct PCs.

## Visualizing PCs [S7.55–S7.56]

### [S7.55] Visualizing PCs (projection picture)
- Left: scatter of a 2-D centered data set (blue points, both axes −3 to 3) with strong positive correlation.
- Right: the same points with a **candidate direction** (black horizontal line through the origin, black circle at the
  mean/origin), each blue point connected by a **red line segment** to its **projection** (red point) on the line; short
  **magenta segments** at the corners mark the diagonal direction (≈45°) along which the data are most spread — the first
  PC direction. (Frame from a rotating-line animation.)
- Takeaway: the PC1 direction is the line that **maximizes the variance of the projected points** — equivalently the line
  that **minimizes the sum of squared perpendicular distances** from the points to the line (the line "closest" to the
  data). A horizontal line (as shown) gives a smaller spread of projections than the diagonal.

### [S7.56] Visualizing PCs (rotation to the PC coordinates)
- Left: scatter of $X_1$ vs $X_2$ (both −5 to 5), strongly positively correlated cloud. Two **red perpendicular lines**
  through the origin: one along the long axis of the cloud (slope ≈ +0.75, PC1 direction) and one perpendicular (PC2).
- Right: the same data plotted in PC coordinates, $Z_1$ (x-axis, −5 to 5) vs $Z_2$ (y-axis, −5 to 5): the cloud is now
  **horizontal**: wide spread along $Z_1$ (≈ −5 to 5), small spread along $Z_2$ (≈ −1.5 to 1.5), and **no correlation**
  between $Z_1$ and $Z_2$.
- Takeaway: PCA is a **rotation** of the coordinate axes so the first axis captures the most variance and the axes are
  uncorrelated; dropping $Z_2$ loses little information here.

## Understanding PCs: USArrests [S7.57–S7.59]

### [S7.57] USArrests correlation plot
- Data: **USArrests** (built into R): for each of the 50 US states, arrests per 100,000 residents for **Murder**,
  **Assault**, **Rape**, plus **UrbanPop** (percent of the population living in urban areas). $n=50$, $p=4$.
- Correlation-matrix plot (`corrplot`-style circles; color bar −1 (red) to 1 (dark blue); circle size/color = correlation):
  - Murder–Assault: strong positive (≈ 0.8); Assault–Rape ≈ 0.67; Murder–Rape ≈ 0.56 (medium-strong positive).
  - UrbanPop–Rape ≈ 0.41 (moderate); UrbanPop–Assault ≈ 0.26 (weak); UrbanPop–Murder ≈ 0.07 (almost zero, tiny circle).
  - No negative correlations.
- Takeaway: the three crime variables are highly correlated with each other and only weakly with UrbanPop → expect one
  PC for overall crime and another dominated by UrbanPop.

### [S7.58] USArrests data, loadings and biplot (ISLR Fig. 10.1/12.1, Table 10.1/12.1)
- First rows printed by `> USArrests`:

  | State | Murder | Assault | UrbanPop | Rape |
  |---|---|---|---|---|
  | Alabama | 13.2 | 236 | 58 | 21.2 |
  | Alaska | 10.0 | 263 | 48 | 44.5 |
  | Arizona | 8.1 | 294 | 80 | 31.0 |
  | Arkansas | 8.8 | 190 | 50 | 19.5 |
  | California | 9.0 | 276 | 91 | 40.6 |
  | Colorado | 7.9 | 204 | 78 | 38.7 |
  | Connecticut | 3.3 | 110 | 77 | 11.1 |
  | Delaware | 5.9 | 238 | 72 | 15.8 |

- **Principal component loading vectors** (data scaled to unit SD):

  | | PC1 | PC2 |
  |---|---|---|
  | Murder | 0.5358995 | −0.4181809 |
  | Assault | 0.5831836 | −0.1879856 |
  | UrbanPop | 0.2781909 | 0.8728062 |
  | Rape | 0.5434321 | 0.1673186 |

  - Check the constraint: $0.536^2+0.583^2+0.278^2+0.543^2\approx 0.287+0.340+0.077+0.295=1$.
  - **PC1** puts approximately equal weight on Murder, Assault, Rape (≈0.54–0.58) and much less on UrbanPop (0.28) →
    PC1 ≈ **overall rate of serious crime**.
  - **PC2** puts most of its weight on UrbanPop (0.87) and much less on the other three → PC2 ≈ **level of urbanization**.
  - The crime variables are located close to each other (correlated); UrbanPop is far from them (less correlated).
- **Biplot** (right): x-axis First Principal Component (scores, −3 to 3; bottom axis), y-axis Second Principal Component
  (scores, −3 to 3; left axis); top and right axes (−0.5 to 0.5) are the scale for the **loading vectors** (orange arrows).
  - Blue state names = **scores** of each state on PC1 and PC2.
  - Orange arrows = **loading vectors**: Rape arrow ≈ (0.54, 0.17), Assault ≈ (0.58, −0.19), Murder ≈ (0.54, −0.42) all
    point right (along PC1); UrbanPop ≈ (0.28, 0.87) points mostly up (along PC2).
  - Reading states: large positive PC1 score (right) = high crime rates, e.g. **California, Nevada, Florida**; negative
    PC1 (left) = low crime, e.g. **North Dakota, Vermont, West Virginia, Maine, New Hampshire**. Large PC2 (top) = highly
    urbanized, e.g. **California, Hawaii, Rhode Island, Massachusetts, New Jersey**; low PC2 (bottom) = less urban, e.g.
    **Mississippi, North Carolina, South Carolina**. States near zero on both, e.g. **Indiana, Virginia**, have roughly
    average crime and urbanization. Southern states (Georgia, Alabama, Louisiana, Tennessee) are in the lower right: high
    crime (especially murder), lower urbanization.
- A **biplot** displays both the PC scores (observations) and the PC loadings (variables) in one plot.

### [S7.59] Feature pre-processing — scaled vs unscaled PCA (ISLR Fig. 10.3/12.4)
- Two biplots of USArrests:
  - **Scaled** (left; each variable standardized to SD 1): same as [S7.58] — Murder, Assault, Rape load on PC1; UrbanPop
    on PC2; scores range ≈ −3 to 3.
  - **Unscaled** (right; raw variables): scores range ≈ −130 to 170 on PC1; the **Assault** arrow lies almost exactly along
    PC1 with loading ≈ 1, **UrbanPop** dominates PC2 (≈ vertical arrow), Murder and Rape arrows are tiny.
- Why: in raw units the variables have very different variances (Murder, Rape, Assault, UrbanPop variances ≈ 18.97,
  87.73, 6945.16, 209.5 in ISLR) — Assault (measured in larger numbers: arrests per 100,000, values in the hundreds) has by
  far the largest variance, so the first PC (maximizing variance) is essentially Assault. The result depends on arbitrary
  units (e.g. changing Murder to per-100 would change PCA).
- Rule: **variables should typically be scaled to have standard deviation one** before PCA, especially when measured in
  different units; if all variables are in the same units, one might not scale. **Centering (mean zero) is always
  required.** R: `prcomp(USArrests, scale = TRUE)`; tidymodels recipe: `step_normalize()` then `step_pca()`.

## Proportion of variance explained [S7.60–S7.64]

### [S7.60] Proportion of variance explained (PVE)
- **The total variance in the data** (assuming centered variables):
  $$\sum_{j=1}^{p}\operatorname{Var}(X_j)=\sum_{j=1}^{p}\frac{1}{n}\sum_{i=1}^{n}x_{ij}^2$$
- **The variance in the data explained by the $m$-th PC**:
  $$\frac{1}{n}\sum_{i=1}^{n}z_{im}^2=\frac1n\sum_{i=1}^n\Big(\sum_{j=1}^p\phi_{jm}x_{ij}\Big)^2$$
- **PVE of the $m$-th PC**:
  $$\text{PVE}_m=\frac{\frac{1}{n}\sum_{i=1}^{n}z_{im}^2}{\sum_{j=1}^{p}\frac{1}{n}\sum_{i=1}^{n}x_{ij}^2}$$
  - A positive quantity; PVEs of all $M=\min(n-1,p)$ PCs **sum to 1** (total variance is preserved by the rotation).
  - If variables are scaled, the total variance $=p$ (each variable has variance 1), so $\text{PVE}_m=\text{Var}(Z_m)/p$.

### [S7.61] PVE and cumulative PVE plots (USArrests, ISLR Fig. 10.4/12.3)
- **Left — scree plot**: Prop. Variance Explained (y, 0–1) vs Principal Component (x, 1–4):
  PC1 ≈ **0.62**, PC2 ≈ **0.247**, PC3 ≈ **0.089**, PC4 ≈ **0.043** (decreasing).
- **Right — cumulative PVE**: ≈ 0.62, **0.87**, **0.96**, **1.00**.
- Formulas: $\text{PVE}_m$ as above and the **cumulative PVE** of the first $k$ PCs
  $$\text{cPVE}_k=\sum_{m=1}^{k}\text{PVE}_m .$$
- Interpretation (ISLR): PC1 explains 62.0% of the variance, PC2 24.7%; together the first two explain almost 87% of the
  variance → the biplot in [S7.58] is a pretty accurate 2-D summary. PC3 and PC4 explain only 8.9% and 4.3%.

### [S7.62] Why it's called a scree plot
- Left: dictionary definition of **scree** — "a mass of small loose stones that form or cover a slope on a mountain"
  (with photos of rocky mountain slopes).
- Right: the USArrests PVE plot (0.62, 0.25, 0.09, 0.04). The plot looks like a mountain slope with rubble at the bottom
  → **scree plot**. Look for the **elbow**: the point after which the remaining PCs explain little additional variance.

### [S7.63] How many PCs to use?
- USArrests cumulative PVE plot (0.62, 0.87, 0.96, 1.00) with a **red dashed horizontal line at ≈ 0.9 (90%)**.
- Red annotation: "**The first 3 PCs explain more than 90% of the variation in the data**" (2 PCs explain ≈ 87%, just
  under the line; 3 PCs ≈ 96%).
- Approaches: (1) choose the smallest number of PCs whose **cumulative PVE exceeds a threshold** (e.g. 90%); (2) look for
  an **elbow** in the scree plot; (3) ISLR: there is no single (or simple) answer; keep looking at successive PCs until no
  further interesting patterns are found. If PCA is used as pre-processing for supervised learning (e.g. principal
  components regression), treat the number of PCs as a **tuning parameter chosen by cross-validation**.

### [S7.64] Scree plot example (10 PCs)
- Bar chart + line: **Percentage of explained variances** (y, 0–40+) vs **Principal Components** 1–10:
  ≈ 41.3%, 18.4%, 12.4%, 8.2%, 7.0%, 4.2%, 3.0%, 2.7%, 1.5%, 1.2% (monotonically decreasing).
- The drop is steep from PC1 to PC2–3, then flattens: the elbow is around PC 3–4 (or 6) — the later PCs each add little.

## Computing PCs and applications [S7.65–S7.70]

### [S7.65] Computing PCs: Singular value decomposition (SVD)
$$\underset{n\times p}{\mathbf X}=\underset{n\times p}{U}\ \underset{p\times p}{D}\ \underset{p\times p}{V^T}$$
- **Columns of $V$ are the loadings of PCs** ($v_m=\phi_m$; $V$ is orthogonal, $V^TV=I$).
- **Columns of $U$ are the (normalized) scores of PCs** (the score vectors are $z_m=\mathbf Xv_m=d_m u_m$; $U^TU=I$).
- **$D$ is a diagonal matrix, with diagonal elements $d_1,\dots,d_p$** (singular values, $d_1\ge d_2\ge\dots\ge d_p\ge0$).
- Inset (generic 2×2 illustration): $M=[\mathbf u_1\ \mathbf u_2]\begin{bmatrix}\sigma_1&0\\0&\sigma_2\end{bmatrix}\begin{bmatrix}\mathbf v_1^T\\ \mathbf v_2^T\end{bmatrix}=U\Sigma V^T$.
- PVE from the singular values (for centered $\mathbf X$):
  $$\text{PVE}_m=\frac{d_m^2}{\sum_{j=1}^{p}d_j^2}$$
  (variance of the $m$-th PC $=d_m^2/n$; total variance $=\sum_j d_j^2/n$.)
- Equivalent: loadings are the eigenvectors of $\mathbf X^T\mathbf X$ (∝ sample covariance matrix), and $d_m^2$ are its
  eigenvalues. R's `prcomp()` uses the SVD: `$rotation` = loadings $V$, `$x` = scores $UD$, `$sdev` = $d_m/\sqrt{n-1}$.

### [S7.66] PC use case: Eigenface
- A 4×4 grid of 16 grayscale face photographs (each image is an observation; each **pixel** is a feature, so $p$ = number
  of pixels is huge). PCA on face images: the loading vectors reshaped as images are called **eigenfaces**.

### [S7.67] First 5 PCs
- The same 16 faces **reconstructed using only the first 5 PCs** (score × loading, summed over 5 components, plus mean).
  All look like blurry, generic "average" faces — only coarse lighting/shape information (face outline, light vs dark
  background) is captured.

### [S7.68] First 50 PCs
- Reconstruction with the **first 50 PCs**: faces become individually distinguishable (hair, face shape, expression),
  still blurry/noisy.

### [S7.69] First 200 PCs
- Reconstruction with the **first 200 PCs**: faces are close to the originals and recognizable (details like glasses,
  smile, hairline), with some graininess.
- Takeaway: an image with thousands of pixels can be approximated by a few hundred PC scores →
  **dimension reduction / compression**; more PCs → better reconstruction (higher cumulative PVE), less compression.
  Approximation formula: $x_{ij}\approx\sum_{m=1}^{M}z_{im}\phi_{jm}$ (exact when $M=\min(n-1,p)$).

### [S7.70] In summary (PCA)
- Standard method of **linear dimension reduction**.
- **Linear combinations of features** that
  - **explain as much variance as possible**,
  - are **orthogonal to all previous PCs**.
- **Can be computed with SVD.**
- **Centering required, scaling depends** (scale when variables are in different units / very different variances).
- **Choose a good number of PCs** (scree plot elbow, cumulative PVE threshold, or CV if used for supervised learning).

---

## Comparison tables (synthesized)

### K-means vs hierarchical clustering
| | K-means | Hierarchical (agglomerative) |
|---|---|---|
| Number of clusters | must pre-specify $K$ | not needed up front; choose by cutting the dendrogram |
| Output | one flat partition $C_1,\dots,C_K$ | dendrogram (nested clusterings for every number 1..n) |
| Objective / procedure | minimize $\sum_k W(C_k)$ (within-cluster SS) by iterating centroid / reassignment steps | greedily fuse the two least-dissimilar clusters, $n-1$ times |
| Randomness | random initialization → local optima → use multiple starts (`nstart`) | deterministic given dissimilarity + linkage |
| Choices | $K$, number of starts, scaling | dissimilarity measure, linkage, where to cut, scaling |
| Structure assumed | none (flat) | nested (hierarchical) structure |
| Distance | Euclidean, uses centroids | any dissimilarity (Euclidean, correlation-based) |

### Linkages
| Linkage | $d(G,H)$ | Behavior |
|---|---|---|
| Single | $\min_{i\in G,j\in H}d_{ij}$ | trailing/chained clusters, unbalanced dendrogram |
| Complete | $\max_{i\in G,j\in H}d_{ij}$ | compact, balanced clusters (preferred) |
| Average | $\frac{1}{|G||H|}\sum_{i\in G,j\in H}d_{ij}$ | balanced (preferred) |
| Centroid (ISLR) | distance between cluster mean vectors | can cause inversions |

### Supervised vs unsupervised
| Supervised | Unsupervised |
|---|---|
| response $Y$ known; predict/infer | only $X_1,\dots,X_p$; find structure |
| clear goal, can check with test error / CV | subjective, no way to check work |
| e.g. regression, classification | e.g. clustering (K-means, hierarchical), PCA |

---

## Likely exam points

- **Unsupervised learning** = only features, no response; goals: find subgroups (clustering) or low-dimensional
  structure (PCA). Harder to assess (no test error). [S7.3–S7.5]
- **Clustering ≠ classification**: classes known vs clusters unknown. [S7.7]
- Uses of clustering: pre-processing before supervised learning, summarizing, discovery. [S7.6]
- **K-means** partitions into a pre-specified $K$; **hierarchical** doesn't require $K$. [S7.8]
- Partition properties: $C_1\cup\dots\cup C_K=\{1,\dots,n\}$ and $C_j\cap C_k=\varnothing$ ($j\ne k$). [S7.10]
- **Within-cluster variation** $W(C_k)=\frac{1}{|C_k|}\sum_{i,i'\in C_k}\sum_{j=1}^p(x_{ij}-x_{i'j})^2
  =2\sum_{i\in C_k}\sum_j(x_{ij}-\bar x_{kj})^2$; K-means solves $\min\sum_{k=1}^K W(C_k)$. [S7.11–S7.12]
- **Algorithm 10.1**: random initial labels 1..K; repeat {(a) compute centroids (feature means); (b) reassign each point
  to nearest centroid (Euclidean)} until assignments stop changing. Each step never increases the objective → converges
  to a **local** optimum; results depend on initialization → run multiple random starts and keep the lowest objective
  (e.g. 235.8 vs 310.9/320.9). Cluster labels/colors are arbitrary. [S7.13–S7.16]
- K-means = **Lloyd's algorithm**; replacing points by centroids = vector quantization/compression (K = 200 vs K = 4). [S7.17]
- Within-cluster SS always decreases as $K$ increases (can't pick $K$ by minimizing it); K-means always returns $K$
  clusters. [S7.9, S7.44]
- **Dendrogram reading**: leaves = observations; fusion height = dissimilarity between merged groups; similarity judged by
  height of first fusion, **not** horizontal adjacency (9 is no closer to 2 than to 8, 5, 7). [S7.20, S7.36]
- **Agglomerative** = bottom-up, merge smallest dissimilarity, end with one group; **divisive** = top-down, split largest
  dissimilarity, end with one group per point. [S7.21]
- Be able to carry out agglomerative clustering by hand on a small example (find the closest pair, fuse, update
  dissimilarities using the linkage, record fusion heights) and draw the dendrogram. 9-point sequence: {5,7}, {1,6},
  {5,7,8}, {1,4,6}, {1,3,4,6}, {2,5,7,8}, {2,5,7,8,9}, all. [S7.22–S7.36]
- **Cutting** the dendrogram at a height gives clusters; # vertical lines crossed = # clusters; higher cut → fewer
  clusters; clusterings are nested. 45-obs example: cut at 9 → 2 clusters, cut at 5 → 3 clusters. [S7.37–S7.38]
- **Algorithm 12.3**: start with $\binom n2=n(n-1)/2$ pairwise dissimilarities; for $i=n,\dots,2$: fuse least dissimilar
  pair (fusion height = their dissimilarity), recompute inter-cluster dissimilarities among $i-1$ clusters. [S7.39]
- **Linkages**: single = min, complete = max, average = mean over $|G||H|$ cross pairs; single → chaining/trailing clusters;
  complete and average → balanced, generally preferred; centroid → inversions. [S7.40–S7.43]
- **Practical choices**: standardize? which $K$? which dissimilarity (Euclidean vs correlation)? which linkage? where to
  cut? — all affect results. [S7.44]
- **PCA**: finds a small number of linear combinations (PCs) of the original features that capture as much variance as
  possible; linear dimension reduction from $p$ to $d\ll p$. [S7.46–S7.47]
- **First PC**: $z_{i1}=\sum_j\phi_{j1}x_{ij}$; loadings $\phi_{11},\dots,\phi_{p1}$ solve
  $\max\frac1n\sum_i(\sum_j\phi_{j1}x_{ij})^2$ s.t. $\sum_j\phi_{j1}^2=1$ (variables centered). Scores = $z_{i1}$.
  Constraint needed because otherwise variance is unbounded. Loadings unique up to sign. [S7.48–S7.53]
- **Second PC**: max variance among linear combinations uncorrelated with $Z_1$ ⇔ $\phi_2\perp\phi_1$. [S7.54]
- Geometric: PC1 direction maximizes the variance of projections ⇔ minimizes squared perpendicular distances; PCA rotates
  axes so the new coordinates are uncorrelated. [S7.55–S7.56]
- **USArrests**: PC1 ≈ overall crime (Murder 0.536, Assault 0.583, Rape 0.543, UrbanPop 0.278); PC2 ≈ urbanization
  (UrbanPop 0.873; Murder −0.418, Assault −0.188, Rape 0.167). Biplot: arrows = loadings, labels = scores; states on the
  right = high crime (California, Nevada, Florida); top = urban. [S7.57–S7.58]
- **Scaling**: unscaled PCA on USArrests is dominated by Assault (largest variance). Always center; usually scale to SD 1
  when units differ. [S7.59]
- **PVE**: $\text{PVE}_m=\frac{\frac1n\sum_i z_{im}^2}{\sum_j\frac1n\sum_i x_{ij}^2}=\frac{d_m^2}{\sum_j d_j^2}$; PVEs sum to 1;
  cumulative $\text{cPVE}_k=\sum_{m\le k}\text{PVE}_m$. USArrests: 62.0%, 24.7%, 8.9%, 4.3%; first two ≈ 87%, first three > 90%.
  [S7.60–S7.63, S7.65]
- **Scree plot** = PVE vs component number; choose number of PCs at the **elbow** or by a cumulative-PVE threshold; CV
  if used for supervised learning. [S7.61–S7.64]
- **SVD** $\mathbf X=UDV^T$: columns of $V$ = loadings, columns of $U$ = normalized scores, $D$ = singular values. [S7.65]
- **Eigenfaces**: reconstructing faces from the first 5 / 50 / 200 PCs — more PCs, better reconstruction. [S7.66–S7.69]
- Summary: PCs are linear combinations explaining max variance, orthogonal to previous PCs; computed with SVD; centering
  required, scaling depends; choose a good number of PCs. [S7.70]
- R functions (from lab/ISLR): `kmeans(x, centers = K, nstart = 20)` (`$cluster`, `$centers`, `$tot.withinss`,
  `$withinss`); `hclust(dist(x), method = "complete")`, `cutree(hc, k = )`, `plot(hc)`; `dist()`; `scale()`;
  `prcomp(x, scale = TRUE)` (`$rotation`, `$x`, `$sdev`), `biplot()`; tidymodels `step_pca(num_comp = )`,
  `step_normalize()`; tidyclust `k_means(num_clusters = )`, `hier_clust(linkage_method = )`.

## Terms

unsupervised learning; supervised learning; response known/not known; K-NN regression; K-NN classifier; non-parametric
method; parametric method; decision trees; bagging; random forests; boosting trees; data matrix $x_{ij}$; observation;
feature; clustering; cluster; similar/different; pre-processing; summarizing; discovery; classification vs clustering;
classes; K-means clustering; pre-specified number of clusters $K$; hierarchical clustering; observation indices
$C_1,\dots,C_K$; partition; non-overlapping clusters; union; intersection; empty set; $|C_k|$; within-cluster variation
$W(C_k)$; sum over all pairs; squared Euclidean distance; objective $\min\sum_k W(C_k)$; centroid; cluster mean
$\bar x_{kj}$; within-cluster sum of squares; Algorithm 10.1; random initial assignment; iterate until assignments stop
changing; minimize over cluster centers; minimize over $C_1,\dots,C_K$; nearest centroid; local optimum; global optimum;
convergence; multiple random starts; nstart; initial cluster assignment; objective values 320.9 / 235.8 / 310.9; Lloyd's
algorithm; vector quantization; image compression; code vectors; recap; dendrogram; leaf; branch; fusion; height of
fusion; agglomerative clustering; bottom-up; merge smallest dissimilarity; divisive clustering; top-down; split largest
dissimilarity; nine-observation example; fusion sequence; cutting the dendrogram; cut height; number of clusters; nested
clusters; Algorithm 12.3; pairwise dissimilarities $\binom n2=n(n-1)/2$; inter-cluster dissimilarity; least dissimilar;
linkage; pairwise dissimilarity $d_{ij}=\|X_i-X_j\|_2$; cluster dissimilarity $d(G,H)$; single linkage
$d_{single}=\min d_{ij}$; minimal intercluster dissimilarity; trailing clusters; chaining; complete linkage
$d_{complete}=\max d_{ij}$; maximal intercluster dissimilarity; average linkage $d_{average}=\frac{1}{|G||H|}\sum d_{ij}$;
mean intercluster dissimilarity; centroid linkage; inversion; balanced dendrogram; practical considerations;
standardization; scaling; dissimilarity measure; Euclidean distance; correlation-based distance; where to cut; PCA;
principal components analysis; dimension reduction; $p\gg d$; low-dimensional representation; original features
$X_1,\dots,X_p$; principal components $Z_1,\dots,Z_d$; interesting = variance; linear combination; linear dimension
reduction; first principal component; $z_{i1}$; loadings $\phi_{j1}$; loading vector; scores; normalized; constraint
$\sum_j\phi_{j1}^2=1$; sample variance; centering; mean zero; second principal component; $z_{i2}$; $\phi_{j2}$;
uncorrelated; orthogonal; projection; perpendicular distance; rotation; USArrests; Murder; Assault; UrbanPop; Rape;
correlation plot (corrplot); biplot; loading arrows; PC scores; feature pre-processing; scaled vs unscaled; standard
deviation one; proportion of variance explained (PVE); total variance; variance explained by $m$-th PC; cumulative PVE
(cPVE); scree plot; scree; elbow; how many PCs; 90% threshold; percentage of explained variances; singular value
decomposition (SVD); $X=UDV^T$; singular values $d_1,\dots,d_p$; $U$ normalized scores; $V$ loadings; diagonal matrix
$D$; $\text{PVE}_m=d_m^2/\sum d_j^2$; eigenvectors; eigenvalues; eigenface; pixels; reconstruction; first 5/50/200 PCs;
principal components regression; `kmeans()`; `centers`; `nstart`; `tot.withinss`; `hclust()`; `method =`; `dist()`;
`cutree()`; `scale()`; `prcomp()`; `scale = TRUE`; `rotation`; `sdev`; `biplot()`; `step_pca()`; `step_normalize()`;
`k_means()`; `hier_clust()`; `set.seed()`.
