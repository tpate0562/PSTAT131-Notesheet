# Lab 8 — Clustering and SVM (k-means with tidyclust; linear and radial SVMs with kernlab)

- **Source:** `source/labs/lab8/lab-8.Rmd` and knitted `source/labs/lab8/lab-8.html`. The 10 plots were extracted from
  the HTML (`work/tmp/notes_trees/lab8img/img01–img10.png`) and looked at.
- **What it is:** PSTAT 131/231 Lab 8 (Week 10). Short demo lab, no "Activities" section. Uses the Palmer penguins data
  for (1) **k-means clustering**, tuning the number of clusters *k* with `tidyclust`, and (2) **support vector
  machines** (SVMs) with a **linear kernel** (`svm_poly(degree = 1)`) and a **radial kernel** (`svm_rbf()`), tuning
  `cost`, to classify penguin **sex**.
- **Sections:** Introduction (Loading Packages, Data) · *k*-means Clustering · Support Vector Machines · Resources
- **Main topics:**
  - Unsupervised recipe with an empty left-hand side: `recipe(~ x1 + x2, data)`
  - `k_means(num_clusters = tune())`, `grid_regular(num_clusters(), levels = 10)`, `tune_cluster()`,
    `cluster_metric_set(sse_within_total, sse_total, sse_ratio)`; elbow/scree plot of WSS/TSS vs *k*
  - `svm_poly(degree = 1, cost = tune())` and `svm_rbf(cost = tune())` with engine `kernlab`, mode `classification`;
    `step_normalize(all_predictors())`
  - `tune_grid()`, `autoplot()`, `select_best()`, `finalize_workflow()`, `fit()`, `extract_fit_engine() %>% plot()`
    (kernlab "SVM classification plot" of the decision boundary)
  - Test-set evaluation: `augment()`, `roc_curve()`, `roc_auc()` (0.915), `conf_mat()` heat map

---

## Introduction [L8 §Introduction]

- Goal: "explore doing some unsupervised learning with *k*-means clustering (in which we'll tune *k*, the number of
  clusters) and how to use and tune support vector machines with both linear and radial kernels." Both parts use the
  **Palmer penguins** data. [L8 §Introduction]

### Loading Packages [L8 §Loading Packages]
```r
library(tidymodels)
library(ISLR)
library(ISLR2)
library(tidyverse)
library(glmnet)
library(modeldata)
library(kernlab)
library(tidyclust)
library(corrplot)
library(palmerpenguins) # for the penguins data
tidymodels_prefer()
```
- New packages this lab: **`kernlab`** (the SVM engine: `ksvm()`), **`tidyclust`** (tidymodels-style clustering:
  `k_means()`, `tune_cluster()`, `cluster_metric_set()`, `sse_*` metrics). The others are carried over (ISLR/ISLR2,
  glmnet, modeldata, corrplot are loaded but not used here). `tidymodels_prefer()` resolves name conflicts in favor of
  tidymodels functions. [L8 §Loading Packages]

### Data [L8 §Data]
- Load penguins as in Lab 7, then **remove every observation with any missing value**:
```r
penguins <- as_tibble(palmerpenguins::penguins) %>% 
  drop_na()
```
  - `palmerpenguins::penguins`: 344 penguins × 8 variables (`species` [Adelie/Chinstrap/Gentoo], `island`,
    `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `sex` [female/male], `year`). After
    `drop_na()` 333 rows remain (11 had a missing `sex`, 2 of these also had missing measurements). [L8 §Data; counts
    from Lab 7 / package documentation]
- Split stratified by `species`, then 5-fold CV stratified by `species`:
```r
set.seed(3435)
penguin_split <- initial_split(penguins, strata = "species")

penguin_train <- training(penguin_split)
penguin_test <- testing(penguin_split)

penguin_folds <- vfold_cv(penguin_train, v = 5, strata = "species")

penguin_pal <- c("#fb7504", "#c65ccc", "#047374")
```
  - `initial_split()` default `prop = 3/4` → about 249 training / 84 testing penguins (the test confusion matrix
    below sums to 84). `strata = "species"` keeps species proportions the same in train and test.
  - `vfold_cv(v = 5, strata = "species")`: 5 folds, each fold's assessment set ≈ 1/5 of training data, stratified.
  - **Note:** the SVM part predicts `sex` but the split/folds are stratified on `species`, not `sex` (sex is roughly
    balanced, so this matters little).
  - `penguin_pal`: a custom 3-color palette (orange, purple, teal) for the species scatterplot.

---

## *k*-means Clustering [L8 §k-means Clustering]

- Note in the lab: you will likely need to install `tidyclust` to run this section.
- Uses **only two features**: `body_mass_g` (body mass, grams) and `bill_length_mm` (bill length, mm).
- "*k*-means clustering is a method of **unsupervised** learning, meaning it is used when we don't have measurements
  of an outcome variable." Here we do know `species`, but "for the purpose of the example, we will pretend not to know
  the species of each penguin." [L8 §k-means]

### Plot 1: the two predictors colored by species [L8 §k-means, IMG 1]
```r
ggplot(penguin_train, aes(body_mass_g, bill_length_mm, color = species)) +
  geom_point() +
  scale_color_manual(values = penguin_pal)
```
- Scatterplot, x = `body_mass_g` (≈2700–6300 g), y = `bill_length_mm` (≈33–60 mm), colored by species.
  - **Adelie** (orange): lower-left — light (≈2900–4800 g) with short bills (≈33–46 mm).
  - **Chinstrap** (purple): upper-left — light (≈2700–4600 g) but long bills (≈41–56 mm).
  - **Gentoo** (teal): right — heavy (≈4100–6300 g) with long bills (≈41–60 mm); one Gentoo at ≈6050 g, 59.6 mm.
- Lab's takeaway: "there are three fairly distinct clusters of points, one per species, although with a little bit of
  overlap" → a good situation for clustering. Overlap is mainly Adelie/Gentoo around 4000–4800 g and 42–47 mm.

### Setting up and tuning k-means [L8 §k-means]
```r
kmeans_spec <- k_means(num_clusters = tune())

kmeans_rec <- recipe(~ body_mass_g + bill_length_mm, data = penguin_train)

kmeans_wflow <- workflow(kmeans_rec, kmeans_spec)

clust_num_grid <- grid_regular(num_clusters(),
                               levels = 10)

kmeans_res <- tune_cluster(kmeans_wflow, 
                            penguin_folds, clust_num_grid,
                            metrics = cluster_metric_set(sse_within_total, sse_total, sse_ratio)
)
kmeans_res %>% autoplot()
```
Explanation of every piece:
- `k_means(num_clusters = tune())` — tidyclust model specification for k-means; `num_clusters` = *k*, marked for
  tuning. (Default engine is `stats`, i.e. `stats::kmeans()`.)
- `recipe(~ body_mass_g + bill_length_mm, data = penguin_train)` — **the left-hand side of `~` is empty** because there
  is no outcome in unsupervised learning; `species` is **not** included. No preprocessing steps.
  - **Watch out:** no `step_normalize()` here, so the variables stay on their raw scales. Body mass (grams, SD in the
    hundreds) has a far larger variance than bill length (mm, SD ≈ 5), so the Euclidean distances, and therefore the
    clusters, are driven almost entirely by body mass. (My observation, not stated in the lab; compare the slides'
    point that variables should usually be scaled before clustering/PCA [S7].) A check: the reported `sse_total` ≈
    1.3 × 10^8 g² is about (n − 1)·Var(body_mass) for n ≈ 200 analysis-set penguins.
- `workflow(kmeans_rec, kmeans_spec)` — shorthand: `workflow(preprocessor, spec)` instead of
  `workflow() %>% add_recipe() %>% add_model()`.
- `grid_regular(num_clusters(), levels = 10)` — `num_clusters()` is a dials parameter with default range 1–10;
  10 levels → *k* = 1, 2, …, 10. (The lab says "with *k* from 1 all the way up to 10"; the knitted plots start at
  *k* = 2, so *k* = 1 is not shown.)
- `tune_cluster(workflow, resamples, grid, metrics = ...)` — tidyclust's version of `tune_grid()` ("that is just
  because `tidyclust` is its own package which works with `tune_cluster()`"). Fits k-means for each *k* on each fold.
- `cluster_metric_set(sse_within_total, sse_total, sse_ratio)` — the clustering metrics to compute:
  - `sse_within_total` = **total within-cluster sum of squares** (WSS), $\mathrm{WSS}=\sum_{k=1}^{K}\sum_{i\in C_k}\lVert x_i-\bar x_k\rVert^2$,
    where $\bar x_k$ is the centroid (mean vector) of cluster $C_k$. This is the quantity k-means minimizes (up to a
    factor of 2 relative to the pairwise form on the slides: $W(C_k)=\frac{1}{|C_k|}\sum_{i,i'\in C_k}\lVert x_i-x_{i'}\rVert^2 = 2\sum_{i\in C_k}\lVert x_i-\bar x_k\rVert^2$ [S7]).
  - `sse_total` = **total sum of squares** (TSS), $\mathrm{TSS}=\sum_{i=1}^{n}\lVert x_i-\bar x\rVert^2$ with
    $\bar x$ the overall mean; does **not** depend on *k*.
  - `sse_ratio` = $\mathrm{WSS}/\mathrm{TSS}$, the fraction of total variation left *within* clusters (between 0 and 1;
    1 − ratio is the fraction "explained" by the clustering).
- `autoplot()` on the tuning results → one facet per metric vs number of clusters.

### Plot 2: autoplot of the three cluster metrics [L8 §k-means, IMG 2]
- Three stacked panels, x = "# Clusters" (2–10):
  - **sse_ratio** (top): ≈0.27 (k=2) → ≈0.13 (k=3) → ≈0.073 (k=4) → ≈0.054 (k=5) → ≈0.038 (k=6) → ≈0.033 (k=7) →
    ≈0.023 (k=8) → ≈0.020 (k=9) → ≈0.022 (k=10). Steep drop up to k = 3–4, then flat.
  - **sse_total** (middle): a flat line at ≈129,956,930 for every k (axis labels all read "129956930") — TSS does not
    depend on k.
  - **sse_within_total** (bottom): ≈3.5e7 (k=2) → ≈1.65e7 (k=3) → ≈9.5e6 (k=4) → ≈7e6 → ≈5e6 → ≈4.3e6 → ≈3e6 →
    ≈2.6e6 → ≈3e6 (k=10). Same shape as sse_ratio (it is sse_ratio × constant TSS).
- Small uptick at k = 10 vs k = 9: values are averages over folds and k-means only finds a local optimum, so WSS is
  not guaranteed to decrease in practice even though the best possible WSS can only go down as k increases.

### Plot 3: the WSS/TSS ("scree") plot, enlarged [L8 §k-means, IMG 3]
```r
kmeans_res %>%
  collect_metrics() %>% 
  filter(.metric == "sse_ratio") %>%
  ggplot(aes(x = num_clusters, y = mean)) +
  geom_point() +
  geom_line() +
  theme_minimal() +
  ylab("mean WSS/TSS ratio, over 5 folds") +
  xlab("Number of clusters") +
  scale_x_continuous(breaks = 1:10)
```
- `collect_metrics()` → tibble with one row per (`num_clusters`, `.metric`): columns include `mean` (average over the 5
  folds), `n`, `std_err`. `filter(.metric == "sse_ratio")` keeps the ratio; then point + line plot of `mean` vs
  `num_clusters`; `scale_x_continuous(breaks = 1:10)` puts a tick at every integer.
- The plot: y = "mean WSS/TSS ratio, over 5 folds", x = "Number of clusters" 2–10. Values as in the top panel above
  (≈0.275, 0.128, 0.073, 0.054, 0.038, 0.033, 0.023, 0.020, 0.022). The "elbow" (where the curve bends from steep to
  flat) is around k = 3–4.
- Lab's conclusion: "You can imagine that we might pick a slightly different number of clusters if we didn't already
  know that there are three species of penguins in the data, but this plot, also known as a **scree plot**, would
  likely lead us to choose anywhere from **2 to 4 clusters**." [L8 §k-means]
- How to read it: choose the smallest k after which adding clusters gives only a small further reduction in WSS/TSS
  (the elbow). WSS/TSS always (ideally) decreases with k, reaching 0 at k = n, so you **cannot** just pick the k that
  minimizes it.

---

## Support Vector Machines [L8 §Support Vector Machines]

- Two SVMs: one with a **linear kernel** and one with a **radial kernel**. Same penguins data, but now the outcome is
  **`sex`** (`male` or `female`) instead of species. "Note that support vector machines all support multiclass
  classification problems as well, but it's easier to visualize them with two-class problems." [L8 §SVM]
- Only two predictors again, so things are easy to visualize: `body_mass_g` and `bill_length_mm`.

### Plot 4: predictors colored by sex [L8 §SVM, IMG 4]
```r
ggplot(penguin_train, aes(body_mass_g, bill_length_mm, color = sex)) +
  geom_point()
```
- Same axes as Plot 1, colored female (red/salmon) vs male (teal). Within each species cluster, males are heavier and
  have longer bills than females, so the two sexes are interleaved across the three species clusters: e.g. light
  short-billed Adelie females at bottom-left, Adelie males just to their right (≈3500–4700 g, 37–44 mm), Chinstrap
  females/males in the upper-left, Gentoo females in the middle (≈4400–5200 g, 42–50 mm) and Gentoo males at the far
  right (≈5000–6300 g, 45–60 mm).
- Lab: "This doesn't look like a case where a linear kernel (straight line) would separate the classes very well."

### Linear-kernel SVM [L8 §SVM]
- Set up the recipe, **normalizing all predictors** to put them on the same scale, then a linear kernel
  (`svm_poly` with `degree = 1`) and tune `cost`, using the default range for `cost` and five levels.
```r
svm_rec <- recipe(sex ~ bill_length_mm + body_mass_g,
                         data = penguin_train) %>% 
  step_normalize(all_predictors())

svm_linear_spec <- svm_poly(degree = 1, cost = tune()) %>%
  set_mode("classification") %>%
  set_engine("kernlab")

svm_linear_wkflow <- workflow() %>% 
  add_recipe(svm_rec) %>% 
  add_model(svm_linear_spec)

svm_linear_grid <- grid_regular(cost(), degree(), levels = 5)

svm_linear_res <- tune_grid(svm_linear_wkflow, 
                            penguin_folds, svm_linear_grid)

svm_linear_res %>% autoplot()
```
- `recipe(sex ~ bill_length_mm + body_mass_g, ...)` — outcome `sex`, two predictors.
- `step_normalize(all_predictors())` — center to mean 0 and scale to SD 1 (computed on the training/analysis data).
  **Important for SVMs**: the margin and kernels are distance-based, so unscaled predictors would let body mass
  dominate. This is why the decision-boundary plots below have axes in standardized units (≈ −2 to 2).
- `svm_poly(degree = 1, cost = tune())` — polynomial-kernel SVM; **degree 1 = linear kernel** (a support vector
  classifier with a straight-line boundary). Other `svm_poly()` arguments: `scale_factor` (polynomial scale),
  `margin` (epsilon, regression only).
- `set_mode("classification")` — SVMs can do classification or regression; must be set. `set_engine("kernlab")` —
  fits with `kernlab::ksvm()`.
- `cost` — the **cost of predicting a sample within or on the wrong side of the margin** (penalty on margin
  violations). Large cost → violations expensive → narrower margin, fewer support vectors, lower bias / higher
  variance. Small cost → wider margin, many support vectors, more bias / lower variance. (See the ISLR note on the
  opposite meaning of the budget *C* below.)
- `grid_regular(cost(), degree(), levels = 5)` — `cost()` default range is $2^{-10}$ to $2^{5}$ (≈0.000977 to 32,
  on a log2 scale); 5 levels → $2^{-10}, 2^{-6.25}, 2^{-2.5}, 2^{1.25}, 2^{5}$ ≈ 0.00098, 0.013, 0.177, 2.38, 32.
  `degree()` default range 1–3 would give 1, 1.5, 2, 2.5, 3 — but `degree` is fixed at 1 in the spec, not marked
  `tune()`. **Discrepancy:** the knitted autoplot shows **10 irregularly spaced** cost values, not 5, which looks like
  the default 10-point space-filling grid rather than this regular grid; treat the plotted points as "the cost values
  tried".
- `tune_grid(workflow, resamples, grid)` — fits every candidate on each of the 5 folds; with no `metrics` argument it
  uses the default classification metrics, **accuracy and roc_auc**.

#### Plot 5: linear SVM tuning autoplot [L8 §SVM, IMG 5]
- x = Cost on a log2 axis (labeled 0.0078125, 0.125, 2, 32); two facets.
  - **accuracy:** ≈0.42 at the smallest cost (≈0.0015), jumps to ≈0.627 at cost ≈0.004, then ≈0.594–0.598 for cost
    ≈0.01–0.08, ≈0.586 at ≈0.4, and flat ≈0.578 for cost ≥ 1.
  - **roc_auc:** ≈0.737 for small costs (≈0.736–0.738 for cost up to ≈0.08), jumps to ≈0.744 at cost ≈0.4, then
    rises slowly to ≈0.745 at the largest cost (≈24). Best ROC AUC ≈ 0.745 at the highest cost.
- Lab text: "the best ROC AUC we obtain across folds with a linear kernel is about **0.76** -- not terrible, but not
  amazing either." (The knitted plot's maximum reads ≈0.745; the text's 0.76 is the lab's rounded/older value.)
- Accuracy around 0.58–0.63 is barely better than guessing for a roughly balanced outcome — a straight line cannot
  separate the interleaved sexes.

#### Fit the best linear model and plot the boundary [L8 §SVM]
```r
svm_best_linear <- select_best(svm_linear_res)

svm_final_linear_fit <- finalize_workflow(svm_linear_wkflow, svm_best_linear) %>% 
  fit(penguin_train)

svm_final_linear_fit %>%  
  extract_fit_engine() %>% 
  plot()
```
- `select_best(svm_linear_res)` — picks the candidate with the best mean metric. No `metric` given, so tune uses the
  first metric of the metric set (roc_auc here, per the lab text; newer tune versions warn and ask you to name it,
  e.g. `select_best(res, metric = "roc_auc")`).
- `finalize_workflow(wkflow, best)` — plugs the chosen `cost` into the `tune()` placeholder.
- `fit(penguin_train)` — refits the finalized workflow on the **entire training set** (recipe re-estimated too).
- `extract_fit_engine()` — pulls out the underlying `kernlab` `ksvm` object (vs `extract_fit_parsnip()`, which returns
  the parsnip wrapper). `plot()` on a `ksvm` object draws kernlab's **"SVM classification plot"** for 2-D data.

#### Plot 6: linear SVM classification plot [L8 §SVM, IMG 6]
- Title "SVM classification plot". x = `body_mass_g`, y = `bill_length_mm`, both **standardized** (x ≈ −1.2 to 1.4,
  y ≈ −1.7 to 2.1).
- Background = filled contour of the SVM **decision value** $\hat f(x)$; color bar from red (≈ −1.2) through white/grey
  (0) to blue (≈ +1.2). The **decision boundary** is the 0-level (white/grey) band; the predicted class is the sign of
  $\hat f(x)$.
- Contours are **parallel straight lines** (linear kernel). The boundary is a steep line running from about
  x ≈ 0 at the top to x ≈ 0.4 at the bottom: it splits mostly on **body mass** (lighter → red side, heavier → blue
  side), with a little tilt from bill length.
- Points: circles and triangles = the two classes; kernlab draws **support vectors as filled symbols**, and every
  plotted point here is filled. Many points of both shapes sit on both sides of the boundary → lots of
  misclassification and many support vectors (expected with heavily overlapping classes). The color bar only reaches
  ±1.2, so most of the data lie inside or near the margin ($|\hat f|\le 1$).

### Radial-kernel SVM [L8 §SVM]
- "Now let's try an SVM with a radial kernel, still tuning cost. The autoplot here reveals that we can obtain a much
  better ROC AUC, about **0.906**."
```r
svm_rbf_spec <- svm_rbf(cost = tune()) %>%
  set_mode("classification") %>%
  set_engine("kernlab")
svm_rbf_wkflow <- workflow() %>% 
  add_recipe(svm_rec) %>% 
  add_model(svm_rbf_spec)

svm_rbf_grid <- grid_regular(cost(), levels = 5)

svm_rbf_res <- tune_grid(svm_rbf_wkflow, 
                            penguin_folds, svm_rbf_grid)

svm_rbf_res %>% autoplot()
```
- `svm_rbf(cost = tune())` — **radial basis function (RBF/Gaussian) kernel** SVM. Other arguments: `rbf_sigma` (the
  kernel width parameter, here left at the engine default; kernlab then estimates it automatically from the data) and
  `margin` (regression only). Same recipe `svm_rec` (normalized predictors) is reused.
- `grid_regular(cost(), levels = 5)` — 5 cost values on the default log2 range ($2^{-10}$ to $2^5$). (The knitted
  autoplot again shows 10 cost values; same discrepancy as above.)

#### Plot 7: radial SVM tuning autoplot [L8 §SVM, IMG 7]
- x = Cost (log2 axis: 0.0078125, 0.125, 2, 32); two facets.
  - **accuracy:** flat ≈0.42 for the four smallest costs (≈0.001–0.03), jumps to ≈0.85 at cost ≈0.11, peaks ≈0.88 at
    cost ≈0.5, then slowly falls: ≈0.863 (≈1.4), ≈0.851 (≈2.3), ≈0.843 (≈12), ≈0.828 (≈24).
  - **roc_auc:** ≈0.9205, 0.9105, 0.9188, 0.9175 for small costs, ≈0.926 (≈0.11), ≈0.924 (≈0.5), **peak ≈0.929 at
    cost ≈1.4**, then ≈0.913, ≈0.913, and ≈0.8975 at the largest cost (≈24).
- Reading: very small cost → accuracy ≈0.42 (a degenerate classifier that essentially predicts one class) even though
  ROC AUC is already ≈0.91–0.92. AUC uses the *ranking* of decision values/probabilities, which can be good even when
  the default class threshold gives poor hard predictions. Very large cost → overfitting (AUC and accuracy drop).
  Moderate cost (≈0.5–1.5) is best.
- Lab text says best ROC AUC "about 0.906" — the knitted plot's peak reads ≈0.929 (text vs output mismatch; either way,
  much better than the linear kernel's ≈0.75).

#### Fit the best radial model and plot the boundary [L8 §SVM]
```r
svm_best_radial <- select_best(svm_rbf_res)

svm_final_radial_fit <- finalize_workflow(svm_rbf_wkflow, svm_best_radial) %>% 
  fit(penguin_train)

svm_final_radial_fit %>%  
  extract_fit_engine() %>% 
  plot()
```

#### Plot 8: radial SVM classification plot [L8 §SVM, IMG 8]
- Same layout: standardized `body_mass_g` (x ≈ −1.8 to 2.6) and `bill_length_mm` (y ≈ −2 to 2.8); color bar from red
  (≈ −2) to blue (≈ +2.3).
- The decision surface is **non-linear and wiggly**: two red "islands" (one at x ≈ −1 to −0.5, y ≈ 0.3 extending down
  to a red blob at x ≈ −1, y ≈ −1.5; one around x ≈ 0.6, y ≈ 0.3) and blue regions (a blue blob at x ≈ −0.3, y ≈ 1.4;
  another at x ≈ 0, y ≈ −1; a broad blue region on the right for x > 1). The white/grey 0-contour curves around these
  blobs, so the predicted sex alternates as you move through the species clusters — matching Plot 4, where males and
  females alternate (light-short-bill females, slightly heavier males, etc.).
- Points: filled circles/triangles (support vectors). Far fewer points are shown than for the linear SVM, i.e. fewer
  support vectors — the flexible boundary fits the data better so fewer points violate the margin.
- Takeaway: a radial kernel can capture the multi-cluster, interleaved class structure that a linear boundary cannot.

### Test-set performance of the radial SVM [L8 §SVM]
- "Now let's look at the performance of this model -- which is the best of our two SVM kernels -- on the testing data":
```r
augment(svm_final_radial_fit, penguin_test) %>% 
  select(sex, starts_with(".pred")) %>% 
  roc_curve(sex, .pred_female) %>% 
  autoplot()

augment(svm_final_radial_fit, penguin_test) %>% 
  select(sex, starts_with(".pred")) %>% 
  roc_auc(sex, .pred_female)

augment(svm_final_radial_fit, penguin_test) %>% 
  select(sex, starts_with(".pred")) %>% 
  conf_mat(sex, .pred_class) %>% 
  autoplot(type = "heatmap")
```
- `augment(fit, new_data)` — adds prediction columns to the test data: `.pred_class` (hard class), `.pred_female`,
  `.pred_male` (class probabilities; kernlab produces these via Platt-type scaling when `prob.model = TRUE`, which
  parsnip sets for classification).
- `select(sex, starts_with(".pred"))` — keep the truth column and all prediction columns.
- `roc_curve(sex, .pred_female)` — ROC curve with truth `sex` and the probability of the **first factor level**
  (`female`, the event by default in yardstick). `autoplot()` draws it.
- `roc_auc(sex, .pred_female)` — area under the ROC curve (binary estimator).
- `conf_mat(sex, .pred_class)` — 2×2 confusion matrix; `autoplot(type = "heatmap")` draws it as shaded tiles.

#### Plot 9: test ROC curve [L8 §SVM, IMG 9]
- x = 1 − specificity, y = sensitivity, dotted diagonal = random guessing. The step curve rises steeply: sensitivity
  ≈0.51 at 1 − spec = 0, ≈0.74 at ≈0.05, ≈0.82 at ≈0.13, ≈0.85 at ≈0.18–0.33, ≈0.97 at ≈0.38, and 1.0 at ≈0.60.
  Well above the diagonal.

#### Printed output: test ROC AUC [L8 §SVM]
```
## # A tibble: 1 × 3
##   .metric .estimator .estimate
##   <chr>   <chr>          <dbl>
## 1 roc_auc binary         0.915
```
- Test ROC AUC = **0.915** (binary estimator), close to the CV estimate (≈0.91–0.93) → no sign of overfitting.

#### Plot 10: test confusion matrix heat map [L8 §SVM, IMG 10]

| Prediction \ Truth | female | male |
|---|---|---|
| **female** | 32 | 8 |
| **male** | 7 | 37 |

- Rows = Prediction, columns = Truth (yardstick layout). Darker tiles = larger counts (diagonal).
- Derived (my arithmetic, female = event): n = 84; accuracy = (32 + 37)/84 = 69/84 ≈ **0.821**; sensitivity
  (recall for female) = 32/39 ≈ 0.821; specificity = 37/45 ≈ 0.822; precision (PPV) for female = 32/40 = 0.80;
  NPV = 37/44 ≈ 0.841. Errors: 8 males predicted female, 7 females predicted male.

---

## Resources [L8 §Resources]
- "The free book *Tidy Modeling with R* is strongly recommended." (https://www.tmwr.org/)

---

## Background: SVM concepts the lab relies on [ISLR Ch. 9 — not in the lab text; added for context]

- **Hyperplane** in $p$ dimensions: $\beta_0+\beta_1X_1+\cdots+\beta_pX_p=0$. A point is classified by the sign of
  $f(x)=\beta_0+\beta_1x_1+\cdots+\beta_px_p$; $|f(x)|$ measures how far from the hyperplane (confidence).
- **Maximal margin classifier** (separable data): choose the separating hyperplane with the largest **margin** $M$
  (smallest distance from the training points to the hyperplane):
  $\max_{\beta,M} M$ s.t. $\sum_j\beta_j^2=1$ and $y_i(\beta_0+\beta_1x_{i1}+\cdots+\beta_px_{ip})\ge M$ for all $i$,
  with $y_i\in\{-1,+1\}$. The points on the margin are the **support vectors**; only they determine the hyperplane.
- **Support vector classifier** (soft margin; non-separable or noisy data): allow slack variables $\epsilon_i$:
  $\max M$ s.t. $\sum_j\beta_j^2=1$, $y_i f(x_i)\ge M(1-\epsilon_i)$, $\epsilon_i\ge 0$, $\sum_i\epsilon_i\le C$.
  $\epsilon_i=0$: correct side of margin; $0<\epsilon_i\le 1$: violates the margin but correct side of hyperplane;
  $\epsilon_i>1$: wrong side of the hyperplane (misclassified). Support vectors = points on or violating the margin.
- **Two meanings of "C" (common trap):** in ISLR's formulation $C$ is a **budget** for violations — larger $C$ →
  wider margin, more support vectors, more bias, less variance. In software (`kernlab`'s `C`, tidymodels' `cost`,
  `e1071::svm(cost=)`) the parameter is a **penalty** on violations — larger `cost` → narrower margin, fewer support
  vectors, less bias, more variance. They move in opposite directions.
- **Kernels / SVM**: replace inner products $\langle x_i,x_{i'}\rangle$ with a kernel $K(x_i,x_{i'})$; the fitted
  function is $f(x)=\beta_0+\sum_{i\in\mathcal S}\alpha_iK(x,x_i)$, where $\mathcal S$ is the set of support vectors.
  - Linear: $K(x_i,x_{i'})=\sum_{j}x_{ij}x_{i'j}$ (= `svm_poly(degree = 1)` / `svm_linear()`).
  - Polynomial of degree $d$: $K=(1+\sum_j x_{ij}x_{i'j})^d$ (`svm_poly(degree = d)`; kernlab also has a
    `scale` factor: $(\text{scale}\cdot\langle x,x'\rangle+\text{offset})^d$).
  - Radial (Gaussian/RBF): $K=\exp(-\gamma\sum_j(x_{ij}-x_{i'j})^2)$, $\gamma>0$ (kernlab calls it `sigma`;
    tidymodels `rbf_sigma`). Larger $\gamma$ → more local, wigglier boundary (higher variance). Training points far
    from a test point have almost no influence.
- **Multiclass** SVMs: one-versus-one (fit all $\binom{K}{2}$ pairwise SVMs, majority vote) or one-versus-all (fit $K$
  SVMs, assign the class with the largest $f_k(x)$). kernlab uses one-versus-one.
- Scaling predictors matters because the margin and kernels depend on Euclidean distances → `step_normalize()`.

---

## Likely exam points

- **Unsupervised recipe:** `recipe(~ x1 + x2, data = ...)` — nothing on the left of `~` (no outcome); the true labels
  (`species`) are left out on purpose.
- **tidyclust functions:** `k_means(num_clusters = tune())`; `num_clusters()` (dials parameter, default range 1–10);
  `tune_cluster()` instead of `tune_grid()`; `cluster_metric_set(sse_within_total, sse_total, sse_ratio)`.
- **Metrics:** `sse_within_total` = WSS (what k-means minimizes), `sse_total` = TSS (constant in k, ≈1.3e8 here),
  `sse_ratio` = WSS/TSS. As k increases, WSS and WSS/TSS decrease (→ 0 at k = n); choose k at the **elbow** of the
  **scree plot** (lab: 2–4 clusters; truth is 3 species).
- **What happens when k increases:** WSS ↓, TSS unchanged, ratio ↓; small non-monotone blips can appear because
  k-means finds local optima and results are averaged over folds.
- **Scaling trap:** the k-means recipe has no `step_normalize()`, so body mass (grams) dominates the distances. The
  SVM recipe does normalize — SVMs (and k-means) are distance-based.
- **SVM specs:** linear = `svm_poly(degree = 1, cost = tune())` (or `svm_linear()`); radial = `svm_rbf(cost = tune())`
  (`rbf_sigma` is the other radial parameter); `set_mode("classification")`; `set_engine("kernlab")`.
- **`cost`** = penalty for points inside or on the wrong side of the margin. Large cost → narrow margin, fewer
  support vectors, possible overfitting (radial AUC dropped to ≈0.90 at cost ≈24). Small cost → wide margin; at very
  small cost accuracy collapsed to ≈0.42 (predicting essentially one class). ISLR's budget *C* works the other way.
- **`cost()` default range:** $2^{-10}$ to $2^{5}$ on a log2 scale; `grid_regular(cost(), levels = 5)`.
- **Results to remember:** linear kernel CV ROC AUC ≈0.75 (lab text: "about 0.76"), accuracy ≈0.58–0.63; radial
  kernel CV ROC AUC ≈0.93 (lab text: "about 0.906"), accuracy up to ≈0.88; radial **test ROC AUC = 0.915**; test
  confusion matrix 32/8/7/37 → accuracy ≈0.82.
- **Why radial wins:** the sexes are interleaved across three species clusters (Plot 4), so no straight line separates
  them; the radial boundary forms several islands.
- **Boundary plots:** `extract_fit_engine()` returns the raw kernlab object; `plot()` gives the "SVM classification
  plot" (filled contours of the decision value, 0-contour = boundary, filled symbols = support vectors, axes in
  standardized units because of `step_normalize()`).
- **Accuracy vs AUC:** a model can have high AUC but poor accuracy (radial SVM at tiny cost: AUC ≈0.92, accuracy
  ≈0.42) because AUC only depends on the ranking of predicted probabilities, not the 0.5 threshold.
- **`roc_curve(sex, .pred_female)` / `roc_auc(sex, .pred_female)`:** the probability column must be for the event
  level, which by default is the **first** factor level (`female`).
- **Confusion matrix layout:** rows = Prediction, columns = Truth in `conf_mat()`.
- **`workflow(rec, spec)`** shorthand = `workflow() %>% add_recipe(rec) %>% add_model(spec)`.

---

## Terms

- Unsupervised learning; clustering; *k*-means clustering; number of clusters *k*; centroid; local optimum
- Within-cluster sum of squares (WSS); total sum of squares (TSS); WSS/TSS ratio; elbow method; scree plot
- Euclidean distance; scaling/standardization; `step_normalize()`; `all_predictors()`
- Support vector machine (SVM); support vector classifier; maximal margin classifier; hyperplane; margin; soft margin;
  slack variable; support vectors; decision value/decision function; decision boundary
- Kernel; linear kernel; polynomial kernel; degree; radial (RBF, Gaussian) kernel; `rbf_sigma` / sigma / gamma;
  scale factor; cost (penalty) vs budget *C*; one-versus-one; one-versus-all; multiclass classification
- Binary classification; event level (first factor level); ROC curve; sensitivity; specificity; 1 − specificity; ROC
  AUC (binary estimator); accuracy; confusion matrix; heat map; precision (PPV); NPV
- Palmer penguins: `species`, `island`, `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `sex`,
  `year`; `drop_na()`; stratified sampling
- R packages: `tidymodels`, `tidyclust`, `kernlab` (`ksvm()`), `palmerpenguins`, `ISLR`, `ISLR2`, `tidyverse`,
  `glmnet`, `modeldata`, `corrplot`; `tidymodels_prefer()`
- R functions/arguments: `as_tibble()`, `drop_na()`, `set.seed()`, `initial_split(strata = )`, `training()`,
  `testing()`, `vfold_cv(v = , strata = )`, `ggplot()`, `aes()`, `geom_point()`, `geom_line()`,
  `scale_color_manual(values = )`, `theme_minimal()`, `ylab()`, `xlab()`, `scale_x_continuous(breaks = )`
- tidyclust: `k_means(num_clusters = )`, `num_clusters()`, `tune_cluster()`, `cluster_metric_set()`,
  `sse_within_total`, `sse_total`, `sse_ratio`
- tidymodels: `recipe()` (formula with empty LHS), `workflow()`, `add_recipe()`, `add_model()`, `tune()`,
  `grid_regular(levels = )`, `cost()`, `degree()`, `svm_poly(degree = , cost = )`, `svm_rbf(cost = )`,
  `svm_linear()`, `set_mode("classification")`, `set_engine("kernlab")`, `tune_grid()`, `autoplot()`,
  `collect_metrics()` (columns `.metric`, `mean`, `n`, `std_err`), `filter()`, `select_best()`,
  `finalize_workflow()`, `fit()`, `extract_fit_engine()`, `extract_fit_parsnip()`, `plot()` (kernlab "SVM
  classification plot"), `augment()`, `select()`, `starts_with(".pred")`, `.pred_class`, `.pred_female`,
  `.pred_male`, `roc_curve()`, `roc_auc()`, `conf_mat()`, `autoplot(type = "heatmap")`
