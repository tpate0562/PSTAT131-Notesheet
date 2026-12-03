# Lab 8 (Clustering and SVM): worked walk-through

Source: `source/labs/lab8/lab-8.Rmd` (+ knitted `lab-8.html`).
Code actually run (`final/solutions/labs/code/`): `lab8.R` (the whole lab in order, plus the checks
below) and `lab8_checks.R` (grid-argument checks, re-tuning with the intended grids, and how tidyclust
computes its metrics). R 4.5.3, tidymodels 1.5.0, tidyclust 0.3.2, kernlab 0.9-33.

**Lab 8 has no "Activities" section, and it asks no explicit questions.** Its only open judgement is
the prose claim that the scree plot "would likely lead us to choose anywhere from 2 to 4 clusters". So
this file is a worked walk-through of the k-means and SVM code and outputs. It is organized as
**checkpoint questions** (my own, labelled `[L8 walk-through]`) that cover what an exam could ask about
this lab. The lab's own claims are quoted and checked.

**Cross-check with the .html.** The .html prints only one number, the radial SVM's **test ROC AUC
0.915**; I get **0.919**. I extracted its embedded plots to compare the rest. The scree plot (WSS/TSS
≈ 0.275, 0.128, 0.073, 0.054 for k = 2–5) matches my 0.288, 0.137, 0.080, 0.063. The SVM autoplots
(linear ROC AUC up to about 0.745; radial up to about 0.929, accuracy 0.42 at tiny cost) match. The test
confusion matrix (32 / 8 / 7 / 37) is nearly identical to mine (33 / 8 / 6 / 37). The small differences
come from random k-means starts, kernlab's random σ estimate and Platt-scaling CV, and the tuning grid
(see the trap below).

Setup (from the lab):

```r
penguins <- as_tibble(palmerpenguins::penguins) %>% drop_na()     # 333 penguins
set.seed(3435)
penguin_split <- initial_split(penguins, strata = "species")      # 249 train / 84 test
penguin_train <- training(penguin_split); penguin_test <- testing(penguin_split)
penguin_folds <- vfold_cv(penguin_train, v = 5, strata = "species")
```

---

## Part A: k-means clustering

```r
kmeans_spec <- k_means(num_clusters = tune())
kmeans_rec  <- recipe(~ body_mass_g + bill_length_mm, data = penguin_train)   # no outcome: unsupervised
kmeans_wflow <- workflow(kmeans_rec, kmeans_spec)
clust_num_grid <- grid_regular(num_clusters(), levels = 10)                    # k = 1, ..., 10
kmeans_res <- tune_cluster(kmeans_wflow, penguin_folds, clust_num_grid,
                           metrics = cluster_metric_set(sse_within_total, sse_total, sse_ratio))
```

### A1 [L8 walk-through: k-means setup]

**Q. What is being fit, and why is the recipe written `~ body_mass_g + bill_length_mm`?**

**A.** k-means is **unsupervised**: there is no outcome, so the left side of `~` is empty. The lab
pretends not to know `species` and asks whether two features, body mass and bill length, contain natural
groups. k-means picks K centroids to **minimize the total within-cluster sum of squares**,
Σₖ Σ_{i∈Cₖ} ‖xᵢ - μₖ‖². It alternates two steps until assignments stop changing: (1) assign each point
to its nearest centroid; (2) move each centroid to the mean of its points. The result depends on the
random starting centroids, so set a seed and/or use several starts (`nstart`). K (`num_clusters`) must be
chosen by the user, here by "tuning" over k = 1–10 with `tune_cluster()` (tidyclust's analogue of
`tune_grid()`).

### A2 [L8 walk-through: the three metrics]

**Q. What do `sse_within_total`, `sse_total` and `sse_ratio` measure?**

**A.**
* `sse_within_total` = **WSS** = Σₖ Σ_{i∈Cₖ} ‖xᵢ - μₖ‖², the spread of points around their own cluster
  centroid. Smaller means tighter clusters.
* `sse_total` = **TSS** = Σᵢ ‖xᵢ - x̄‖², the spread around the overall centroid. It does not depend on K
  (about 32.6 million in every row of the output; the raw units are dominated by grams²).
* `sse_ratio` = **WSS / TSS**, the share of total variation *not* explained by the clustering (like
  1 - R²). It is 1 at K = 1 and falls toward 0 as K grows.

With resampling, tidyclust learns the centroids on each fold's analysis set and evaluates the metrics on
the **assessment** set. (Check: fold 1's `sse_total` of 30.27M is about its assessment-set TSS of 29.47M,
not the analysis-set TSS of 132.4M.)

### A3 [L8 walk-through: choosing k; checks the lab's "2 to 4 clusters" claim]

**Q. Using the scree (elbow) plot of WSS/TSS, how many clusters would you choose?**

**A. k = 3** is the clearest elbow. **2–4 is a defensible range**, as the lab says. WSS always goes down
as k goes up (k = n would give WSS = 0), so you cannot just minimize it. You look for the **elbow**,
where adding a cluster stops buying much:

```
k            1      2      3      4      5      7      8      9      10
WSS/TSS    1.000  0.288  0.137  0.080  0.063  0.038  0.025  0.022  0.019
drop         -    0.712  0.151  0.057  0.017  0.025  0.013  0.003  0.003
```

(5-fold means; SE 0.002–0.02. k = 6 is missing; see the trap below.)

Going from 1 to 2 clusters removes 71% of the variation, from 2 to 3 another 15%, and from 3 to 4 only
about 6%. After that the gains are small. The plot bends at k = 3, which happens to match the 3 species,
but in a truly unsupervised problem you would not know that, and 2 or 4 would also be reasonable.

### A4 [L8 walk-through: do the clusters recover species? the scaling trap]

**Q. Fit k = 3 and compare the clusters with the true species. What goes wrong with this recipe?**

**A.** The lab's k-means recipe **does not normalize** the features. Body mass has SD ≈ 809 g; bill
length has SD ≈ 5.5 mm. Euclidean distance is dominated by body mass, so k-means essentially cuts the
penguins into **three body-mass bands** and ignores bill length:

```
UNSCALED (lab recipe), k = 3            centroids: mass 3473 / 4322 / 5447 g, bill 41.2 / 44.2 / 49.3 mm
cluster     Adelie Chinstrap Gentoo
  1             70        36      0
  2             39        15     35
  3              0         0     54     purity (best match) = 0.65

NORMALIZED (add step_normalize), k = 3
cluster     Adelie Chinstrap Gentoo
  1             99         4      1
  2             10        47     31
  3              0         0     57     purity = 0.82
```

Adelie and Chinstrap have the *same* body mass (3,708 vs 3,710 g on average) and differ only in bill
length (38.8 vs 48.6 mm). The unscaled clustering cannot separate them. After `step_normalize()`, bill
length counts equally and the Adelie cluster is nearly pure (99 of 104). **Lesson: always standardize
before distance-based methods** (k-means, hierarchical clustering, KNN, SVM), unless the variables are
already on comparable scales. The lab's statement that the plot shows "three fairly distinct clusters"
is true on the *plotted* axes, but k-means does not see the plot's axis scaling, only raw distances.

### A5 [L8 walk-through: a grid-argument trap]

**Q. Did `tune_cluster()` actually use `clust_num_grid`?**

**A. No.** `tune_cluster(kmeans_wflow, penguin_folds, clust_num_grid, metrics = ...)` passes the grid
**positionally**. In tune/tidyclust the third argument is `...`, so the grid is swallowed and ignored,
with the warning "The `...` are not used in this function but 1 unnamed object was passed". The default
`grid = 10` (a 10-point space-filling grid) is used instead. After rounding to integers this run got 9
distinct k values (1, 2, 3, 4, 5, 7, 8, 9, 10, so no k = 6); the .html's run got 2–10. The fix is to
name it: `tune_cluster(kmeans_wflow, resamples = penguin_folds, grid = clust_num_grid, metrics = ...)`.
With `grid = tibble(num_clusters = 1:10)` you get all ten k values, and the elbow is still at 3
(ratios 1, 0.286, 0.138, 0.075, 0.058, 0.046, 0.032, 0.033, 0.026, 0.022). The same trap affects both
SVM `tune_grid()` calls below.

---

## Part B: Support vector machines (predict `sex` from bill length and body mass)

Training data: 126 female and 123 male, so the classes are balanced. On average males are heavier
(4,554 vs 3,863 g) and have longer bills (45.9 vs 42.2 mm), but the classes overlap heavily because the
species differ so much in size.

```r
svm_rec <- recipe(sex ~ bill_length_mm + body_mass_g, data = penguin_train) %>%
  step_normalize(all_predictors())                      # SVMs are distance-based: scale first
svm_linear_spec <- svm_poly(degree = 1, cost = tune()) %>% set_mode("classification") %>% set_engine("kernlab")
svm_rbf_spec    <- svm_rbf(cost = tune())              %>% set_mode("classification") %>% set_engine("kernlab")
```

### B1 [L8 walk-through: what `cost` does]

**Q. What is `cost`, and what happens as it grows?**

**A.** A support vector classifier finds the separating hyperplane with the **widest margin**, allowing
some points to violate the margin (slack ξᵢ). In kernlab/parsnip, `cost` = **C is the penalty per unit
of violation**: minimize ½‖β‖² + C Σ ξᵢ.
* **Large cost**: violations are expensive, so the margin is narrow, there are few support vectors, and
  the boundary hugs the training data: **low bias, high variance**.
* **Small cost**: the margin is wide, many points are support vectors, and the boundary is smoother:
  **high bias, low variance**.
* **Trap:** in **ISLR**, C is a **budget** for violations, so it works the *opposite* way (a large
  budget means a wide margin). Here `cost()` from dials is on a **log2 scale**, range [-10, 5], i.e.
  0.00098 to 32.

Only the **support vectors** (points on or inside the margin, or misclassified) determine the boundary.

### B2 [L8 walk-through: linear kernel results; checks the lab's "about 0.76"]

**Q. How well does a linear kernel separate the sexes, and why?**

**A. Poorly.** The best CV **ROC AUC is about 0.745**, the .html's own plot shows the same (the prose
says "about 0.76"), and CV accuracy is only about **0.58–0.61**. The final linear model (cost 9.2) has
**training error 0.418**, with 180 of 249 training points as support vectors: the margin is so wide it
swallows most of the data. On the test set: ROC AUC 0.757, accuracy 0.583.

```
cost      0.0011  0.0044  0.0135  0.049  0.143  0.407  1.20   3.29   9.20   31.4
accuracy  0.422   0.603   0.606   0.599  0.586  0.582  0.578  0.578  0.578  0.578
roc_auc   0.737   0.737   0.737   0.737  0.742  0.744  0.745  0.745  0.745  0.745
```

(With the intended `grid = grid_regular(cost(), levels = 5)`: ROC AUC 0.737, 0.737, 0.744, 0.744,
0.745, the same conclusion.)

Why: sex is **species-dependent**. Within each species, males are bigger and have longer bills, but a
female Gentoo outweighs a male Adelie. In the (bill length, mass) plane, the "male" region is three
separate pieces (one per species cluster), and **no single straight line** can split them. The kernlab
`plot()` of the linear fit shows a straight boundary through the middle of the cloud, with filled
support vectors on both sides.

Code note: `svm_poly(degree = 1)` gives a linear kernel; `svm_linear()` is the direct alternative.
**With a correctly named `grid =`, the lab's `grid_regular(cost(), degree(), levels = 5)` would throw an
error**, "The provided grid has 1 parameter column (`degree`) that has not been marked for tuning",
because `degree` is fixed at 1. It only "ran" in the lab because the positional grid was ignored (A5),
so tune used its default 10-point grid. That is why the costs in the table above (and in the .html's
autoplot) are irregular.

### B3 [L8 walk-through: radial kernel results; checks the lab's "about 0.906"]

**Q. Why does the radial kernel do so much better, and how does `cost` behave?**

**A.** The radial (Gaussian) kernel K(x, x') = exp(-σ‖x - x'‖²) lets the boundary curve and even enclose
separate regions. It can draw a different male/female cutoff inside each species cluster. kernlab picks
σ automatically (`sigest`; σ ≈ 1.60 here) because `rbf_sigma` was not tuned.

```
cost      0.0012  0.0048  0.0147  0.057  0.154  0.440  1.10   2.93   9.34   31.0
accuracy  0.422   0.422   0.422   0.783  0.876  0.864  0.863  0.851  0.832  0.832
roc_auc   0.911   0.909   0.919   0.921  0.930  0.921  0.928  0.917  0.904  0.889
best (roc_auc): cost = 0.154 -> CV ROC AUC 0.930 (SE 0.009), accuracy 0.876; 177 support vectors; training error 0.129
```

The .html's plot peaks at about 0.929; its text says "about 0.906", which looks like it came from a
different run. Either way it is much better than linear (0.745).

* **Cost too large** (9–31): ROC AUC falls to 0.89. The boundary wraps around individual training points,
  which is **overfitting**.
* **Cost tiny** (≤ 0.015): **accuracy 0.42 but ROC AUC 0.91**. The predicted class comes from the
  *sign* of the SVM decision function, and with almost no penalty its offset b is badly placed, so the
  labels are mostly wrong. The class probabilities come from a separately fitted logistic (Platt)
  calibration of the decision values, which still **rank** penguins well. Accuracy depends on the
  cutoff; AUC depends only on the ranking, so the two metrics can disagree sharply.

The kernlab `plot()` of the radial fit shows curved, island-like decision regions instead of a straight
line.

### B4 [L8 walk-through: test-set performance]

**Q. How does the final radial SVM do on the test set?**

**A. Test ROC AUC = 0.919** (.html 0.915), close to the CV estimate of 0.93, so it generalizes well.
**Accuracy 0.833**; `female` is the first factor level, so it is the "event":

```
          Truth
Prediction female male          (.html: 32 / 8 / 7 / 37)
    female     33    8
    male        6   37
sensitivity (female) = 33/39 = 0.846   specificity (male) = 37/45 = 0.822
```

The ROC curve (`roc_curve(sex, .pred_female)`) bows well toward the top-left corner. The radial kernel
roughly halves the error rate of the linear one (accuracy 0.83 vs 0.58 on test).

### B5 [L8 walk-through: how to improve]

**Q. Given the explanation in B2, what single change would help most?**

**A. Add `species` as a predictor**, so the model can use a different size threshold for each species.
The radial SVM with `species` dummies (same cost, 5-fold CV) reaches **ROC AUC 0.964 and accuracy 0.90**,
up from 0.930 / 0.876. Other options: tune `rbf_sigma` together with `cost` (e.g.
`grid_regular(cost(), rbf_sigma(), levels = 5)` with `grid =` named); add bill depth and flipper length;
or select by `roc_auc` explicitly (`select_best(res, metric = "roc_auc")`, since newer tune warns when
no metric is given).

---

## Key takeaways

* **k-means** (`tidyclust::k_means(num_clusters = )`): unsupervised, so the recipe is `recipe(~ x1 + x2)`.
  It minimizes WSS by alternating assignment and centroid steps, and is **random**, so set a seed or use
  `nstart`. Tune with `tune_cluster()` and `cluster_metric_set(sse_within_total, sse_total, sse_ratio)`.
  WSS/TSS always falls with K: **choose K at the elbow** of the scree plot (k = 3 here; 2–4 is
  reasonable). `extract_centroids()`, `extract_cluster_assignment()`, and `predict()` assign new points to
  the nearest centroid.
* **Scale before any distance-based method.** Unscaled body mass (SD 809) swamped bill length (SD 5.5);
  normalizing raised species purity from 0.65 to 0.82.
* **Pass grids by name.** `tune_grid(wf, folds, my_grid)` and `tune_cluster(wf, folds, my_grid)` silently
  ignore `my_grid` (it goes to `...`) and use the default `grid = 10`. Write `grid = my_grid`. A grid
  column for a parameter that is not marked `tune()` is an error.
* **SVM**: `svm_poly(degree = 1)` or `svm_linear()` for a linear kernel, `svm_rbf()` for radial, engine
  `kernlab`. `cost` is the **penalty** on margin violations (large means narrow margin and high
  variance), the opposite of ISLR's budget C. `rbf_sigma` sets how local the radial kernel is (kernlab
  estimates it if it is not tuned). Only support vectors define the boundary. `cost()` uses a log2
  scale.
* **Linear vs nonlinear boundaries**: when classes form several separate regions (sex across three
  species), a linear SVM fails (AUC 0.75) and a radial kernel succeeds (AUC 0.92–0.93). Adding the
  variable that explains the regions (species) helps even more.
* **Accuracy and ROC AUC can disagree**: SVM class labels come from the sign of the decision function,
  and probabilities come from Platt scaling. A tiny cost gave accuracy 0.42 with AUC 0.91.
* **Binary yardstick conventions**: the first factor level (`female`) is the event, so use
  `roc_auc(sex, .pred_female)`, and sensitivity refers to female.
