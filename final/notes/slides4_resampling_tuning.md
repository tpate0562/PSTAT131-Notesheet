# Slide Set 4 — Resampling Methods (Resampling, Model Tuning and Comparison)

- **Source:** `source/slides/Slide Set 4 - Resampling Model Tuning and Comparison.pdf`
- **What it is:** PSTAT 131/231 lecture slides, Week 6 (post-midterm material). Title slide reads "Resampling Methods". Image-only PDF; every page rendered to `work/render/slides4/pNNN.png` and inspected visually.
- **Page count:** 35 slides.
- **Main topics:**
  - Model assessment vs. model selection; generalization performance; training / validation / test split.
  - Validation set approach (polynomial regression on `Auto`: `mpg ~ horsepower`), its drawbacks (high variability, wasted data, overestimated test MSE).
  - Cross-validation: $k$-fold CV and LOOCV (formulas, algorithms, bias–variance trade-off of the choice of $k$), CV vs true test MSE, CV for classification.
  - Stratified sampling / stratified CV; class imbalance: undersampling vs oversampling with the themis package (`step_upsample()`, `step_downsample()`, SMOTE, …).
  - Bootstrap: sampling with replacement, out-of-bag observations, bootstrap standard error $\text{SE}_B(\hat\alpha)$, bootstrap vs true sampling distribution.
  - tidymodels code on the slides: `initial_split()`, `training()`, `testing()`, `validation_split()`, themis recipe steps. (Despite the file name, the slides contain no `tune()`/`tune_grid()` code; tuning code is in Labs 4–6.)

Tag convention: `[S4.n]` = Slide Set 4, slide (PDF page) n.

---

## 1. Title and motivation (slides 1–5)

### [S4.1] Title slide
- "Resampling Methods", PSTAT 131/231.

### [S4.2] "So far in 131/231…"
- Methods seen so far:
  - **Regression:** linear regression, KNN (KNN regression).
  - **Classification:** logistic regression, LDA/QDA, KNN.
- Key message: **"There is no 'best' method for all data sets."** (No-free-lunch idea: which method wins depends on the data set, so we need a data-driven way to choose.)

### [S4.3] "Today…"
- For a *specific* data set and learning task:
  1. **What method/model should we use?** (→ model selection)
  2. **How can we assess the performance of that method/model?** (→ model assessment)

### [S4.4] Model assessment & selection — what performance?
- Question: what *performance* of a model are we actually assessing?
- **Generalization performance** of a learning method = **its prediction capability on independent test data** ("prediction capability" underlined: we care about predicting *new* data, not fitting the training data).
  - **Regression:** test mean squared error (test MSE), test mean absolute error (MAE), …
    - $\text{MSE}_{\text{test}} = \frac{1}{n_{\text{test}}}\sum_{i \in \text{test}} (y_i - \hat f(x_i))^2$; $\text{MAE}_{\text{test}} = \frac{1}{n_{\text{test}}}\sum_{i\in\text{test}} |y_i - \hat f(x_i)|$, where $\hat f$ is fit on training data only.
  - **Classification:** test error rate, test TPR (true positive rate / sensitivity), test FPR (false positive rate = 1 − specificity), …
    - Test error rate $= \frac{1}{n_{\text{test}}}\sum_{i\in\text{test}} I(y_i \neq \hat y_i)$.

### [S4.5] Two separate (yet related) goals
- **Model selection:** *selecting the best model from different models* (e.g., choosing among model types, or choosing a tuning parameter value such as the polynomial degree $d$, $k$ in KNN, $\lambda$ in ridge/lasso).
- **Model assessment:** *estimating the generalization performance of a model* (having chosen a final model, estimate its test error).
- For **model selection**, we need to assess the performance of **each model considered**.
- Having selected a **final model**, we need to assess **its generalization performance** (on data never used for fitting or selecting).

---

## 2. Validation set approach (slides 6–12)

### [S4.6] Validation set approach — three-way split
- Figure: a horizontal bar split into **Training** (blue, ~50%), **Validation** (green, ~25%), **Test** (pink, ~25%).
- **Training:** used to **fit the models**.
- **Validation:** used to **estimate prediction error for model selection** (compare candidate models / tuning values).
- **Test:** used to **assess the generalization performance of the selected model** (touched only once, at the very end).

### [S4.7] Validation set approach — two equivalent diagrams
- Left diagram: **All Data** → three children: **Training**, **Validation**, **Testing** (one three-way split).
- Right diagram (the tidymodels way): **All Data** → **Not Testing** and **Testing**; then **Not Testing** → **Partition** → **Training** and **Validation**.
  - I.e., first split off the test set; then partition the remaining ("not testing") data into a training set and a validation set.

### [S4.8] The idea of resampling
- Figure: a single blue box "Whole dataset".
- **Resampling:** *fit the **same** statistical method **multiple times** using **different subsets** of the data.*
- **Cross-validation:** ***hold out*** *a subset of the training observations from the fitting process, and apply the learned model to those held-out observations* (used to estimate test error → model assessment/selection).
- **Bootstrap:** *a much more general statistical method of measuring accuracy of sample estimates by **random sampling with replacement*** (e.g., standard errors, confidence intervals of an estimator).

### [S4.9] A polynomial regression example (Auto data)
- Model:
  $$\text{mpg} = \beta_0 + \beta_1\,\text{horsepower} + \beta_2\,\text{horsepower}^2 + \dots + \beta_d\,\text{horsepower}^d + \varepsilon$$
  - $\text{mpg}$ = miles per gallon (response), $\text{horsepower}$ = predictor, $\beta_j$ = coefficients, $d$ = polynomial degree, $\varepsilon$ = random error.
  - Still a *linear* model (linear in the $\beta$'s), fit by least squares.
- Plot: scatter of Miles per gallon (y-axis, ~10–50) vs Horsepower (x-axis, ~50–230) for the `Auto` data, with three fitted curves:
  - **Linear** (orange): straight decreasing line, underfits the curvature (too high in the middle, too low at both ends).
  - **Degree 2** (blue): smooth convex curve that follows the curved trend well.
  - **Degree 5** (green): wiggly; bends down at low horsepower (~50) and shoots upward at the right edge (horsepower > 200) — sign of overfitting/high variance at the boundaries.
- **Model selection here = select the best value of $d$, the degree of the polynomial.**

### [S4.10] A validation set approach (procedure)
- Same model formula; bar diagram Training | Validation | Test.
- Procedure:
  1. **Fit the polynomial regression (with $d = 1, 2, \dots$) on the training set.**
  2. **Compute MSE on the validation set** for each $d$; choose the $d$ with smallest validation MSE.
  - (Then assess the chosen model on the test set.)

### [S4.11] A validation set approach — results and drawbacks
- **Left plot:** Mean Squared Error (y-axis, 16–28) vs Degree of Polynomial (x-axis, 1–10), one random split (red points/line). Validation MSE ≈ 23.5 at $d=1$, drops sharply to ≈ 19 at $d=2$, ≈ 19.3 at $d=3,4$, then slowly declines to ≈ 18.4 for $d = 7$–10. Takeaway: quadratic is much better than linear; higher degrees give little improvement.
- **Right plot:** the same validation MSE curves for **10 different random training/validation splits** (10 colored lines). All share the same shape (big drop from $d=1$ to $d=2$), but the **levels vary widely** (from ≈ 15–16 up to ≈ 23–25 at $d \ge 2$), and the curves disagree on which $d > 2$ is best.
- **Drawbacks of the validation set approach:**
  1. **The estimate of the test MSE is highly variable** — it largely depends on which observations land in the training vs. validation split.
  2. **"Waste" of data** — only the training data are used to fit the model (the validation observations are not used for fitting).
     - Statistical methods tend to perform worse when trained on fewer observations, so this can **potentially lead to an *overestimate* of the test MSE for the model fit on the entire data set**.

### [S4.12] Validation split in tidymodels (diagram annotated with code)
- Diagram: All Data → Not Testing / Testing; Not Testing → Partition → Training / Validation, each step annotated with R code:
```r
set.seed(3435)
Auto_split <- initial_split(Auto, strata = mpg, prop = 0.7)   # 70% "not testing", 30% testing
Auto_train <- training(Auto_split)                            # the "Not Testing" part
Auto_test  <- testing(Auto_split)                             # the "Testing" part
Auto_valid <- validation_split(Auto_train, prop = .75,        # partition Auto_train:
                               strata = mpg)                  # 75% training / 25% validation
```
- `set.seed(3435)`: makes the random split reproducible.
- `initial_split(data, strata =, prop =)` (rsample): creates a random train/test split object; `prop = 0.7` = proportion kept for training ("not testing"); `strata = mpg` = stratified sampling on the outcome (for a numeric outcome, rsample bins it into quartiles and samples within each bin) so training and test have similar `mpg` distributions.
- `training(split)` / `testing(split)`: extract the two data frames from the split object.
- `validation_split(data, prop =, strata =)`: makes a single training/validation resample (an `rset` with one split) from the training data; `prop = .75` → 75% of `Auto_train` used for fitting, 25% for validation. (In newer rsample this is superseded by `initial_validation_split()`, but the slide uses `validation_split()`.)

---

## 3. Resampling in general and $k$-fold cross-validation (slides 13–17)

### [S4.13] Resampling methods (in general) — tidymodels vocabulary
- Diagram: **All Data** → **Training** and **Testing**. The **Training** set is then resampled into **Resample 1, Resample 2, …, Resample $B$**; each resample is split into an **Analysis** set and an **Assessment** set.
- Vocabulary (tidymodels / rsample):
  - **Analysis set** = the part of a resample used to **fit** the model (plays the role of a training set inside the resample).
  - **Assessment set** = the part of a resample used to **evaluate** the fitted model (plays the role of a validation set).
  - $B$ = number of resamples (e.g., $B = k$ folds in $k$-fold CV, or $B$ bootstrap samples).
- The **test set is never resampled**; it is set aside and used once at the end.

### [S4.14] $K$-fold cross-validation ($k = 3$) — illustration
- 30 observations (numbered 1–30 in a 5×6 grid) are **randomly assigned** to 3 folds (colors green / orange / blue), 10 observations each.
  - Green fold: {1, 3, 12, 14, 15, 17, 19, 21, 24, 30}; orange fold: {2, 4, 7, 10, 11, 18, 22, 23, 25, 27}; blue fold: {5, 6, 8, 9, 13, 16, 20, 26, 28, 29}.
- **Fold 1 iteration:** "Model fit using" the 20 orange + blue observations; "Estimate performance using" the 10 green observations.
- **Fold 2 iteration:** fit using green + blue; estimate performance using orange.
- **Fold 3 iteration:** fit using green + orange; estimate performance using blue.
- Every observation is used for assessment **exactly once** and for fitting $k-1 = 2$ times.

### [S4.15] $K$-fold cross-validation — algorithm and formula
**For each model** (each candidate model / tuning value):
1. **Randomly divide the data into $k$ groups (or *folds*) of (roughly) equal sizes.**
2. **Hold out the 1st fold as the validation set, and fit the model on the remaining $k-1$ folds** (as if they were the training set).
3. **Compute $\text{MSE}_1$ on the observations in the held-out fold.**
4. **Repeat steps 2–3 $k$ times; each time a different fold is treated as the validation set** → $\text{MSE}_1, \text{MSE}_2, \dots, \text{MSE}_k$.
5. **The $k$-fold CV estimate of test MSE:**
$$\boxed{\text{CV}_{(k)} = \frac{1}{k}\sum_{i=1}^{k} \text{MSE}_i}$$
- $\text{MSE}_i = \frac{1}{n_i}\sum_{j \in \text{fold } i}(y_j - \hat y_j^{(-i)})^2$ where $n_i \approx n/k$ is the size of fold $i$ and $\hat y_j^{(-i)}$ is the prediction from the model fit **without** fold $i$.
- Then pick the model / tuning value with the smallest $\text{CV}_{(k)}$.

### [S4.16] $K$-fold cross-validation ($k = 5$) — cubic regression example
- Example model (cubic regression): $\text{mpg} = \beta_0 + \beta_1\,\text{horsepower} + \beta_2\,\text{horsepower}^2 + \beta_3\,\text{horsepower}^3 + \varepsilon$.
- Figure: 5 rows of 5 blocks; in row $i$ the $i$-th block is green (held-out validation fold) and the other 4 are blue (training). Row $i$ produces $\text{MSE}_i$.
$$\text{CV}_{(5)} = \frac{1}{k}\sum_{i=1}^{5}\text{MSE}_i \quad (k=5).$$

### [S4.17] Validation set vs. 10-fold cross-validation (Auto data, MSE vs degree)
- **Left: "validation set approach"** — MSE (16–28) vs Degree of Polynomial (1–10) for 10 random splits (same as [S4.11]): curves spread widely (≈15–25 at $d \ge 2$).
- **Right: "10-fold CV"** — 10-fold CV estimates for **several (about nine) different random fold assignments** (colored lines): the curves almost **coincide**: ≈ 24 at $d=1$, ≈ 19.3 at $d=2$, flat ≈ 19 from $d=2$ to $d=9$, slight variation at $d = 10$ (one curve up to ≈ 21).
- **Takeaway:** $k$-fold CV gives a **much less variable** estimate of test MSE than the validation set approach (and uses more data to fit), and all versions agree that quadratic ($d=2$) is a big improvement over linear while higher degrees add little.

---

## 4. LOOCV and how CV estimates compare with the true test MSE (slides 18–20)

### [S4.18] LOOCV (Leave-One-Out Cross-Validation)
- **LOOCV = $K$-fold CV with $k = n$** (each fold is a single observation).
- Left figure: $n$ rows of red ("Train") boxes; in row $i$, box $i$ is yellow ("Test"). Right figure (ISLR style): the full data $1, 2, 3, \dots, n$ split $n$ times; split $i$ holds out only observation $i$ (orange/tan) and trains on the other $n-1$ (blue).
- LOOCV estimate (standard ISLR formula, implied by $k=n$ in [S4.15]):
$$\text{CV}_{(n)} = \frac{1}{n}\sum_{i=1}^{n}\text{MSE}_i, \qquad \text{MSE}_i = (y_i - \hat y_i^{(-i)})^2,$$
  where $\hat y_i^{(-i)}$ is the prediction for observation $i$ from the model fit on the other $n-1$ observations.
- Properties (standard, also implied by the next slides): no randomness in the splits (the result is the same every time); requires fitting the model $n$ times (computationally expensive for large $n$; for least-squares linear/polynomial regression there is a shortcut $\text{CV}_{(n)} = \frac1n\sum_i\left(\frac{y_i-\hat y_i}{1-h_i}\right)^2$ with leverage $h_i$ — ISLR fact, not on the slide).

### [S4.19] LOOCV vs 10-fold CV (Auto data)
- **Left: "LOOCV"** — a single blue curve (LOOCV is deterministic, so only one curve): MSE ≈ 24.2 at $d=1$, ≈ 19.2 at $d=2$, ≈ 19.3–19.4 at $d=3,4$, ≈ 19.0 at $d=5,6$, minimum ≈ 18.8 at $d=7$, ≈ 18.9–19.0 at $d=8,9$, ≈ 19.5 at $d=10$.
- **Right: "10-fold CV"** — several runs with different random folds, all very close to each other and to the LOOCV curve.
- **Takeaway:** 10-fold CV gives nearly the same answer as LOOCV while needing only 10 model fits instead of $n$; both clearly favor $d \ge 2$ over $d = 1$.

### [S4.20] CV estimates vs. the true test MSE (simulated examples, ISLR Fig. 5.6)
- Three panels, each: Mean Squared Error (y) vs **Flexibility** (x, log scale, ≈ 2 to ≈ 30 degrees of freedom, e.g., of a smoothing spline). Curves:
  - **Blue solid = True test MSE.**
  - **Black dashed = LOOCV estimate of test MSE.**
  - **Orange solid = 10-fold CV estimate of test MSE.**
  - Crosses (×) mark the **minimum** of each curve.
- **Left panel** (y 0–3): true test MSE is U-shaped with minimum ≈ 1.1 at flexibility ≈ 5–6; the CV curves are U-shaped too but **sit below** the true curve (minimum ≈ 0.75 at flexibility ≈ 8–9). They underestimate the level, but their minimum is near the right flexibility.
- **Middle panel** (y 0–3): true test MSE is flat (≈ 1.05) for low flexibility, rising for high flexibility; CV curves track it well at low flexibility; minima at ≈ 3 (true) vs ≈ 5 (CV). All curves blow up at high flexibility.
- **Right panel** (y 0–20): true MSE starts ≈ 19 at flexibility 2, falls steeply to ≈ 1–2 by flexibility ≈ 6–10, then flat/slight rise; the CV curves (start ≈ 15.5) follow the true curve very closely; minima all ≈ 10.
- **Key messages:**
  - **Model assessment focuses on the actual estimated test MSE** (the *level* of the curve: how big is the error?).
  - **Model selection depends on the minimum point in the estimated test MSE curve** (the *location* of the minimum: which flexibility is best?).
  - Even when CV misestimates the level of the test MSE (left panel), it usually identifies roughly the correct level of flexibility (the minimizer) — so CV can be good for selection even when it is imperfect for assessment.

---

## 5. Choosing $k$; CV for classification (slides 21–23)

### [S4.21] Bias–variance trade-off for $k$-fold CV
- Question: **what value of $k$ should we use in CV?**
- In estimating test MSE:
  - **Large value of $k$: smaller *bias*.** Each training set has $n(k-1)/k$ observations, close to the full $n$, so the fitted models are nearly as good as the model fit on all data → little (pessimistic) bias. LOOCV ($k=n$) is approximately unbiased.
  - **Small value of $k$: smaller *variance*.** With large $k$ the $k$ fitted models are trained on almost identical data, so their errors are highly (positively) correlated and the average of highly correlated quantities has high variance; small $k$ → less overlap → less correlated → lower variance. (Also: small $k$ is computationally cheaper.)
  - The validation set approach (≈ one split, half the data) is the extreme of high bias (overestimates test error) and high variability.
- **Typically, one uses $k = 5$ or $k = 10$** — *shown empirically to yield test MSE estimates that achieve a good bias–variance trade-off.*
- Summary table (from slide + ISLR §5.1.4):

| Method | Training size per fit | Bias of test-error estimate | Variance of estimate | # fits |
|---|---|---|---|---|
| Validation set | ~ $n/2$ (or chosen prop) | high (overestimates) | high (depends on split) | 1 |
| $k$-fold, $k=5,10$ | $n(k-1)/k$ | intermediate | intermediate | $k$ |
| LOOCV ($k=n$) | $n-1$ | lowest (≈ unbiased) | highest among CV | $n$ |

### [S4.22] $K$-fold CV for classification problems
- Same 5-fold diagram (green = held-out fold, blue = training folds), but each fold produces an **error rate** $\text{Err}_i$ instead of an MSE:
$$\text{CV}_{(5)} = \frac{1}{k}\sum_{i=1}^{5}\text{Err}_i, \qquad \text{Err}_i = \frac{1}{n_i}\sum_{j \in \text{fold } i} I\big(y_j \ne \hat y_j\big)$$
  - $\text{Err}_i$ = misclassification rate on the $i$-th held-out fold; $I(\cdot)$ = indicator; $n_i$ = number of observations in fold $i$.
  - General $k$: $\text{CV}_{(k)} = \frac1k\sum_{i=1}^k \text{Err}_i$; for LOOCV $\text{CV}_{(n)} = \frac1n\sum_{i=1}^n \text{Err}_i$ with $\text{Err}_i = I(y_i \ne \hat y_i)$.
  - Any other metric (accuracy, ROC AUC, …) can be averaged across folds the same way.

### [S4.23] CV for classification problems (ISLR Fig. 5.8 — simulated 2-class data)
- Legend: **test error rate** (gold/orange), **training error rate** (light blue), **10-fold CV estimate of test error rate** (black). × marks the minima.
- **Left plot:** Error Rate (0.12–0.20) vs **Order of Polynomials Used** (1–10) in **logistic regression** with polynomial terms of the predictors.
  - Training error (blue) generally decreases with flexibility (≈ 0.20 → ≈ 0.13 at order 4; bumps up to 0.15 at order 6, then down to ≈ 0.12 at order 10) — training error is not a reliable guide.
  - True test error (gold): ≈ 0.20 at orders 1–2, minimum ≈ 0.16 at **order 3**, flat ≈ 0.162 to order 6, then rises to ≈ 0.19 at order 10.
  - 10-fold CV (black): ≈ 0.205 at order 1, minimum ≈ 0.145 at **order 4**, rises to ≈ 0.195 at order 10. CV underestimates the test error somewhat but picks a model close to the best (order 4 vs. true best order 3).
- **Right plot:** Error Rate vs **$1/K$** (log scale, 0.01 → 1.00) for the **KNN classifier** ($K$ = number of neighbors; larger $1/K$ = smaller $K$ = more flexible).
  - Training error (blue) keeps decreasing as $1/K$ increases (goes to 0 at $K=1$; falls off the bottom of the plot after $1/K \approx 0.07$).
  - Test error (gold): U-shaped, minimum ≈ 0.135 near $1/K \approx 0.09$ ($K \approx 11$), rises to ≈ 0.17 at $1/K = 1$.
  - 10-fold CV (black): U-shaped, minimum ≈ 0.12 at $1/K \approx 0.12$ ($K \approx 8$), rising to ≈ 0.13 at $1/K = 1$.
- **Takeaway:** training error keeps decreasing with flexibility (useless for selection); the CV error curve has the U-shape of the test error and its minimum is close to the test-error minimum, even if CV underestimates the level.

---

## 6. Stratified sampling, stratified CV, class imbalance (slides 24–29)

### [S4.24] Stratified sampling (picture)
- **Population** of 12 people in 3 groups (strata) shown by color: white {1, 10, 12}, dark/black {2, 4, 6, 7, 8, 11}, light gray {3, 5, 9}.
- The **Sample** is drawn by sampling **within each stratum** in proportion to its size: 1 white (10), 2 dark (2, 8), 1 gray (5) → sample {2, 10, 8, 5}.
- **Stratified sampling:** divide the population into homogeneous subgroups (strata) and randomly sample within each stratum so that the sample preserves the strata proportions (here 3 : 6 : 3 → 1 : 2 : 1).
- In tidymodels this is the `strata =` argument of `initial_split()`, `vfold_cv()`, `bootstraps()`, `validation_split()`.

### [S4.25] 5-fold CV vs 5-fold *stratified* CV
- **Top: "Example of 5 fold Cross Validation":** five columns (Round 1 … Round 5), each with folds 1–5; in round $i$, fold $i$ is highlighted (yellow) as the held-out fold; the others (light blue) are used for training.
- **Bottom: "Example of 5 folds Stratified Cross Validation":** "Class Distributions" panel shows an imbalanced outcome, **M** (tall blue bar, majority) vs **F** (short pink bar, minority). In Rounds 1–5, **every fold contains the same M:F ratio** as the full data (each fold shows a tall blue and short pink bar); in round $i$ fold $i$ is held out (yellow).
- **Stratified $k$-fold CV:** folds are formed so that each fold has (approximately) the same class proportions as the whole data set. Important for imbalanced classification so no fold is missing the minority class and the fold-wise error estimates are less variable. (For a numeric outcome, rsample stratifies on quantile bins.)

### [S4.26] Class imbalance: undersampling vs oversampling
- Top bar chart (ggplot): `count` (0–50) by `class` a–e: **a = 10, b = 20, c = 30, d = 40, e = 50** → imbalanced classes.
- **Undersampling** (left diagram): original data set = small orange minority class + large blue majority class; take **samples of the majority class** (a random subset) so it is about the size of the minority class → balanced but smaller data set (throws information away).
- **Oversampling** (right diagram): original data set = large blue majority + small orange minority; make **copies of the minority class** (sample with replacement / replicate) until it matches the majority size → balanced, larger data set (risk of overfitting to duplicated points).

### [S4.27] themis package (https://themis.tidymodels.org/) — recipe steps for imbalance
- Table of themis recipe steps (name — function — multi-class support):
  | name | function | Multi-class |
  |---|---|---|
  | Random minority over-sampling with replacement | `step_upsample()` | ✓ |
  | Synthetic Minority Over-sampling Technique (SMOTE) | `step_smote()` | ✓ |
  | Borderline SMOTE-1 | `step_bsmote(method = 1)` | ✓ |
  | Borderline SMOTE-2 | `step_bsmote(method = 2)` | ✓ |
  | Adaptive synthetic sampling approach for imbalanced learning (ADASYN) | `step_adasyn()` | ✓ |
  | Generation of synthetic data by Randomly Over Sampling Examples (ROSE) | `step_rose()` | (no check mark: binary only) |
- Code (upsample to full balance):
```r
recipe(~., example_data) %>%
  step_upsample(class, over_ratio = 1) %>%   # upsample every minority class to the majority count
  prep() %>%                                 # estimate the recipe (decide how many rows to replicate)
  bake(new_data = NULL) %>%                  # return the processed TRAINING data
  ggplot(aes(class)) +
  geom_bar()
```
- Result bar chart: all 5 classes a–e have **count = 50** (= majority class size).
- `step_upsample(var, over_ratio =)`: randomly replicates rows of minority classes (sampling with replacement). `over_ratio` = desired ratio of the number of minority rows to the number of majority rows; `over_ratio = 1` → every class is brought up to the majority count.
- `prep()` trains the recipe on the training data; `bake(new_data = NULL)` returns the preprocessed training data. Note: subsampling steps like `step_upsample()` have `skip = TRUE` by default, so they are applied **only to the training data** (not to new/test data when baked with new data) — never upsample the test set.
- (`step_downsample()` is the corresponding undersampling step in themis; SMOTE creates *synthetic* minority points by interpolating between a minority point and its nearest minority neighbors rather than copying.)

### [S4.28] themis with `over_ratio = 0.5`
```r
recipe(~., example_data) %>%
  step_upsample(class, over_ratio = 0.5) %>%
  prep() %>%
  bake(new_data = NULL) %>%
  ggplot(aes(class)) +
  geom_bar()
```
- Result: **a = 25, b = 25, c = 30, d = 40, e = 50**. With majority count 50 and `over_ratio = 0.5`, every class with fewer than $0.5 \times 50 = 25$ rows is upsampled to 25 (a: 10 → 25, b: 20 → 25); classes already above 25 (c, d, e) are unchanged.
- Rule: target minimum count $= \text{over\_ratio} \times (\text{majority count})$.

### [S4.29] themis undersampling steps
- Table (name — function — Multi-class — `under_ratio` argument):
  | name | function | Multi-class | under_ratio |
  |---|---|---|---|
  | Random majority under-sampling with replacement | `step_downsample()` | ✓ | ✓ |
  | NearMiss-1 | `step_nearmiss()` | ✓ | ✓ |
  | Extraction of majority-minority Tomek links | `step_tomek()` | | |
- Code:
```r
recipe(~., example_data) %>%
  step_downsample(class, under_ratio = 1) %>%   # shrink every class down to the minority count
  prep() %>%
  bake(new_data = NULL) %>%
  ggplot(aes(class)) +
  geom_bar()
```
- Result bar chart: all 5 classes a–e have **count = 10** (= size of the smallest class, a).
- `step_downsample(var, under_ratio =)`: randomly removes rows of the majority classes. `under_ratio` = ratio of the majority-to-minority frequencies after downsampling; `under_ratio = 1` → every class reduced to the minority count (10). (E.g., `under_ratio = 2` would cap each class at $2 \times 10 = 20$.)
- NearMiss-1 removes majority points based on distance to minority points; Tomek links removes majority points that form "Tomek link" pairs (nearest neighbors of opposite classes) — only the names appear on the slide.
- Trade-off: downsampling discards data (higher variance, info lost) but is fast; upsampling keeps all data but duplicates minority points (risk of overfitting).

---

## 7. The bootstrap and summary (slides 30–35)

### [S4.30] Bootstrap — setup
- **A very general and powerful statistical tool to assess statistical accuracy** (e.g., standard error of an estimator).
- Suppose we want to estimate an **unknown parameter $\alpha$**,
- using data $Z_1 = (X_1, Y_1), \dots, Z_n = (X_n, Y_n)$ (the $n$ observed pairs),
- and we have an **estimate $\hat\alpha(Z_1, Z_2, \dots, Z_n)$** (a statistic computed from the sample).
- **How can we quantify the standard deviation of $\hat\alpha$** (its standard error)?
- (Context, ISLR §5.2: $\alpha$ is the fraction of money invested in asset $X$ vs $Y$ that minimizes the portfolio risk $\text{Var}(\alpha X + (1-\alpha)Y)$; $\alpha = \frac{\sigma_Y^2 - \sigma_{XY}}{\sigma_X^2 + \sigma_Y^2 - 2\sigma_{XY}}$, estimated by plugging in sample variances/covariance. The slides do not show this formula, only the $\alpha$ notation; true $\alpha = 0.6$ in the simulation shown on [S4.34].)

### [S4.31] Bootstrap — the ideal (population) version
- **Ideally, if we had unlimited observations from the true population of $(X, Y)$:**
  - We could generate, say, **1000 sets of training data, each containing 100 pairs of observations $(X, Y)$.**
  - On the **$r$-th training set** we get an estimate $\hat\alpha_r$.
  - So in total we have $\hat\alpha_1, \hat\alpha_2, \dots, \hat\alpha_{1000}$.
  - The standard deviation of these estimates:
$$\sqrt{\frac{1}{1000-1}\sum_{r=1}^{1000}(\hat\alpha_r - \bar\alpha)^2} = 0.083, \qquad \bar\alpha = \frac{1}{1000}\sum_{r=1}^{1000}\hat\alpha_r.$$
  - So $\text{SD}(\hat\alpha) \approx 0.083$ in this (simulated) example — the "true" standard error, obtainable only because we can simulate from the population.

### [S4.32] Bootstrap in practice — resampling the original data
- **In practice, we can never draw unlimited observations from the underlying distribution.**
- **Instead, we mimic this process of "drawing observations" by *repeatedly sampling* observations from the *original* data set** (with replacement).
- Figure: 30 observations; three bootstrap iterations. Each **bootstrap sample** ("Model Fit Using", yellow) has 30 draws **with replacement**, so some observations appear multiple times (e.g., Iteration 1 contains 1, 1, 8, 8, 13, 13, 13, 16, 16, 16, 25, 25, 25, …) and some not at all.
  - The observations **not** drawn = **out-of-bag (OOB)** observations ("Estimate Performance Using", purple): Iteration 1 OOB = {2, 3, 5, 6, 9, 11, 12, 18, 20, 24, 26, 28, 30} (13 obs); Iteration 2 OOB = {1, 5, 8, 9, 13, 16, 19, 20, 24, 26, 29} (11 obs); Iteration 3 OOB = {1, 8, 9, 13, 14, 17, 23, 24, 25, 26, 27, 28} (12 obs).
  - (Figure quirk: in Iteration 1, 24 appears in both the bootstrap sample and the OOB set — a typo in the source figure from *Tidy Modeling with R*.)
- In tidymodels resampling language, the bootstrap sample is the **analysis set** and the OOB observations are the **assessment set**; `bootstraps(data, times = B)` creates such resamples.
- Fact: each observation has probability $(1 - 1/n)^n \approx e^{-1} \approx 0.368$ of being left out of a bootstrap sample, so about **63.2%** of distinct observations appear in each bootstrap sample and ≈ 36.8% are OOB (consistent with 11–13 of 30 here).

### [S4.33] Bootstrap in practice — computing $\text{SE}_B(\hat\alpha)$ (ISLR Fig. 5.11)
- **Original data $Z$** (3 observations):
  | Obs | X | Y |
  |---|---|---|
  | 1 | 4.3 | 2.4 |
  | 2 | 2.1 | 1.1 |
  | 3 | 5.3 | 2.8 |
- Bootstrap data sets (each of size $n = 3$, drawn **with replacement**):
  - $Z^{*1}$ = obs {3, 1, 3} → $\hat\alpha^{*1}$
  - $Z^{*2}$ = obs {2, 3, 1} → $\hat\alpha^{*2}$
  - … $Z^{*B}$ = obs {2, 2, 1} → $\hat\alpha^{*B}$
- **Bootstrap standard error:**
$$\boxed{\text{SE}_B(\hat\alpha) = \sqrt{\frac{1}{B-1}\sum_{r=1}^{B}\left(\hat\alpha^{*r} - \frac{1}{B}\sum_{r'=1}^{B}\hat\alpha^{*r'}\right)^2}}$$
  - $B$ = number of bootstrap samples; $\hat\alpha^{*r}$ = estimate computed on the $r$-th bootstrap sample $Z^{*r}$; $\frac1B\sum_{r'}\hat\alpha^{*r'}$ = mean of the bootstrap estimates. I.e., the sample standard deviation of the $B$ bootstrap estimates.
- **Bootstrap algorithm:**
  1. For $r = 1, \dots, B$: draw $n$ observations **with replacement** from the original data → $Z^{*r}$.
  2. Compute the statistic on it → $\hat\alpha^{*r}$.
  3. Estimate $\text{SE}(\hat\alpha)$ by the standard deviation of $\hat\alpha^{*1}, \dots, \hat\alpha^{*B}$ (formula above). (A percentile CI can be taken from the 2.5% and 97.5% quantiles of the $\hat\alpha^{*r}$.)

### [S4.34] Bootstrap from population vs. in practice (ISLR Fig. 5.10)
- **Left histogram (orange):** 1000 estimates $\hat\alpha$ from 1000 **simulated data sets drawn from the true population**; x-axis $\alpha$ 0.4–0.9, y = counts up to ≈ 240; centered at the true value **$\alpha = 0.6$** (pink vertical line).
- **Middle histogram (blue):** 1000 **bootstrap estimates** $\hat\alpha^{*}$ from a **single** data set; x-axis 0.3–0.9; similar spread and shape, centered slightly below 0.6 (around the original-sample estimate, ≈ 0.57).
- **Right boxplots:** "True" (orange) vs "Bootstrap" (blue) distributions of $\alpha$ estimates; pink horizontal line at 0.6. Medians ≈ 0.60 (True) and ≈ 0.57 (Bootstrap); the boxes/whiskers have very similar widths.
- **Takeaway:** the bootstrap distribution reproduces the **spread** (variability) of the true sampling distribution well, so the bootstrap SE is a good estimate of the true SE (ISLR: bootstrap SE ≈ 0.087 vs true ≈ 0.083), even though it is centered at the sample estimate rather than at the true $\alpha$.

### [S4.35] In summary
- **Model selection & assessment.**
- **Cross-validation:**
  - $k$-fold cross-validation;
  - understand CV using the bias–variance trade-off.
- **Bootstrap.**

---

## Likely exam points

**Definitions**
- *Model selection* = choosing the best model among candidates (incl. tuning-parameter values); *model assessment* = estimating the generalization (test) performance of the chosen model. [S4.5]
- *Generalization performance* = prediction capability on independent test data (test MSE/MAE for regression; test error rate, TPR, FPR for classification). [S4.4]
- *Training* set fits; *validation* set estimates prediction error for model selection; *test* set assesses the final selected model once. [S4.6]
- *Resampling* = fitting the same method many times on different subsets of the data. [S4.8]
- *Cross-validation* = hold out part of the training data, fit on the rest, predict the held-out part. *Bootstrap* = sample with replacement to measure the accuracy of an estimate. [S4.8]
- *Analysis set* (fit) vs *assessment set* (evaluate) within each resample. [S4.13]
- *LOOCV* = $k$-fold CV with $k = n$. [S4.18]
- *Stratified sampling/CV*: sample within strata so each fold/split keeps the outcome distribution. [S4.24–25]
- *Out-of-bag* observations = those not selected in a bootstrap sample (~36.8%). [S4.32]

**Formulas**
- $\text{CV}_{(k)} = \frac1k\sum_{i=1}^k \text{MSE}_i$ (regression); $\text{CV}_{(k)} = \frac1k\sum_{i=1}^k\text{Err}_i$ (classification). [S4.15, S4.22]
- LOOCV: $\text{CV}_{(n)} = \frac1n\sum_{i=1}^n (y_i - \hat y_i^{(-i)})^2$. [S4.18]
- $\text{SE}_B(\hat\alpha) = \sqrt{\frac{1}{B-1}\sum_{r=1}^B(\hat\alpha^{*r} - \bar{\hat\alpha}^*)^2}$. [S4.33]
- Population-simulation SD: $\sqrt{\frac{1}{999}\sum_{r=1}^{1000}(\hat\alpha_r - \bar\alpha)^2} = 0.083$. [S4.31]
- P(obs not in a bootstrap sample) $=(1-1/n)^n \to 1/e \approx 0.368$.

**Comparisons / "what happens when…"**
- Validation set approach: (1) highly variable estimate depending on the split; (2) fits on fewer observations → tends to **overestimate** test MSE of the model fit on all data. [S4.11]
- $k$-fold CV vs validation set: CV curves for different random fold assignments nearly coincide (low variability). [S4.17]
- LOOCV: deterministic (no randomness), $n$ fits, ≈ unbiased but high variance (training sets almost identical → highly correlated errors). [S4.18–19, S4.21]
- **As $k$ increases:** bias of the CV estimate ↓, variance ↑, computation ↑. **As $k$ decreases:** bias ↑ (overestimates test error), variance ↓. Typical $k = 5$ or $10$. [S4.21]
- CV may misestimate the **level** of test MSE (matters for assessment) but usually finds the right **minimizer** (what matters for selection). [S4.20]
- Training error always decreases with flexibility → can't use it to select; CV error is U-shaped like the test error. [S4.23]
- Bootstrap distribution has about the same **spread** as the true sampling distribution (so SE is accurate) but is centered at the sample estimate. [S4.34]
- Upsampling (copies of minority class; `step_upsample(over_ratio=)`) vs downsampling (subset of majority class; `step_downsample(under_ratio=)`). With counts 10/20/30/40/50: `over_ratio = 1` → all 50; `over_ratio = 0.5` → 25/25/30/40/50; `under_ratio = 1` → all 10. [S4.27–29]
- Subsampling (themis) steps should be applied to training data only (`skip = TRUE` default).

**R functions**
- `set.seed()`, `initial_split(data, prop =, strata =)`, `training()`, `testing()`, `validation_split(data, prop =, strata =)`. [S4.12]
- themis: `step_upsample(class, over_ratio =)`, `step_downsample(class, under_ratio =)`, `step_smote()`, `step_bsmote(method = 1/2)`, `step_adasyn()`, `step_rose()`, `step_nearmiss()`, `step_tomek()`; `recipe()`, `prep()`, `bake(new_data = NULL)`. [S4.27–29]
- (From the labs, related: `vfold_cv(data, v =, strata =)`, `bootstraps(data, times =)`, `fit_resamples()`, `collect_metrics()`.)

**Traps**
- The test set is never used for model selection or resampling. [S4.6, S4.13]
- LOOCV has *lower* bias but *higher* variance than 5/10-fold CV (counter-intuitive: more folds ≠ less variance).
- The validation set approach *overestimates* (not underestimates) the test error of the model refit on the full data.
- Bootstrap samples have the same size $n$ as the original data and are drawn **with** replacement; CV folds are drawn **without** replacement.
- `over_ratio` is a minority:majority ratio (target count = over_ratio × majority count); `under_ratio` is majority:minority (cap = under_ratio × minority count).

---

## Terms
resampling; model selection; model assessment; generalization performance; prediction capability; independent test data; test mean squared error (test MSE); test mean absolute error (MAE); test error rate; true positive rate (TPR); false positive rate (FPR); no "best" method for all data sets; training set; validation set; test set; validation set approach; "Not Testing" set; partition; polynomial regression; degree of polynomial $d$; `Auto` data; `mpg`; `horsepower`; overfitting; high variability; waste of data; overestimate of test MSE; cross-validation (CV); hold out; held-out fold; bootstrap; random sampling with replacement; analysis set; assessment set; resample; $B$ resamples; $k$-fold cross-validation; folds; $\text{CV}_{(k)}$; $\text{MSE}_i$; $\text{Err}_i$; cubic regression; leave-one-out cross-validation (LOOCV); $k = n$; flexibility; true test MSE; LOOCV estimate; 10-fold CV estimate; minimum point of estimated test MSE curve; bias–variance trade-off for $k$-fold CV; $k=5$, $k=10$; CV for classification; misclassification/error rate; training error rate; logistic regression with polynomial terms; KNN classifier; $1/K$; stratified sampling; strata; population; sample; stratified cross-validation; class distributions; class imbalance; majority class; minority class; undersampling; oversampling; copies of the minority class; themis package; `step_upsample()`; `over_ratio`; `step_smote()` (SMOTE, Synthetic Minority Over-sampling Technique); `step_bsmote(method = 1)` / `step_bsmote(method = 2)` (Borderline SMOTE-1/2); `step_adasyn()` (ADASYN, adaptive synthetic sampling); `step_rose()` (ROSE, Randomly Over Sampling Examples); `step_downsample()`; `under_ratio`; `step_nearmiss()` (NearMiss-1); `step_tomek()` (Tomek links); multi-class; `recipe()`; `prep()`; `bake(new_data = NULL)`; `ggplot()`; `aes()`; `geom_bar()`; `set.seed()`; `initial_split()`; `strata`; `prop`; `training()`; `testing()`; `validation_split()`; parameter $\alpha$; estimate $\hat\alpha$; standard deviation / standard error of $\hat\alpha$; bootstrap sample $Z^{*r}$; bootstrap estimate $\hat\alpha^{*r}$; $\text{SE}_B(\hat\alpha)$; bootstrap iteration; out-of-bag (OOB) observations; sampling distribution; true vs bootstrap distribution; portfolio allocation $\alpha$ (ISLR context).
