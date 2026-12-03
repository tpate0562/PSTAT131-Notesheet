# Lab 4 — Resampling

- **Source:** `source/labs/lab4/lab-4.Rmd` (code + prose) and `source/labs/lab4/lab-4.html` (knitted output; 2 embedded plots extracted and viewed).
- **What it is:** PSTAT 131/231 Lab 4 ("Lab 4: Resampling"), Week 6. Companion to Slide Set 4.
- **Size:** Rmd 447 lines; sections: Introduction (Loading Packages, Data), The Initial Split, Validation Set Approach (Linear Model, $k$-Nearest Neighbors), $k$-fold Cross-Validation, Bootstrap Illustration, Resources, Source. 6 "Activities" bullets in total.
- **Main topics:**
  - Packages: `rsample` (resamples), `yardstick` (metrics), `tune` (fit within resamples / tuning), `dials` (tuning-parameter values).
  - Initial train/test split with stratification; validation set approach with `validation_split()` + `fit_resamples()`.
  - Linear regression vs KNN regression (`kknn` engine) for `mpg` on `Auto`.
  - Hyperparameter tuning of `neighbors` with 10-fold CV: `tune()`, `vfold_cv()`, `grid_regular()`, `tune_grid()`, `autoplot()`, `collect_metrics()`, `show_best()`, `select_by_one_std_err()`, `finalize_workflow()`, final `fit()` and test RMSE.
  - Bootstrap illustration: `bootstraps()`, custom function with `analysis()`, `map()`, `unnest()`, `group_by()`/`summarise()` to estimate the SD of regression coefficients.

Tag convention: `[L4 §Section]`.

---

## Introduction [L4 §Introduction]
- Lab goal: perform different resampling techniques. "In this course, we'll primarily be using **stratified *k*-fold cross-validation**, but other techniques (like bootstrapping) can be valuable in different cases."
- Packages (all loaded by `library(tidymodels)`):
  - **`rsample`** — creating resampled data frames (`initial_split`, `vfold_cv`, `bootstraps`, `validation_split`).
  - **`yardstick`** — calculating performance metrics (`rmse`, `rsq`, `mae`, …).
  - **`tune`** — fitting models within resamples (`fit_resamples`, `tune_grid`, `collect_metrics`, …).
  - **`dials`** — used together with `tune` to select hyperparameter tuning values (`neighbors()`, `penalty()`, `grid_regular()`, …).

### Loading Packages [L4 §Loading Packages]
```r
library(tidymodels)
library(ISLR)
library(ISLR2)
library(tidyverse)
library(ggthemes)
tidymodels_prefer()
```
- `tidymodels_prefer()` is not required for loading; it makes sure that, for packages with functions of the same name, the tidymodels/tidyverse version is prioritized (prevents name-conflict errors, e.g. `filter`, `select`).

### Data [L4 §Data]
```r
Auto <- tibble(ISLR::Auto) %>%
  mutate(origin = factor(origin))
```
- `Auto` data (ISLR): 392 cars, 9 variables: `mpg`, `cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `year`, `origin`, `name`.
- `origin` is categorical (country of origin; coded 1 = American, 2 = European, 3 = Japanese) but stored as a number → converted to a **factor** right after reading so it is not mishandled as numeric.
- **Activity [L4 §Data]:** *Access the help page for `Auto`. Familiarize yourself with the subject of the data set — the outcome variable (`mpg`) and the predictor variables.*

---

## The Initial Split [L4 §The Initial Split]
- Evaluating a model on the data it was fit on gives **overly optimistic** results → always split into training and testing.
- Splitting uses random sampling → **set a seed** for reproducibility.
- `initial_split()` takes a data frame and returns an **`rsplit`** object recording which observations are in training vs testing. `prop` = proportion used for training.
- **`strata`**: makes both sides of the split have roughly the same distribution of the stratifying variable. **Numeric** strata variable → it is **binned** (quartiles) and distributions matched within bins; **discrete** variable → each sample has approximately the same proportion of each level.
- **Even when we go on to do cross-validation, we *must* perform the initial split.**
```r
set.seed(3435)
Auto_split <- initial_split(Auto, strata = mpg, prop = 0.7)
Auto_split
## <Training/Testing/Total>
## <272/120/392>
```
```r
Auto_train <- training(Auto_split)
Auto_test  <- testing(Auto_split)
dim(Auto_train)   ## [1] 272   9
dim(Auto_test)    ## [1] 120   9
```
- Output: 272 training / 120 testing / 392 total; 9 columns each.
- Why resample: choosing a model by **training-set** performance almost always leads to **overfitting**; choosing by comparing every model on the **testing set** uses the test set as a second training set. Resampling avoids both.
- Three common resampling methods are covered; **$k$-fold CV will be our default**.
- Special cases (not featured in the course): **time series** data with autocorrelation — simple random splitting isn't sufficient; keep some days/years as training and set aside a later period for testing.

---

## Validation Set Approach [L4 §Validation Set Approach]
- Create one more random sample from the training set = **validation set**. **Train** models on the training sample, **choose** the best by validation performance, finally fit the best model and **evaluate** on the **testing set**.
```r
Auto_valid <- validation_split(Auto_train, prop = .75, strata = mpg)
```
- `validation_split(data, prop = .75, strata = mpg)`: one resample: 75% of `Auto_train` (≈ 204 obs) = analysis/training, 25% (≈ 68) = assessment/validation, stratified on `mpg`.
- **Use the testing set only *once*!** After assessing performance on the test set, do not modify the models; otherwise you overfit through **data leakage** ("the phenomenon that occurs when there is an overlap between training data and testing data").
- Modeling goal: predict `mpg` with `horsepower`, `displacement`, `weight`, `origin` using (1) a linear regression model and (2) a **$k$-nearest neighbors regression** with $k = 5$ (the default); decide which fits better.

### Linear Model [L4 §Linear Model]
```r
Auto_recipe <- recipe(mpg ~ horsepower + displacement +
                        weight + origin, data = Auto_train) %>%
  step_dummy(origin)

lm_mod <- linear_reg() %>%
  set_mode("regression") %>%
  set_engine("lm")

lm_wkflow <- workflow() %>%
  add_model(lm_mod) %>%
  add_recipe(Auto_recipe)
```
- `recipe(formula, data)`: preprocessing specification; `step_dummy(origin)` converts the factor `origin` into dummy (indicator) variables (2 dummies for 3 levels).
- `linear_reg()` + `set_mode("regression")` + `set_engine("lm")`: ordinary least squares.
- `workflow() %>% add_model() %>% add_recipe()`: bundles preprocessing + model.
- Use **`fit_resamples()`** instead of `fit()` because the validation set is stored as a **resample object**:
```r
lm_fit_val <- lm_wkflow %>%
  fit_resamples(resamples = Auto_valid)
collect_metrics(lm_fit_val)
## # A tibble: 2 × 6
##   .metric .estimator  mean     n std_err .config
## 1 rmse    standard   4.56      1      NA Preprocessor1_Model1
## 2 rsq     standard   0.718     1      NA Preprocessor1_Model1
```
- `collect_metrics()` for regression gives **RMSE** and **$R^2$** by default (averaged over resamples). With only one resample, `n = 1` and **`std_err = NA`** (no standard error).
- Text: RMSE ≈ 4.57 (printed 4.56) and $R^2$ ≈ 0.72; values vary with the seed.
- Columns: `.metric` (metric name), `.estimator` ("standard"), `mean` (average over resamples), `n` (# resamples), `std_err` (SD/√n across resamples), `.config` (model/preprocessor configuration ID).
- Formulas: $\text{RMSE} = \sqrt{\frac1n\sum_i (y_i - \hat y_i)^2}$; $R^2$ (yardstick `rsq`) = squared correlation between $y$ and $\hat y$.
- **Activity [L4 §Linear Model]:** *Try fitting a simple linear regression of `mpg` on `horsepower` to the validation set. What RMSE did you obtain? Compare this to the RMSE from the multiple linear regression.*

### $k$-Nearest Neighbors [L4 §k-Nearest Neighbors]
```r
knn_mod <- nearest_neighbor(neighbors = 5) %>%
  set_mode("regression") %>%
  set_engine("kknn")

knn_wkflow <- workflow() %>%
  add_model(knn_mod) %>%
  add_recipe(Auto_recipe)

knn_fit_val <- knn_wkflow %>%
  fit_resamples(resamples = Auto_valid)
collect_metrics(knn_fit_val)
## 1 rmse    standard   3.31      1      NA Preprocessor1_Model1
## 2 rsq     standard   0.855     1      NA Preprocessor1_Model1
```
- `nearest_neighbor(neighbors = 5)`: KNN model spec; `neighbors` = $k$; engine `"kknn"` (weighted KNN package).
- Validation RMSE **3.31**, $R^2$ **0.85** → KNN ($k=5$) likely better on new data than linear regression (4.56 / 0.72).
- Caveats: $k = 5$ was chosen arbitrarily (maybe $k = 3$ is better), and we only have **one** estimate of performance (validation set approach is not often optimal).
- Assessing the 5-NN model on the test set (fit on the full training set):
```r
final_val_fit <- fit(knn_wkflow, Auto_train)
augment(final_val_fit, new_data = Auto_test) %>%
  rmse(truth = mpg, estimate = .pred)
## 1 rmse    standard        3.75
```
- `augment(fit, new_data)` adds prediction column `.pred` to the new data; `rmse(truth =, estimate =)` (yardstick) computes RMSE. Test RMSE ≈ **3.75**.
- **Activity [L4 §k-Nearest Neighbors]:** *Try fitting $k$-nearest neighbors, with $k = 5$, using the simpler model that predicts `mpg` with only `horsepower`. What RMSE did you obtain from the validation set for this simpler KNN model?*

---

## $k$-fold Cross-Validation [L4 §k-fold Cross-Validation]
- Want the best value of `neighbors` for new data. Choosing the best value of a hyperparameter = **hyperparameter tuning**; $k$-fold CV is used for it.
- **To use $k$-fold CV for tuning we need 3 things:**
  1. A **`workflow`** object with one or more arguments **marked for tuning**;
  2. A **`vfold_cv`** rsample object of the CV resamples;
  3. A **tibble of hyperparameter values** to explore (a grid).
- Setting `neighbors = tune()` flags the argument as a tuning parameter (try multiple candidate values). Such a workflow cannot be `fit()` directly (value required but unspecified → error).
```r
knn_mod_cv <- nearest_neighbor(neighbors = tune()) %>%
  set_mode("regression") %>%
  set_engine("kknn")

knn_wkflow_cv <- workflow() %>%
  add_model(knn_mod_cv) %>%
  add_recipe(Auto_recipe)
```
- **Folds:** `vfold_cv()` uses **`v`** for what ISLR calls $k$ (equivalent). Common choices: 5 or 10. Here 10:
```r
Auto_folds <- vfold_cv(Auto_train, v = 10)
Auto_folds
## #  10-fold cross-validation
## # A tibble: 10 × 2
##    splits           id
##  1 <split [244/28]> Fold01
##  2 <split [244/28]> Fold02
##  3 <split [245/27]> Fold03
##  ...
## 10 <split [245/27]> Fold10
```
- Each row = one fold; `<split [244/28]>` = 244 analysis (training) / 28 assessment (held-out) observations (272 total; 272/10 ≈ 27.2 → two folds of 28, eight of 27).
- Inspecting a split:
```r
Auto_folds[[1]] %>% head()      # first column = list of splits; each prints <Analysis/Assess/Total> <244/28/272>
Auto_folds[[1]][[1]]            # the very first split: <244/28/272>
testing(Auto_folds[[1]][[1]])   # the 28 assessment observations of fold 1 (tibble 28 × 9)
```
  (Printed assessment rows for Fold01 start: mpg 10, 8 cyl, 307 disp, 200 hp, 4376 wt (chevy…); 14, 8, 400, 175, 4464 (pontiac…); … — "with 18 more rows".) `testing()`/`assessment()` give the held-out part; `training()`/`analysis()` the fitting part.
- **Grid:** each tunable parameter has a `dials` function; `neighbors()` with range extended to 1–10, passed to `grid_regular()`:
```r
neighbors_grid <- grid_regular(neighbors(range = c(1, 10)), levels = 10)
neighbors_grid      # tibble 10 × 1: neighbors = 1, 2, ..., 10
```
- **Tuning:** `tune_grid()` fits the model within each fold for each grid value (10 folds × 10 values = 100 fits):
```r
tune_res <- tune_grid(
  object = knn_wkflow_cv,
  resamples = Auto_folds,
  grid = neighbors_grid
)
```
- `control = control_grid(verbose = TRUE)` prints progress (which fold / which model is being fit), e.g. `i Fold01: preprocessor 1/1`, `✓ Fold01: preprocessor 1/1, model 1/1`, `i Fold01: preprocessor 1/1, model 1/1 (predictions)` … for Fold01–Fold10:
```r
tune_res <- tune_grid(
  object = knn_wkflow_cv,
  resamples = Auto_folds,
  grid = neighbors_grid,
  control = control_grid(verbose = TRUE)
)
```
- (The prose says "for each value specified in `degree_grid`" — a leftover name; the grid is `neighbors_grid`.)
- Printing `tune_res`: "# Tuning results / # 10-fold cross-validation", tibble 10 × 4 with columns `splits`, `id`, `.metrics` (`<tibble [20 × 5]>` = 10 neighbor values × 2 metrics per fold), `.notes` (`<tibble [0 × 3]>` = no warnings/errors).
- **`autoplot(tune_res)`** — plot (viewed): two facets vs "# Nearest Neighbors" (1–10):
  - **rmse** facet: decreasing curve 4.59 (k=1) → 4.31 → 4.15 → 4.05 → 4.00 → 3.98 → 3.96 → 3.94 → 3.93 → 3.92 (k=10); flattening out.
  - **rsq** facet: increasing curve 0.68 (k=1) → 0.708 → 0.724 → 0.734 → 0.739 → 0.742 → 0.745 → 0.747 → 0.748 → 0.749.
  - Smaller RMSE and larger $R^2$ = better. $k = 1$ fits poorly ($R^2 = 0.68$); increasing $k$ improves performance (the gain could represent overfitting, but the danger is smaller with CV).
- **`collect_metrics(tune_res)`** — averages over the 10 folds and now gives **standard errors** (10 estimates per value):

| neighbors | rmse mean | rmse std_err | rsq mean | rsq std_err |
|---|---|---|---|---|
| 1 | 4.59 | 0.400 | 0.680 | 0.0473 |
| 2 | 4.31 | 0.332 | 0.708 | 0.0389 |
| 3 | 4.15 | 0.308 | 0.724 | 0.0350 |
| 4 | 4.05 | 0.293 | 0.734 | 0.0328 |
| 5 | 4.00 | 0.281 | 0.739 | 0.0314 |
| 6 | 3.98 | 0.271 | 0.742 | 0.0303 |
| 7 | 3.96 | 0.262 | 0.745 | 0.0292 |
| 8 | 3.94 | 0.257 | 0.747 | 0.0284 |
| 9 | 3.93 | 0.254 | 0.748 | 0.0278 |
| 10 | 3.92 | 0.251 | 0.749 | 0.0273 |

  (Tibble 20 × 7: `neighbors`, `.metric`, `.estimator`, `mean`, `n` = 10, `std_err`, `.config` = `Preprocessor1_Model01` … `Model10`.)
- **`show_best(tune_res, metric = "rmse")`** — top 5 by RMSE: neighbors 10 (3.92, se 0.251), 9 (3.93), 8 (3.94), 7 (3.96), 6 (3.98).
- 10 neighbors gives RMSE 3.92 but 6 neighbors is only ≈ 0.06 worse — is the gain worth it?
- **Model-selection rules:** `select_by_one_std_err()` and `select_by_pct_loss()`. **`select_by_one_std_err()` selects the most simple (parsimonious) model that is within one standard error of the numerically optimal result.** You must tell it which direction is simpler:
  - use **`desc(param)`** if **larger** values of the parameter give a **simpler** model;
  - use **`param`** if **smaller** values give a simpler model.
  - For KNN, **smaller $k$** = more "bendy" boundaries, **lower bias, higher variance**; **larger $k$** = simpler → use `desc(neighbors)`.
```r
select_by_one_std_err(tune_res, desc(neighbors), metric = "rmse")
## # A tibble: 1 × 9
##   neighbors .metric .estimator  mean     n std_err .config          .best .bound
## 1        10 rmse    standard    3.92    10   0.251 Preprocessor1_M…  3.92   4.18
```
  - `.best` = best mean RMSE (3.92); `.bound` = best + 1 SE = 3.92 + 0.251 ≈ **4.18**; among models with RMSE ≤ 4.18, choose the simplest = largest neighbors = **10**. (Here the best and the simplest coincide.)
```r
best_neighbors <- select_by_one_std_err(tune_res, desc(neighbors), metric = "rmse")
final_wf <- finalize_workflow(knn_wkflow_cv, best_neighbors)
final_wf
## Preprocessor: Recipe   Model: nearest_neighbor()
## 1 Recipe Step: • step_dummy()
## K-Nearest Neighbor Model Specification (regression)
## Main Arguments: neighbors = 10
## Computational engine: kknn
```
- `finalize_workflow(workflow, best_params)`: replaces `tune()` placeholders with the chosen values.
- **Refit on the full training set** (during CV we fit 10 models to 10 "miniature" training sets per candidate; now fit the chosen model to all the training data — more data → hopefully better predictions). We don't fit all 10 candidate models to the full training set because then we couldn't estimate their test RMSE as CV does.
```r
final_fit <- fit(final_wf, Auto_train)
final_fit
## kknn::train.kknn(formula = ..y ~ ., data = data, ks = min_rows(10L, data, 5))
## Type of response variable: continuous
## minimal mean absolute error: 2.734259
## Minimal mean squared error: 15.45017
## Best kernel: optimal
## Best k: 10
```
- Test-set assessment:
```r
augment(final_fit, new_data = Auto_test) %>%
  rmse(truth = mpg, estimate = .pred)
## 1 rmse    standard        3.50
```
- **Test RMSE = 3.50** — lowest yet, even lower than the CV estimate (3.92).
- **Do not** then try $k = 11$ on the test set: that uses the test set as a second training/validation set → **data leakage**. To try $k = 11$, add it to the grid and use CV.
- **Activities [L4 §k-fold Cross-Validation]:**
  1. *Expand the grid of candidate values for $k$ to include values from $k = 5$ to $k = 20$. Use cross-validation to determine the optimal value of $k$ using this adjusted range. Does a different value of $k$ now appear to be a better choice than $k = 10$?*
  2. *We considered the metrics RMSE and $R^2$ in this example. Figure out how to adapt the code presented to include the metric MAE (Mean Absolute Error). Create an `autoplot()` of our models' MAE across folds.* (Hint: `metric_set(rmse, rsq, mae)` passed as `metrics =` to `tune_grid()`.)

---

## Bootstrap Illustration [L4 §Bootstrap Illustration]
- The course will **not** typically use bootstrap resampling to assess model performance (disadvantages discussed in lecture/textbook), but `bootstraps()` works much like `validation_split()` and `vfold_cv()`.
- Educational exercise: study the **variability** of the slope and intercept estimates of the simple linear regression `mpg ~ horsepower` via bootstrap.
```r
Auto_boots <- bootstraps(Auto)
```
- `bootstraps(data, times = 25)` (default `times = 25`): each resample = $n$ rows drawn **with replacement** (analysis set); out-of-bag rows = assessment set. (Prose says "of the training data" but the code uses the full `Auto` data: splits are `<split [392/~145–154]>`, i.e., 392 analysis rows and ~37–39% OOB.)
- Function applied to each split (returns a tibble of coefficient estimates):
```r
boot_fn <- function(split) {
  lm_fit <- linear_reg() %>%
    set_engine("lm") %>%
    fit(mpg ~ horsepower, data = analysis(split))   # fit on the bootstrap sample
  return(tidy(lm_fit))                              # tibble: term, estimate, std.error, statistic, p.value
}
```
- `analysis(split)` = the bootstrap sample (the data used to fit). `collect_metrics()` would not work here: it extracts overall performance metrics (like RMSE), not individual coefficient estimates.
```r
boot_res <- Auto_boots %>%
  mutate(models = map(splits, boot_fn))   # map() because `splits` is a list column
boot_res %>% unnest(models)
## # A tibble: 50 × 7
##    splits            id          term        estimate std.error statistic   p.value
##  1 <split [392/150]> Bootstrap01 (Intercept)   41.1    0.725      56.7 1.85e-190
##  2 <split [392/150]> Bootstrap01 horsepower    -0.168  0.00646   -26.0 4.98e- 87
##  3 <split [392/145]> Bootstrap02 (Intercept)   41.1    0.733      56.0 1.75e-188
##  4 <split [392/145]> Bootstrap02 horsepower    -0.164  0.00659   -24.9 1.33e- 82
##  5 <split [392/154]> Bootstrap03 (Intercept)   39.9    0.661      60.3 6.51e-200
##  6 <split [392/154]> Bootstrap03 horsepower    -0.155  0.00579   -26.7 5.06e- 90
##  7 <split [392/142]> Bootstrap04 (Intercept)   40.2    0.687      58.5 3.48e-195
##  8 <split [392/142]> Bootstrap04 horsepower    -0.163  0.00615   -26.5 3.31e- 89
##  9 <split [392/146]> Bootstrap05 (Intercept)   40.3    0.715      56.3 1.73e-189
## 10 <split [392/146]> Bootstrap05 horsepower    -0.161  0.00666   -24.2 8.77e- 80
```
- `unnest(models)` expands 25 rows (one per bootstrap) to **50 rows** (two per bootstrap: intercept and slope).
- `group_by(term)` (shows "Groups: term [2]") then `summarise()`:
```r
boot_res %>%
  unnest(models) %>%
  group_by(term) %>%
  summarise(mean = mean(estimate),
            sd = sd(estimate))
## # A tibble: 2 × 3
##   term          mean      sd
## 1 (Intercept) 40.2   0.849
## 2 horsepower  -0.160 0.00715
```
- Bootstrap estimates of $E[\hat\beta_0] \approx 40.2$ and $E[\hat\beta_1] \approx -0.160$ (means of the bootstrap sampling distributions) and their **bootstrap standard deviations (= bootstrap SEs)**: $\text{SE}_B(\hat\beta_0) \approx 0.849$, $\text{SE}_B(\hat\beta_1) \approx 0.00715$. (Compare: a single `lm` fit's reported SEs are ≈ 0.7 and ≈ 0.0065 — the bootstrap SEs are a bit larger because the bootstrap does not rely on the linear-model assumptions, which are violated here by the nonlinear relationship; ISLR §5.3.4 makes this point.)
- Bootstrap gives approximate sampling distributions for virtually **any statistic**, even ones whose sampling distribution is hard to derive — just recompute the statistic many times. Cost: computation (here only 25 simple fits).
- Density plot of the bootstrap intercepts:
```r
boot_res %>%
  unnest(models) %>%
  filter(term == "(Intercept)") %>%
  ggplot(aes(x = estimate)) +
  geom_density() +
  geom_vline(xintercept = 40.1722523) +   # mean of the bootstrap intercepts
  theme_bw()
```
  - Plot (viewed): density (y 0–0.5) of `estimate` (x ≈ 38.7–41.9), choppy (only 25 resamples): main peak ≈ 0.51 at ≈ 40.2, a shoulder near 39.1, right tail to ≈ 41.9; vertical line at 40.17.
- **Activities [L4 §Bootstrap Illustration]:**
  1. *Make a density curve plot for the bootstrapped distribution of the slope. Add a line at its mean.*
  2. *Compare the standard deviations we obtained via bootstrapping for the intercept and slope of this linear model to the standard deviations obtained by fitting one simple linear model to the entire training set (`lm(mpg ~ horsepower, data = Auto_train)`). What do you notice?*

## Resources / Source [L4 §Resources]
- *Tidy Modeling with R* (https://www.tmwr.org/) recommended. Code adapted from Emil Hvitfeldt's "ISLR Tidymodels Labs".

---

## Likely exam points
- Always do the initial split first, even when using CV; test set used **once** (data leakage otherwise). [L4 §The Initial Split, §Validation Set Approach]
- `initial_split(data, prop =, strata =)` → `rsplit`; numeric strata are binned (quartiles). [L4 §The Initial Split]
- `validation_split()` makes a single resample → fit with `fit_resamples()`; `collect_metrics()` then has `n = 1`, `std_err = NA`. [L4 §Linear Model]
- Default regression metrics in `collect_metrics()`: RMSE and $R^2$ (`rmse`, `rsq`). Smaller RMSE / larger $R^2$ = better.
- Three ingredients for tuning with CV: workflow with `tune()`, `vfold_cv()` object, grid tibble. [L4 §k-fold Cross-Validation]
- `vfold_cv(v = 10)`: `v` = ISLR's $k$; `<split [244/28]>` = analysis/assessment sizes.
- `grid_regular(neighbors(range = c(1, 10)), levels = 10)` → 10 candidate values; `tune_grid(object, resamples, grid, control = control_grid(verbose = TRUE))`.
- `autoplot()`, `collect_metrics()` (mean + std_err over folds), `show_best(metric = "rmse")` (top 5).
- **One-standard-error rule:** `select_by_one_std_err(tune_res, desc(neighbors), metric = "rmse")` picks the simplest model with metric within 1 SE of the best (`.bound` = 3.92 + 0.251 = 4.18). Use `desc()` when larger values = simpler (KNN $k$, penalty $\lambda$), plain name when smaller = simpler (polynomial degree, tree depth). Also `select_by_pct_loss()`, `select_best()`.
- KNN: small $k$ → low bias, high variance (bendy); large $k$ → simpler, higher bias, lower variance.
- `finalize_workflow()` then `fit()` on the **full training set**, then `augment(new_data = test) %>% rmse(truth, estimate = .pred)` for test RMSE.
- Numbers: LM validation RMSE 4.56 / $R^2$ 0.718; 5-NN validation RMSE 3.31 / $R^2$ 0.855; 5-NN test RMSE 3.75; CV best $k = 10$ with RMSE 3.92 (se 0.251); final 10-NN test RMSE 3.50.
- Bootstrap: `bootstraps()` (default 25), `analysis(split)`, `map()`, `unnest()`, `group_by(term) %>% summarise(mean, sd)`; SD of bootstrap estimates = bootstrap SE (intercept 0.849, slope 0.00715).

## Terms
resampling; stratified $k$-fold cross-validation; bootstrapping; `rsample`; `yardstick`; `tune`; `dials`; `tidymodels`; `ISLR`; `ISLR2`; `tidyverse`; `ggthemes`; `tidymodels_prefer()`; `Auto` data; `mpg`; `horsepower`; `displacement`; `weight`; `origin` (factor); `cylinders`; `acceleration`; `year`; `name`; `tibble()`; `mutate()`; `factor()`; overly optimistic; training set; testing set; `set.seed()`; `initial_split()`; `rsplit`; `prop`; `strata`; binning; `training()`; `testing()`; `dim()`; overfitting; time series; autocorrelation; validation set approach; validation set; `validation_split()`; data leakage; linear regression; $k$-nearest neighbors regression; `recipe()`; `step_dummy()`; dummy variables; `linear_reg()`; `set_mode("regression")`; `set_engine("lm")`; `workflow()`; `add_model()`; `add_recipe()`; `fit()`; `fit_resamples()`; `resamples`; resample object; `collect_metrics()`; RMSE; $R^2$ (`rsq`); `.metric`; `.estimator`; `mean`; `n`; `std_err`; `.config`; `nearest_neighbor(neighbors =)`; `kknn` engine; `augment()`; `.pred`; `rmse(truth =, estimate =)`; hyperparameter; hyperparameter tuning; `tune()`; `vfold_cv(v =)`; `v` vs $k$; folds; `splits`; `id`; analysis set; assessment set; `<Analysis/Assess/Total>`; `neighbors()` (dials); `range`; `grid_regular(levels =)`; `neighbors_grid`; `tune_grid(object =, resamples =, grid =, control =)`; `control_grid(verbose = TRUE)`; `.metrics`; `.notes`; `autoplot()`; # Nearest Neighbors; standard error; `show_best(metric =)`; `select_by_one_std_err()`; `select_by_pct_loss()`; one-standard-error rule; parsimonious model; `desc()`; `.best`; `.bound`; bias; variance; `finalize_workflow()`; `train.kknn`; best kernel optimal; testing RMSE; MAE (mean absolute error); `metric_set()`; `bootstraps()`; `times` (default 25); `boot_fn`; `analysis()`; `tidy()`; `map()`; list column; `unnest()`; `group_by()`; `summarise()`; `mean()`; `sd()`; `var()`; `term`; `(Intercept)`; `estimate`; `std.error`; `statistic`; `p.value`; bootstrap sampling distribution; $E[\hat\beta_0]$, $E[\hat\beta_1]$; standard deviation of estimates; `filter()`; `ggplot()`; `aes()`; `geom_density()`; `geom_vline(xintercept =)`; `theme_bw()`; `lm()`; Tidy Modeling with R.
