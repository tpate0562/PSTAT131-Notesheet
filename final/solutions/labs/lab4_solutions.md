# Lab 4 (Resampling): solutions to every Activity

Source: `source/labs/lab4/lab-4.Rmd` (+ knitted `lab-4.html`).
Code actually run: `final/solutions/labs/code/lab4.R` (whole lab in order, then all activities) and
`final/solutions/labs/code/lab4_robust.R` (Activity 4a, repeated over 5 fold seeds).
R 4.5.3, tidymodels 1.5.0, tune 2.1.0, rsample 1.3.2.

**Cross-check with the knitted .html.** These match exactly: the split (272 train / 120 test), the
validation-set metrics (MLR: RMSE 4.56, R² 0.718; KNN(5): RMSE 3.31, R² 0.855), the test RMSE for KNN(5)
(3.75) and the test RMSE for KNN(10) (3.50). The **10-fold CV folds do not match** the .html:
`vfold_cv()` comes right after `fit_resamples()`, and the 2023 version of `tune` used up random numbers
there, while tune 2.1.0 puts the RNG state back. The CV numbers below therefore come from different folds
than the .html's (for example, CV RMSE at k = 10 is 3.74 here vs 3.92 in the .html). The same goes for the
25 bootstrap resamples. Both outputs are shown where it matters.

Setup used by every activity (from the lab):

```r
library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(ggthemes)
tidymodels_prefer()
Auto <- tibble(ISLR::Auto) %>% mutate(origin = factor(origin))
set.seed(3435)
Auto_split <- initial_split(Auto, strata = mpg, prop = 0.7)
Auto_train <- training(Auto_split); Auto_test <- testing(Auto_split)
Auto_valid <- validation_split(Auto_train, prop = .75, strata = mpg)   # 202 analysis / 70 assessment
Auto_recipe <- recipe(mpg ~ horsepower + displacement + weight + origin, data = Auto_train) %>%
  step_dummy(origin)
lm_mod  <- linear_reg() %>% set_mode("regression") %>% set_engine("lm")
knn_mod <- nearest_neighbor(neighbors = 5) %>% set_mode("regression") %>% set_engine("kknn")
```

(`validation_split()` now warns that it is deprecated: since rsample 1.2.0 the replacement is
`initial_validation_split()` + `validation_set()`. It still works.)

---

## Activity 1 [L4 Activities after §Data]

**Question.** "Access the help page for `Auto`. Familiarize yourself with the subject of the data set --
the outcome variable (`mpg`) and the predictor variables."

**Answer.** Run `?Auto` (or `?ISLR::Auto`). `Auto` holds gas mileage, horsepower and other information for
**392 cars**, with 9 variables:

| variable | meaning | type in the lab |
|---|---|---|
| `mpg` | **outcome**: miles per gallon | numeric (9 to 46.6, mean 23.45, median 22.75) |
| `cylinders` | number of cylinders (4 to 8) | numeric |
| `displacement` | engine displacement (cubic inches) | numeric |
| `horsepower` | engine horsepower | numeric |
| `weight` | vehicle weight (lbs) | numeric |
| `acceleration` | time to go from 0 to 60 mph (seconds) | numeric |
| `year` | model year (modulo 100, so 70 to 82) | numeric |
| `origin` | 1 = American, 2 = European, 3 = Japanese | **stored as a number, so the lab turns it into a factor** |
| `name` | vehicle name | factor (an ID, not a useful predictor) |

The help page says the original data had 408 cars; the 16 with missing values were removed. The source is
the StatLib library at CMU (used in the 1983 ASA Exposition).

**Code.**

```r
?Auto                      # or help(Auto, package = "ISLR")
glimpse(Auto); summary(Auto$mpg)
```

**Interpretation.** This is a regression problem, because the outcome `mpg` is continuous. `origin` has
to be a factor. Left numeric, a linear model would treat "Japanese = 3" as three times "American = 1",
which means nothing. As a factor it is turned into dummy variables (`step_dummy(origin)` gives
`origin_X2` and `origin_X3`, with American as the baseline). `mpg` goes down as `horsepower`,
`displacement` and `weight` go up, and the drop is curved, which matters for Activity 6.

---

## Activity 2 [L4 Activities after §Validation Set Approach > Linear Model]

**Question.** "Try fitting a simple linear regression of `mpg` on `horsepower` to the validation set. What
RMSE did you obtain? Compare this to the RMSE from the multiple linear regression."

**Answer.** The simple linear regression gets a **validation RMSE of 5.46** (R² = 0.572). The multiple
regression (horsepower + displacement + weight + origin) gets **RMSE 4.56** (R² = 0.718). The simple
model is worse by about 0.9 mpg per car on average, and explains about 15 percentage points less of the
variance in `mpg`.

**Code.**

```r
slr_recipe <- recipe(mpg ~ horsepower, data = Auto_train)     # no dummy step needed
slr_wkflow <- workflow() %>% add_model(lm_mod) %>% add_recipe(slr_recipe)
slr_fit_val <- slr_wkflow %>% fit_resamples(resamples = Auto_valid)
collect_metrics(slr_fit_val)
```

**Output.**

```
  .metric .estimator  mean     n std_err .config
1 rmse    standard   5.46      1      NA pre0_mod0_post0
2 rsq     standard   0.572     1      NA pre0_mod0_post0
```

(MLR, from the lab and matching the .html: rmse 4.56, rsq 0.718.)

**Interpretation.** `fit_resamples()` fits the model on the 202-row analysis part of `Auto_valid` and
scores it on the 70-row validation part. RMSE = sqrt(mean((y - ŷ)²)) is in the units of `mpg`, and lower
is better. The extra predictors help because weight and displacement carry information about `mpg` that
horsepower alone does not. `n = 1` and `std_err = NA` because the validation-set approach gives only
**one** estimate of test error, and that estimate is noisy: it depends on which 70 cars landed in the
validation set.

---

## Activity 3 [L4 Activities after §k-Nearest Neighbors]

**Question.** "Try fitting *k*-nearest neighbors, with *k* = 5, using the simpler model that predicts
`mpg` with only `horsepower`. What RMSE did you obtain from the validation set for this simpler KNN
model?"

**Answer.** **Validation RMSE = 4.98** (R² = 0.685) for KNN(5) on `horsepower` alone. Ranking on the same
validation set:

| model | validation RMSE | R² |
|---|---|---|
| KNN(5), 4 predictors | **3.31** | 0.855 |
| linear, 4 predictors | 4.56 | 0.718 |
| **KNN(5), horsepower only** | **4.98** | 0.685 |
| linear, horsepower only | 5.46 | 0.572 |

**Code.**

```r
knn_slr_wkflow <- workflow() %>% add_model(knn_mod) %>%
  add_recipe(recipe(mpg ~ horsepower, data = Auto_train))
knn_slr_fit_val <- knn_slr_wkflow %>% fit_resamples(resamples = Auto_valid)
collect_metrics(knn_slr_fit_val)
```

**Output.**

```
  .metric .estimator  mean     n std_err .config
1 rmse    standard   4.98      1      NA pre0_mod0_post0
2 rsq     standard   0.685     1      NA pre0_mod0_post0
```

**Interpretation.** With one predictor, KNN still beats the straight line (4.98 vs 5.46) because the
mpg–horsepower relationship is **curved**. KNN is non-parametric and averages the 5 nearest cars in
horsepower, so it follows the curve, while the linear model has too much bias. Dropping the other three
predictors hurts KNN even more (3.31 → 4.98), so weight and displacement carry real signal. The usual
warning that KNN suffers from many predictors (the curse of dimensionality) does not bite with only 4–5
predictors.

---

## Activity 4 [L4 Activities after §k-fold Cross-Validation #1]

**Question.** "Expand the grid of candidate values for *k* to include values from *k* = 5 to *k* = 20. Use
cross-validation to determine the optimal value of k using this adjusted range. Does a different value of
*k* now appear to be a better choice than *k* = 10?"

**Answer.** **No meaningfully better k shows up.** On my folds, the numerically best CV RMSE is at
**k = 8** (3.73), against 3.74 at k = 10. The whole curve from k = 5 to 20 is flat: it runs from 3.73 to
3.82 while the fold-to-fold standard error is about 0.3. The **one-standard-error rule**
(`select_by_one_std_err(..., desc(neighbors))`) picks **k = 20**, the simplest (largest-k) model in the
grid, because every k from 5 to 20 is within one SE of the best (bound = 3.73 + 0.316 = 4.05). So:

* by **minimum CV RMSE** → k = 8 here, but this depends on the random folds (see the robustness table);
* by the **one-SE rule** the lab uses → **k = 20**, a different (larger) k than 10. Since 20 is the edge
  of the grid, the grid should really be pushed further out to check for an even larger k.

**Code.**

```r
neighbors_grid2 <- grid_regular(neighbors(range = c(5, 20)), levels = 16)   # 5, 6, ..., 20
tune_res2 <- tune_grid(object = knn_wkflow_cv, resamples = Auto_folds, grid = neighbors_grid2,
                       metrics = metric_set(rmse, rsq, mae))     # mae added for Activity 5
show_best(tune_res2, metric = "rmse")
select_best(tune_res2, metric = "rmse")
select_by_one_std_err(tune_res2, desc(neighbors), metric = "rmse")
```

**Output (CV RMSE by k, 10 folds):**

```
 k : 5    6    7    8    9    10   11   12   13   14   15   16   17   18   19   20
RMSE: 3.78 3.76 3.74 3.73 3.73 3.74 3.75 3.75 3.77 3.78 3.78 3.79 3.80 3.80 3.81 3.82
SE  : .322 .320 .317 .316 .313 .309 .305 .304 .301 .298 .295 .293 .291 .288 .287 .285

show_best(rmse):  k=8 3.73, k=9 3.73, k=7 3.74, k=10 3.74, k=11 3.75
select_best(rmse):           neighbors = 8
select_by_one_std_err(rmse): neighbors = 20
show_best(rsq):   k=8 0.768, k=7 0.768, k=9 0.767, k=6 0.766, k=10 0.766
```

Robustness check (`lab4_robust.R`): the same tuning over five other fold seeds.

```
seed    1: best-RMSE k = 15 (RMSE 3.852); RMSE at k=10 = 3.872; one-SE k = 20
seed    2: best-RMSE k = 13 (RMSE 3.893); RMSE at k=10 = 3.908; one-SE k = 20
seed    3: best-RMSE k = 20 (RMSE 3.970); RMSE at k=10 = 4.005; one-SE k = 20
seed  131: best-RMSE k = 13 (RMSE 3.927); RMSE at k=10 = 3.946; one-SE k = 20
seed 2023: best-RMSE k = 11 (RMSE 3.861); RMSE at k=10 = 3.862; one-SE k = 20
```

For reference only (choosing on the test set would be data leakage): test RMSE is 3.58 with k = 8 and 3.31
with k = 20.

**Interpretation.**
* In the .html's own folds the CV RMSE was still falling at k = 10 (4.59 at k = 1 down to 3.92 at k = 10),
  so on those folds the minimum over 5–20 would very likely sit above 10. Across fold seeds, the best k
  ranges over 8–20, and the gap between it and k = 10 is never more than 0.04 mpg. That is noise next to
  an SE of about 0.3. **k = 10 is about as good as any k in 8–15.**
* Larger k means more averaging: smoother fit, **higher bias, lower variance**, a *simpler* model. That is
  why the one-SE rule uses `desc(neighbors)` and keeps sliding to the largest k still within one SE of
  the best.
* Correct workflow: widen the **grid** and re-run CV, never try new k's on the test set. Then
  `finalize_workflow()` → `fit()` on all of `Auto_train` → evaluate on `Auto_test` **once**.

---

## Activity 5 [L4 Activities after §k-fold Cross-Validation #2]

**Question.** "We considered the metrics RMSE and R² in this example. Figure out how to adapt the code
presented to include the metric MAE (Mean Absolute Error). Create an `autoplot()` of our models' MAE across
folds."

**Answer.** Pass a **yardstick metric set** through the `metrics =` argument of `tune_grid()` (the same
argument works in `fit_resamples()`), then pick MAE in `autoplot()` with `metric = "mae"`. The default for
regression is just RMSE and R²; once you give `metrics =`, *only* the metrics you list are computed, so
list all three.

**Code.**

```r
tune_res2 <- tune_grid(knn_wkflow_cv, resamples = Auto_folds, grid = neighbors_grid2,
                       metrics = metric_set(rmse, rsq, mae))
collect_metrics(tune_res2) %>% filter(.metric == "mae")
show_best(tune_res2, metric = "mae")
autoplot(tune_res2, metric = "mae")          # autoplot(tune_res2) alone draws all 3 panels
```

**Output (CV MAE by k):**

```
 k : 5    6    7    8    9    10   11   12   13   14   15   16   17   18   19   20
MAE: 2.69 2.69 2.69 2.69 2.70 2.71 2.72 2.73 2.74 2.75 2.76 2.77 2.78 2.78 2.79 2.80
SE : .195 .194 .189 .186 .182 .179 .178 .179 .179 .179 .178 .178 .177 .176 .176 .176
show_best(mae): k=6 2.69, k=5 2.69, k=7 2.69, k=8 2.69, k=9 2.70
```

**Plot.** `autoplot()` plots the **mean MAE across the 10 folds** (y) against `# Nearest Neighbors` (x),
one point per k joined by a line. It is flat at about 2.69 for k = 5–8 and then rises steadily to 2.80 at
k = 20. (Use `metric = c("rmse", "mae")` for side-by-side panels.)

**Interpretation.** MAE = mean |y - ŷ|, also in mpg. Errors are not squared, so a few large misses count
for less than they do in RMSE. That is why MAE (2.7) < RMSE (3.7) for the same model; in general
MAE ≤ RMSE. MAE favors slightly smaller k (best at k = 5–8) than RMSE does: a large k smooths over a few
extreme cars, which RMSE punishes more and MAE punishes less. Other yardstick regression metrics you can
put in the set: `rsq_trad`, `mape`, `huber_loss`, `ccc`.

---

## Activity 6 [L4 Activities after §Bootstrap Illustration #1]

**Question.** "Make a density curve plot for the bootstrapped distribution of the slope. Add a line at its
mean."

**Answer.** Filter the unnested results to `term == "horsepower"`, then use `geom_density()` with a
`geom_vline()` at the mean slope. The slope distribution is centered near **-0.160** (.html: mean -0.160;
my 25 resamples: mean -0.1602, range -0.177 to -0.149).

**Code.**

```r
Auto_boots <- bootstraps(Auto)                       # 25 resamples of the full 392 cars (the lab's call)
boot_res <- Auto_boots %>% mutate(models = map(splits, boot_fn))
slope_mean <- boot_res %>% unnest(models) %>% filter(term == "horsepower") %>%
  summarise(m = mean(estimate)) %>% pull(m)
boot_res %>%
  unnest(models) %>%
  filter(term == "horsepower") %>%
  ggplot(aes(x = estimate)) +
  geom_density() +
  geom_vline(xintercept = slope_mean) +     # computed mean, not a hard-coded number
  theme_bw()
```

**Output.**

```
summary of the 25 bootstrap slopes:  Min -0.1771  Q1 -0.1631  Median -0.1603  Mean -0.1602  Q3 -0.1523  Max -0.1487
bootstrap summary (my run):  (Intercept) mean 40.2, sd 0.981 | horsepower mean -0.160, sd 0.00812
bootstrap summary (.html):   (Intercept) mean 40.2, sd 0.849 | horsepower mean -0.160, sd 0.00715
```

**Plot.** A single-humped, roughly bell-shaped density over about -0.18 to -0.145, with a vertical line at
about -0.160. It is bumpy because there are only 25 resamples, and the exact shape changes with the seed.

**Interpretation.** This density is an approximation of the **sampling distribution of β̂₁**: how much
the fitted slope would move from sample to sample. Its spread (SD ≈ 0.007–0.008) is the bootstrap estimate
of SE(β̂₁). Its center sits on the full-data estimate (-0.158), as it should, since bootstrap samples are
drawn from the observed data. Each bootstrap resample is drawn **with replacement**, has n = 392 rows,
and leaves out about 36.8% of the original rows (the out-of-bag rows, the assessment set).

---

## Activity 7 [L4 Activities after §Bootstrap Illustration #2]

**Question.** "Compare the standard deviations we obtained via bootstrapping for the intercept and slope
of this linear model to the standard deviations obtained by fitting one simple linear model to the entire
training set (`lm(mpg ~ horsepower, data = Auto_train)`). What do you notice?"

**Answer.** They are **close: same order of magnitude**, intercept SE ≈ 0.8–1.0 and slope SE ≈ 0.007–0.008.
The details:

| source | data | SE(intercept) | SE(slope) |
|---|---|---|---|
| bootstrap, 25 resamples (.html) | full `Auto`, n = 392 | 0.849 | 0.00715 |
| bootstrap, 25 resamples (my run) | full `Auto`, n = 392 | 0.981 | 0.00812 |
| bootstrap, 1000 resamples (my run) | full `Auto`, n = 392 | 0.832 | 0.00731 |
| `lm()` formula SE | `Auto_train`, n = 272 | **0.895** | **0.00809** |
| `lm()` formula SE | full `Auto`, n = 392 | 0.717 | 0.00645 |

What to notice:
1. With the .html's numbers, the bootstrap SDs (0.849, 0.00715) come out a bit *smaller* than the
   training-set `lm` SEs (0.895, 0.00809). But the comparison is not like-for-like: the lab ran
   `bootstraps(Auto)` on all **392** cars, while the `lm` uses only the **272** training cars. SEs shrink
   like 1/sqrt(n), and sqrt(392/272) ≈ 1.20 accounts for most of the gap.
2. On the **same** data (full `Auto`), the bootstrap SEs are **larger** than the textbook formula SEs
   (0.832 vs 0.717 and 0.00731 vs 0.00645). This is the ISLR §5.3.4 result. The formula
   SE = sqrt(σ̂² / Σ(xᵢ - x̄)²) assumes the linear model is right and the errors have constant variance,
   with the xᵢ held fixed. The mpg–horsepower relationship is curved, so those assumptions fail and the
   formula is off. The bootstrap makes none of these assumptions, so its SE is probably more accurate
   here. (With a quadratic fit, the two agree closely.)
3. 25 resamples is very few. The bootstrap SD itself is noisy: 0.849 in the .html vs 0.981 in my run on
   the same data. Use B in the hundreds or thousands for stable SEs.

**Code.**

```r
summary(lm(mpg ~ horsepower, data = Auto_train))$coefficients
summary(lm(mpg ~ horsepower, data = Auto))$coefficients        # same data the bootstrap used
set.seed(131)
bootstraps(Auto, times = 1000) %>% mutate(models = map(splits, boot_fn)) %>%
  unnest(models) %>% group_by(term) %>% summarise(mean = mean(estimate), sd = sd(estimate))
```

**Output.**

```
lm on Auto_train:      Estimate  Std. Error
(Intercept)          40.3119308 0.895237345
horsepower           -0.1625571 0.008086589
lm on full Auto:
(Intercept)          39.9358610 0.717498656
horsepower           -0.1578447 0.006445501
1000 bootstraps:  (Intercept) mean 40.0 sd 0.832 | horsepower mean -0.158 sd 0.00731
```

**Interpretation.** The SD of a statistic across bootstrap resamples **is** the bootstrap estimate of
that statistic's standard error. The bootstrap is useful because it works for any statistic, including
ones with no closed-form SE (a median, a ratio, a tuned model's RMSE). It is not the course's main tool
for *model assessment*: each resample shares about 63.2% of its distinct rows with the original data, so
error estimates are biased. That is why k-fold CV is the default for tuning.

---

## Key takeaways

* **Always do the initial split first** (`initial_split(prop, strata)` → `training()` / `testing()`),
  even when you also cross-validate. Use the test set **once**, at the very end. Trying new
  hyperparameters on it is **data leakage**.
* **Validation-set approach**: `validation_split()` (now `initial_validation_split()`). Gives one noisy
  estimate, `n = 1`, and no `std_err`.
* **k-fold CV**: `vfold_cv(train, v = 10)` (rsample says *v* where ISLR says *k*). Gives 10 estimates,
  averaged, with `std_err = sd / sqrt(10)`. Fit with `fit_resamples()` (no tuning) or `tune_grid()`
  (tuning). The k in KNN and the v in v-fold are unrelated.
* **Tuning recipe**: mark `neighbors = tune()` → `grid_regular(neighbors(range = c(a, b)), levels = m)` →
  `tune_grid(wf, resamples, grid, metrics = metric_set(...))` → `collect_metrics()` / `show_best()` /
  `autoplot()` → `select_best()` or `select_by_one_std_err()` → `finalize_workflow()` → `fit()` on the
  full training set → `augment()` + `rmse()` on the test set.
* **One-SE rule**: choose the simplest model within 1 SE of the best. For KNN, larger k = simpler, so use
  `desc(neighbors)`. For a penalty, larger penalty = simpler, so use `desc(penalty)`. Watch out when it
  picks a grid boundary (k = 20 here): extend the grid.
* **Metrics**: `metric_set(rmse, rsq, mae)` in `metrics =`; `autoplot(res, metric = "mae")`. MAE ≤ RMSE,
  and RMSE punishes large errors more.
* **Bias–variance in KNN**: small k means flexible, low bias, high variance; large k means smooth, high
  bias, low variance. KNN beats linear regression here because mpg vs horsepower is nonlinear.
* **Bootstrap**: `bootstraps(data, times = B)`, apply a function with `map(splits, fn)` using
  `analysis(split)`, then `unnest()` + `group_by(term)` + `summarise(sd = sd(estimate))`. The SD of the
  bootstrap estimates is the bootstrap SE. It is valid without the linear-model assumptions, so it can
  differ from (here, exceed) `lm`'s formula SE.
* **Traps**: `origin` stored as a number, so convert it with `factor()`; `std_err` is NA with a single
  validation split; CV results depend on the random folds, and package versions change RNG use, so
  differences of 0.01–0.05 in RMSE are noise next to an SE of about 0.3.
