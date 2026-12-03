# Lab 5 (Regularized Regression): solutions to every Activity

Source: `source/labs/lab5/lab-5.Rmd` (+ knitted `lab-5.html`).
Code actually run (`final/solutions/labs/code/`):
* `lab5.R`: the whole lab in order, plus all activities;
* `lab5_extra.R`: what `penalty = 0` really means for glmnet, plus unpenalized baselines;
* `lab5_tables.R`: penalty × mixture tables from the saved tuning results.

R 4.5.3, tidymodels 1.5.0, tune 2.1.0, dials 1.4, glmnet 4.x.

**Cross-check with the .html.** The Hitters numbers match exactly: CV RMSE 325.6 (.html "326"),
R² 0.497, SE 37.1, the one-SE pick (penalty 0, mixture 0), and test RMSE 387.6 (.html "388"). The churn
numbers are close but not identical, because `step_upsample()` is random: CV ROC AUC at (0, 0) is 0.825
vs 0.826 in the .html, and training ROC AUC is 0.8316 vs 0.832. Newer `tune` also adds `brier_class`
to the default classification metrics, and `select_*()` now returns only the parameter columns.

Setup (from the lab):

```r
hitters <- as_tibble(Hitters) %>% clean_names()
set.seed(3435)
hitters_split <- initial_split(hitters, strata = "salary", prop = 0.75)   # 240 train / 82 test
hitters_train <- training(hitters_split); hitters_test <- testing(hitters_split)
hitters_fold <- vfold_cv(hitters_train, v = 10)
hitters_recipe <- recipe(salary ~ ., data = hitters_train) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors()) %>%
  step_impute_linear(salary, impute_with = imp_vars(c_hits, c_runs, crbi, c_walks, c_at_bat), skip = TRUE) %>%
  step_pca(hits, hm_run, runs, rbi, walks, num_comp = 1, prefix = "first_pc") %>%
  step_pca(years, c_hits, c_runs, crbi, c_walks, c_at_bat, num_comp = 1, prefix = "second_pc")
# churn: drop the 4 *_charge columns, collapse state -> region (west/midwest/northeast/south),
# set.seed(3435); 75/25 split stratified on churn (3749 train / 1251 test); 10 folds;
churn_recipe <- recipe(churn ~ ., data = mlc_train) %>% step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>% step_upsample(churn, over_ratio = 1)
en_spec_hitters <- linear_reg(mixture = tune(), penalty = tune()) %>% set_engine("glmnet")
en_spec_churn   <- logistic_reg(mixture = tune(), penalty = tune()) %>% set_engine("glmnet")
en_grid <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()),
                        mixture(range = c(0, 1)), levels = 10)
tune_res_hitters <- tune_grid(en_workflow_hitters, resamples = hitters_fold, grid = en_grid)
tune_res_churn   <- tune_grid(en_workflow_churn,   resamples = mlc_fold,     grid = en_grid)
```

---

## Activities after §Data (Regression: Baseball salaries)

### Activity 1.1 [L5 Activities after §Data #1]

**Question.** "Access the help page for `Hitters`. Familiarize yourself with the predictor variables and
any other useful information about the data."

**Answer.** `?Hitters` (package ISLR) describes **Major League Baseball data from the 1986 and 1987
seasons**: **322 players × 20 variables**. The outcome is **`Salary`, the 1987 opening-day annual salary
in thousands of dollars**. The predictors fall into four groups:

* **1986 season batting**: `AtBat`, `Hits`, `HmRun` (home runs), `Runs`, `RBI` (runs batted in), `Walks`.
* **Career totals**: `Years` (years in the majors), `CAtBat`, `CHits`, `CHmRun`, `CRuns`, `CRBI`, `CWalks`.
* **1986 fielding**: `PutOuts`, `Assists`, `Errors`.
* **Factors** (2 levels each): `League` (A/N at end of 1986), `Division` (E/W at end of 1986),
  `NewLeague` (A/N at start of 1987).

Other useful facts: the data come from StatLib (1988 ASA Graphics Poster Session); the salaries are from
*Sports Illustrated* (April 20, 1987). **`Salary` is missing for 59 players**; it is the only variable
with missing values. After `clean_names()` the names are snake case: `at_bat`, `c_hm_run`, `crbi`,
`new_league`, …

**Code.** `?Hitters`, `glimpse(hitters)`, `colSums(is.na(hitters))`.

---

### Activity 1.2 [L5 Activities after §Data #2]

**Question.** "What variables are correlated with `Salary`?"

**Answer.** Every numeric predictor except two fielding stats is moderately and positively correlated
with salary. **Career statistics are the strongest** (r ≈ 0.52–0.59), then 1986 batting (r ≈ 0.32–0.45)
and `years` (0.39). **`assists` (0.06) and `errors` (0.04) are essentially uncorrelated** with salary.

**Code.**

```r
hitters_train %>% select(where(is.numeric)) %>% cor(use = "pairwise.complete.obs") %>%
  .[, "salary"] %>% sort(decreasing = TRUE) %>% round(3)
```

**Output (training set, pairwise complete):**

```
c_hm_run  crbi  c_runs  c_hits  c_at_bat  c_walks  walks   rbi   hits   runs  years  at_bat  put_outs  hm_run  assists  errors
   0.589 0.588   0.559   0.537     0.520    0.518  0.451 0.448  0.436  0.402  0.386   0.373     0.330   0.317    0.062   0.040
mean salary by division: E 659.6  vs  W 417.5      by league: A 540.0  vs  N 523.7
```

**Interpretation.** Pay tracks a player's **track record** (career totals and years in the league) more
than one season's numbers, and it tracks **offense** much more than fielding. Among the factors,
`division` matters (East players earn about $240k more on average) and `league` barely matters. No
single r is above 0.6, so a multi-predictor model is needed. Many predictors are highly correlated with
each other (see 1.4), which is the setting where ridge and PCA help.

---

### Activity 1.3 [L5 Activities after §Data #3]

**Question.** "How do you think you might choose to handle the missing data in this data set, and why
might you choose to handle it that way?"

**Answer.** Only the **outcome** `salary` is missing: 59 / 322 rows (18.3%), of which 42 are in training
and 17 in test. Two defensible choices:

1. **Drop the rows with missing salary (complete-case analysis).** This is my preferred choice, and it is
   what ISLR does (`na.omit(Hitters)` → 263 players). Do it before splitting with
   `filter(!is.na(salary))`, or in the recipe with `step_naomit(salary, skip = TRUE)`. Reasons: the
   missing value is the *response*. An imputed salary is not real information; it is a prediction from
   the same predictors the model will use. Training on imputed responses makes the X→y relationship look
   cleaner than it is (the imputed points lie exactly on a linear surface), which shrinks residual
   variance and flatters training error. Test rows with no salary cannot be scored anyway.
2. **Impute, as the lab does**: `step_impute_linear(salary, impute_with = imp_vars(c_hits, c_runs, crbi,
   c_walks, c_at_bat), skip = TRUE)`. The argument for it: salary is fairly well predicted by the career
   stats (r ≈ 0.52–0.59), so a linear imputation is plausible, and it keeps 18% more training rows in a
   small data set. `skip = TRUE` means the imputation happens only when the recipe is prepped on
   training data. On new data (test set or CV assessment folds) the NA salaries stay NA, and yardstick
   drops them (`na_rm = TRUE`). You can see this in the lab's own output: `bake(new_data = hitters_train)`
   still shows `NA` (42 of them), while `bake(new_data = NULL)` (the retained training data) shows 0 NAs.

Caveat for either choice: are the values **missing completely at random**? The 59 players with no salary
had far fewer 1986 at-bats (280 vs 404) and hits (71 vs 108) but similar careers. They look like part-time
or injured players, so dropping them (or imputing from career stats only) may bias the sample toward
regulars. Whatever you choose, it must be decided from the training data only, which is why the lab puts
it inside the recipe.

**Output.**

```
NA counts: salary 59, every other column 0   (train 42 of 240, test 17 of 82)
           n  years  c_hits  hits  at_bat
observed 263   7.31   722.2 107.8   403.6
missing   59   8.03   697.0  70.7   279.7
```

---

### Activity 1.4 [L5 Activities after §Data #4]

**Question.** "Are there any correlations in the data that surprised you? Why or why not?"

**Answer (from the training correlation matrix).**

*Not surprising (they follow from how the stats are built):*
* Career totals are almost perfectly correlated with each other and with `years`: `c_at_bat`–`c_hits`
  0.995, `c_hits`–`c_runs` 0.987, `years`–`c_at_bat` 0.91. They are all running totals that grow with
  time in the league.
* The 1986 counts are correlated with each other: `at_bat`–`hits` 0.97, `hits`–`runs` 0.93,
  `hm_run`–`rbi` 0.86. More plate appearances means more of everything.
  These two blocks are why the lab collapses each block into one principal component (`step_pca`).

*Possibly surprising:*
* **`assists`–`errors` = 0.73**, the strongest link involving the fielding stats. It makes sense once you
  think about position: infielders (shortstop, 2B, 3B) handle the ball the most, so they pile up both
  assists *and* errors. A large error count is partly a sign of playing a hard position every day.
* **Fielding is almost unrelated to pay** (`assists` 0.06, `errors` 0.04 with salary). Good or bad
  defense barely shows up in salary; hitting and seniority do.
* **`years` is uncorrelated with 1986 production** (`years`–`at_bat` 0.02, `years`–`runs` -0.03). Being
  a veteran does not mean you played more or hit better in that one season.
* Small **negative** correlations between power and assists (`c_hm_run`–`assists` -0.17,
  `hm_run`–`assists` -0.11). Power hitters tend to play first base, outfield or DH, where there are few
  assists.

---

## Activities after §Hyperparameter Tuning

### Activity 2.1 [L5 Activities after §Elastic Net > Hyperparameter Tuning #1]

**Question.** "How does `en_grid` change if you set `levels = 100`? `levels = 50`?"

**Answer.** `grid_regular()` crosses `levels` evenly spaced values of each parameter, so the grid has
levels² rows:
* `levels = 10` (lab): 10 × 10 = **100** combos, spacing 1/9 ≈ 0.111;
* `levels = 50`: 50 × 50 = **2,500** combos, spacing 1/49 ≈ 0.0204;
* `levels = 100`: 100 × 100 = **10,000** combos, spacing 1/99 ≈ 0.0101.

The range stays [0, 1] for both parameters with the endpoints included; only the resolution changes. The
cost grows with the square: with 10 folds that is 25,000 or 100,000 fits per data set, against 1,000 for
the lab. `levels` can also differ by parameter: `levels = c(penalty = 20, mixture = 5)` gives 100 combos.

**Code / Output.**

```r
g100 <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = 100)
g50  <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = 50)
# levels=100: 10000 rows; 100 penalties, step 0.01010101
# levels=50:  2500 rows;  50 penalties, step 0.02040816
```

Note: without `trans = identity_trans()` (in new dials the argument is spelled `transform`), `penalty()`
lives on a **log10 scale** with default range [-10, 0], i.e. λ from 1e-10 to 1.
`grid_regular(penalty(), levels = 5)` gives 1e-10, 3.2e-8, 1e-5, 0.0032, 1.

---

### Activity 2.2 [L5 Activities after §Elastic Net > Hyperparameter Tuning #2]

**Question.** "Investigate the other `grid` functions in `tidymodels`. Try one of them out here. What do
you notice?"

**Answer.** Besides `grid_regular()` (a full lattice), dials has **`grid_random()`** (independent uniform
draws) and the **space-filling designs** `grid_latin_hypercube()` and `grid_max_entropy()`. In dials ≥ 1.3
these last two are deprecated in favor of **`grid_space_filling()`**. All of them take `size =` (the
number of candidate combinations) instead of `levels =`. What I noticed:

* **Not a lattice.** With `size = 100`, `grid_random()` gives 100 *distinct* penalty values and 100
  distinct mixture values. A regular grid with 100 points has only 10 of each. Space-filling and random
  grids try many more values of each parameter for the same budget.
* **Latin hypercube = even coverage of each axis.** With `size = 10`, each of the 10 equal-width bins of
  penalty *and* of mixture is hit exactly once (output below). A regular grid would need 100 points to
  show 10 distinct values per parameter.
* **Random grids can clump or leave gaps.** They are not reproducible without `set.seed()`.
* **Dimension.** For 1–2 parameters, regular grids are fine. With many parameters, regular grids blow up
  (levels^p), and random or space-filling grids are the practical choice.

**Code / Output.**

```r
set.seed(131)
grid_latin_hypercube(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 10)
#   penalty mixture        (sorted by penalty)
#   0.0831  0.616
#   0.1301  0.817
#   0.2803  0.400
#   0.3999  0.282
#   0.4303  0.055
#   0.5011  0.960
#   0.6445  0.722
#   0.7868  0.413
#   0.8554  0.516
#   0.9633  0.120
# bins [0,.1],(.1,.2],...,(.9,1]: penalty 1 1 1 1 1 1 1 1 1 1 ; mixture 1 1 1 1 1 1 1 1 1 1
# (warning: grid_latin_hypercube() deprecated in dials 1.3.0; use grid_space_filling())

set.seed(131)
grid_space_filling(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 10)
# a Latin-square-like design: penalties 0, .111, ..., 1 each paired once with a different mixture

grid_random(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 100)
# 100 rows; 100 unique penalties
```

Tuning Hitters with a 25-point Latin hypercube on the **default log-scale** penalty gave best
CV RMSE 329.9 (penalty 0.53, mixture 0.88). That is no better than the regular grid's 325.6, because no
point landed exactly at mixture = 0, and pure ridge behaves specially in glmnet (see 3.3).

---

### Activity 2.3 [L5 Activities after §Elastic Net > Hyperparameter Tuning #3]

**Question.** "How many models are we fitting for each individual data set here?"

**Answer.** **1,000 per data set**: 100 (penalty, mixture) combinations × 10 folds. That is 2,000 across
both data sets, plus one final fit on the full training set for each chosen model. That is why each
fold's `.metrics` tibble has 100 × 2 = 200 rows for Hitters (rmse, rsq). In tune 2.1.0 the churn one has
300 rows, because `brier_class` is now a default classification metric.

Detail worth knowing: glmnet fits the **whole λ path in one call**, so tune uses the "submodel trick". For
each fold it makes only one glmnet call per mixture value (10 mixtures × 10 folds = **100 actual glmnet
fits**) and reads all 10 penalties off each path. Conceptually there are still 1,000 models evaluated.

---

### Activity 2.4 [L5 Activities after §Elastic Net > Hyperparameter Tuning #4]

**Question.** "Interpret the tuning results for the customer churn data set. What general patterns do you
see?"

**Answer.**

1. **Best = (almost) no penalty.** The top ROC AUC is about **0.826**, at penalty = 0 for every mixture.
   Pure ridge at penalty 0 gives 0.825. With about 3,700 training rows and only 18 predictor columns after dummies,
   there is little variance to cut, so shrinkage does not help discrimination.
2. **More penalty → worse.** ROC AUC falls as the penalty grows for every mixture, and so does Brier
   (0.170 at penalty 0 → 0.25).
3. **Ridge degrades gently, lasso falls off a cliff.** Mixture 0 only slips from 0.825 to 0.814 by
   penalty = 1. For mixture ≥ 0.22, once the penalty passes a threshold, ROC AUC drops to exactly
   **0.500** and Brier to **0.250**. At that point the lasso part has set *every* coefficient to 0, so
   the model predicts the same probability (about 0.5, because training was upsampled to 50/50) for
   every customer and cannot rank anyone. The collapse happens where **penalty × mixture ≳ 0.15**
   (mixture 0.67 at penalty 0.222, mixture 0.33 at 0.444, mixture 0.22 at 0.667). The all-zero solution
   depends only on the L1 part λα, because the ridge term has zero gradient at β = 0.
4. **Accuracy is misleading here.** Accuracy is about 0.77 at the best models. That is *below* the
   no-information rate of 0.86 (always say "no"), because upsampling pushes the model to predict "yes"
   more often, trading specificity for sensitivity. The highest-accuracy cells (0.806 at penalty 0.556,
   mixture 0.22) are heavily shrunk models that predict "no" more often, *not* better models. The
   collapsed models score 0.489–0.494: the constant prediction falls on "yes" in some folds (accuracy
   about 0.14) and on "no" in others (about 0.86), and the 10-fold average is about 0.49. With class
   imbalance, choose by **ROC AUC**, as the lab does.
5. The y-axis spread among the non-collapsed models is small (0.79–0.826), as with Hitters. For Hitters,
   ridge (mixture 0) is best (325.6 vs 330 for the rest) and the RMSE barely moves over penalties 0–1,
   because λ ≤ 1 is tiny on a salary scale of hundreds of thousands of dollars.

**Output (`lab5_tables.R`, CV ROC AUC; rows = penalty, columns = mixture):**

```
 penalty     0  0.11  0.22  0.33  0.44  0.56  0.67  0.78  0.89     1
   0.000 0.825 0.826 0.826 0.826 0.826 0.826 0.826 0.826 0.826 0.826
   0.111 0.823 0.825 0.824 0.820 0.816 0.811 0.806 0.805 0.804 0.800
   0.222 0.821 0.823 0.816 0.806 0.804 0.771 0.506 0.500 0.500 0.500
   0.333 0.819 0.820 0.807 0.796 0.506 0.500 0.500 0.500 0.500 0.500
   0.444 0.818 0.816 0.803 0.506 0.500 0.500 0.500 0.500 0.500 0.500
   0.556 0.817 0.812 0.766 0.500 0.500 0.500 0.500 0.500 0.500 0.500
   0.667 0.816 0.807 0.506 0.500 0.500 0.500 0.500 0.500 0.500 0.500
   1.000 0.814 0.793 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500
accuracy at penalty 0: 0.765-0.766 ; collapsed cells: 0.489/0.494 ; max 0.806 (pen 0.556, mix 0.22)
show_best(roc_auc): penalty 0, mixture 0.222, 0.8263 (SE 0.0111), essentially tied with the other penalty-0 rows
```

**Plot.** `autoplot(tune_res_churn)` draws one panel per metric with x = penalty and one colored line per
mixture: flat-topped lines that peel off downward, the high-mixture lines dropping to 0.5 first.
**Trap:** autoplot draws penalty on a log10 axis (the parameter's default transform), so the penalty = 0
points become -Inf and are dropped. That is the "log-10 transformation introduced infinite values"
warning, and it means the best models are not shown on the plot.

---

## Activities after §Model Selection

### Activity 3.1 [L5 Activities after §Model Selection #1]

**Question.** "Explore what happens when you use `select_best()` instead of `select_by_one_std_error()`."

**Answer.** `select_best()` returns the combination with the **numerically best mean** CV metric and
ignores the SE and simplicity:
* **Hitters**: penalty = 0, mixture = 0, the **same** as the lab's one-SE pick. All ten ridge rows are
  tied at RMSE 325.6, and `select_best()` takes the first.
* **Churn**: **penalty = 0, mixture = 0.222** (ROC AUC 0.8263), versus (0, 0) from the lab's one-SE call.
  The difference is in the 4th decimal (0.8263 vs 0.8253), well inside one SE (0.011), so it is
  practically meaningless.

The two functions only differ in an interesting way when you tell `select_by_one_std_err()` the *right*
direction of simplicity (next activity). The lab's call sorts ascending, so it treats the least
penalized model as the simplest. That is why it lands on (0, 0), basically the same answer as
`select_best()`.

**Output.**

```
select_best(tune_res_hitters, metric = "rmse")   -> penalty 0, mixture 0      (RMSE 325.6, SE 37.1)
select_best(tune_res_churn, metric = "roc_auc")  -> penalty 0, mixture 0.222  (ROC AUC 0.8263, SE 0.0111)
lab's select_by_one_std_err(..., penalty, mixture): Hitters (0, 0); churn (0, 0)   [.html: .best 0.827, .bound 0.815]
```

---

### Activity 3.2 [L5 Activities after §Model Selection #2]

**Question.** "Do you think ascending or descending values of `penalty` and `mixture` are more
parsimonious? Explain why."

**Answer.** **Descending, for both.** Use `desc(penalty), desc(mixture)`.
* **Larger penalty λ** means more shrinkage: coefficients closer to zero, fewer effective degrees of
  freedom, lower variance. That is a simpler model, and λ → ∞ gives the intercept-only model.
* **Larger mixture α** means more L1 (lasso) weight, so more coefficients set **exactly** to zero: a
  sparser model with fewer predictors. On the Hitters lasso path, the number of nonzero coefficients goes
  10 → 4 as λ goes from 0 to 100.

The order you list them sets the sort priority: the first argument is the primary key. The lab wrote
ascending `penalty, mixture`, which picks the *least* regularized model within one SE. That is backwards.

**Code / Output.**

```r
select_by_one_std_err(tune_res_hitters, metric = "rmse",    desc(penalty), desc(mixture))  # penalty 1,     mixture 1
select_by_one_std_err(tune_res_churn,   metric = "roc_auc", desc(penalty), desc(mixture))  # penalty 0.667, mixture 0
```

Hitters: every model is within one SE (SE ≈ 37 while RMSE only ranges 325.6–330.2), so the most
regularized corner (1, 1) is chosen. Even that is barely penalized at this scale: the lasso path for
salary starts at λ_max ≈ 276, so λ = 1 removes nothing. **The [0, 1] penalty grid is far too narrow for
an outcome measured in $1000s**; a log-scale range (e.g. `penalty(range = c(-2, 3))`) would be better.
Churn: the largest penalty still within one SE (best 0.8263 - 0.0111 = 0.815) is 0.667 with ridge
(ROC AUC 0.816). Any mixture > 0 at that penalty is outside the bound.

---

### Activity 3.3 [L5 Activities after §Model Selection #3]

**Question.** "Assuming we go on to fit these models as described, explain in your own words what the
functional difference(s) are between them and typical linear or logistic regression."

**Answer.** Ordinary least squares and logistic regression pick β to fit the training data as well as
possible: OLS minimizes RSS, logistic maximizes the likelihood. **Elastic net adds a penalty on the size
of the coefficients.** glmnet minimizes

  linear:  (1/2n) Σᵢ (yᵢ - β₀ - xᵢᵀβ)²  +  λ [ (1-α)/2 · ‖β‖₂² + α · ‖β‖₁ ]
  logistic: -(1/n) · log-likelihood(β₀, β)  +  λ [ (1-α)/2 · ‖β‖₂² + α · ‖β‖₁ ]

with λ = `penalty` and α = `mixture`. The consequences:
* **Shrinkage**: the coefficients are pulled toward 0, so they are biased but less variable. That trade
  can lower test error, especially with many predictors, correlated predictors, or p close to or above n.
* **Lasso part (α > 0)**: some coefficients become **exactly 0**, so the model selects variables
  automatically. **Ridge part (α < 1)**: correlated predictors share the weight instead of taking wild
  ±values, and a unique solution exists even when p > n.
* **Scale matters**: the penalty treats all β's equally, so predictors must be **standardized**
  (`step_normalize`). The intercept is not penalized. OLS predictions do not depend on predictor scaling.
* **Tuning and inference**: λ and α must be chosen by CV. There are no classical standard errors or
  p-values for penalized coefficients.
* The model form is unchanged: a linear predictor, and for logistic, log-odds linear in x with
  probabilities through the logistic function. Only *how β is estimated* changes.

**But for the models the lab actually chose (penalty = 0)**, there is a subtle point:
* With **mixture > 0** and penalty 0, glmnet effectively reproduces ordinary regression: CV RMSE about
  330, the same as plain `lm` with this recipe (330.0).
* With **mixture = 0 (ridge), "penalty = 0" is *not* OLS in tidymodels.** parsnip fits glmnet's default
  λ path and predicts at `s = penalty`, and any `s` below the path's smallest λ is clamped to that
  smallest λ. For ridge the default path stops at λ_min ≈ 27.7 here, versus 0.28 for lasso. So the
  "penalty 0" ridge model really is ridge with λ ≈ 27.7: its coefficients are visibly shrunk (`at_bat`
  -21.8 vs -76.9 OLS, `first_pc1` 49.0 vs 74.3). That is also why ridge's RMSE is flat at 325.6 across
  penalties 0–1, and better than OLS's 330. The lab's sentence "penalty value of 0, meaning that it's
  basically traditional linear regression" is therefore only approximately right.

**Output (`lab5_extra.R`):**

```
default glmnet lambda path (salary in $1000s): ridge max 276503.5 min 27.65 | enet(0.5) min 0.47 | lasso max 276.5 min 0.283
ridge coef at s=0 equals coef at smallest path lambda?  TRUE
                   lm ridge_s0 lasso_s0
at_bat         -76.86   -21.83   -71.05
assists         87.12    62.24    85.08
first_pc1       74.29    48.97    71.46
CV RMSE: plain lm 330 (SE 36.4)  vs  ridge "penalty 0" 325.6 (SE 37.1)
ridge CV RMSE by penalty: 0-30: 326 | 60: 324 | 100: 325 | 200: 327 | 400: 336 | 1000: 360
```

---

## Activities after §Model Generalizability

### Activity 4.1 [L5 Activities after §Model Generalizability #1]

**Question.** "Evaluate the performance of both of these models on the testing sets."

**Answer.**
* **Hitters (elastic net at penalty 0, mixture 0, i.e. ridge at λ_min): test RMSE = 387.6** (about
  $388k), R² = 0.282, MAE = 273.3. Only 65 of the 82 test players have an observed salary; the 17 NAs
  are dropped.
* **Churn (logistic elastic net at penalty 0, mixture 0): test ROC AUC = 0.830**, accuracy 0.779,
  sensitivity 0.740, specificity 0.785.

**Code.**

```r
augment(en_final_hitters, new_data = hitters_test) %>% metric_set(rmse, rsq, mae)(truth = salary, estimate = .pred)
en_final_churn <- finalize_workflow(en_workflow_churn, best_en_churn) %>% fit(data = mlc_train)
c_test <- augment(en_final_churn, new_data = mlc_test)          # the lab scored mlc_train by mistake
c_test %>% metric_set(roc_auc, accuracy, sensitivity, specificity)(truth = churn, estimate = .pred_class, .pred_yes)
c_test %>% conf_mat(truth = churn, estimate = .pred_class)
```

**Output.**

```
Hitters test:  rmse 387.6   rsq 0.2824   mae 273.3
Churn test:    roc_auc 0.8300   accuracy 0.7786   sensitivity 0.7401   specificity 0.7849
          Truth
Prediction yes  no
       yes 131 231
       no   46 843
```

(`yes` is the first factor level, so it is the "event" for `roc_auc(churn, .pred_yes)` and for
sensitivity. The model catches 131 of 177 churners, at the cost of 231 false alarms.)

---

### Activity 4.2 [L5 Activities after §Model Generalizability #2]

**Question.** "Does the performance of each model increase or decrease when you go from training to
testing? Why do you think this might be?"

**Answer.** **Both get worse on the test set. Hitters gets much worse; churn barely changes.**

| | training | CV estimate | testing |
|---|---|---|---|
| Hitters RMSE (lower is better) | **318.2** (R² 0.524) | 325.6 | **387.6** (R² 0.282) |
| Churn ROC AUC (higher is better) | **0.832** | 0.825 | **0.830** |
| Churn sensitivity | 0.789 | n/a | 0.740 |

Why:
* **Training error is optimistic.** The model was fit to those exact rows, so it is always at least as
  good on them as on new data. The gap measures overfitting plus sampling noise.
* **Hitters drops a lot** because:
  1. The data are **small**: 198 observed training salaries and only **65 scored test players**, so test
     RMSE is very noisy. The CV SE is about 37, and a test RMSE 62 above the CV estimate is under
     2 SEs.
  2. Salary is **right-skewed with big outliers**. The five worst test errors are each $750k–$1.26M
     (e.g. predicted $1.75M for a player paid $487.5k). Squared errors are dominated by a few players.
  3. **Imputed training salaries** (42 rows) lie exactly on a linear function of career stats, so they
     are easy to fit and they flatter the training RMSE.
* **Churn barely moves** because n is large (3,749 train / 1,251 test) relative to 18
  coefficients, so the logistic model has low variance and little room to overfit. Its training ROC AUC
  is a near-unbiased guide. Sensitivity drops more (0.79 → 0.74) because the minority class has only 177
  test cases.
* Note: the lab's last chunk computed the churn ROC AUC on **`mlc_train`** (0.832), which is training
  performance, not generalization. The test set should be scored once, at the end.

---

## Key takeaways

* **Elastic net in parsnip**: `linear_reg()` / `logistic_reg()` with `penalty = λ` and `mixture = α`,
  engine `"glmnet"`. α = 0 is ridge (L2), α = 1 is lasso (L1), in between is elastic net. λ = 0 is the
  unpenalized fit. **Always `step_normalize()` predictors first**: the penalty is scale dependent.
* **Lasso zeros coefficients (selection); ridge only shrinks** (handles collinearity, p > n). Whether
  everything collapses to zero depends on λα. A collapsed classifier gives ROC AUC = 0.5 (and
  Brier = 0.25 at p = 0.5).
* **Parsimony direction**: larger penalty and larger mixture are simpler, so use
  `select_by_one_std_err(res, desc(penalty), desc(mixture), metric = ...)`. The first argument is the
  primary sort key. `select_best()` ignores simplicity.
* **Grids**: `grid_regular(..., levels = L)` has L^p rows. `penalty()` defaults to log10 scale (1e-10 to
  1); use `trans`/`transform = identity_trans()` for a raw scale. Alternatives: `grid_random()` and
  `grid_space_filling()` (formerly `grid_latin_hypercube`, `grid_max_entropy`), which take `size =`.
* **Model count** = grid size × folds (100 × 10 = 1,000 here). glmnet's submodel trick fits one path per
  mixture per fold.
* **glmnet quirk**: parsnip predicts at `s = penalty` on glmnet's default λ path, and `s` below the
  path's minimum is clamped. For ridge that minimum can be large (27.7 here), so "penalty 0 ridge" is not
  OLS. Pick the penalty range to match the scale of the outcome.
* **Recipes**: `step_impute_linear(..., skip = TRUE)` imputes the training data only; NA outcomes in new
  data are dropped by yardstick. `step_upsample(churn, over_ratio = r)` (themis) is skipped at bake by
  default and needs `skip = FALSE` to see its effect. `fct_collapse()` turns states into regions so you
  need 3 dummies instead of 49. `step_pca()` merges highly correlated blocks. `clean_names()` makes snake
  case.
* **Imbalanced classes**: upsample or downsample *inside the recipe* (so only analysis folds are
  resampled). Judge by ROC AUC, not accuracy, which can sit below the no-information rate.
* **Generalization**: training > CV ≥ test is typical. Small, skewed data (Hitters) give big, noisy
  gaps; large data with simple models (churn) give almost none. Evaluate on the test set once.
* **autoplot trap**: penalty = 0 disappears on the default log-scale x-axis.
