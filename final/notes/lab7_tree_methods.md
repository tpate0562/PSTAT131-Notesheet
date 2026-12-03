# Lab 7 — Tree-Based Methods (Random Forests, Gradient-Boosted Trees, Model Selection)

- **Source:** `source/labs/lab7/lab-7.Rmd` and knitted `source/labs/lab7/lab-7.html` (plus saved tuning results
  `tune_reg.rda`, `tune_class.rda`, `tune_bt_reg.rda`, `tune_bt_class.rda`, which the Rmd loads instead of re-running
  the slow tuning). Plots were extracted from the HTML (`work/tmp/notes_trees/lab7img/`) and looked at.
- **What it is:** PSTAT 131/231 Lab 7 (Week 9). Demonstrates tuning and fitting random forests (`ranger`) and boosted
  trees (`xgboost`) in tidymodels on a regression data set (`Wage`) and a 3-class classification data set
  (`palmerpenguins`), then choosing the best model, fitting it to the training set, and evaluating on the test set.
- **Sections:** Introduction (Loading Packages, Wage Data, Penguin Data, Activities) · Random Forest Models (Activities)
  · Gradient-Boosted Trees (Activities) · Model Selection (Regression Model, Classification Model, Activities) · Resources
- **Main topics:**
  - Stratified initial split and 5-fold CV stratified on the outcome; missing data with `vis_miss()` / `drop_na()`
  - `rand_forest(mtry, trees, min_n)` with engine `ranger` (`importance = "impurity"`); `grid_regular()` with ranges and `levels`
  - `boost_tree(mtry, trees, learn_rate)` with engine `xgboost`; `learn_rate()` on the log10 scale
  - `tune_grid()`, `autoplot()`, `show_best()`, `select_best()`, `finalize_workflow()`, `fit()`, `augment()`
  - Variable importance plots with `vip()`; test RMSE; multiclass ROC AUC (`hand_till`), `roc_curve()`, `conf_mat()`

---

## Introduction [L7 §Introduction]

- Goal: "demonstrating how to tune and fit random forest models and gradient-boosted tree models (or 'boosted trees')",
  on (1) a **regression** data set — the `Wage` data from Lab 6 — and (2) a **classification data set with multiple
  levels of the outcome** — the `palmerpenguins` data. [L7 §Introduction]

### Loading Packages [L7 §Loading Packages]
```r
library(tidymodels)
library(ISLR)
library(ISLR2)
library(tidyverse)
library(glmnet)
library(modeldata)
library(ggthemes)
library(janitor)
library(naniar)
library(xgboost)
library(ranger)
library(vip)
library(corrplot)
library(palmerpenguins) # for the penguins data
tidymodels_prefer()
```
- `xgboost` = boosted-tree engine; `ranger` = random-forest engine; `vip` = variable importance plots; `naniar` =
  missingness visualization (`vis_miss()`); `janitor` = `clean_names()`; `corrplot` = correlation plots;
  `tidymodels_prefer()` resolves function-name conflicts in favor of tidymodels.

### Wage Data [L7 §Wage Data]
- `Wage` (ISLR/ISLR2): wage information and other descriptive variables for about **3,000 males in the mid-Atlantic
  region** of the US. Converted to a tibble with snake_case names:
```r
wage <- as_tibble(Wage) %>% 
  clean_names()
```
- Initial split + **5-fold CV**, both **stratified on the outcome `wage`**:
```r
set.seed(3435)
wage_split <- initial_split(wage, strata = "wage")

wage_train <- training(wage_split)
wage_test <- testing(wage_split)

wage_folds <- vfold_cv(wage_train, v = 5, strata = "wage")
```
  - `initial_split()` default proportion 3/4 training; `strata` makes training/testing (and each fold) have similar
    outcome distributions (for a numeric outcome it stratifies on quartile bins).
  - `vfold_cv(v = 5, strata = )` creates 5 folds of the **training** set only.

### Penguin Data [L7 §Penguin Data]
- Image: Allison Horst's artwork of the three penguin species.
- Background: `iris` is the classic multiclass data set, but there has been discussion about whether its continued use is
  desirable/ethical (blog "It's time to retire the iris data set"). `palmerpenguins` (Allison Horst) is the alternative.
- Data: **344 penguins** from **three species** — **Chinstrap, Gentoo, Adelie** — on **three islands** in the Palmer
  Archipelago, Antarctica. Variables: `species` (outcome), `island`, `bill_length_mm`, `bill_depth_mm`,
  `flipper_length_mm`, `body_mass_g`, `sex` (male/female), `year`.
```r
penguins <- as_tibble(palmerpenguins::penguins)
vis_miss(penguins)
```
- **`vis_miss()` plot**: species 0%, island 0%, bill_length_mm 0.58%, bill_depth_mm 0.58%, flipper_length_mm 0.58%,
  body_mass_g 0.58%, **sex 3.2%**, year 0%; overall Missing 0.7%, Present 99.3%. Two rows are missing all four body
  measurements (and sex).
- Handle missingness by **dropping incomplete rows**:
```r
penguins <- penguins %>% 
  drop_na()
```
  - Lose about **11 observations**: ≈ 3.2% of `sex` is missing and $0.032(344)\approx 11$; the one or two penguins
    missing other values are also missing `sex`, so only 11 rows are dropped total (333 remain).
- Initial split + 5-fold CV stratified on the outcome `species`:
```r
set.seed(3435)
penguin_split <- initial_split(penguins, strata = "species")

penguin_train <- training(penguin_split)
penguin_test <- testing(penguin_split)

penguin_folds <- vfold_cv(penguin_train, v = 5, strata = "species")
```

#### EDA
- **Class balance** (custom color palette via hex codes + `scale_fill_manual()`; `forcats::fct_infreq()` orders bars by
  frequency; `y = (..count..)/sum(..count..)` gives proportions):
```r
custom_pal <- c("#fb7504", "#c65ccc", "#047374")
penguin_train %>% 
  ggplot(aes(x = forcats::fct_infreq(species), fill = species,
             y = (..count..)/sum(..count..))) + 
  geom_bar() +
  scale_fill_manual(values = custom_pal)+
  xlab("Species") +
  ylab("Proportion of Training Set") +
  theme_minimal() +
  theme(legend.position = "none")
```
  - Plot: Adelie ≈ 0.44, Gentoo ≈ 0.36, **Chinstrap ≈ 0.20** of the training set.
  - Lab text: Chinstrap is least common (~20%), but this isn't a **huge** imbalance, so we can likely get away without
    upsampling or downsampling (though we could try).
- **Island by species** (dodged bar chart):
```r
penguin_train %>% 
  ggplot(aes(x = island, fill = species)) +
  geom_bar(position = "dodge") +
  scale_fill_manual(values = custom_pal) +
  xlab("Island") +
  ylab("Count") +
  theme_minimal()
```
  - Plot: Biscoe: Adelie ≈ 36, Gentoo ≈ 89; Dream: Adelie ≈ 38, Chinstrap ≈ 51; Torgersen: Adelie ≈ 35 only.
  - Lab text: include `island` as a predictor — Adelie found in roughly equal amounts on all three islands, but **Gentoo
    only on Biscoe** and **Chinstrap only on Dream**.
- **Flipper length vs body mass by species**:
```r
penguin_train %>% 
  ggplot(aes(x = flipper_length_mm, y = body_mass_g, 
             color = species)) +
  geom_point() +
  scale_color_manual(values = custom_pal) +
  theme_minimal() +
  xlab("Flipper Length (mm)") +
  ylab("Body Mass (g)") + 
  labs(color = "Species")
```
  - Plot: positive association between flipper length (≈170–230 mm) and body mass (≈2700–6300 g). Gentoo (teal) form a
    separate cluster with long flippers (≈ 205–230 mm) and heavy bodies (≈ 4200–6300 g); Adelie (orange) and Chinstrap
    (purple) overlap heavily at shorter flippers (≈ 172–212 mm) and lighter masses (≈ 2700–4800 g).

### Activities (Introduction) [L7 §Introduction Activities]
1. Describe the relationship(s) between body mass, flipper length, and species in the above picture. Do these predictors
   seem like they can help differentiate between species?
2. Make a correlation plot of the numeric variables in `penguins`. What relationships do you see?

---

## Random Forest Models [L7 §Random Forest Models]

### Recipes
- **Wage recipe** — same as for the single pruned decision tree in Lab 6: all predictors, but remove `region` (a
  constant — every observation is from the same region) and `logwage` (a direct function of `wage`, so including it
  would make no sense / leak the outcome); dummy-code nominal predictors; normalize all predictors:
```r
rec_wage <- recipe(wage ~ ., data = wage_train) %>%
  step_rm(region, logwage) %>% 
  step_dummy(all_nominal_predictors()) %>% 
  step_normalize(all_predictors())
```
- **Penguin recipe** — remove `year` (the year the penguins were recorded; likely conveys little information), then
  same steps:
```r
rec_penguin <- recipe(species ~ ., data = penguin_train) %>% 
  step_rm(year) %>% 
  step_dummy(all_nominal_predictors()) %>% 
  step_normalize(all_predictors())
```
- `step_rm()` drops variables; `step_dummy(all_nominal_predictors())` creates indicator columns for factor predictors
  (not the outcome); `step_normalize(all_predictors())` centers and scales (trees don't need it, but it's harmless).

### Model specs and workflows
- Default engine for `rand_forest()` in tidymodels is **`ranger`**. Three hyperparameters flagged for tuning:
  **`mtry`**, **`trees`**, **`min_n`**.
```r
rf_reg_spec <- rand_forest(mtry = tune(), 
                           trees = tune(), 
                           min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>% 
  set_mode("regression")

rf_reg_wf <- workflow() %>% 
  add_model(rf_reg_spec) %>% 
  add_recipe(rec_wage)

rf_class_spec <- rand_forest(mtry = tune(), 
                           trees = tune(), 
                           min_n = tune()) %>%
  set_engine("ranger") %>% 
  set_mode("classification")

rf_class_wf <- workflow() %>% 
  add_model(rf_class_spec) %>% 
  add_recipe(rec_penguin)
```
- Argument meanings:
  - **`mtry`** = number of predictors **randomly sampled as split candidates at each split** (the $m$ of Slide Set 6;
    `mtry` = number of predictors → bagging). Autoplot axis label: "# Randomly Selected Predictors".
  - **`trees`** = number of trees in the ensemble ($B$).
  - **`min_n`** = minimum number of data points in a node required for the node to be split further ("Minimal Node
    Size"); larger `min_n` → shallower, simpler trees.
  - `set_engine("ranger", importance = "impurity")` — engine argument so ranger records **impurity-based variable
    importance** (needed later for `vip()`); `set_mode("regression")` / `set_mode("classification")`.
  - `workflow() %>% add_model() %>% add_recipe()` bundles preprocessing and model.

### Tuning grid
- `mtry` from 1 to 6, `trees` from 200 to 600, `min_n` from 10 to 20, **five levels of each**:
```r
rf_grid <- grid_regular(mtry(range = c(1, 6)), 
                        trees(range = c(200, 600)),
                        min_n(range = c(10, 20)),
                        levels = 5)
rf_grid
```
- Printed output:
```
## # A tibble: 125 × 3
##     mtry trees min_n
##    <int> <int> <int>
##  1     1   200    10
##  2     2   200    10
##  3     3   200    10
##  4     4   200    10
##  5     6   200    10
##  6     1   300    10
##  7     2   300    10
##  8     3   300    10
##  9     4   300    10
## 10     6   300    10
## # … with 115 more rows
```
  - $5\times5\times5=125$ combinations. Note the **integer rounding**: 5 equally spaced values from 1 to 6 become
    **mtry ∈ {1, 2, 3, 4, 6}** (no 5). trees ∈ {200, 300, 400, 500, 600}; min_n ∈ {10, 12, 15, 17, 20}.
  - `grid_regular()` = all combinations of evenly spaced values; `levels` = number of values per parameter;
    `range = c(lo, hi)` sets the limits for each `dials` parameter function (`mtry()`, `trees()`, `min_n()`).

### Tuning (run once, saved, reloaded)
```r
tune_reg <- tune_grid(
  rf_reg_wf, 
  resamples = wage_folds, 
  grid = rf_grid
)
tune_class <- tune_grid(
  rf_class_wf,
  resamples = penguin_folds,
  grid = rf_grid
)
```
```r
save(tune_reg, file = "tune_reg.rda")
save(tune_class, file = "tune_class.rda")
```
- Both chunks have **`eval=FALSE`**: fitting takes a few minutes, so results are saved to `.rda` files and loaded back:
```r
load("tune_reg.rda")
load("tune_class.rda")

autoplot(tune_reg) + theme_minimal()
autoplot(tune_class) + theme_minimal()
```
- `tune_grid(workflow, resamples = folds, grid = grid)` fits every grid combination on every fold and computes default
  metrics (regression: `rmse`, `rsq`; classification: `accuracy`, `roc_auc`).

### Autoplot — wage random forest (`autoplot(tune_reg)`)
- Facets: columns = **Minimal Node Size** 10, 12, 15, 17, 20 (left → right); rows = **rmse** (top) and **rsq** (bottom);
  x = **# Randomly Selected Predictors** (mtry 1–6); colored lines = **# Trees** (200–600).
- RMSE: very high at mtry = 1 (≈ 36.5), drops sharply at mtry = 2 (≈ 34.3), minimum around **mtry = 3–4** (≈ 33.8), then
  rises slightly at mtry = 6 (≈ 34.0–34.3). R² mirrors this: lowest at mtry 1 (≈ 0.314–0.320) and mtry 6, peak ≈ 0.330–0.334
  at mtry 3–4.
- The tree-count lines nearly overlap.
- Lab interpretation: as `mtry` increases, performance improves (RMSE ↓, R² ↑) until about **mtry = 3**, then gets worse
  again; **`trees` doesn't make much of a difference** (lines virtually on top of each other — "and that tends to be the
  case"); **`min_n` = 20** (far right) seems slightly better than `min_n` = 10 (far left).

### Autoplot — penguin random forest (`autoplot(tune_class)`)
- Same layout; rows = **accuracy** (top) and **roc_auc** (bottom).
- Accuracy: ≈ 0.984–0.988 at mtry = 1, falling to ≈ 0.980 at mtry 2–3, ≈ 0.976 at 4, ≈ 0.972–0.976 at 6. ROC AUC:
  ≈ 0.998–0.9995 at mtry 1–3, dropping to ≈ 0.993–0.997 at mtry 6. All values are extremely high (y-axis ranges are very
  narrow: accuracy 0.972–0.988, AUC 0.993–1.000). Smaller mtry is slightly better here; trees and min_n make little
  systematic difference.

### Selecting the best random forests
- Wage by RMSE, penguins by ROC AUC:
```r
show_best(tune_reg, n = 1)
best_rf_reg <- select_best(tune_reg)

show_best(tune_class, n = 1)
best_rf_class <- select_best(tune_class)
```
- Printed:
```
## # A tibble: 1 × 9
##    mtry trees min_n .metric .estimator  mean     n std_err .config              
##   <int> <int> <int> <chr>   <chr>      <dbl> <int>   <dbl> <chr>                
## 1     4   600    20 rmse    standard    33.7     5    1.06 Preprocessor1_Model1…

## # A tibble: 1 × 9
##    mtry trees min_n .metric .estimator  mean     n  std_err .config             
##   <int> <int> <int> <chr>   <chr>      <dbl> <int>    <dbl> <chr>               
## 1     2   200    10 roc_auc hand_till   1.00     5 0.000152 Preprocessor1_Model…
```
  - Best wage RF: **mtry = 4, trees = 600, min_n = 20**, mean CV RMSE **33.7** (33.74469) across n = 5 folds, SE 1.06.
  - Best penguin RF: **mtry = 2, trees = 200, min_n = 10**, mean CV ROC AUC **1.00** (0.9998485), SE 0.000152;
    estimator **`hand_till`** = the Hand–Till multiclass generalization of AUC (average of pairwise AUCs).
  - How to read `show_best()`: one row per candidate (sorted best first); `mean` = average metric across folds; `n` =
    number of folds; `std_err` = standard error of the mean across folds; `.config` = which model configuration.
  - `select_best()` returns the tibble of best hyperparameter values (used with `finalize_workflow()`). (With newer
    tune versions the `metric =` argument should be given explicitly, e.g. `select_best(tune_reg, metric = "rmse")`;
    here the first metric is used by default.)

### Activities (Random Forests) [L7 §Random Forest Activities]
1. How many random forest models are we fitting across folds for each data set (that is, how many are we fitting for the
   `wage` data? How many for the `penguins` data?)
2. Interpret the `autoplot()` results for the `penguins` data.
3. For both these data sets, which of the three hyperparameters we tuned seems to have the biggest effect on model
   performance overall?

---

## Gradient-Boosted Trees [L7 §Gradient-Boosted Trees]

- Same recipes; two new **boosted tree** workflows (regression and classification). Tune `mtry` and `trees` again; we
  *could* tune `min_n` again, but the **learning rate tends to have a much bigger impact on the performance of
  gradient-boosted models**, and to keep the grid size manageable we add **`learn_rate`** instead of `min_n`.
- Default engine for `boost_tree()` is **`xgboost`** ("eXtreme Gradient Boosting").
```r
bt_reg_spec <- boost_tree(mtry = tune(), 
                           trees = tune(), 
                           learn_rate = tune()) %>%
  set_engine("xgboost") %>% 
  set_mode("regression")

bt_reg_wf <- workflow() %>% 
  add_model(bt_reg_spec) %>% 
  add_recipe(rec_wage)

bt_class_spec <- boost_tree(mtry = tune(), 
                           trees = tune(), 
                           learn_rate = tune()) %>%
  set_engine("xgboost") %>% 
  set_mode("classification")

bt_class_wf <- workflow() %>% 
  add_model(bt_class_spec) %>% 
  add_recipe(rec_penguin)
```
- `boost_tree()` arguments: `trees` = number of boosting iterations ($B$); **`learn_rate`** = shrinkage $\lambda$ (rate at
  which the boosting algorithm adapts from iteration to iteration); `mtry` = predictors sampled per split (xgboost column
  subsampling); other tunable args include `tree_depth` ($d$, max depth), `min_n`, `loss_reduction`, `sample_size`,
  `stop_iter`.

### Grid
- Same `mtry` and `trees` ranges; `learn_rate` range `c(-10, -1)` — the default, on the **log10 scale** (default
  transformation, see `?learn_rate`), i.e. from $10^{-10}=1\times10^{-10}$ to $10^{-1}=0.1$:
```r
bt_grid <- grid_regular(mtry(range = c(1, 6)), 
                        trees(range = c(200, 600)),
                        learn_rate(range = c(-10, -1)),
                        levels = 5)
bt_grid
```
- Printed:
```
## # A tibble: 125 × 3
##     mtry trees   learn_rate
##    <int> <int>        <dbl>
##  1     1   200 0.0000000001
##  2     2   200 0.0000000001
##  3     3   200 0.0000000001
##  4     4   200 0.0000000001
##  5     6   200 0.0000000001
##  6     1   300 0.0000000001
##  7     2   300 0.0000000001
##  8     3   300 0.0000000001
##  9     4   300 0.0000000001
## 10     6   300 0.0000000001
## # … with 115 more rows
```
  - learn_rate levels (evenly spaced in log10 from −10 to −1, step 2.25): $10^{-10}$, $10^{-7.75}\approx1.778\times10^{-8}$,
    $10^{-5.5}\approx3.162\times10^{-6}$, $10^{-3.25}\approx5.623\times10^{-4}$, $10^{-1}=0.1$ (these appear as the facet
    labels "Learning Rate: 1e-10", "1.778279410e-08", "3.16227766e-06", "0.0005623413", "0.1").

### Tuning (eval=FALSE, saved, reloaded)
```r
tune_bt_reg <- tune_grid(
  bt_reg_wf, 
  resamples = wage_folds, 
  grid = bt_grid
)
tune_bt_class <- tune_grid(
  bt_class_wf,
  resamples = penguin_folds,
  grid = bt_grid
)
```
```r
save(tune_bt_reg, file = "tune_bt_reg.rda")
save(tune_bt_class, file = "tune_bt_class.rda")
```
```r
load("tune_bt_reg.rda")
load("tune_bt_class.rda")

autoplot(tune_bt_reg) + theme_minimal()
```
```r
autoplot(tune_bt_class) + theme_minimal()
```

### Autoplot — wage boosted trees (`autoplot(tune_bt_reg)`)
- Facet columns = **Learning Rate** (1e-10, 1.78e-8, 3.16e-6, 5.62e-4, 0.1); rows = rmse, rsq; x = mtry; lines = # Trees.
- Learning rates 1e-10, 1.78e-8, 3.16e-6: RMSE ≈ **117** (flat) — the model has barely moved from its starting value
  (learning far too slowly; essentially predicting a constant). R² not shown/undefined for 1e-10, ≈ 0.31–0.32 for the next two.
- Learning rate 5.62e-4: RMSE ≈ 107 (200 trees) down to ≈ 88 (600 trees) — **more trees help** because learning is slow;
  still far from converged.
- Learning rate **0.1**: RMSE ≈ **34–40**, by far the best; at this rate RMSE rises slightly with mtry and R² falls from
  ≈ 0.32 (mtry = 1, 200 trees) to ≈ 0.21 (mtry = 6, 600 trees) — **more trees and more mtry hurt** here (overfitting:
  boosting can overfit as $B$ grows).
- Takeaway: learning rate dominates; tiny λ requires an enormous number of trees.

### Autoplot — penguin boosted trees (`autoplot(tune_bt_class)`)
- Rows = accuracy, roc_auc. Learning rates 1e-10 and 1.78e-8: accuracy ≈ **0.44** (= proportion of the majority class,
  Adelie — predicting one class for all) and ROC AUC = **0.5** (no better than chance). Learning rates 3.16e-6, 5.62e-4,
  0.1: accuracy ≈ 0.98–0.99, ROC AUC ≈ 1.0; mtry and trees make little difference.

### Selecting the best boosted trees
```r
show_best(tune_bt_reg, n = 1)
best_bt_reg <- select_best(tune_bt_reg)

show_best(tune_bt_class, n = 1)
best_bt_class <- select_best(tune_bt_class)
```
```
## # A tibble: 1 × 9
##    mtry trees learn_rate .metric .estimator  mean     n std_err .config         
##   <int> <int>      <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
## 1     1   200        0.1 rmse    standard    34.1     5    1.02 Preprocessor1_M…

## # A tibble: 1 × 9
##    mtry trees learn_rate .metric .estimator  mean     n std_err .config         
##   <int> <int>      <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
## 1     2   300        0.1 roc_auc hand_till      1     5       0 Preprocessor1_M…
```
- Best wage BT: **mtry = 1, trees = 200, learn_rate = 0.1**, CV RMSE **34.1** (34.07487), SE 1.02.
- Best penguin BT: **mtry = 2, trees = 300, learn_rate = 0.1**, CV ROC AUC **1** (perfect in every fold), SE 0.

### Activities (Boosted Trees) [L7 §Gradient-Boosted Trees Activities]
1. Practice interpreting the results for each of these sets of models.

---

## Model Selection [L7 §Model Selection]

- Table of best CV performance (across folds):

  | | Random Forest | Boosted Tree |
  |---|---|---|
  | **RMSE** (wage) | 33.74469 | 34.07487 |

  | | Random Forest | Boosted Tree |
  |---|---|---|
  | **ROC AUC** (penguins) | 0.9998485 | 1 |

- Decision: **best random forest for the wage data** (lower RMSE) and **best boosted tree for the penguin data** (higher
  ROC AUC). Each is fit to the entire training set.

### Regression Model [L7 §Regression Model]
- `importance = "impurity"` was specified in the ranger engine so that `extract_fit_parsnip()` + `vip()` can make a
  variable importance plot.
```r
final_rf_model <- finalize_workflow(rf_reg_wf, best_rf_reg)
final_rf_model <- fit(final_rf_model, wage_train)
```
```r
final_rf_model %>% extract_fit_parsnip() %>% 
  vip() +
  theme_minimal()
```
- `finalize_workflow(wf, best)` replaces the `tune()` placeholders with the selected values; `fit(wf, data)` fits the
  finalized workflow on the full training set; `extract_fit_parsnip()` pulls out the fitted parsnip model; `vip()` plots
  importance.
- **VIP plot (wage RF)**, Importance (impurity = total decrease in node variance/RSS, ×1e5): 
  education_X5..Advanced.Degree ≈ 4.1e5 > age ≈ 3.6e5 > health_ins_X2..No ≈ 2.3e5 > maritl_X2..Married ≈ 1.35e5 >
  education_X4..College.Grad ≈ 1.2e5 > year ≈ 1.15e5 > education_X2..HS.Grad ≈ 1.05e5 > jobclass_X2..Information ≈ 0.65e5
  > health_X2....Very.Good ≈ 0.5e5 > education_X3..Some.College ≈ 0.47e5 (top 10 shown).
- Lab text: the three most useful predictors of wage are **whether or not someone has an advanced degree, their age, and
  whether or not they have health insurance**.
- **Testing RMSE**:
```r
final_rf_model_test <- augment(final_rf_model, wage_test)

rmse(final_rf_model_test, truth = wage, .pred)
```
```
## # A tibble: 1 × 3
##   .metric .estimator .estimate
##   <chr>   <chr>          <dbl>
## 1 rmse    standard        34.4
```
  - Test RMSE **34.4** (close to the CV estimate 33.7 → CV estimated test error well). `augment(fit, new_data)` adds a
    `.pred` column (and `.pred_class`/probabilities for classification) to the data.
- **Actual vs predicted scatterplot**:
```r
final_rf_model_test %>% 
  ggplot(aes(x = wage, y = .pred)) +
  geom_point(alpha = 0.5) +
  theme_minimal()
```
  - Plot: x = actual wage (≈ 20–320), y = `.pred` (≈ 65–185). Main cloud of wages 50–200 shows a positive trend but with
    much scatter; a separate cluster of very high actual wages (≈ 270–320) has predictions of only ≈ 110–180 — the model
    badly **underpredicts the extreme high wages** (and predictions are compressed toward the middle: low wages are
    somewhat overpredicted).

### Classification Model [L7 §Classification Model]
- No need for `importance = "impurity"` because **xgboost stores variable importance by default**.
```r
final_bt_model <- finalize_workflow(bt_class_wf, best_bt_class)
final_bt_model <- fit(final_bt_model, penguin_train)
```
```r
final_bt_model %>% extract_fit_parsnip() %>% 
  vip() +
  theme_minimal()
```
- **VIP plot (penguin BT)**, Importance (xgboost gain): bill_length_mm ≈ 0.34 > flipper_length_mm ≈ 0.185 >
  bill_depth_mm ≈ 0.175 > island_Dream ≈ 0.143 > body_mass_g ≈ 0.125 > island_Torgersen ≈ 0.03 > sex_male ≈ 0.005.
- Lab text: top three predictors of species were **bill length, bill depth, and flipper length**.
- **Testing ROC AUC** — multiclass: instead of a single `.pred_Yes` column, select **all** predicted-probability columns
  with `.pred_Adelie:.pred_Gentoo` (selects first, last and any in between):
```r
final_bt_model_test <- augment(final_bt_model, 
                               penguin_test) %>% 
  select(species, starts_with(".pred"))

roc_auc(final_bt_model_test, truth = species, .pred_Adelie:.pred_Gentoo)
```
```
## # A tibble: 1 × 3
##   .metric .estimator .estimate
##   <chr>   <chr>          <dbl>
## 1 roc_auc hand_till          1
```
  - Test ROC AUC ≈ **1** ("basically perfect").
- **ROC curves** (one per class, one-vs-all):
```r
roc_curve(final_bt_model_test, truth = species, .pred_Adelie:.pred_Gentoo) %>% 
  autoplot()
```
  - Three panels (Adelie, Chinstrap, Gentoo), x = 1 − specificity, y = sensitivity: each curve goes straight up to
    sensitivity 1 at 1 − specificity = 0 (perfect separation), dotted diagonal = random classifier.
- **Confusion matrix**:
```r
conf_mat(final_bt_model_test, truth = species, 
         .pred_class) %>% 
  autoplot(type = "heatmap")
```
  - Heatmap (rows = Prediction, columns = Truth):

    | Prediction \ Truth | Adelie | Chinstrap | Gentoo |
    |---|---|---|---|
    | Adelie | 36 | 0 | 0 |
    | Chinstrap | **1** | 17 | 0 |
    | Gentoo | 0 | 0 | 30 |

  - 84 test penguins, 83 correct → test accuracy $83/84\approx0.988$. Lab text: only **one** penguin misclassified — an
    actual **Adelie predicted as Chinstrap**.
  - `.pred_class` = class with the highest predicted probability (for multiclass, the plurality class).

### Activities (Model Selection) [L7 §Model Selection Activities]
1. Interpret the scatterplot of predicted vs. actual values for the wage data. Does our model tend to overpredict or
   underpredict wage? Do you think excluding those observations with an extremely high wage might affect model
   performance? Do you think it might make sense to do so? Why or why not?
2. Do you think using a different threshold for probabilities would result in the penguin model's correctly predicting
   every single observation? What threshold value(s) was used in creating the confusion matrix here? How do you know?

## Resources [L7 §Resources]
- The free book *Tidy Modeling with R* (https://www.tmwr.org/) is strongly recommended.

---

## Likely exam points

- **`rand_forest(mtry, trees, min_n)`**: `mtry` = # predictors randomly sampled at each split (RF's $m$; = number of
  predictors → bagging); `trees` = # trees $B$; `min_n` = minimum node size to split. Engine `"ranger"` (default); add
  `importance = "impurity"` in `set_engine()` to get variable importance for `vip()`.
- **`boost_tree(mtry, trees, learn_rate, tree_depth, min_n, ...)`**: engine `"xgboost"` (default); `learn_rate` = shrinkage
  λ; `trees` = $B$; `tree_depth` = $d$. xgboost stores importance by default.
- **Learning rate dominates boosting performance**: tiny rates (1e-10 … 3e-6) never learn in 200–600 trees (RMSE ≈ 117,
  accuracy = majority-class rate 0.44, AUC = 0.5); λ = 0.1 is best here. Smaller λ needs more trees (at λ = 5.6e-4 more
  trees help a lot). At a large λ more trees/mtry can overfit.
- **Number of trees in RF barely matters** once large enough (lines overlap) — RF doesn't overfit as trees increase.
- **mtry** for the wage RF: too small (1) is bad, best ≈ 3–4, worse at 6 (approaching bagging; trees more correlated).
- `grid_regular(..., levels = 5)` with 3 parameters → $5^3=125$ candidates; integer parameters get rounded (mtry 1–6 →
  1, 2, 3, 4, 6). `learn_rate(range = c(-10, -1))` is on the **log10** scale → $10^{-10}$ to $0.1$.
- General count: number of model fits in `tune_grid()` = (number of grid candidates) × (number of folds) (+ the final fit).
- Stratify `initial_split()` and `vfold_cv()` on the outcome (`strata = "wage"`, `strata = "species"`).
- `eval=FALSE` + `save()`/`load()` of `.rda` tuning results to avoid re-running slow tuning when knitting.
- Workflow: recipe → spec with `tune()` → `workflow()` → `grid_regular()` → `tune_grid()` → `autoplot()` /
  `show_best()` / `select_best()` → `finalize_workflow()` → `fit()` on training → `augment()` on test → metric
  (`rmse()`, `roc_auc()`), `roc_curve()`, `conf_mat()`.
- `show_best()` columns: hyperparameters, `.metric`, `.estimator`, `mean` (CV average), `n` (folds), `std_err`, `.config`.
- Multiclass ROC AUC uses the **Hand–Till** estimator; pass all probability columns `.pred_Adelie:.pred_Gentoo`.
- Model selection by CV metric: wage RF (RMSE 33.74) beat BT (34.07); penguins BT (AUC 1) beat RF (0.99985). Test results:
  wage RF test RMSE 34.4; penguin BT test AUC 1, 1 error in 84 (Adelie → Chinstrap).
- VIP: wage — advanced degree, age, health insurance; penguins — bill length, flipper length, bill depth.
- Remove `logwage` (function of the outcome — leakage) and `region` (constant) from the Wage recipe; remove `year` in the
  penguin recipe.
- Missing data: `vis_miss()` shows % missing per variable; `drop_na()` removed 11 rows (sex missing 3.2%).
- Class imbalance: Chinstrap ≈ 20% — not severe; could upsample/downsample if needed.

## Terms

tree-based methods; random forest; gradient-boosted trees; boosted trees; Wage data; palmerpenguins; penguins; iris;
Adelie; Chinstrap; Gentoo; island (Biscoe, Dream, Torgersen); bill_length_mm; bill_depth_mm; flipper_length_mm;
body_mass_g; sex; year; wage; logwage; region; education; age; health_ins; maritl; jobclass; health; multiclass
classification; regression; `library()`; tidymodels; ISLR; ISLR2; tidyverse; glmnet; modeldata; ggthemes; janitor;
naniar; xgboost; ranger; vip; corrplot; `tidymodels_prefer()`; `as_tibble()`; `clean_names()`; snake case;
`set.seed()`; `initial_split()`; `strata`; `training()`; `testing()`; `vfold_cv()`; `v = 5`; 5-fold cross-validation;
stratified sampling; `vis_miss()`; missingness; `drop_na()`; EDA; class balance; upsampling; downsampling;
custom color palette; hex codes; `scale_fill_manual()`; `scale_color_manual()`; `forcats::fct_infreq()`; `geom_bar()`;
`position = "dodge"`; `geom_point()`; `theme_minimal()`; correlation plot; `recipe()`; `step_rm()`; `step_dummy()`;
`all_nominal_predictors()`; `step_normalize()`; `all_predictors()`; `rand_forest()`; `mtry`; `trees`; `min_n`; `tune()`;
`set_engine("ranger", importance = "impurity")`; impurity importance; `set_mode()`; `workflow()`; `add_model()`;
`add_recipe()`; `grid_regular()`; `mtry(range = )`; `trees(range = )`; `min_n(range = )`; `levels`; `tune_grid()`;
`resamples`; `grid`; `eval=FALSE`; `save()`; `load()`; `.rda`; `autoplot()`; # Randomly Selected Predictors; Minimal Node
Size; # Trees; rmse; rsq; R²; accuracy; roc_auc; `show_best()`; `n = 1`; `select_best()`; `.metric`; `.estimator`;
`mean`; `std_err`; `.config`; `hand_till`; Hand–Till multiclass AUC; `boost_tree()`; `learn_rate`; learning rate;
shrinkage; `learn_rate(range = c(-10, -1))`; log10 transformation; xgboost (eXtreme Gradient Boosting); `tree_depth`;
model selection; `finalize_workflow()`; `fit()`; `extract_fit_parsnip()`; `vip()`; variable importance plot; test RMSE;
`augment()`; `.pred`; `rmse(truth = , estimate)`; predicted vs actual plot; overpredict; underpredict; `select()`;
`starts_with(".pred")`; `.pred_Adelie:.pred_Gentoo`; `roc_auc()`; `roc_curve()`; sensitivity; 1 − specificity;
`conf_mat()`; `autoplot(type = "heatmap")`; `.pred_class`; confusion matrix; probability threshold; Tidy Modeling with R.
