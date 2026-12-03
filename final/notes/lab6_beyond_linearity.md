# Lab 6 — Beyond Linearity (polynomial regression tuning, pruned decision trees)

- **Source:** `source/labs/lab6/lab-6.Rmd` (code + prose) and `source/labs/lab6/lab-6.html` (knitted output; all 5 embedded plots extracted and viewed).
- **What it is:** PSTAT 131/231 Lab 6 ("Lab 6: Beyond Linearity"), Week 8. Bridges Slide Sets 4–5 (tuning by CV) and Slide Set 6 (decision trees: cost-complexity pruning).
- **Size:** Rmd 282 lines. Sections: Introduction (Loading Packages, Data, Activities, The Initial Split), Polynomial Regression Tuning (+ Activities), Pruned Decision Trees (+ Activities), Resources. 9 Activity bullets total.
- **Main topics:**
  - `Wage` data (ISLR): EDA with `corrplot`, grouped bar charts, histograms, `patchwork`.
  - Stratified split + **stratified 5-fold CV**.
  - **Tuning the polynomial degree** via a recipe step: `step_poly(age, degree = tune())`, `degree()` grid, `tune_grid()`, `select_best()`, `metric_set(rmse, rsq)`.
  - **Pruned regression tree**: `decision_tree(cost_complexity = tune())` with `rpart` engine, `cost_complexity(range = c(-3, -1))` (log10 scale), `rpart.plot()`, `extract_fit_engine()`, reading the printed tree.

Tag convention: `[L6 §Section]`.

---

## Introduction [L6 §Introduction]
- Ways to introduce **non-linearity** into a model through **preprocessing**: **polynomial expansion**, **step functions**, and **splines** (only polynomial expansion is actually coded here, plus a decision tree).
- Packages: `parsnip` for model fitting; `recipes` and `workflows` for transformations.
- Data: **`Wage`** (ISLR).

### Loading Packages [L6 §Loading Packages]
```r
library(tidymodels)
library(ISLR)
library(ISLR2)
library(tidyverse)
library(glmnet)
library(modeldata)
library(ggthemes)
library(janitor)     # for naming conventions
library(naniar)      # to assess missing data patterns
library(corrplot)    # for a correlation plot
library(patchwork)   # for putting plots together
library(rpart.plot)  # plotting rpart trees
tidymodels_prefer()
```
- (Prose says `glmnet` is loaded "to perform ridge regression", but no ridge model is fit in this lab.)

### Data [L6 §Data]
- **`Wage`**: wage information plus other variables for ≈ **3,000 male workers in the mid-Atlantic region**. Variables (after `clean_names()`): `year`, `age`, `maritl` (marital status), `race`, `education`, `region`, `jobclass`, `health`, `health_ins`, `logwage`, `wage`.
```r
wage <- as_tibble(Wage) %>%
  clean_names()
# vis_miss(wage)     # no missingness, so the plot isn't printed
```
- **Correlation matrix** of the numeric variables except `logwage`:
```r
wage %>%
  select(is.numeric, -logwage) %>%
  cor() %>%
  corrplot(type = "lower", diag = FALSE)
```
  - Plot (viewed): only 3 numeric variables (`year`, `age`, `wage`). All correlations are weak and positive: `age`–`wage` the largest (light blue, ≈ 0.2), `year`–`age` and `year`–`wage` ≈ 0.05–0.07.
- **Four EDA plots combined with patchwork** (`p1 + p2 + p3 + p4 + plot_layout(ncol = 2)`):
```r
p1 <- wage %>% ggplot(aes(y = education, fill = maritl, x = wage)) +
  stat_summary(fun = "mean", geom = "bar", position = "dodge") + theme_bw()
p2 <- wage %>% ggplot(aes(x = health_ins, fill = jobclass)) +
  geom_bar(position = "fill") + theme_bw()
p3 <- wage %>% ggplot() + geom_histogram(aes(x = wage), fill = "red") + theme_bw()
p4 <- wage %>% ggplot() + geom_histogram(aes(x = age), fill = "blue") + theme_bw()
p1 + p2 + p3 + p4 + plot_layout(ncol = 2)
```
  - `stat_summary(fun = "mean", geom = "bar", position = "dodge")` = bars of the **mean** wage per group, side by side; `geom_bar(position = "fill")` = stacked bars rescaled to proportions.
  - **p1 (viewed):** mean `wage` by `education` (1. < HS Grad, 2. HS Grad, 3. Some College, 4. College Grad, 5. Advanced Degree), dodged by `maritl` (1. Never Married, 2. Married, 3. Widowed, 4. Divorced, 5. Separated). Mean wage increases with education (≈ 70–90 for < HS Grad up to ≈ 120–150 for Advanced Degree); **Married** workers generally have higher mean wages than Never Married; one outlying bar: **Separated with Advanced Degree ≈ 280** (likely a tiny group).
  - **p2 (viewed):** proportion by `health_ins` (1. Yes / 2. No) filled by `jobclass` (1. Industrial / 2. Information): among those **with** health insurance ≈ 53% Information / 47% Industrial; among those **without** ≈ 37% Information / 63% Industrial → the proportion with health insurance differs by job class (information workers more often insured).
  - **p3 (viewed):** histogram of `wage`: right-skewed, mode ≈ 100 (count ≈ 420), most between 50 and 150, plus a separate small cluster of high earners ≈ 250–320.
  - **p4 (viewed):** histogram of `age`: roughly bell-shaped from ≈ 18 to 80, center ≈ 40–45, spike near ≈ 47.
- **Activities [L6 §Data]:**
  1. *Access the help page for `Wage`. Familiarize yourself with the predictor variables that are included.*
  2. *Do you think the variable `region` will be useful in this data set? Why or why not? (Looking at the distribution of the variable might help in answering this question.)*
  3. *What patterns or relationships do you notice between marital status, education level, and average wage?*
  4. *Is the proportion of male employees with health insurance the same across levels of job class?*

### The Initial Split [L6 §The Initial Split]
```r
set.seed(3435)
wage_split <- initial_split(wage, strata = "wage")     # default prop = 3/4

wage_train <- training(wage_split)                     # 2248 rows (n = 2248 in the tree output)
wage_test  <- testing(wage_split)                      # ≈ 752 rows

wage_folds <- vfold_cv(wage_train, v = 5, strata = "wage")   # stratified 5-fold CV
```
- `initial_split()` default `prop = 3/4`. `vfold_cv(v = 5, strata = "wage")` = **stratified** 5-fold CV (folds have similar wage distributions).

---

## Polynomial Regression Tuning [L6 §Polynomial Regression Tuning]
- **Polynomial regression** = polynomial expansion of a variable fed into a linear regression model. **`step_poly()`** does the expansion on one or more variables (orthogonal polynomials by default).
- Tune the **degree** for `age` from 1 to 10. **You can flag a recipe-step argument for tuning** (not just model arguments):
```r
rec_poly <- recipe(wage ~ age, data = wage_train) %>%
  step_poly(age, degree = tune())

lm_spec <- linear_reg() %>%
  set_mode("regression") %>%
  set_engine("lm")

poly_wf <- workflow() %>%
  add_model(lm_spec) %>%
  add_recipe(rec_poly)

degree_grid <- grid_regular(degree(range = c(1, 10)),
                            levels = 10)        # degree = 1, 2, ..., 10

poly_tune <- tune_grid(poly_wf, resamples = wage_folds,
                       grid = degree_grid)
autoplot(poly_tune)
```
- `degree()` (dials) = the tuning-parameter object for polynomial degree.
- **`autoplot(poly_tune)` (viewed):** x = Polynomial Degree (1–10), facets rmse and rsq:
  - **rmse:** ≈ 40.4 at degree 1, big drop to ≈ 39.39 at degree 2, **minimum ≈ 39.32 at degree 3**, then roughly flat/slightly increasing (≈ 39.33–39.37) up to degree 10.
  - **rsq:** ≈ 0.042 at degree 1, ≈ 0.088 at degree 2, **max ≈ 0.091 at degree 3**, then ≈ 0.089–0.090.
- Interpretation (lab text): **none of these models predicts `wage` well**. The biggest gain is from degree 1 to degree 2; beyond that only small fluctuations, so **degree 2 might be optimal in terms of parsimony**. $R^2$ never exceeds ≈ 0.10 → **age alone explains < 10% of the variation in wage**.
- Model fit:
$$\text{Wage} = \beta_0 + f(\text{Age}),\qquad f(\text{Age}) = \beta_1\text{Age} + \dots + \beta_d\text{Age}^d,\quad d = 1,\dots,10,$$
  each of the 10 models fit once per fold → **50 polynomial regressions**.
- Variant: put **several continuous variables** in `step_poly()` with `degree = tune()` → one common degree tuned for all of them simultaneously.
- Select, finalize, fit on the full training set, evaluate on the test set:
```r
best_degree <- select_best(poly_tune)          # (no metric given → defaults to the first metric, rmse, with a warning in newer tune versions) → degree 3
poly_final <- finalize_workflow(poly_wf, best_degree)
poly_final_fit <- fit(poly_final, data = wage_train)

wage_metrics <- metric_set(rmse, rsq)          # call both metrics in one line
augment(poly_final_fit, new_data = wage_test) %>%
  wage_metrics(wage, .pred)
## # A tibble: 2 × 3
##   .metric .estimator .estimate
## 1 rmse    standard     41.5
## 2 rsq     standard      0.0714
```
- **Test RMSE = 41.5, test $R^2$ = 0.0714** (vs CV ≈ 39.3 and ≈ 0.09 → slightly worse on new data).
- `metric_set(rmse, rsq)` creates a function computing several yardstick metrics at once: `wage_metrics(data, truth, estimate)`.
- **Activities [L6 §Polynomial Regression Tuning]:**
  1. *Compare the RMSE and $R^2$ values from the folds to those for the testing set. How did the model do on brand new data?*
  2. *What do you think would happen to the testing RMSE and $R^2$ if we used a model of degree 10 rather than degree 3? Why?*

---

## Pruned Decision Trees [L6 §Pruned Decision Trees]
- Fit and **prune** a decision tree on `Wage`. Continuous outcome → **regression tree**. For a **classification tree**, the only code changes: `set_mode("classification")` and a classification metric (ROC AUC, accuracy, TPR/FPR, …) instead of `rmse(wage, .pred)`.
- Recipe: remove **`region`** (a **constant** in this data set — all workers are from the mid-Atlantic) and **`logwage`** (a function of `wage` itself → must not be used as a predictor: leakage), dummy-code, normalize:
```r
rec_tree <- recipe(wage ~ ., data = wage_train) %>%
  step_rm(region, logwage) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors())
```
- Model: **`decision_tree(cost_complexity = tune())`** with engine **`rpart`** (chosen so we can use `rpart.plot()` later). Other engines exist (`?decision_tree`); most parsnip model functions have multiple engines — "the engine is the package that underlies the tidymodels framework — literally analogous to the engine of a car."
```r
tree_spec <- decision_tree(cost_complexity = tune()) %>%
  set_engine("rpart") %>%
  set_mode("regression")

tree_wf <- workflow() %>%
  add_model(tree_spec) %>%
  add_recipe(rec_tree)
```
- **`cost_complexity`** = the cost-complexity (pruning) parameter $\alpha$ (rpart's `cp`): larger values penalize the number of terminal nodes more → **smaller, more heavily pruned trees** (higher bias, lower variance); smaller values → bigger trees (risk of overfitting). (Cost-complexity criterion from Slide Set 6: minimize $\sum_{m=1}^{|T|}\sum_{i: x_i\in R_m}(y_i - \hat y_{R_m})^2 + \alpha|T|$, where $|T|$ = number of terminal nodes.)
- Grid: **`cost_complexity()` uses `log10_trans()` by default**, so the range $-3$ to $-1$ means $10^{-3}$ to $10^{-1}$; 10 levels → 10 values × 5 folds = **50 decision trees**:
```r
param_grid <- grid_regular(cost_complexity(range = c(-3, -1)), levels = 10)
#   values: 0.001, 0.00167, 0.00278, 0.00464, 0.00774, 0.0129, 0.0215, 0.0359, 0.0599, 0.1

tune_tree <- tune_grid(
  tree_wf,
  resamples = wage_folds,
  grid = param_grid
)
autoplot(tune_tree)
```
- **`autoplot(tune_tree)` (viewed):** x = Cost-Complexity Parameter (log scale, 0.001–0.1):
  - **rmse:** ≈ 35.4 at 0.001, ≈ 35.0 at 0.00167, **minimum ≈ 34.7 at ≈ 0.0028** (≈ 34.7 also at 0.0046), then rises: ≈ 35.5 (0.0077), ≈ 35.8–35.9 (0.013–0.022), ≈ 36.6 (0.036), ≈ 37.2 (0.06), **≈ 38.1 at 0.1**.
  - **rsq:** ≈ 0.284 at 0.001, ≈ 0.291, **max ≈ 0.300 at ≈ 0.0028**, ≈ 0.296, then decreasing to ≈ 0.15 at 0.1.
  - U-shape in RMSE: too little pruning (small cp) → slight overfitting; too much pruning (large cp) → underfitting.
- The pruned tree still isn't amazing but is **considerably better than the polynomial regression** (which only used `age`).
```r
best_complexity <- select_best(tune_tree)        # cost_complexity ≈ 0.00278 (minimum CV RMSE)
tree_final <- finalize_workflow(tree_wf, best_complexity)
tree_final_fit <- fit(tree_final, data = wage_train)

tree_final_fit %>%
  extract_fit_engine() %>%      # pull out the underlying rpart object
  rpart.plot()                  # only works for the rpart engine
```
- **`rpart.plot()` (viewed):** a fairly deep tree, hard to read even after pruning (optimal cp still gives a somewhat deep tree): root node mean 111 (100%); first split `education_X5..Advanced.Degree < 1` (yes → left, 105, 85%; no → right, 150, 15%); left subtree splits on `education_X4..College.Grad`, `health_ins_X2..No`, `maritl_X2..Married`, `education_X3..Some.College`, `age`; right subtree splits on `age`, `health_ins_X2..No`, `health_X2....Very.Good`, `year`, `maritl_X2..Married`. 23 leaves with predicted mean wages from 74 (9% of obs) to 217 (1%). Node color darkness ∝ predicted wage.
- **Printed tree** (`tree_final_fit %>% extract_fit_engine()`), format `node), split, n, deviance, yval` (`*` = terminal node; deviance = RSS in the node; yval = mean wage):
```
n= 2248
  1) root 2248 3830675.00 111.40310
    2) education_X5..Advanced.Degree< 1.005366 1921 2378029.00 104.85590
      4) education_X4..College.Grad< 0.6735272 1425 1362284.00  98.16252
        8) health_ins_X2..No>=0.4150963 525  515598.90  85.39538
         16) maritl_X2..Married< -0.4139678 209   88528.87  74.13634 *
         17) maritl_X2..Married>=-0.4139678 316  383052.90  92.84203
           34) education_X3..Some.College< 0.6766525 238  184053.90  88.22369 *
           35) education_X3..Some.College>=0.6766525 78  178433.40 106.93390
             70) age< 0.8533634 65   65141.35  99.57248 *
             71) age>=0.8533634 13   92157.86 143.74090 *
        9) health_ins_X2..No< 0.4150963 900  711192.00 105.61000
         18) maritl_X2..Married< -0.4139678 277  158258.00  95.02354
           36) education_X3..Some.College< 0.6766525 162   57002.12  89.64713 *
           37) education_X3..Some.College>=0.6766525 115   89976.63 102.59730 *
         19) maritl_X2..Married>=-0.4139678 623  508086.50 110.31700
           38) education_X3..Some.College< 0.6766525 384  310800.10 105.93640 *
           39) education_X3..Some.College>=0.6766525 239  178077.70 117.35540
             78) age< -0.701504 40   25901.08  99.99603 *
             79) age>=-0.701504 199  137699.80 120.84470 *
      5) education_X4..College.Grad>=0.6735272 496  768488.50 124.08570
       10) health_ins_X2..No>=0.4150963 111  150460.00 105.79760
         20) maritl_X2..Married< -0.4139678 32   14554.01  82.39566 *
         21) maritl_X2..Married>=-0.4139678 79  111282.40 115.27690 *
       11) health_ins_X2..No< 0.4150963 385  570200.70 129.35840
         22) age< -0.8742671 70   90843.10 113.39280 *
         23) age>=-0.8742671 315  457549.40 132.90630 *
    3) education_X5..Advanced.Degree>=1.005366 327  886548.40 149.86560
      6) age< -0.7878856 47   31934.32 123.48690 *
      7) age>=-0.7878856 280  816420.20 154.29340
       14) health_ins_X2..No>=0.4150963 50  129666.30 132.79390 *
       15) health_ins_X2..No< 0.4150963 230  658618.20 158.96730
         30) age>=0.9397449 66  159638.30 143.02820
           60) health_X2....Very.Good< -0.4661765 22   28854.95 124.17790 *
           61) health_X2....Very.Good>=-0.4661765 44  119057.40 152.45340 *
         31) age< 0.9397449 164  475464.50 165.38170
           62) year< -0.1625032 77  173395.60 154.33190 *
           63) year>=-0.1625032 87  284346.10 175.16150
            126) maritl_X2..Married< -0.4139678 18   35693.89 148.11840 *
            127) maritl_X2..Married>=-0.4139678 69  232054.20 182.21630
              254) age< -0.3559779 17   13507.18 150.84120 *
              255) age>=-0.3559779 52  196341.40 192.47350
                510) year>=0.8248136 30   79484.23 174.80440 *
                511) year< 0.8248136 22   94719.65 216.56770 *
```
- **Reading the first split** (lab text): nodes 2) and 3): **does the individual have an advanced degree?** `education_X5..Advanced.Degree` is a dummy variable from `education` (0 = no advanced degree, 1 = advanced degree). Node 2) = "score < 0.5" → **no** advanced degree (1921 workers, mean wage ≈ 104.9); node 3) = "score ≥ 0.5" → advanced degree (327 workers, mean wage ≈ 149.9). Makes intuitive sense: an advanced degree → higher wage.
  - Caveat: because the recipe **normalized the dummy variables**, the printed thresholds are on the standardized scale (e.g. `< 1.005366` rather than `< 0.5`), but they still separate 0's from 1's. Similarly `age < -0.79` means age below ≈ 0.79 SD under the mean.
- Node numbering: children of node $m$ are $2m$ (left) and $2m+1$ (right). Root deviance 3,830,675 = total sum of squares of wage in the training set; each split chooses the predictor/cutpoint that most reduces RSS (recursive binary splitting).
- Test performance:
```r
augment(tree_final_fit, new_data = wage_test) %>%
  wage_metrics(wage, .pred)
## 1 rmse    standard      35.8
## 2 rsq     standard       0.307
```
- **Test RMSE = 35.8, test $R^2$ = 0.307.** Compared with the degree-3 polynomial in `age` (41.5, 0.0714): RMSE decreased by ≈ 6 (in wage units — thousands of dollars) and $R^2$ went from ≈ 7% to ≈ 31%. (The lab text says the model "explains approximately 31% of the variance in `age`" — a typo for `wage`.) A random forest or boosted tree might do better → Lab 7.
- **Activities [L6 §Pruned Decision Trees]:**
  1. *Try running the same code but **without** removing `logwage`. What happens? Why does it happen? Does it make sense to use `logwage` to predict `wage`?*
  2. *Explain why we need or want to prune decision trees at all. What tends to happen if we don't prune them?*
  3. *What do you think one of the more useful predictors is in this model? What makes you say so?*

## Resources [L6 §Resources]
- *Tidy Modeling with R* strongly recommended.

---

## Likely exam points
- Non-linearity via preprocessing: polynomial expansion (`step_poly()`), step functions, splines. [L6 §Introduction]
- Recipe arguments can be tuned: `step_poly(age, degree = tune())` + `grid_regular(degree(range = c(1, 10)), levels = 10)`. [L6 §Polynomial Regression Tuning]
- Polynomial model $\text{Wage} = \beta_0 + \beta_1\text{Age} + \dots + \beta_d\text{Age}^d$; 10 degrees × 5 folds = 50 fits. Degree 1 → 2 is the big improvement; best CV RMSE at degree 3 (≈ 39.3); $R^2 < 0.10$. Test RMSE 41.5, $R^2$ 0.0714.
- Larger polynomial degree = more flexible (lower bias, higher variance) → degree 10 would likely do slightly worse on the test set (overfitting) — activity question.
- `metric_set(rmse, rsq)` → one function for multiple metrics.
- Decision tree: `decision_tree(cost_complexity = tune()) %>% set_engine("rpart") %>% set_mode("regression")`; switch to `"classification"` for classification trees. [L6 §Pruned Decision Trees]
- `cost_complexity()` is on the **log10 scale** by default: `range = c(-3, -1)` → 0.001 to 0.1. Larger cost complexity → more pruning → smaller tree (more bias, less variance). Best ≈ 0.0028 (CV RMSE ≈ 34.7).
- Why prune: unpruned trees overfit (low bias, high variance); pruning via cost complexity trades a little bias for lower variance and interpretability.
- Remove constant predictors (`region`) and outcome-derived predictors (`logwage` — leakage) with `step_rm()`.
- `extract_fit_engine()` + `rpart.plot()` to visualize; printed tree format: node), split, n, deviance, yval, `*` = leaf.
- First split = advanced degree or not (most important predictor); tree test RMSE 35.8, $R^2$ 0.307 vs polynomial 41.5 / 0.071.
- Stratified CV: `vfold_cv(v = 5, strata = "wage")`; default `initial_split` prop = 3/4.

## Terms
non-linearity; preprocessing; polynomial expansion; step functions; splines; `parsnip`; `recipes`; `workflows`; `Wage` data; `year`; `age`; `maritl`; `race`; `education`; `region`; `jobclass`; `health`; `health_ins`; `logwage`; `wage`; mid-Atlantic; `glmnet`; `modeldata`; `ggthemes`; `janitor`; `clean_names()`; `naniar`; `vis_miss()`; `corrplot()`; `patchwork`; `plot_layout(ncol =)`; `rpart.plot`; `tidymodels_prefer()`; `as_tibble()`; `select(is.numeric, -logwage)`; `cor()`; `stat_summary(fun = "mean", geom = "bar", position = "dodge")`; `geom_bar(position = "fill")`; `geom_histogram()`; `theme_bw()`; `initial_split(strata =)` (default prop 3/4); `training()`; `testing()`; `vfold_cv(v = 5, strata =)`; stratified cross-validation; polynomial regression; `step_poly(degree = tune())`; orthogonal polynomials; tuning a recipe parameter; `linear_reg()`; `set_mode("regression")`; `set_engine("lm")`; `workflow()`; `add_model()`; `add_recipe()`; `degree()`; `grid_regular(levels =)`; `degree_grid`; `tune_grid(resamples =, grid =)`; `autoplot()`; Polynomial Degree; RMSE; $R^2$; parsimony; $f(\text{Age})$; `select_best()`; `finalize_workflow()`; `fit()`; `metric_set(rmse, rsq)`; `augment(new_data =)`; `.pred`; decision tree; regression tree; classification tree; pruning; pruned decision tree; `step_rm()`; constant predictor; `step_dummy(all_nominal_predictors())`; `step_normalize(all_predictors())`; `decision_tree(cost_complexity = tune())`; cost-complexity parameter ($\alpha$, `cp`); `rpart` engine; engine; `?decision_tree`; `cost_complexity(range =)`; `log10_trans()`; `param_grid`; `tune_tree`; Cost-Complexity Parameter; `best_complexity`; `extract_fit_engine()`; `rpart.plot()`; node; split; n; deviance; yval; terminal node (leaf) `*`; root; dummy variable `education_X5..Advanced.Degree`; `education_X4..College.Grad`; `health_ins_X2..No`; `maritl_X2..Married`; `education_X3..Some.College`; `health_X2....Very.Good`; recursive binary splitting; RSS; overfitting; random forest; boosted tree; Lab 7; Tidy Modeling with R.
