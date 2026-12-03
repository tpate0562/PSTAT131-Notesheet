# Lab 5 — Regularized Regression

- **Source:** `source/labs/lab5/lab-5.Rmd` (code + prose) and `source/labs/lab5/lab-5.html` (knitted output; all 9 embedded images extracted and viewed).
- **What it is:** PSTAT 131/231 Lab 5 ("Lab 5: Regularized Regression"), Week 7. Companion to Slide Set 5 (and the class-imbalance part of Slide Set 4).
- **Size:** Rmd 480 lines. Sections: Introduction (Loading Packages; Data → Regression: Baseball salaries; Classification: Customer churn), Elastic Net Regression (Hyperparameter Tuning, Model Selection, Model Generalizability), Resources. 4 groups of Activities (13 bullets).
- **Main topics:**
  - Regularized (ridge / lasso / elastic net) **linear** regression (`Hitters`, outcome `salary`) and **logistic** regression (`mlc_churn`, outcome `churn`) with the `glmnet` engine.
  - Data prep: `janitor::clean_names()`, `naniar::vis_miss()`, `corrplot()`, recipes with `step_dummy`, `step_normalize`, `step_impute_linear`, `step_pca`; collapsing factor levels with `forcats::fct_collapse()`.
  - Class imbalance with `themis::step_upsample(over_ratio =, skip =)`.
  - Tuning `penalty` and `mixture` jointly with `grid_regular()` + `tune_grid()` over 10-fold CV; `autoplot()`, `collect_metrics()`, `select_by_one_std_err()`, `finalize_workflow()`, `fit()`, `augment()`.

Tag convention: `[L5 §Section]`.

---

## Introduction [L5 §Introduction]
- Lab covers (1) **regularized regression models**, (2) their **hyperparameter tuning** for both **linear** and **logistic** regression, and (3) handling **imbalanced categorical outcomes** with **upsampling** and **downsampling**.
- Packages: `parsnip` (model fitting), `recipes` and `workflows` (transformations), `tune` and `dials` (hyperparameter tuning) — all in `tidymodels`.
- **Regularization (ridge, lasso, …) can be used for both linear and logistic regression.** (For logistic regression the penalty is added to the negative log-likelihood instead of the SSR.)

### Loading Packages [L5 §Loading Packages]
```r
library(tidymodels)
library(ISLR)
library(ISLR2)
library(tidyverse)
library(glmnet)     # engine for regularized regressions
library(modeldata)  # mlc_churn data
library(ggthemes)
library(janitor)    # for naming conventions
library(naniar)     # to assess missing data patterns
library(corrplot)   # for a correlation plot
library(themis)     # for upsampling
tidymodels_prefer()
```
- R gives priority to the **most recently loaded** package when two packages export a function with the same name (a **"conflict"**). `tidymodels_prefer()` resolves tidyverse/tidymodels conflicts in favor of those packages; usually put it after loading all libraries.

---

## Data — Regression: Baseball salaries [L5 §Regression: Baseball salaries]
- **`Hitters`** (ISLR): MLB players; goal = predict **`Salary`** from characteristics (times at bat, hits, division, etc.). 322 rows × 20 columns.
```r
hitters <- as_tibble(Hitters)
head(hitters)
## # A tibble: 6 × 20
##   AtBat  Hits HmRun  Runs   RBI Walks Years CAtBat CHits CHmRun CRuns  CRBI
## 1   293    66     1    30    29    14     1    293    66      1    30    29
## 2   315    81     7    24    38    39    14   3449   835     69   321   414
## ...  (+ CWalks, League <fct>, Division <fct>, PutOuts, Assists, Errors, Salary <dbl>, NewLeague <fct>)
```
- **`janitor::clean_names()`**: converts all column names to one consistent naming convention — by default **snake case** (all lowercase words separated by underscores, "look_like_little_snakes"). `AtBat` → `at_bat`, `HmRun` → `hm_run`, `CAtBat` → `c_at_bat`, `CRBI` → `crbi`, `PutOuts` → `put_outs`, `NewLeague` → `new_league`, `Salary` → `salary`.
```r
hitters <- hitters %>% clean_names()
```
- **Split + folds** (stratified on salary, 75% train, 10-fold CV):
```r
set.seed(3435)
hitters_split <- initial_split(hitters, strata = "salary", prop = 0.75)
hitters_train <- training(hitters_split)    # 240 rows
hitters_test  <- testing(hitters_split)
hitters_fold  <- vfold_cv(hitters_train, v = 10)   # splits <216/24>
```
- **Missingness:** `vis_miss(hitters)` (naniar) — plot (viewed): heat map of observations (rows 0–322) × variables; every variable 0% missing **except `salary` (18.32% missing)**, overall Missing 0.9% / Present 99.1%. Missing salaries scattered throughout the rows.
- **Correlation matrix** of numeric training variables:
```r
hitters_train %>%
  select(is.numeric) %>%                    # numeric columns only
  cor(use = "pairwise.complete.obs") %>%    # handles the missing salaries
  corrplot(type = "lower", diag = FALSE)    # lower triangle, no diagonal 1's
```
  - Plot (viewed): lower-triangle circle plot (blue = positive, red = negative; size/darkness = strength). Two clusters of strong positive correlations:
    - Career stats: **`years`, `c_at_bat`, `c_hits`, `c_runs`, `crbi`, `c_walks`** (and `c_hm_run`) — very strongly correlated with each other.
    - Season stats: **`at_bat`, `hits`, `runs`, `rbi`, `walks`** (and `hm_run`).
    - `salary` moderately positively correlated with most offensive stats, strongest with career stats (`c_runs`, `crbi`, `c_hits`, `c_at_bat`, `c_hm_run`); `assists`–`errors` strongly positive; season vs career stats only weakly correlated; few/weak negatives.
  - Text: "strong positive linear correlations between `years`, `c_hits`, `c_runs`, `crbi`, and `c_walks`… also … between `at_bat`, `hits`, `runs`, `rbi`, and `walks`. We'll try including `step_pca()` to combat this **collinearity**."
- **Activities [L5 §Regression: Baseball salaries]:**
  1. *Access the help page for `Hitters`. Familiarize yourself with the predictor variables and any other useful information about the data.*
  2. *What variables are correlated with `Salary`?*
  3. *How do you think you might choose to handle the missing data in this data set, and why might you choose to handle it that way?*
  4. *Are there any correlations in the data that surprised you? Why or why not?*

### Hitters recipe [L5 §Regression: Baseball salaries]
- Recommended to `prep()` and `bake()` a recipe after setting it up: not necessary, but otherwise recipe errors appear only when models are fit and are hard to trace. Most code errors in the course come from a misspecified recipe.
```r
hitters_recipe <- recipe(salary ~ . , data = hitters_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_impute_linear(salary,
                     impute_with = imp_vars(c_hits, c_runs, crbi, c_walks, c_at_bat),
                     skip = TRUE) %>%
  step_pca(hits, hm_run, runs, rbi, walks,
           num_comp = 1, prefix = "first_pc") %>%
  step_pca(years, c_hits, c_runs, crbi, c_walks, c_at_bat,
           num_comp = 1, prefix = "second_pc")

prep(hitters_recipe) %>% bake(new_data = hitters_train)
```
- Step by step:
  - `recipe(salary ~ ., data = hitters_train)`: outcome `salary`, all other columns predictors.
  - `step_dummy(all_nominal_predictors())`: dummy-codes the factors `league`, `division`, `new_league` → `league_N`, `division_W`, `new_league_N`.
  - `step_normalize(all_predictors())`: centers and scales every predictor to mean 0, SD 1 (recommended before PCA and essential for ridge/lasso so the penalty treats coefficients equally — see [S5.30]).
  - `step_impute_linear(salary, impute_with = imp_vars(...), skip = TRUE)`: imputes missing `salary` values with a **linear regression** on `c_hits, c_runs, crbi, c_walks, c_at_bat`; `skip = TRUE` → not applied when baking new data.
  - `step_pca(..., num_comp = 1, prefix =)`: replaces each group of correlated predictors by its **first principal component** (one column `first_pc1` for the season stats `hits, hm_run, runs, rbi, walks`; one column `second_pc1` for career stats `years, c_hits, c_runs, crbi, c_walks, c_at_bat`), capturing the common information and removing collinearity. (PCA is covered later in the course.)
- Baked output: **tibble 240 × 11** — columns `at_bat`, `c_hm_run`, `put_outs`, `assists`, `errors`, `salary`, `league_N`, `division_W`, `new_league_N`, `first_pc1`, `second_pc1` (predictors standardized, e.g. `league_N` ∈ {1.12, −0.888}). Row 8 still shows `salary = NA` because baking with `new_data = hitters_train` treats it as new data, so the `skip = TRUE` imputation step is skipped (it would be applied with `bake(new_data = NULL)` or during model fitting).

---

## Data — Classification: Customer churn [L5 §Classification: Customer churn]
- **`mlc_churn`** (`modeldata` package): **simulated** data on customer **churn** (customer attrition — whether customers stop doing business with a company) at a **phone company**; predictors include day/evening/night/international minutes, calls, charges, plans, customer-service calls; outcome **`churn`** (yes/no). 5000 rows × 20 columns. Already snake case.
```r
mlc_churn <- modeldata::mlc_churn %>% as_tibble()
mlc_churn %>% head()
## state account_length area_code international_plan voice_mail_plan number_vmail_messages
## total_day_minutes total_day_calls total_day_charge total_eve_minutes total_eve_calls total_eve_charge
## total_night_minutes total_night_calls total_night_charge total_intl_minutes total_intl_calls
## total_intl_charge number_customer_service_calls churn
## e.g. row 1: KS, 128, area_code_415, no, yes, 25, 265., 110, 45.1, 197., ...
```
- No missing data (simulated) — `vis_miss()` can verify.
- **Correlation matrix** (`select(is.numeric) %>% cor() %>% corrplot(type = "lower", diag = FALSE)`) — plot (viewed): essentially all correlations ≈ 0 **except** four dark-blue circles: each **`_charge`** variable vs its **`_minutes`** variable (day, eve, night, intl) — correlation exactly **1.00** (charge is a linear function of minutes; check with `cor()` or `corrplot(method = "number")`).
- Handle the perfect collinearity by **dropping one of each pair** (the charges). (Prose also mentions dropping `state` and `area_code` because of many levels, but the code below only drops the charge variables; `state` is handled later by recoding into regions.)
```r
set.seed(3435)
mlc_churn <- mlc_churn %>%
  select(-c(total_day_charge, total_eve_charge, total_night_charge,
            total_intl_charge))
mlc_split <- initial_split(mlc_churn, strata = "churn", prop = 0.75)
mlc_train <- training(mlc_split)    # 3,749 rows
mlc_test  <- testing(mlc_split)
mlc_fold  <- vfold_cv(mlc_train, v = 10)
```
- **Outcome distribution:** `ggplot(aes(x = churn)) + geom_bar()` — bar chart (viewed): yes ≈ 530, no ≈ 3220 → **class imbalance**.
```r
mlc_train %>%
  group_by(churn) %>%
  summarise(prop = n()/(dim(mlc_train)[1]))
##   churn  prop
## 1 yes   0.141
## 2 no    0.859
```
  - ≈ **86% did not churn, 14% did**; the imbalance makes it hard for the model to learn to predict `yes` → adjust later.
- **Dummy-coding `state`** blows up the columns **from 16 to 66** (50 states + DC → 50 dummies; area code too):
```r
churn_recipe <- recipe(churn ~ ., data = mlc_train) %>%
  step_dummy(all_nominal_predictors())
prep(churn_recipe) %>% bake(new_data = mlc_train)
## # A tibble: 3,749 × 66   (... state_AL, state_AR, state_AZ, state_CA, ... )
```
- Could drop `state`, but churn might differ by state. Bar chart of customers per state, ordered by frequency with `forcats::fct_infreq(state)` (viewed): counts from ≈ 39 (CA) up to ≈ 115 (WV); **at least 30 customers in every state**.
```r
mlc_train %>%
  ggplot(aes(y = forcats::fct_infreq(state))) +
  geom_bar() + theme_base() + ylab("State")
```
- Options for many-level factors (see the `forcats` package):
  - `fct_lump()` — lump the less common levels into "Other"; not sensible here because most states have a fair number of observations.
  - Better: **recode states into US census regions** (Figure 1: US state census regions map) with **`fct_collapse()`**. Easier to do on the whole data set **before** splitting (otherwise the test set must be recoded manually), so the split is redone:
```r
set.seed(3435)
mlc_churn <- mlc_churn %>%
  mutate(region = forcats::fct_collapse(state,
    west      = c("CA","OR","WA","ID","MT","NV","WY","UT","CO","AZ","NM","AK","HI"),
    midwest   = c("ND","SD","NE","KS","MN","IA","MO","WI","IL","MI","IN","OH"),
    northeast = c("ME","VT","NH","MA","CT","RI","NY","PA","NJ"),
    south     = c("TX","OK","AR","LA","KY","TN","MS","AL","WV","DE","MD","VA",
                  "NC","SC","GA","FL","DC"))) %>%
  select(-state)
mlc_split <- initial_split(mlc_churn, strata = "churn", prop = 0.75)
mlc_train <- training(mlc_split)
mlc_test  <- testing(mlc_split)
mlc_fold  <- vfold_cv(mlc_train, v = 10)
```
- Region bar chart (viewed): south ≈ 1270, west ≈ 920, midwest ≈ 885, northeast ≈ 660. `region` needs only **3 dummy variables instead of 49**.

### Handling the imbalance: upsampling [L5 §Classification: Customer churn]
- Training on a severely imbalanced data set can make a model much better at identifying one level than the other; companies care more about correctly identifying who **will** churn.
- Use **`step_upsample()`** from **themis**. **Downsampling** is also reasonable (and would be fine here with many observations), but for course projects losing observations is costly, so upsampling may be better.
- **`step_upsample()` and `step_downsample()` have `skip = TRUE` by default** → their effect is **not applied by `bake()`** (on new data) unless `skip = FALSE`. Demo with `skip = FALSE` to show the counts:
- **`over_ratio = 0.5`** → about half as many `yes` as `no`. Default `over_ratio = 1` (full balance) can cause **overfitting** → trade-off.
```r
churn_recipe_demo <- recipe(churn ~ ., data = mlc_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_upsample(churn, over_ratio = 0.5, skip = FALSE)

prep(churn_recipe_demo) %>% bake(new_data = mlc_train) %>%
  group_by(churn) %>%
  summarise(count = n())
##   churn count
## 1 yes    1609
## 2 no     3219
```
  - 3219 `no` unchanged; `yes` upsampled (with replacement) from ≈ 530 to **1609 ≈ 0.5 × 3219**.
- Final recipe actually used (full balance, default skip = TRUE so only training/analysis data are upsampled):
```r
churn_recipe <- recipe(churn ~ ., data = mlc_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_upsample(churn, over_ratio = 1)
```

---

## Elastic Net Regression [L5 §Elastic Net Regression]
- parsnip has **no dedicated ridge function**: use `linear_reg()` or `logistic_reg()` with **`mixture = 0`** for ridge.
- **`mixture`** = amount of each type of regularization: **`mixture = 0` → only ridge (L2)**; **`mixture = 1` → only lasso (L1)**; **between 0 and 1 → mixture of L1 and L2 = "elastic net"**.
- By tuning `mixture` over [0, 1] **inclusive**, we fit ridge, lasso, **and** a variety of elastic nets at once, across all `penalty` values.
- With the `glmnet` engine we must set a **`penalty`** (= $\lambda$ in slides/textbook). $\lambda = 0$ is equivalent to traditional (unpenalized) linear or logistic regression; upper limit $+\infty$. Choose $\lambda$ by tuning.
```r
en_spec_hitters <- linear_reg(mixture = tune(),
                              penalty = tune()) %>%
  set_mode("regression") %>%
  set_engine("glmnet")

en_spec_churn <- logistic_reg(mixture = tune(),
                              penalty = tune()) %>%
  set_mode("classification") %>%
  set_engine("glmnet")

en_spec_hitters
## Linear Regression Model Specification (regression)
## Main Arguments:
##   penalty = tune()
##   mixture = tune()
## Computational engine: glmnet
```
- `tune()` flags these as values to try; if you don't then use `tune_grid()`, R complains that you must set specific values or give ranges.

### Hyperparameter Tuning [L5 §Hyperparameter Tuning]
- Hyperparameter tuning = fitting many models with different hyperparameter sets to find the one that performs "best". Complexity comes from the number of models tried.
- Here: an **evenly spaced grid search** (regular grid). Fine with 1–2 hyperparameters and simple models (like regularized regression); with many hyperparameters × many levels it becomes **computationally infeasible** → reduce levels or tune fewer hyperparameters (or use iterative search — *Tidy Modeling with R* chapter on iterative search).
- **`tune_grid()` needs 3 things:**
  1. a **`workflow`** object containing the model and preprocessor;
  2. an **`rset`** object containing the resamples to fit within;
  3. a **tibble of parameter values** to evaluate.
  - Optional: a metric set. Defaults: regression → **`rmse` and `rsq`**; classification → **`accuracy` and `roc_auc`**.
```r
en_workflow_churn <- workflow() %>%
  add_recipe(churn_recipe) %>%
  add_model(en_spec_churn)

en_workflow_hitters <- workflow() %>%
  add_recipe(hitters_recipe) %>%
  add_model(en_spec_hitters)
```
- **Grid:** `grid_regular()` makes evenly spaced values. `penalty()` (dials) is **log-scaled by default** (range given in log10 units); `trans = identity_trans()` makes it use the exact values 0 to 1. `mixture()` is not log-scaled, so no `trans`. 10 levels each:
```r
en_grid <- grid_regular(penalty(range = c(0, 1),
                                trans = identity_trans()),
                        mixture(range = c(0, 1)),
                        levels = 10)
```
  - penalty ∈ {0, 0.111, 0.222, …, 1}; mixture ∈ {0, 0.111, …, 1}; **10 × 10 = 100 combinations**. (Without `identity_trans()`, `range = c(0, 1)` would mean $10^0$ to $10^1$, i.e. 1 to 10.)
- Fit everything (the slowest chunk of the lab):
```r
tune_res_hitters <- tune_grid(
  en_workflow_hitters,
  resamples = hitters_fold,
  grid = en_grid
)

tune_res_churn <- tune_grid(
  en_workflow_churn,
  resamples = mlc_fold,
  grid = en_grid
)

tune_res_hitters
## # Tuning results
## # 10-fold cross-validation
## # A tibble: 10 × 4
##    splits           id     .metrics           .notes
##  1 <split [216/24]> Fold01 <tibble [200 × 6]> <tibble [0 × 3]>
##  ...
## 10 <split [216/24]> Fold10 <tibble [200 × 6]> <tibble [0 × 3]>
```
- Reading the output (a **"nested tibble"**, 4 columns × 10 rows):
  - `splits`: info to recreate the analysis/assessment subsets of each resample; `id`: which fold.
  - `.metrics`: list of 10 tibbles, each **200 rows = 100 hyperparameter combinations × 2 metrics** (`rmse`, `rsq` or `accuracy`, `roc_auc`). View with `tune_res_hitters$.metrics`.
  - `.notes`: list of 10 tibbles of warnings/errors; empty 0 × 3 tibbles if nothing went wrong. View with `tune_res_hitters$.notes`.
- Total model fits per data set: 100 combinations × 10 folds = **1000 fits**.

#### `autoplot(tune_res_hitters)` (viewed)
- Two facets (**rmse** top, **rsq** bottom) vs x = **"Amount of Regularization"** (penalty; log10 axis 0.1 to 1.0 — the penalty = 0 points can't appear on a log axis), color = **"Proportion of Lasso Penalty"** (mixture 0, 0.111, …, 1).
- **rmse:** the **mixture = 0 (ridge, red) line is flat at ≈ 325.6**, clearly below all others (≈ 330.0–330.2); lines with lasso share decrease slightly as penalty → 1 (to ≈ 329.5 for mixture = 1).
- **rsq:** ridge flat at ≈ 0.497; others ≈ 0.483, rising slightly to ≈ 0.484–0.485 as penalty increases.
- Interpretation (lab text): y-axis scales are small → performance doesn't vary drastically across models. **Ridge models (0% lasso) do better** (red line consistently better), implying it is better not to shrink predictors all the way to zero as lasso can. Models with some lasso improve slightly as penalty increases but don't reach ridge's level.

#### `autoplot(tune_res_churn)` (viewed)
- Facets **accuracy** (top) and **roc_auc** (bottom) vs Amount of Regularization (0.1–1.0, log scale), color = proportion of lasso penalty.
- At small penalty (0.1) all models have accuracy ≈ 0.77 and ROC AUC ≈ 0.82–0.83.
- **Ridge (mixture 0, red)** degrades only slowly: accuracy ≈ 0.77 → 0.75, ROC AUC ≈ 0.826 → 0.81 at penalty 1. Mixture 0.111 similar (ROC AUC ≈ 0.78 at penalty 1).
- **The larger the lasso proportion, the sooner the model collapses**: accuracy drops to ≈ 0.47–0.49 and **ROC AUC drops to 0.5** (no better than random — all coefficients shrunk to exactly 0, null model predicting a constant) — at penalty ≈ 0.22 for mixture ≥ 0.67, ≈ 0.33 for mixture 0.44–0.56, ≈ 0.44 for 0.33, ≈ 0.67–0.78 for 0.22. (Accuracy ≈ 0.49 rather than 0.86 because the upsampled training data are balanced, so a constant model predicts one class for everybody.)
- Some isolated accuracy spikes (≈ 0.80) just before collapse.

#### `collect_metrics()` (averaged over 10 folds; tibbles 200 × 8)
```r
collect_metrics(tune_res_hitters)
##    penalty mixture .metric .estimator    mean     n std_err .config
##  1   0           0 rmse    standard   326.       10 37.1    Preprocessor1_Model…
##  2   0           0 rsq     standard     0.497    10  0.0729 ...
##  3   0.111       0 rmse    standard   326.       10 37.1
##  4   0.111       0 rsq     standard     0.497    10  0.0729
##  ... (identical for penalty 0.222, 0.333, 0.444 with mixture 0) ... 190 more rows

collect_metrics(tune_res_churn)
##    penalty mixture .metric  .estimator  mean     n std_err
##  1   0           0 accuracy binary     0.771    10 0.00962
##  2   0           0 roc_auc  binary     0.826    10 0.0116
##  3   0.111       0 accuracy binary     0.770    10 0.00842
##  4   0.111       0 roc_auc  binary     0.822    10 0.0115
##  5   0.222       0 accuracy binary     0.765    10 0.00773
##  6   0.222       0 roc_auc  binary     0.820    10 0.0114
##  7   0.333       0 accuracy binary     0.762    10 0.00793
##  8   0.333       0 roc_auc  binary     0.818    10 0.0115
##  9   0.444       0 accuracy binary     0.759    10 0.00763
## 10   0.444       0 roc_auc  binary     0.816    10 0.0116
```
- Hitters ridge RMSE ≈ 326 (thousand dollars; salary is in \$1000s) with SE 37.1; $R^2$ ≈ 0.497.

- **Activities [L5 §Hyperparameter Tuning]:**
  1. *How does `en_grid` change if you set `levels = 100`? `levels = 50`?*
  2. *Investigate the other `grid` functions in `tidymodels`. Try one of them out here. What do you notice?* (e.g., `grid_random()`, `grid_latin_hypercube()`, `grid_max_entropy()`)
  3. *How many models are we fitting for each individual data set here?*
  4. *Interpret the tuning results for the customer churn data set. What general patterns do you see?*

### Model Selection [L5 §Model Selection]
- Choose the "best" values with **`select_best()`** or variants like **`select_by_one_std_err()`**; you must give a **metric**: `rmse` for MLB, `roc_auc` for churn.
```r
best_en_hitters <- select_by_one_std_err(tune_res_hitters,
                          metric = "rmse",
                          penalty,
                          mixture
                          )
best_en_hitters
##   penalty mixture .metric .estimator  mean     n std_err .config    .best .bound
## 1       0       0 rmse    standard    326.    10    37.1 Preproces…  326.   363.
```
  - Best MLB combination: **penalty = 0** (basically traditional linear regression) and **mixture = 0** (no lasso). `.bound` = 326 + 37.1 ≈ 363.
```r
best_en_churn <- select_by_one_std_err(tune_res_churn,
                          metric = "roc_auc",
                          penalty,
                          mixture
                          )
best_en_churn
##   penalty mixture .metric .estimator  mean     n std_err .config    .best .bound
## 1       0       0 roc_auc binary     0.826    10  0.0116 Preproces… 0.827  0.815
```
  - Churn: also **penalty = 0, mixture = 0** → essentially ordinary logistic regression. For ROC AUC (higher is better), `.best` = 0.827 and `.bound` = best − 1 SE ≈ 0.815.
  - Note: the parameters are passed **unwrapped** (`penalty, mixture`), meaning the function sorts them in **ascending** order and treats **smaller** values as simpler. For penalty this is arguably backwards (a *larger* penalty is the simpler model, so `desc(penalty)` would be the parsimonious direction) — this is exactly what the second activity below asks about.
- **Activities [L5 §Model Selection]:**
  1. *Explore what happens when you use `select_best()` instead of `select_by_one_std_error()`.*
  2. *Do you think ascending or descending values of `penalty` and `mixture` are more parsimonious? Explain why.*
  3. *Assuming we go on to fit these models as described, explain in your own words what the functional difference(s) are between them and typical linear or logistic regression.*

### Model Generalizability [L5 §Model Generalizability]
- `finalize_workflow()` replaces `tune()` with the selected values; the **best models are re-fit on the whole training set**.
```r
en_final_hitters <- finalize_workflow(en_workflow_hitters, best_en_hitters)
en_final_hitters <- fit(en_final_hitters, data = hitters_train)

augment(en_final_hitters, new_data = hitters_test) %>%
  rmse(truth = salary, estimate = .pred)
## 1 rmse    standard        388.
```
  - **MLB test RMSE ≈ 388** (vs CV estimate 326).
```r
en_final_churn <- finalize_workflow(en_workflow_churn, best_en_churn)
en_final_churn <- fit(en_final_churn, data = mlc_train)

augment(en_final_churn, new_data = mlc_train) %>%
  roc_auc(churn, .pred_yes)
## 1 roc_auc binary         0.832
```
  - Note: this evaluates on the **training** data (`new_data = mlc_train`) → **training ROC AUC = 0.832**; the test-set evaluation is left as an activity. `roc_auc(truth, .pred_yes)` uses the predicted probability of the first factor level (`yes`), which `augment()` adds as `.pred_yes` (also `.pred_no`, `.pred_class`).
- **Activities [L5 §Model Generalizability]:**
  1. *Evaluate the performance of both of these models on the testing sets.*
  2. *Does the performance of each model increase or decrease when you go from training to testing? Why do you think this might be?*

## Resources [L5 §Resources]
- *Tidy Modeling with R* strongly recommended.

---

## Likely exam points
- Regularization applies to linear **and** logistic regression; `linear_reg()` / `logistic_reg()` with `set_engine("glmnet")`. [L5 §Elastic Net Regression]
- `penalty` = $\lambda$ (≥ 0; 0 = ordinary regression); `mixture` = proportion of L1: 0 = ridge, 1 = lasso, in between = elastic net. No separate ridge function in parsnip. [L5 §Elastic Net Regression]
- `tune_grid()` needs workflow + rset (resamples) + grid; default metrics rmse/rsq (regression), accuracy/roc_auc (classification). [L5 §Hyperparameter Tuning]
- `penalty()` is log10-scaled by default (`range` in log units); use `trans = identity_trans()` for raw values. `mixture()` is not log-scaled. `grid_regular(..., levels = 10)` with 2 parameters → 100 combos; × 10 folds = 1000 fits; `.metrics` has 200 rows per fold.
- `select_by_one_std_err(res, metric = "rmse", penalty, mixture)`; `.bound` = best ± 1 SE. Results: both data sets picked penalty 0, mixture 0.
- Ridge did best on Hitters (RMSE ≈ 326 vs ≈ 330); with high lasso proportions and larger penalties the churn model collapses to ROC AUC 0.5 (all coefficients zero).
- Test RMSE (Hitters) 388; training ROC AUC (churn) 0.832.
- Recipe steps: `step_dummy(all_nominal_predictors())`, `step_normalize(all_predictors())` (needed before regularization/PCA), `step_impute_linear(var, impute_with = imp_vars(...), skip = TRUE)`, `step_pca(..., num_comp = 1, prefix =)`, `step_upsample(churn, over_ratio =, skip =)`.
- `skip = TRUE` (default for upsample/downsample) → step not applied when baking new data (test set left untouched). `over_ratio = 0.5` → minority ≈ half the majority (1609 vs 3219); `over_ratio = 1` (default) → equal counts (risk of overfitting).
- Perfectly collinear predictors (charge = linear function of minutes, r = 1.00) → drop one of each pair. Strongly correlated groups → PCA.
- Many-level factors: `fct_lump()` (lump rare levels) vs `fct_collapse()` (manual grouping, e.g. states → 4 regions → 3 dummies instead of 49). Recode before splitting.
- `clean_names()` → snake_case; `vis_miss()` shows missingness (salary 18.32% missing); `corrplot(type = "lower", diag = FALSE)`; `cor(use = "pairwise.complete.obs")`.

## Terms
regularized regression; ridge; lasso; elastic net; L1 regularization; L2 regularization; hyperparameter tuning; linear regression; logistic regression; imbalanced outcome; upsampling; downsampling; `parsnip`; `recipes`; `workflows`; `tune`; `dials`; `glmnet` (package and engine); `modeldata`; `ggthemes`; `janitor`; `naniar`; `corrplot`; `themis`; `tidymodels_prefer()`; conflict; `Hitters` data; `Salary`/`salary`; `as_tibble()`; `head()`; `clean_names()`; snake case; naming convention; `initial_split(strata =, prop =)`; `training()`; `testing()`; `vfold_cv(v = 10)`; `vis_miss()`; missing data; `select(is.numeric)`; `cor(use = "pairwise.complete.obs")`; `corrplot(type = "lower", diag = FALSE)`; correlation matrix; collinearity; multicollinearity; `step_pca()`; principal components; `num_comp`; `prefix`; `prep()`; `bake(new_data =)`; recipe misspecification; `recipe()`; `step_dummy(all_nominal_predictors())`; `step_normalize(all_predictors())`; `step_impute_linear()`; `impute_with = imp_vars()`; `skip = TRUE`; `first_pc1`; `second_pc1`; `league_N`; `division_W`; `new_league_N`; `mlc_churn`; customer churn; customer attrition; simulated data; `churn`; `_charge` vs `_minutes` variables; perfect correlation 1.00; `corrplot(method = "number")`; `state`; `area_code`; `geom_bar()`; class imbalance; `group_by()`; `summarise()`; `n()`; `dim()`; dummy variables (16 → 66 columns); `forcats`; `fct_infreq()`; `theme_base()`; `ylab()`; `fct_lump()`; `fct_collapse()`; census regions (west, midwest, northeast, south); `region`; `mutate()`; `select(-state)`; `step_upsample(over_ratio =, skip =)`; `step_downsample()`; `over_ratio = 0.5`; `over_ratio = 1`; overfitting; `linear_reg(mixture = tune(), penalty = tune())`; `logistic_reg()`; `set_mode("regression")`; `set_mode("classification")`; `set_engine("glmnet")`; `mixture`; `penalty`; $\lambda$; `tune()`; grid search; evenly spaced grid; iterative search; `tune_grid()`; workflow; `rset`; resamples; metric set; `rmse`; `rsq`; `accuracy`; `roc_auc`; `workflow()`; `add_recipe()`; `add_model()`; `grid_regular(levels =)`; `penalty(range =, trans = identity_trans())`; log scale; `mixture(range =)`; nested tibble; `splits`; `id`; `.metrics`; `.notes`; `autoplot()`; Amount of Regularization; Proportion of Lasso Penalty; `collect_metrics()`; `std_err`; `.config`; other grid functions (`grid_random()`, `grid_latin_hypercube()`, `grid_max_entropy()`); `select_best()`; `select_by_one_std_err()`; `.best`; `.bound`; parsimonious; `finalize_workflow()`; `fit()`; `augment(new_data =)`; `.pred`; `.pred_yes`; `rmse(truth =, estimate =)`; `roc_auc(truth, .pred_yes)`; generalizability; training vs testing performance; Tidy Modeling with R.
