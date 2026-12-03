# Homework 4 — Resampling

- **Source:** `source/homework/homework-4/homework-4.Rmd` and `source/homework/homework-4/homework-4.html` (the knitted HTML contains only the question text — no code output or plots). Data note: `source/homework/homework-4/data/_duplicates_removed.txt` says the zip also shipped `abalone.csv` + codebook (identical to `source/homework/homework-2/data/`) and `titanic.csv` + codebook (identical to `source/homework/homework-3/data/`).
- **What it is:** PSTAT 131/231 Homework 4 ("Homework 4", section "Resampling"), assigned Week 8. 14 questions: Section 1 Regression (abalone age) Q1–Q6, Section 2 Classification (Titanic survival) Q7–Q12, "Required for 231 Students" Q13–Q14.
- **Main topics:**
  - Stratified train/test split + 5-fold cross-validation; meaning and purpose of $k$-fold CV vs the validation set approach.
  - Tuning and comparing three model types by CV: KNN (`kknn`, tune `neighbors`), linear/logistic regression, elastic net (`glmnet`, tune `penalty` and `mixture`) with `grid_regular()` and `tune_grid()`.
  - Counting the number of model fits across folds and grid combinations.
  - Selecting the best model by mean CV RMSE / ROC AUC (with standard errors), `finalize_workflow()`, `fit()`, `augment()`; comparing test vs CV performance.
  - Class imbalance with `step_upsample()`.
  - (231) Least-squares estimate in the intercept-only model and the covariance between LOOCV estimators.

**No solutions are written here** (other agents solve the homework); each question is transcribed in full with the concepts it tests.

Tag convention: `[HW4 Qn]`.

---

## Preamble [HW4 intro]
- Work with **two** previously used data sets:
  - **Classification:** predict which passengers **survived** the **Titanic** shipwreck (`data/titanic.csv`).
  - **Regression:** predict **abalone age** (`data/abalone.csv`).
- *"Load the data from `data/titanic.csv` and `data/abalone.csv` into R and refresh your memory about the variables they contain using their attached codebooks."*
- *"Make sure to change `survived` and `pclass` to factors, as before, and make sure to generate the `age` variable as `rings` + 1.5!"*
- *"Remember that you'll need to set a seed at the beginning of the document to reproduce your results."*

### Data reference (from the codebooks / CSV headers in HW2/HW3 folders)
- **abalone.csv** (4177 rows): `type` (nominal: M, F, I = infant), `longest_shell` (mm, longest shell measurement), `diameter` (mm, perpendicular to length), `height` (mm, with meat in shell), `whole_weight` (g), `shucked_weight` (g, weight of meat), `viscera_weight` (g, gut weight after bleeding), `shell_weight` (g, after being dried), `rings` (integer; **+1.5 gives the age in years**). Outcome: `age = rings + 1.5`.
- **titanic.csv** (891 rows): `passenger_id`, `survived` (Yes/No), `pclass` (ticket class 1/2/3), `name`, `sex`, `age` (years; has missing values), `sib_sp` (# siblings/spouses aboard), `parch` (# parents/children aboard), `ticket`, `fare`, `cabin`, `embarked` (C = Cherbourg, Q = Queenstown, S = Southampton).
- **"Same recipe from Homework 2"** (abalone, HW2 Q3): predict `age` with all other predictors **except `rings`** (rings determines age exactly → leakage); steps: (1) dummy code categorical predictors (`type`); (2) interactions between `type` and `shucked_weight`, `longest_shell` and `diameter`, `shucked_weight` and `shell_weight`; (3) center all predictors; (4) scale all predictors. (HW2 Q2: split with stratified sampling, choose proportions.)
- **"Same recipe from Homework 3"** (Titanic, HW3 Q4): predict `survived` with ticket class, sex, age, number of siblings/spouses aboard, number of parents/children aboard, passenger fare; `step_impute_linear()` for missing `age`; `step_dummy()` for categorical predictors; interactions between sex and passenger fare, and between age and passenger fare. (HW3 Q1: split stratified on `survived`.)

---

## Section 1: Regression (abalone age)

### Question 1 [HW4 Q1]
> Follow the instructions from Homework 2 to split the data set, stratifying on the outcome variable, `age`. You can choose the proportions to split the data into. Use *k*-fold cross-validation to create 5 folds from the training set.
>
> Set up the same recipe from Homework 2.

- Tests: `initial_split(abalone, prop =, strata = age)`, `training()`/`testing()`, `vfold_cv(train, v = 5)` (optionally `strata = age`), recipe steps `step_dummy()`, `step_interact()`, `step_center()`, `step_scale()` (or `step_normalize()`), excluding `rings`.

### Question 2 [HW4 Q2]
> In your own words, explain what we are doing when we perform *k*-fold cross-validation:
> - What **is** *k*-fold cross-validation?
> - Why should we use it, rather than simply comparing our model results on the entire training set?
> - If we split the training set into two and used one of those two splits to evaluate/compare our models, what resampling method would we be using?

- Tests: definition/algorithm of $k$-fold CV ([S4.15]: split into $k$ folds, hold out each fold once, average the $k$ errors: $\text{CV}_{(k)} = \frac1k\sum\text{MSE}_i$); why training-set performance is overly optimistic (overfitting; training error decreases with flexibility [S4.23]); CV gives an estimate of test error plus a standard error, uses all training data for both fitting and assessment; the **validation set approach** ([S4.6–S4.11]).

### Question 3 [HW4 Q3]
> Set up workflows for three models:
> 1. *k*-nearest neighbors with the `kknn` engine, tuning `neighbors`;
> 2. linear regression;
> 3. elastic net **linear** regression, tuning `penalty` and `mixture`.
>
> Use `grid_regular` to set up grids of values for all of the parameters we're tuning. Use values of `neighbors` from $1$ to $10$, the default values of penalty, and values of mixture from $0$ to $1$. Set up 10 levels of each.
>
> How many models total, **across all folds**, will we be fitting to the **abalone data**? To answer, think about how many folds there are, how many combinations of model parameters there are, and how many models you'll fit to each fold.

- Tests: `nearest_neighbor(neighbors = tune()) %>% set_engine("kknn") %>% set_mode("regression")`; `linear_reg() %>% set_engine("lm")`; `linear_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet")`; `workflow() %>% add_model() %>% add_recipe()`.
- Grids: `grid_regular(neighbors(range = c(1, 10)), levels = 10)`; `grid_regular(penalty(), mixture(range = c(0, 1)), levels = 10)` — **default `penalty()` range is $10^{-10}$ to $10^{0}$ on the log10 scale**; `levels = 10` per parameter → a 2-parameter regular grid has $10 \times 10$ combinations.
- Counting principle: total fits $=$ (number of folds) $\times$ (number of candidate models = sum over model types of their grid sizes; an untuned model counts as 1).

### Question 4 [HW4 Q4]
> Fit all the models you created in Question 3 to your folded data.
>
> *Suggest using `tune_grid()`; see the documentation and examples included for help by running `?tune_grid`. You can also see the code in **Lab 4** for help with the tuning process.*

- Tests: `tune_grid(workflow, resamples = folds, grid = grid)` for the tuned models; `fit_resamples(workflow, resamples = folds)` (or `tune_grid` without a grid) for plain linear regression. ([L4 §k-fold Cross-Validation])

### Question 5 [HW4 Q5]
> Use `collect_metrics()` to print the mean and standard errors of the performance metric ***root mean squared error (RMSE)*** for each model across folds.
>
> Decide which of the models has performed the best. Explain how/why you made this decision. Note that each value of the tuning parameter(s) is considered a different model; for instance, KNN with $k = 4$ is one model, KNN with $k = 2$ another.

- Tests: `collect_metrics()` output columns (`mean`, `n`, `std_err`), filtering to `.metric == "rmse"`, `show_best(metric = "rmse")`, `select_best()` vs `select_by_one_std_err()`; lower RMSE = better; using standard errors to judge whether differences are meaningful.
- $\text{RMSE} = \sqrt{\frac1n\sum_{i}(y_i - \hat y_i)^2}$.

### Question 6 [HW4 Q6]
> Use `finalize_workflow()` and `fit()` to fit your chosen model to the entire **training set**.
>
> Lastly, use `augment()` to assess the performance of your chosen model on your **testing set**. Compare your model's **testing** RMSE to its average RMSE across folds.

- Tests: `finalize_workflow(wf, best_params)`, `fit(final_wf, data = train)`, `augment(fit, new_data = test) %>% rmse(truth = age, estimate = .pred)`; interpreting CV RMSE as an estimate of test RMSE.

---

## Section 2: Classification (Titanic survival)

### Question 7 [HW4 Q7]
> Follow the instructions from Homework 3 to split the data set, stratifying on the outcome variable, `survived`. You can choose the proportions to split the data into. Use *k*-fold cross-validation to create 5 folds from the training set.

- Tests: stratified split on a factor outcome; `vfold_cv(v = 5)` (stratify on `survived` to keep class proportions in each fold — stratified CV [S4.25]).

### Question 8 [HW4 Q8]
> Set up the same recipe from Homework 3 — but this time, add `step_upsample()` so that there are equal proportions of the `Yes` and `No` levels (you'll need to specify the appropriate function arguments). *Note: See Lab 5 for code/tips on handling imbalanced outcomes.*

- Tests: themis `step_upsample(survived, over_ratio = …)` — `over_ratio` = target ratio of minority to majority count ([S4.27–28], [L5 §Classification: Customer churn]); `skip = TRUE` default (applies only to training/analysis data); plus HW3 recipe steps (`step_impute_linear()`, `step_dummy()`, `step_interact()`).

### Question 9 [HW4 Q9]
> Set up workflows for three models:
> 1. *k*-nearest neighbors with the `kknn` engine, tuning `neighbors`;
> 2. logistic regression;
> 3. elastic net **logistic** regression, tuning `penalty` and `mixture`.
>
> Set up the grids, etc. the same way you did in Question 3. Note that you can use the same grids of parameter values without having to recreate them.

- Tests: `nearest_neighbor(neighbors = tune()) %>% set_engine("kknn") %>% set_mode("classification")`; `logistic_reg() %>% set_engine("glm")`; `logistic_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet") %>% set_mode("classification")`; regularization applies to logistic regression too ([L5 §Introduction]).

### Question 10 [HW4 Q10]
> Fit all the models you created in Question 9 to your folded data.

- Tests: `tune_grid()` / `fit_resamples()` on the classification folds; default classification metrics `accuracy` and `roc_auc`.

### Question 11 [HW4 Q11]
> Use `collect_metrics()` to print the mean and standard errors of the performance metric ***area under the ROC curve*** for each model across folds.
>
> Decide which of the models has performed the best. Explain how/why you made this decision.

- Tests: filtering `collect_metrics()` to `roc_auc`; higher ROC AUC = better (0.5 = random guessing, 1 = perfect); comparing models using mean ± std_err.

### Question 12 [HW4 Q12]
> Use `finalize_workflow()` and `fit()` to fit your chosen model to the entire **training set**.
>
> Lastly, use `augment()` to assess the performance of your chosen model on your **testing set**. Compare your model's **testing** ROC AUC to its average ROC AUC across folds.

- Tests: `augment(fit, new_data = test) %>% roc_auc(truth = survived, .pred_Yes)` (probability column of the event level; check factor level order); test vs CV comparison.

---

## Required for 231 Students [HW4 Q13–Q14]
> Consider the following intercept-only model, with $\epsilon \sim N(0, \sigma^2)$:
> $$Y = \beta + \epsilon$$
> where $\beta$ is the parameter that we want to estimate. Suppose that we have $n$ observations of the response, i.e. $y_1, \dots, y_n$, with uncorrelated errors.

### Question 13 [HW4 Q13]
> Derive the least-squares estimate of $\beta$.

- Tests: minimizing $\sum_{i=1}^n (y_i - \beta)^2$ by differentiating with respect to $\beta$.

### Question 14 [HW4 Q14]
> Suppose that we perform leave-one-out cross-validation (LOOCV). Recall that, in LOOCV, we divide the data into $n$ folds.
>
> Derive the covariance between $\hat\beta^{(1)}$, or the least-squares estimator of $\beta$ that we obtain by taking the first fold as a training set, and $\hat\beta^{(2)}$, the least-squares estimator of $\beta$ that we obtain by taking the second fold as a training set?

- Tests: LOOCV training sets (each leaves out one observation, so two training sets share $n-2$ observations); covariance of sums of uncorrelated variables, $\text{Cov}(\sum a_iY_i, \sum b_jY_j) = \sigma^2\sum_i a_ib_i$; the overlap of training sets explains why LOOCV estimates are **highly correlated** → high variance of the LOOCV error estimate ([S4.21]). (Wording note: "taking the first fold as a training set" — in LOOCV the $i$-th fold is the single held-out observation; the intended training set for $\hat\beta^{(i)}$ is presumably all observations except observation $i$.)

---

## Likely exam points
- What $k$-fold CV is, why we use it instead of training-set performance, and that splitting the training set in two = **validation set approach**. [HW4 Q2]
- Number of model fits = folds × total candidate models (sum of grid sizes across model types; untuned model = 1). [HW4 Q3]
- `grid_regular(..., levels = 10)`: one parameter → 10 values; two parameters → 100 combinations. Default `penalty()` range: $10^{-10}$–$10^{0}$ (log10 scale); `mixture()` 0–1; `neighbors(range = c(1, 10))`. [HW4 Q3]
- Each tuning-parameter value is a different model. [HW4 Q5]
- Choose by CV metric (lowest mean RMSE / highest mean ROC AUC), considering standard errors (one-SE rule for parsimony). [HW4 Q5, Q11]
- Finalize → refit on the whole training set → evaluate once on the test set; compare test metric with CV estimate. [HW4 Q6, Q12]
- `step_upsample(outcome, over_ratio = 1)` gives equal class counts (skip = TRUE so test data untouched). [HW4 Q8]
- Don't use `rings` to predict `age` (age = rings + 1.5 → leakage). [HW4 intro / HW2]
- LOOCV training sets overlap in $n-2$ observations → estimators highly correlated (high variance). [HW4 Q14]
- Intercept-only least squares: minimize $\sum(y_i-\beta)^2$. [HW4 Q13]

## Terms
resampling; abalone data; abalone age; `rings`; `age = rings + 1.5`; `type`; `longest_shell`; `diameter`; `height`; `whole_weight`; `shucked_weight`; `viscera_weight`; `shell_weight`; Titanic data; `survived`; `pclass`; `sex`; `age`; `sib_sp`; `parch`; `fare`; `ticket`; `cabin`; `embarked`; codebook; factor; `set.seed()`; stratified sampling; `initial_split(strata =, prop =)`; `training()`; `testing()`; $k$-fold cross-validation; folds; `vfold_cv(v = 5)`; recipe; `step_dummy()`; `step_interact()`; `step_center()`; `step_scale()`; `step_normalize()`; `step_impute_linear()`; validation set approach; overfitting; $k$-nearest neighbors; `kknn` engine; `nearest_neighbor(neighbors = tune())`; `neighbors`; linear regression; `linear_reg()`; `lm` engine; elastic net; `glmnet` engine; `penalty`; `mixture`; `tune()`; workflow; `grid_regular()`; `levels`; default penalty values; `neighbors()`; `penalty()`; `mixture()`; number of models across folds; `tune_grid()`; `?tune_grid`; `fit_resamples()`; `collect_metrics()`; mean; standard error; root mean squared error (RMSE); `show_best()`; `select_best()`; `select_by_one_std_err()`; `finalize_workflow()`; `fit()`; `augment()`; testing RMSE vs average RMSE across folds; logistic regression; `logistic_reg()`; `glm` engine; elastic net logistic regression; `step_upsample()`; `over_ratio`; themis; imbalanced outcome; `Yes`/`No` levels; area under the ROC curve (ROC AUC); `roc_auc()`; `.pred_Yes`; testing ROC AUC; intercept-only model; $Y = \beta + \epsilon$; $\epsilon \sim N(0,\sigma^2)$; uncorrelated errors; least-squares estimate; leave-one-out cross-validation (LOOCV); $\hat\beta^{(1)}$, $\hat\beta^{(2)}$; covariance; 231 students.
