# PSTAT 131/231 Homework 4: Resampling (answer key)

Source: `source/homework/homework-4/homework-4.Rmd` (the knitted `.html` has only the prompts, no outputs).
Code that produced every number below: `final/solutions/homework/code/hw4.R`
(run as `Rscript --vanilla hw4.R > out.txt 2>&1` from `work/tmp/solve_hw4/`, which has a `data/` folder).
Run with R 4.5.3, tidymodels 1.5.0, tune 2.1.0, dials 1.4.4, glmnet 5.2, kknn 1.4.1, themis 1.1.0. The whole script runs in about 25 seconds.

The homework lets you choose the split proportions and the seed, so your numbers will differ a little
from these. The **method** and the **reasoning** are what matter. Choices made here:
`set.seed(3435)` at the top (the course's usual seed), 75/25 split for abalone, 70/30 for Titanic,
5 stratified folds for both. The seed is set again before Section 2 so that the Titanic results don't depend
on how many random draws Section 1 used (`tune_grid()` uses up random numbers).

---

## Setup [HW4 intro]

**Question.** "For this assignment, we will be working with **two** of our previously used data sets: one
for classification and one for regression. For the classification problem, our goal is (once again) to
predict which passengers would survive the Titanic shipwreck. For the regression problem, our goal is (also
once again) to predict abalone age. Load the data from `data/titanic.csv` and `data/abalone.csv` into *R*
and refresh your memory about the variables they contain using their attached codebooks. Make sure to change
`survived` and `pclass` to factors, as before, and make sure to generate the `age` variable as `rings` + 1.5!
*Remember that you'll need to set a seed at the beginning of the document to reproduce your results.*"

**Answer.** Load both files, create `age = rings + 1.5` and then **drop `rings`**. Make `survived` a factor
with `"Yes"` as the **first** level, and make `pclass` a factor.

```r
library(tidyverse); library(tidymodels); library(kknn); library(glmnet); library(themis)
tidymodels_prefer()
set.seed(3435)

abalone <- read_csv("data/abalone.csv") %>%
  mutate(age = rings + 1.5) %>%
  select(-rings)          # age is exactly rings + 1.5, so rings must not be used as a predictor
titanic <- read_csv("data/titanic.csv") %>%
  mutate(survived = factor(survived, levels = c("Yes", "No")),   # "Yes" = first level = the event
         pclass   = factor(pclass))
```

**Output.** abalone: 4,177 rows × 9 columns (`type`, `longest_shell`, `diameter`, `height`,
`whole_weight`, `shucked_weight`, `viscera_weight`, `shell_weight`, `age`). titanic: 891 × 12.
`levels(titanic$survived)` gives `"Yes" "No"`.

**Interpretation.**
- `rings` has to go. Age is a deterministic function of it (age = rings + 1.5), so keeping it would
  "predict" age perfectly (RMSE 0). That is leakage, and it also defeats the point of the study: counting
  rings means cutting the shell open, which is exactly what we want to avoid.
- The `"Yes"` level comes first because yardstick treats the **first** factor level as the event by default
  (`event_level = "first"`). So `roc_auc(truth = survived, .pred_Yes)` measures how well we pick out survivors.
- `pclass` is stored as 1/2/3. If it stayed numeric, the model would treat it as a number with equal spacing.
  As a factor it becomes two dummy variables.

---

## Section 1: Regression (abalone age)

### Question 1 [HW4 Q1]

**Question.** "Follow the instructions from Homework 2 to split the data set, stratifying on the outcome
variable, `age`. You can choose the proportions to split the data into. Use *k*-fold cross-validation to
create 5 folds from the training set. Set up the same recipe from Homework 2."

(The Homework 2 recipe: predict `age` from all other predictors, but not `rings`. Steps: (1) dummy code any
categorical predictors; (2) create interactions between `type` and `shucked_weight`, between `longest_shell`
and `diameter`, and between `shucked_weight` and `shell_weight`; (3) center all predictors; (4) scale all predictors.)

**Answer.** 75/25 stratified split: 3,131 training rows and 1,046 testing rows. Five stratified folds:
about 2,505 analysis rows and 626 assessment rows each. The recipe has 13 predictor columns
(7 numeric, 2 type dummies, 4 interaction columns), all centered and scaled.

```r
abalone_split <- initial_split(abalone, prop = 0.75, strata = age)
abalone_train <- training(abalone_split)
abalone_test  <- testing(abalone_split)

abalone_folds <- vfold_cv(abalone_train, v = 5, strata = age)

abalone_recipe <- recipe(age ~ ., data = abalone_train) %>%
  step_dummy(all_nominal_predictors()) %>%                       # type -> type_I, type_M (F is the baseline)
  step_interact(terms = ~ starts_with("type"):shucked_weight +    # dummies x shucked_weight
                          longest_shell:diameter +
                          shucked_weight:shell_weight) %>%
  step_center(all_predictors()) %>%
  step_scale(all_predictors())
```

**Output.**
```
dim(abalone_train)  3131 9        dim(abalone_test)  1046 9
age summary  train: min 2.5, median 10.5, mean 11.43, max 28.5
             test:  min 3.5, median 10.5, mean 11.46, max 30.5
#  5-fold cross-validation using stratification
1 <split [2504/627]> Fold1      2-5 <split [2505/626]> Fold2..Fold5
Baked predictors: longest_shell diameter height whole_weight shucked_weight viscera_weight shell_weight
  type_I type_M type_I_x_shucked_weight type_M_x_shucked_weight longest_shell_x_diameter
  shucked_weight_x_shell_weight          (every baked predictor has mean 0, sd 1)
```

**Interpretation.**
- **Stratifying on a numeric outcome**: rsample cuts `age` into quartile bins (`breaks = 4` by default) and
  samples within each bin. That way training, testing and every fold have the same distribution of ages,
  including the long right tail of old abalone. The train and test summaries above are almost the same.
- **The folds come from the training set only.** The testing set stays untouched until Question 6.
- **Step order matters.** You have to `step_dummy()` before `step_interact()`, because interactions need numeric
  columns. That is why the term is written `starts_with("type"):shucked_weight`: after dummying, `type` no
  longer exists, only `type_I` and `type_M`. Center and scale come last so the interaction columns get
  standardized too.
- The recipe is only *defined* here. Inside `tune_grid()` it is re-`prep()`ed on each fold's analysis set,
  so the centering and scaling means and SDs never use the assessment rows. This prevents leakage.

### Question 2 [HW4 Q2]

**Question.** "In your own words, explain what we are doing when we perform *k*-fold cross-validation:
(a) What **is** *k*-fold cross-validation? (b) Why should we use it, rather than simply comparing our model
results on the entire training set? (c) If we split the training set into two and used one of those two
splits to evaluate/compare our models, what resampling method would we be using?"

**Answer.**

**(a) What k-fold CV is.** It is a resampling method for estimating how a model will do on **new** data,
using only the training set:
1. Randomly split the training set into *k* folds of roughly equal size (here *k* = 5, stratified on the outcome).
2. For each fold *i* = 1, …, *k*: fit the model on the other *k* − 1 folds (the **analysis** set), predict
   the held-out fold *i* (the **assessment** set), and compute the metric (RMSE, ROC AUC, …) on it.
3. Average the *k* metrics: CV(*k*) = (1/*k*) Σᵢ RMSEᵢ. The standard error is SD(RMSE₁, …, RMSEₖ)/√*k*.

Every observation is used for assessment exactly once and for fitting *k* − 1 times. We repeat this for
every candidate model or hyperparameter value and pick the candidate with the best average. Then we refit
that candidate on the whole training set.

**(b) Why not just compare on the whole training set?** Training-set performance measures how well a model
fits data it has **already seen**. It is optimistically biased, and the bias grows with model flexibility.
So comparing training errors always rewards the most overfit model. CV error is computed on data the
model did **not** see, so it estimates test error honestly. And it does this without touching the testing set, which
we must save for one final, unbiased check. CV also gives a standard error, so we can tell real
differences from noise. And because every row eventually serves as validation data, it is less variable
than one validation split.
Our own run shows the problem clearly (Supplement F in the code):

| model | training-set RMSE | 5-fold CV RMSE |
|---|---|---|
| KNN, *k* = 1 | **0.000** | 2.909 (worst of all) |
| KNN, *k* = 10 | 1.605 | 2.277 |
| Linear regression | 2.133 | 2.162 (about the best) |

On the training set, 1-NN looks perfect, because each point is its own nearest neighbor. CV shows it is the worst model.

**(c)** That is the **validation set approach** (a single train/validation split; in tidymodels,
`validation_split()`, or `initial_validation_split()` in newer rsample). It gives one estimate with no
standard error. The estimate is highly variable because it depends on which rows land in the validation half.
It is also biased upward (pessimistic), because each model is fit on only part of the training data.

### Question 3 [HW4 Q3]

**Question.** "Set up workflows for three models: (1) *k*-nearest neighbors with the `kknn` engine, tuning
`neighbors`; (2) linear regression; (3) elastic net **linear** regression, tuning `penalty` and `mixture`.
Use `grid_regular` to set up grids of values for all of the parameters we're tuning. Use values of
`neighbors` from 1 to 10, the default values of penalty, and values of mixture from 0 to 1. Set up 10
levels of each. How many models total, **across all folds**, will we be fitting to the **abalone data**? To
answer, think about how many folds there are, how many combinations of model parameters there are, and how
many models you'll fit to each fold."

**Answer.** **555 models**: 5 folds × (10 KNN + 1 linear regression + 10 × 10 = 100 elastic net)
= 5 × 111 = 555.

```r
knn_reg_spec <- nearest_neighbor(neighbors = tune()) %>% set_mode("regression") %>% set_engine("kknn")
lm_spec      <- linear_reg() %>% set_mode("regression") %>% set_engine("lm")
en_reg_spec  <- linear_reg(penalty = tune(), mixture = tune()) %>%
  set_mode("regression") %>% set_engine("glmnet")

knn_reg_wf <- workflow() %>% add_model(knn_reg_spec) %>% add_recipe(abalone_recipe)
lm_wf      <- workflow() %>% add_model(lm_spec)      %>% add_recipe(abalone_recipe)
en_reg_wf  <- workflow() %>% add_model(en_reg_spec)  %>% add_recipe(abalone_recipe)

neighbors_grid <- grid_regular(neighbors(range = c(1, 10)), levels = 10)        # 10 rows
en_grid <- grid_regular(penalty(), mixture(range = c(0, 1)), levels = 10)       # 10 x 10 = 100 rows
```

**Output.**
```
neighbors: 1 2 3 4 5 6 7 8 9 10
distinct penalty values: 1.00e-10 1.29e-09 1.67e-08 2.15e-07 2.78e-06 3.59e-05 4.64e-04 5.99e-03 7.74e-02 1.00e+00
distinct mixture values: 0.000 0.111 0.222 0.333 0.444 0.556 0.667 0.778 0.889 1.000
 knn  lm  en
  10   1 100
Total model fits across folds = 5 x 111 = 555
```

**Interpretation.**
- `penalty()` defaults to the range −10 to 0 **on the log10 scale**. So the 10 "default" penalties are
  10⁻¹⁰, …, 10⁰ = 1, equally spaced in log10 (step 10/9 ≈ 1.11). `mixture` is not log-transformed:
  0, 1/9, …, 1. `mixture = 0` is ridge, `mixture = 1` is lasso, and values in between are elastic nets.
- `grid_regular(..., levels = 10)` with two parameters gives every **combination**: 10 × 10 = 100 candidates.
- Linear regression has nothing to tune: 1 model per fold.
- Each candidate is fit once per fold. You don't count the final refit on the whole training set (Q6).
- *Exam nuance (true but not the expected answer):* tune uses a "submodel trick" to save time.
  `min_grid()` shows that it really fits **1** kknn model per fold (at *k* = 10; predictions for *k* = 1…9
  come from that same fit via `multi_predict`). It fits **10** glmnet models per fold, one per mixture,
  because glmnet computes the whole penalty path in one call. So the engine runs only 5 × (1 + 1 + 10) = 60
  times. Conceptually, though, 555 distinct models are evaluated.

### Question 4 [HW4 Q4]

**Question.** "Fit all the models you created in Question 3 to your folded data. *Suggest using
`tune_grid()`; see the documentation and examples included for help by running `?tune_grid`. You can also
see the code in Lab 4 for help with the tuning process.*"

**Answer.** Use `tune_grid()` for the two tuned workflows and `fit_resamples()` for linear regression,
which has no tuning parameters. (`tune_grid()` on a workflow with no `tune()` placeholders just warns and
calls `fit_resamples()` for you.)

```r
knn_reg_res <- tune_grid(knn_reg_wf, resamples = abalone_folds, grid = neighbors_grid,
                         metrics = metric_set(rmse, rsq))
lm_res      <- fit_resamples(lm_wf, resamples = abalone_folds, metrics = metric_set(rmse, rsq))
en_reg_res  <- tune_grid(en_reg_wf, resamples = abalone_folds, grid = en_grid,
                         metrics = metric_set(rmse, rsq))
```

**Output.**
```
Time difference of 8.17 secs
# Tuning results
# 5-fold cross-validation using stratification
  splits             id    .metrics          .notes
1 <split [2504/627]> Fold1 <tibble [20 x 5]> <tibble [0 x 4]>     (20 = 10 k-values x 2 metrics)
...
```
No notes (no warnings or errors) in any fold.

**Interpretation.** The result is a tibble with one row per fold. The `.metrics` list-column holds the
assessment-set metric for every candidate on that fold. Nothing has been fit to the full training set yet.
These results are only for **comparing** candidates.

### Question 5 [HW4 Q5]

**Question.** "Use `collect_metrics()` to print the mean and standard errors of the performance metric
***root mean squared error (RMSE)*** for each model across folds. Decide which of the models has performed
the best. Explain how/why you made this decision. Note that each value of the tuning parameter(s) is
considered a different model; for instance, KNN with *k* = 4 is one model, KNN with *k* = 2 another."

**Answer.** **Best model: the elastic net with `penalty` = 1e-10 and `mixture` = 0.222. It has the lowest
mean CV RMSE, 2.1615 (SE 0.0325).** Plain linear regression is practically tied (2.1622, SE 0.0338). The best
KNN (*k* = 10, RMSE 2.277) is clearly worse. Rule used: smallest mean RMSE across the 5 folds,
which is what `select_best(metric = "rmse")` does. Then check the standard errors before calling it a "real" win.

```r
collect_metrics(knn_reg_res) %>% filter(.metric == "rmse")
collect_metrics(lm_res)      %>% filter(.metric == "rmse")
collect_metrics(en_reg_res)  %>% filter(.metric == "rmse")
show_best(en_reg_res, metric = "rmse", n = 5)
```

**Output: KNN**
```
   neighbors .metric  mean     n std_err
 1         1 rmse    2.909     5 0.04437
 2         2 rmse    2.699     5 0.03909
 3         3 rmse    2.552     5 0.03365
 4         4 rmse    2.464     5 0.03105
 5         5 rmse    2.406     5 0.03037
 6         6 rmse    2.364     5 0.03057
 7         7 rmse    2.332     5 0.03105
 8         8 rmse    2.309     5 0.03141
 9         9 rmse    2.291     5 0.03174
10        10 rmse    2.277     5 0.03223
```
**Output: linear regression**
```
  .metric  mean     n std_err
1 rmse    2.162     5 0.03380        (mean = 2.1622; CV R^2 = 0.5456)
```
**Output: elastic net.** `collect_metrics()` prints 100 rows (all in `out.txt`). Here they are as
penalty × mixture tables:
```
mean RMSE         mixture:  0      0.11   0.22   0.33   0.44   0.56   0.67   0.78   0.89   1
penalty 1.0e-10           2.2574 2.1619 2.1615 2.1622 2.1622 2.1623 2.1623 2.1623 2.1623 2.1624
        1.3e-09 ... 3.6e-05  (identical to the 1e-10 row)
        4.6e-04           2.2574 2.1619 2.1615 2.1622 2.1622 2.1622 2.1622 2.1622 2.1623 2.1624
        6.0e-03           2.2574 2.1642 2.1651 2.1655 2.1661 2.1669 2.1675 2.1682 2.1690 2.1698
        7.7e-02           2.2574 2.2155 2.2227 2.2290 2.2342 2.2371 2.2407 2.2448 2.2495 2.2549
        1.0e+00           2.4083 2.4709 2.5103 2.5253 2.5450 2.5701 2.5999 2.6323 2.6556 2.6800

std_err: 0.031-0.039 for penalty <= 0.077 with mixture > 0; 0.045 for the ridge column; 0.041-0.047 at penalty = 1.
```
```
show_best(en_reg_res, metric = "rmse", n = 5)
    penalty mixture .metric  mean     n std_err .config
1 1    e-10  0.2222 rmse    2.162     5 0.03254 pre0_mod003_post0   (2.16151)
2 1.292e- 9  0.2222 rmse    2.162     5 0.03254 ...                 (ties: every penalty <= 3.6e-05)
best of each model type:
1 Elastic net (penalty=1e-10, mixture=0.222) 2.1615 0.03254
2 Linear regression                          2.1622 0.03380
3 KNN (k=10)                                 2.2771 0.03223
one-SE rule, elastic net (simplest = largest penalty): penalty = 0.005995, mixture = 0.1111 (RMSE 2.1642)
```

**Interpretation / why this model.**
- **Decision rule.** RMSE is in years of age and smaller is better. Each (model, hyperparameter) combination
  is one candidate, and we compare their *mean* RMSE over the 5 assessment folds. The lowest is the elastic
  net with penalty 1e-10 and mixture 0.222, at 2.1615.
- **But look at the SEs.** It beats linear regression by only 0.0007, about 0.02 standard errors. That is
  a tie: a penalty of 10⁻¹⁰ is essentially *no* penalty, so this "elastic net" *is* least-squares regression.
  Choosing plain linear regression on parsimony grounds is equally defensible. The one-standard-error rule
  (pick the most-regularized model within 1 SE of the best) would choose penalty 0.006, mixture 0.111. Here
  `select_best()` is used, so the elastic net goes forward.
- **The linear models clearly beat KNN.** The best KNN (*k* = 10, 2.277) is about 0.115 worse, roughly 3.5 SEs.
  KNN RMSE is still falling at *k* = 10 (bias–variance: small *k* has low bias and high variance and
  overfits; *k* = 1 is worst at 2.909). The optimum may lie above the grid's upper limit, but the grid is
  fixed by the assignment. The relationship between size and age is close to linear after standardizing,
  so the linear models' low variance wins.
- **Penalty pattern.** RMSE is flat for penalty ≤ about 5e-4 (the shrinkage is negligible). It rises at 0.077
  and jumps at penalty = 1, where heavy shrinkage underfits. At penalty = 1, RMSE increases with mixture:
  the lasso end sets coefficients exactly to zero, which hurts more than ridge's proportional shrinkage.
- **Why is the ridge column (mixture = 0) constant at 2.2574 for every penalty up to 0.077?** glmnet fits
  a whole λ path, and parsnip predicts at `s = penalty`. A penalty **below the smallest λ on the path is
  clamped to that smallest λ**. For ridge, glmnet's default path stops at λ ≈ 0.20 here (from 2025 down to
  0.2025; Supplement B), so every penalty ≤ 0.077 is really evaluated at λ ≈ 0.2. That over-shrinks
  slightly, which is why "ridge" looks worse than OLS. For mixture > 0 the path goes down to about 0.0009,
  so those columns reach the OLS solution. This is a glmnet quirk, not a statistical fact about ridge.
- CV R² is about 0.546 for the linear models (0.498 for KNN *k* = 10): about 55% of the variation in age is explained.

### Question 6 [HW4 Q6]

**Question.** "Use `finalize_workflow()` and `fit()` to fit your chosen model to the entire **training
set**. Lastly, use `augment()` to assess the performance of your chosen model on your **testing set**.
Compare your model's **testing** RMSE to its average RMSE across folds."

**Answer.** **Testing RMSE = 2.208** (R² = 0.546, MAE = 1.569), against a mean CV RMSE of 2.1615 (SE 0.0325).
The test RMSE is 0.046 higher (about 2% higher, 1.4 CV standard errors). So the CV estimate was accurate,
just slightly optimistic, and the model generalizes about as well as cross-validation predicted.

```r
best_en_reg   <- select_best(en_reg_res, metric = "rmse")       # penalty = 1e-10, mixture = 0.2222
final_reg_wf  <- finalize_workflow(en_reg_wf, best_en_reg)       # fills in the tune() placeholders
final_reg_fit <- fit(final_reg_wf, data = abalone_train)         # refit on ALL 3131 training rows

abalone_test_res <- augment(final_reg_fit, new_data = abalone_test)   # adds a .pred column
metric_set(rmse, rsq, mae)(abalone_test_res, truth = age, estimate = .pred)
```

**Output.**
```
  .metric .estimator .estimate
1 rmse    standard      2.208
2 rsq     standard      0.5463
3 mae     standard      1.569
CV mean RMSE = 2.1615 (SE 0.0325) | test RMSE = 2.2076 | diff (test - CV) = 0.0460 | diff in SEs = 1.41
fold RMSEs of this model: 2.087 2.177 2.085 2.219 2.240
(reference only, not used for choosing: plain lm test RMSE = 2.2037)
```

**Interpretation.**
- The test RMSE (2.208) falls inside the range of the five fold RMSEs (2.085 to 2.240). It is exactly
  what you would expect from one more held-out sample, so there is no sign of overfitting from the tuning step.
- In plain terms: a typical prediction misses the true age by about 2.2 years (RMSE). The average
  absolute miss is about 1.6 years (MAE). Test-set ages have SD 3.28 years, so the model removes about
  half the variance (R² ≈ 0.55). Age is hard to predict from physical measurements alone, especially for older abalone.
- A test RMSE a bit worse than CV is normal. The test set is a single random sample, and the CV estimate
  can be slightly optimistic because the winning model was *chosen* for having the smallest CV error (a mild
  selection effect over 111 candidates).
- Rule: the test set is used **once**, here, after the model is chosen. Do not go back and re-tune because
  of the test result.

---

## Section 2: Classification (Titanic survival)

### Question 7 [HW4 Q7]

**Question.** "Follow the instructions from Homework 3 to split the data set, stratifying on the outcome
variable, `survived`. You can choose the proportions to split the data into. Use *k*-fold cross-validation to
create 5 folds from the training set."

**Answer.** 70/30 stratified split: 623 training and 268 testing passengers, both about 38.4% survivors.
Five stratified folds of about 498 analysis and 125 assessment rows, each with 38.4% "Yes".

```r
set.seed(3435)
titanic_split <- initial_split(titanic, prop = 0.70, strata = survived)
titanic_train <- training(titanic_split)
titanic_test  <- testing(titanic_split)
titanic_folds <- vfold_cv(titanic_train, v = 5, strata = survived)
```

**Output.**
```
dim(titanic_train) 623 12     dim(titanic_test) 268 12
train: Yes 239 (0.3836)  No 384 (0.6164)
test:  Yes 103 (0.3843)  No 165 (0.6157)
missing values in training set: age 128, cabin 481, embarked 2 (everything else 0)
folds: 498/125 (Fold1-4), 500/123 (Fold5); share of "Yes" in each assessment fold: 0.384 0.384 0.384 0.384 0.382
```

**Interpretation.** The outcome is imbalanced (about 62% died vs 38% survived). Stratifying keeps that ratio
the same in the training set, the testing set and every fold. Without it, a fold could by chance get
noticeably fewer survivors, which would distort that fold's metric and inflate the CV variance. `age` has
missing values (128 in training), which the recipe must impute. `cabin` is mostly missing but is not used.

### Question 8 [HW4 Q8]

**Question.** "Set up the same recipe from Homework 3, but this time, add `step_upsample()` so that there
are equal proportions of the `Yes` and `No` levels (you'll need to specify the appropriate function
arguments). *Note: See Lab 5 for code/tips on handling imbalanced outcomes.*"

(The Homework 3 recipe: predict `survived` from ticket class, sex, age, number of siblings/spouses,
number of parents/children, and fare. Impute `age` with `step_impute_linear()`, dummy encode categorical
predictors with `step_dummy()`, and add interactions between sex and fare and between age and fare.)

**Answer.** `step_upsample(survived, over_ratio = 1)` added as the last step. In the training data it
turns 239 Yes / 384 No into **384 / 384**.

```r
titanic_recipe <- recipe(survived ~ pclass + sex + age + sib_sp + parch + fare,
                         data = titanic_train) %>%
  step_impute_linear(age, impute_with = imp_vars(pclass, sex, sib_sp, parch, fare)) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(terms = ~ starts_with("sex"):fare + age:fare) %>%
  step_upsample(survived, over_ratio = 1)     # themis; skip = TRUE by default
```

**Output.**
```
before (training set):                     Yes 239  No 384
prep() then bake(new_data = NULL):         Yes 384  No 384    <- upsampled training data
bake(new_data = titanic_test):             Yes 103  No 165    <- skipped on new data
baked columns: age sib_sp parch fare survived pclass_X2 pclass_X3 sex_male sex_male_x_fare fare_x_age
any NA left in age: FALSE
```

**Interpretation.**
- **Arguments.** The first argument is the outcome column whose classes get balanced (`survived`).
  `over_ratio` is the target ratio of minority to majority count after sampling. `over_ratio = 1` means the
  minority class ("Yes") is resampled **with replacement** until it matches the majority: equal
  proportions, as asked. (Lab 5 also shows `over_ratio = 0.5`, which would give half as many Yes as No.)
  Upsampling needs `library(themis)`.
- **`skip = TRUE` (the default) is essential.** The step runs only when the recipe is trained, i.e. on
  each fold's analysis set and on the full training set. It is **skipped** when baking assessment folds and
  the testing set. Evaluation data must keep its real class balance and contain no duplicated rows, or the
  metrics would be distorted. This is also why upsampling belongs **inside the recipe**, not done to the data
  before `vfold_cv()`. Upsampling first would put copies of the same passenger into both the analysis and the
  assessment set of a fold, and CV would be optimistic (leakage).
- Why upsample at all: with 62/38 imbalance, models lean toward predicting "No". Balancing trains them to
  find survivors (sensitivity goes up). The predicted probabilities then reflect a 50/50 prior, so P(Yes)
  is inflated. **ROC AUC is barely affected**, because it depends only on how the probabilities rank the passengers.
- Step order: impute before dummying, because the imputation model uses `pclass` and `sex` as factors. Dummy
  before interacting, hence `starts_with("sex"):fare`, which produces `sex_male_x_fare`. Listing the
  imputation predictors explicitly with `imp_vars()` makes it clear which complete variables are used to predict `age`.
- No `step_normalize()` is needed because the recipe is "the same as HW3". Both tuned engines standardize
  internally: kknn's `train.kknn(scale = TRUE)` is the default (Supplement D), and glmnet has
  `standardize = TRUE`.

### Question 9 [HW4 Q9]

**Question.** "Set up workflows for three models: (1) *k*-nearest neighbors with the `kknn` engine, tuning
`neighbors`; (2) logistic regression; (3) elastic net **logistic** regression, tuning `penalty` and
`mixture`. Set up the grids, etc. the same way you did in Question 3. Note that you can use the same grids
of parameter values without having to recreate them."

**Answer.** Same structure as Q3, with `set_mode("classification")` and `logistic_reg()`. We reuse
`neighbors_grid` (10 values) and `en_grid` (100 combinations). That is again 5 × (10 + 1 + 100) = 555 model fits.

```r
knn_cls_spec <- nearest_neighbor(neighbors = tune()) %>% set_mode("classification") %>% set_engine("kknn")
log_spec     <- logistic_reg() %>% set_mode("classification") %>% set_engine("glm")
en_cls_spec  <- logistic_reg(penalty = tune(), mixture = tune()) %>%
  set_mode("classification") %>% set_engine("glmnet")

knn_cls_wf <- workflow() %>% add_model(knn_cls_spec) %>% add_recipe(titanic_recipe)
log_wf     <- workflow() %>% add_model(log_spec)     %>% add_recipe(titanic_recipe)
en_cls_wf  <- workflow() %>% add_model(en_cls_spec)  %>% add_recipe(titanic_recipe)
```

**Interpretation.** Elastic net logistic regression maximizes the log-likelihood minus
λ[(1−α)/2·‖β‖₂² + α‖β‖₁], with λ = `penalty` and α = `mixture`. Penalty → 0 recovers ordinary logistic
regression. The grids are only lists of parameter values, so they don't depend on the data set and can be
reused.

### Question 10 [HW4 Q10]

**Question.** "Fit all the models you created in Question 9 to your folded data."

**Answer.**
```r
cls_metrics <- metric_set(roc_auc, accuracy)
knn_cls_res <- tune_grid(knn_cls_wf, resamples = titanic_folds, grid = neighbors_grid, metrics = cls_metrics)
log_res     <- fit_resamples(log_wf, resamples = titanic_folds, metrics = cls_metrics)
en_cls_res  <- tune_grid(en_cls_wf, resamples = titanic_folds, grid = en_grid, metrics = cls_metrics)
```

**Output.** Ran in about 10.8 s. `collect_notes()` is empty for all three: no warnings or failures in any fold.

**Interpretation.** Inside each fold, tune preps the recipe on the analysis set (imputation model fit,
dummies, interactions, **then upsampling of that analysis set only**), fits every candidate, and computes
ROC AUC and accuracy on the untouched, imbalanced assessment set.

### Question 11 [HW4 Q11]

**Question.** "Use `collect_metrics()` to print the mean and standard errors of the performance metric
***area under the ROC curve*** for each model across folds. Decide which of the models has performed the
best. Explain how/why you made this decision."

**Answer.** **Best model: the elastic net logistic regression with `penalty` = 0.005995 and `mixture` = 0.111.
It has the highest mean CV ROC AUC, 0.8373 (SE 0.0219).** Plain logistic regression has 0.8340 (SE 0.0220),
and the best KNN (*k* = 10) has 0.8139 (SE 0.0295). Rule used: largest mean ROC AUC across the 5 folds
(`select_best(metric = "roc_auc")`). All the margins are small next to the standard errors.

```r
collect_metrics(knn_cls_res) %>% filter(.metric == "roc_auc")
collect_metrics(log_res)     %>% filter(.metric == "roc_auc")
collect_metrics(en_cls_res)  %>% filter(.metric == "roc_auc")
show_best(en_cls_res, metric = "roc_auc", n = 8)
```

**Output: KNN**
```
   neighbors .metric   mean     n std_err
 1         1 roc_auc 0.7258     5 0.02355
 2         2 roc_auc 0.7609     5 0.02880
 3         3 roc_auc 0.7773     5 0.02863
 4         4 roc_auc 0.7871     5 0.02834
 5         5 roc_auc 0.7985     5 0.03086
 6         6 roc_auc 0.8007     5 0.03241
 7         7 roc_auc 0.8062     5 0.03170
 8         8 roc_auc 0.8076     5 0.03080
 9         9 roc_auc 0.8121     5 0.03002
10        10 roc_auc 0.8139     5 0.02953
```
**Output: logistic regression**
```
  .metric   mean     n std_err
1 roc_auc 0.8340     5 0.02197        (CV accuracy 0.7481)
```
**Output: elastic net logistic** (100 rows in `out.txt`; shown here as a table of mean ROC AUC):
```
mean ROC AUC      mixture:  0      0.11   0.22   0.33   0.44   0.56   0.67   0.78   0.89   1
penalty 1.0e-10 ... 3.6e-05 0.8328 0.8347 0.8347 0.8346 0.8348 0.8347 0.8346 0.8345 0.8344 0.8344
        4.6e-04           0.8328 0.8351 0.8349 0.8350 0.8351 0.8350 0.8350 0.8350 0.8349 0.8349
        6.0e-03           0.8328 0.8373 0.8365 0.8359 0.8358 0.8357 0.8354 0.8350 0.8356 0.8351
        7.7e-02           0.8288 0.8247 0.8225 0.8191 0.8142 0.8103 0.8122 0.8065 0.8065 0.8069
        1.0e+00           0.8062 0.8101 0.7509 0.5000 0.5000 0.5000 0.5000 0.5000 0.5000 0.5000
std_err: 0.021-0.027 in every cell, except exactly 0 where AUC = 0.5
```
```
show_best(en_cls_res, metric = "roc_auc", n = 3)
   penalty mixture .metric   mean     n std_err .config
1 0.005995  0.1111 roc_auc 0.8373     5 0.02194 pre0_mod072_post0
2 0.005995  0.2222 roc_auc 0.8365     5 0.02153 pre0_mod073_post0
3 0.005995  0.3333 roc_auc 0.8359     5 0.02166 pre0_mod074_post0
best of each model type:
1 Elastic net (penalty=0.00599, mixture=0.111) 0.8373 0.02194
2 Logistic regression                          0.8340 0.02197
3 KNN (k=10)                                   0.8139 0.02953
one-SE rule, elastic net (simplest = largest penalty): penalty = 0.07743, mixture = 0 (AUC 0.8288)
```

**Interpretation / why this model.**
- ROC AUC is the probability that a randomly chosen survivor gets a higher predicted P(Yes) than a randomly
  chosen non-survivor. 1 is perfect ranking and 0.5 is random guessing, so **larger is better**. The elastic
  net with a small penalty (0.006) and mostly-ridge mixing (0.111) has the largest mean, so it is chosen.
- **How big are the differences?** The elastic net beats logistic regression by 0.003, about 0.15 SE. They are
  essentially tied: a little shrinkage helps a tiny bit, as you'd expect with correlated predictors like
  `fare`, `pclass` and the fare interactions. KNN is about 0.023 lower, roughly 1 SE, so it is the weakest
  family but not by a decisive margin. A parsimony-minded analyst could choose plain logistic regression,
  or the one-SE elastic net (penalty 0.077, ridge).
- **KNN pattern.** AUC rises steadily with *k* (0.726 at *k* = 1 to 0.814 at *k* = 10). With *k* = 1 the
  "probabilities" are basically 0/1, so there is almost no ranking information, and the model has high variance.
- **Penalty = 1 with mixture ≥ 0.333 gives AUC exactly 0.5 with SE 0.** The penalty is so strong that the
  lasso-heavy fits set **every** coefficient to 0. Each passenger then gets the same predicted probability
  (the intercept), which ranks no one, so AUC = 0.5 on every fold. Ridge (mixture 0) never zeroes
  coefficients, so it still ranks reasonably (0.806).
- The ridge column is again constant (0.8328) for small penalties. The reason is the same λ-path clamping
  as in Q5: the ridge path stops at λ ≈ 0.025 here.

### Question 12 [HW4 Q12]

**Question.** "Use `finalize_workflow()` and `fit()` to fit your chosen model to the entire **training
set**. Lastly, use `augment()` to assess the performance of your chosen model on your **testing set**.
Compare your model's **testing** ROC AUC to its average ROC AUC across folds."

**Answer.** **Testing ROC AUC = 0.884**, against a mean CV ROC AUC of 0.837 (SE 0.022). The test AUC is
0.047 **higher**, about 2 CV standard errors. That is well within the fold-to-fold spread (fold AUCs ran
from 0.781 to 0.907), so it is ordinary sampling luck, not a sign that anything is wrong. Testing accuracy
is 0.836.

```r
best_en_cls   <- select_best(en_cls_res, metric = "roc_auc")     # penalty = 0.005995, mixture = 0.1111
final_cls_wf  <- finalize_workflow(en_cls_wf, best_en_cls)
final_cls_fit <- fit(final_cls_wf, data = titanic_train)          # recipe (incl. upsampling) prepped on all 623 rows

titanic_test_res <- augment(final_cls_fit, new_data = titanic_test)   # adds .pred_class, .pred_Yes, .pred_No
roc_auc(titanic_test_res, truth = survived, .pred_Yes)
accuracy(titanic_test_res, truth = survived, estimate = .pred_class)
conf_mat(titanic_test_res, truth = survived, estimate = .pred_class)
```

**Output.**
```
  .metric .estimator .estimate
1 roc_auc binary        0.8843
1 accuracy binary       0.8358
          Truth
Prediction Yes  No
       Yes  88  29
       No   15 136
CV mean ROC AUC = 0.8373 (SE 0.0219) | test ROC AUC = 0.8843 | diff (test - CV) = 0.0470 | diff in SEs = 2.14
fold AUCs of this model: 0.8279 0.9067 0.8082 0.7806 0.8631   (sd 0.049)
(reference only, not used for choosing: plain glm logistic test ROC AUC = 0.8772)
```

**Interpretation.**
- **Why is test higher than CV?** (1) The test set is small (268 passengers, 103 survivors), so a single
  test AUC is noisy. Individual folds of 125 passengers already varied with SD 0.049, and 0.884 sits inside
  that range. (2) The final model is trained on all 623 training rows instead of about 498 per fold, which
  helps a little. CV is the more stable estimate (an average of 5). The test AUC is the honest final number
  to report. A test score *above* CV does not mean overfitting. Overfitting would show as test performance
  clearly *below* CV.
- Confusion matrix (0.5 threshold): sensitivity = 88/103 = 0.854 and specificity = 136/165 = 0.824. Upsampling
  makes the model willing to predict "Yes", so sensitivity is high, at the cost of 29 false "Yes".
- **Coefficient trap.** For a two-level factor, glm/glmnet model the probability of the **second** level.
  With levels `c("Yes","No")`, `tidy(final_cls_fit)` gives coefficients for the log-odds of **No** (death).
  For example, `sex_male` = +2.02 and `pclass_X3` = +1.92 mean that males and 3rd class have *higher* odds
  of dying. `augment()`'s `.pred_Yes` is still the correct survival probability, and `roc_auc(..., .pred_Yes)`
  is correct because "Yes" is the first (event) level.

---

## Required for 231 Students

Setup [HW4 231 intro]: "Consider the following intercept-only model, with ε ~ N(0, σ²): Y = β + ε,
where β is the parameter that we want to estimate. Suppose that we have *n* observations of the response,
i.e. y₁, …, yₙ, with uncorrelated errors."

### Question 13 [HW4 Q13]

**Question.** "Derive the least-squares estimate of β."

**Answer.** **β̂ = ȳ = (1/n) Σᵢ yᵢ**, the sample mean.

**Derivation.** Least squares minimizes the residual sum of squares

  RSS(β) = Σᵢ₌₁ⁿ (yᵢ − β)².

Differentiate and set the derivative to zero:

  dRSS/dβ = −2 Σᵢ (yᵢ − β) = 0  ⇒  Σᵢ yᵢ − nβ = 0  ⇒  β̂ = (1/n) Σᵢ yᵢ = ȳ.

The second derivative is d²RSS/dβ² = 2n > 0, so this is a minimum. (In matrix form, X = **1**ₙ and
β̂ = (XᵀX)⁻¹Xᵀy = (1/n)·**1**ᵀy = ȳ.)
Properties: E[β̂] = β (unbiased), and since the errors are uncorrelated, Var(β̂) = σ²/n.

**Check (code).** `coef(lm(y ~ 1))` = 5.138268 = `mean(y)` for a simulated sample.

### Question 14 [HW4 Q14]

**Question.** "Suppose that we perform leave-one-out cross-validation (LOOCV). Recall that, in LOOCV, we
divide the data into *n* folds. Derive the covariance between β̂⁽¹⁾, or the least-squares estimator of β
that we obtain by taking the first fold as a training set, and β̂⁽²⁾, the least-squares estimator of β that
we obtain by taking the second fold as a training set?"

**Answer.** **Cov(β̂⁽¹⁾, β̂⁽²⁾) = (n − 2)σ² / (n − 1)².**

**Derivation.** In LOOCV, the *j*-th training set is all observations **except** observation *j*. By Q13,
the LS estimate on a training set is that set's mean:

  β̂⁽¹⁾ = (1/(n−1)) Σ_{i≠1} yᵢ = (1/(n−1)) (y₂ + y₃ + … + yₙ),
  β̂⁽²⁾ = (1/(n−1)) Σ_{j≠2} yⱼ = (1/(n−1)) (y₁ + y₃ + … + yₙ).

Covariance is bilinear, so

  Cov(β̂⁽¹⁾, β̂⁽²⁾) = (1/(n−1)²) Σ_{i≠1} Σ_{j≠2} Cov(yᵢ, yⱼ).

Since yᵢ = β + εᵢ with β a constant, Cov(yᵢ, yⱼ) = Cov(εᵢ, εⱼ), which is σ² if i = j and 0 if i ≠ j
(uncorrelated errors). The only non-zero terms are those with i = j where i ≠ 1 and i ≠ 2, i.e.
i ∈ {3, …, n}: there are **n − 2** of them. So

  Cov(β̂⁽¹⁾, β̂⁽²⁾) = (n − 2)σ² / (n − 1)².

For comparison, Var(β̂⁽¹⁾) = Var(β̂⁽²⁾) = (n−1)σ²/(n−1)² = σ²/(n−1), so

  Corr(β̂⁽¹⁾, β̂⁽²⁾) = (n − 2)/(n − 1) → 1 as n → ∞.

**Check (simulation, 200,000 replications, n = 8, σ² = 4):**
```
simulated Cov(b1, b2) = 0.4870 | formula (n-2) sigma^2 / (n-1)^2 = 0.4898
simulated Var(b1)     = 0.5680 | formula sigma^2 / (n-1)          = 0.5714
simulated Cor(b1, b2) = 0.8564 | formula (n-2)/(n-1)              = 0.8571
```

**Interpretation (the point of the exercise).** Two LOOCV training sets share n − 2 of their n − 1
observations, so the fitted models are almost identical: the correlation (n−2)/(n−1) is nearly 1. The LOOCV
error averages *n* quantities that are very highly positively correlated. Averaging correlated quantities
reduces variance much less than averaging independent ones, so **the LOOCV estimate of test error has high
variance**. With *k*-fold CV (*k* = 5 or 10), training sets overlap less, so the fold estimates are less
correlated and the CV estimate has lower variance. LOOCV does have lower bias (each fit uses n − 1 points).
This is the bias–variance tradeoff in the choice of *k* (ISLR §5.1.4), and it is why *k* = 5 or 10 is the
usual default.
*(If "taking the first fold as a training set" were read literally as training on the single observation
y₁, then β̂⁽¹⁾ = y₁, β̂⁽²⁾ = y₂ and the covariance would be 0. That is not how LOOCV works: the left-out fold
is the validation set, and the model is trained on the other n − 1 points.)*

---

## Key takeaways

- **Resampling workflow:** `initial_split(strata=)` → `training()`/`testing()` → `vfold_cv(train, v = 5, strata=)`
  → recipe + model spec with `tune()` → `workflow()` → `grid_regular()` → `tune_grid()` (or `fit_resamples()`
  if nothing is tuned) → `collect_metrics()` / `show_best()` / `select_best()` → `finalize_workflow()` →
  `fit(..., training)` → `augment(..., testing)` + yardstick metric. The testing set is used **once**, at the end.
- **k-fold CV:** fit on k−1 folds, assess on the held-out fold, average k metrics. SE = SD/√k. Training-set
  error is optimistic (1-NN: training RMSE 0 vs CV RMSE 2.91). Splitting the training set once into two parts is the **validation set approach**.
- **Counting fits:** folds × (number of candidates per model, summed). Here 5 × (10 + 1 + 100) = 555. Under the
  hood, tune's submodel trick fits fewer: 1 kknn per fold, 1 glmnet path per mixture.
- **`grid_regular(penalty(), mixture(), levels = 10)`** gives 100 combinations. `penalty()` is on the **log10 scale**,
  default range 10⁻¹⁰ to 1. `mixture`: 0 = ridge, 1 = lasso.
- **Choosing a model:** lowest mean RMSE / highest mean ROC AUC, then compare differences to the SE. Ties go to
  the simpler model (`select_by_one_std_err(res, desc(penalty), metric = ...)`; for KNN, larger *k* is simpler,
  so use `desc(neighbors)`). An elastic net with penalty ≈ 0 *is* OLS / plain logistic regression.
- **Regression results:** the linear models (CV RMSE 2.16) beat KNN (2.28 at *k* = 10). Test RMSE 2.21 ≈ CV.
  **Classification results:** elastic net logistic (CV AUC 0.837) ≈ logistic (0.834) > KNN (0.814). Test AUC 0.884
  is higher than CV by chance (small test set).
- **`step_upsample(outcome, over_ratio = 1)`** (themis) balances the classes. `skip = TRUE` by default means it is
  applied only to training/analysis data, never to assessment or test data. Put it in the recipe, never before splitting.
- **Recipe order:** impute → dummy → interact (`starts_with("type"):x` after dummying) → center/scale.
  The recipe is re-prepped inside every fold, which prevents leakage.
- **Traps:**
  - With glmnet, a ridge (mixture = 0) penalty below the default λ path's minimum is **clamped**, so ridge results
    look flat across small penalties.
  - A huge penalty with any lasso component zeroes every coefficient, giving a constant prediction and AUC = 0.5.
  - glm/glmnet coefficients are for the **second** factor level ("No" here). yardstick's event is the **first** level.
- **231:** the intercept-only LS estimate is ȳ. Two LOOCV training-set estimates have Cov = (n−2)σ²/(n−1)² and
  Corr = (n−2)/(n−1) ≈ 1, which is why LOOCV error estimates have high variance.

---

## Differences from the student's submission

I compared this key with the submitted `homework-4.qmd`/`.pdf` only after the key was finished. The
submission's code and pipeline match the key (same recipes, same model specs and grids, `tune_grid()` /
`fit_resamples()`, `select_best()`, `finalize_workflow()`, `augment()`). Its numbers differ for two harmless
reasons:
- **Abalone:** `set.seed(174)` with an 85/15 split, vs 3435 and 75/25 here.
- **Titanic:** the split and folds are *identical* to the key's (seed 3435, 70/30). The only difference is
  `step_upsample(..., seed = 3435)`. I re-ran the key's pipeline with that one change
  (`final/solutions/homework/code/hw4_check_student.R`) and reproduced the submission's numbers exactly: logistic AUC
  0.83453, best elastic net penalty 0.006 / mixture 1, AUC 0.83497. The abalone linear-regression numbers
  also reproduce exactly (CV 2.1975, test 1.9485).

Re-checking did not change any answer in the key. Each disagreement:

1. **Q2(a): incomplete definition. The key is right.** The submission says the data are broken into chunks,
   you train on all but one, and rotate. That misses the step that makes it an *estimate*: the
   held-out-fold metrics are **averaged** over the *k* folds (with SE = SD/√k). It also doesn't say that the
   folds are made from the **training set only**, so the testing set stays untouched, or that each observation
   is held out exactly once. Expect these points on an exam.

2. **Q2(c): "holdout method" vs "validation set approach". Same idea, but use the course's name.**
   "Holdout" is a common synonym, so the idea is right. The course (Lab 4, ISLR §5.1.1) calls it the
   **validation set approach** (`validation_split()`), and a full answer notes its drawbacks: one noisy
   estimate with no SE, fit on less data.

3. **Q5: wrong decision criterion in the explanation. The key is right; the submission's *choice* is fine.**
   The submission says linear regression "did the best, it had the lowest standard error", and that the
   elastic net was "1.5% worse on rmse variance". Both use the wrong quantity. Models are ranked by **mean CV
   RMSE**. `std_err` measures how *uncertain* that mean is, not how good the model is, and it is not "RMSE
   variance". The 1.5% is the gap between the two standard errors (0.04809 vs 0.04736). The quantity that
   matters is the gap in mean RMSE: 2.1978 vs 2.1975, i.e. 0.0003, about 0.01% and about 0.006 SE. That is a
   tie, so picking the simpler linear model is sensible. Linear regression also *did* have the lowest mean in
   the student's run, so the selected model is correct for that run. The key picks the elastic net
   (penalty 1e-10) only because, with its split, that candidate's mean is lower by 0.0007. Both answers apply
   the same rule correctly to different splits.

4. **Q6: the test-vs-CV comparison is misread. The key's reasoning is right.** The submission calls the test
   RMSE (1.9485) "a bit lower" than the CV RMSE (2.1975) and concludes that the model "generalizes well". The
   gap, 0.249, is about **5 standard errors** of the CV mean. The test RMSE is below *every* one of the five
   fold RMSEs (2.044 to 2.319; I re-created this split). That is not a sign of extra generalization ability;
   it is an unusually **easy test set**. The student's 629-row test set happens to contain no very old
   abalone (oldest 23.5 years, vs 30.5 in training), and old abalone produce the largest errors. A test
   error well *below* CV is sampling luck. The more trustworthy estimate of future error is still about 2.2.
   ("No overfitting" is a fair conclusion; overfitting would show as test error clearly *above* CV.)

5. **Q12: vague interpretation. The key is more precise.** "Generalizes to new data, not poorly but not
   perfectly" doesn't explain the gap. Test AUC (0.886) above CV (0.835) by about 2.5 SE has the same cause
   as in Q6: a small 268-row test set, inside the fold-to-fold spread (SD about 0.05), plus a final fit on
   all 623 rows. Report the test AUC as the final number and don't re-tune because of it.

6. **Q11 / Q12: a different winning mixture (1 vs 0.111). Not an error on either side.** This comes only
   from the upsampling random draw (see above). The top elastic nets differ by less than 0.003 AUC, about
   0.1 SE, so *which* near-tie wins is essentially random. That is a lesson in itself: don't over-interpret
   the exact tuned values when the metrics are this close.

7. **Q13–Q14 (231 only): not attempted** in the submission. See the derivations above: β̂ = ȳ, and
   Cov(β̂⁽¹⁾, β̂⁽²⁾) = (n−2)σ²/(n−1)².

Agreements worth noting: Q3 (555 fits) is the same, and so are the recipes, including dropping `rings`
(the submission does it through an explicit formula) and `step_upsample(survived, over_ratio = 1)` with
`skip = TRUE`. In both, the elastic net and plain linear/logistic regression are practically tied and KNN is weakest.
