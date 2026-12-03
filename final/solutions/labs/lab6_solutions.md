# Lab 6 (Beyond Linearity): solutions to every Activity

Source: `source/labs/lab6/lab-6.Rmd` (+ knitted `lab-6.html`).
Code actually run: `final/solutions/labs/code/lab6.R` (whole lab in order, plus all activities).
R 4.5.3, tidymodels 1.5.0.

**Cross-check with the .html: everything matches.** Polynomial test RMSE 41.5, R² 0.0714; the
pruned tree is identical node for node (root split on `education_X5..Advanced.Degree < 1.005`, 22
leaves); tree test RMSE 35.8, R² 0.307. Newer tune warns `No value of metric was given; "rmse" will be
used` for `select_best(poly_tune)`, so it is better to write `select_best(poly_tune, metric = "rmse")`.

Setup (from the lab):

```r
wage <- as_tibble(Wage) %>% clean_names()
set.seed(3435)
wage_split <- initial_split(wage, strata = "wage")          # default prop 3/4: 2248 train / 752 test
wage_train <- training(wage_split); wage_test <- testing(wage_split)
wage_folds <- vfold_cv(wage_train, v = 5, strata = "wage")
wage_metrics <- metric_set(rmse, rsq)
```

---

## Activities after §Data

### Activity 1.1 [L6 Activities after §Data #1]

**Question.** "Access the help page for `Wage`. Familiarize yourself with the predictor variables that are
included."

**Answer.** `?Wage` (ISLR): wage and other data for **3,000 male workers in the Mid-Atlantic region**,
from the March 2011 Supplement to the Current Population Survey; 11 variables, **no missing values**.

| variable | description |
|---|---|
| `year` | year the wage was recorded (2003–2009) |
| `age` | age of worker (18–80) |
| `maritl` | 1. Never Married, 2. Married, 3. Widowed, 4. Divorced, 5. Separated |
| `race` | 1. White, 2. Black, 3. Asian, 4. Other |
| `education` | 1. < HS Grad, 2. HS Grad, 3. Some College, 4. College Grad, 5. Advanced Degree |
| `region` | region of the country (**mid-Atlantic only**) |
| `jobclass` | 1. Industrial, 2. Information |
| `health` | 1. <=Good, 2. >=Very Good |
| `health_ins` | has health insurance: 1. Yes, 2. No |
| `logwage` | log of wage (**derived from the outcome**) |
| `wage` | **outcome**: raw wage, in $1000s (median 104.9, mean 111.7, max 318.3) |

Numeric correlations are weak: `age`–`wage` 0.196, `year`–`wage` 0.066, `age`–`year` 0.038.

---

### Activity 1.2 [L6 Activities after §Data #2]

**Question.** "Do you think the variable `region` will be useful in this data set? Why or why not?
(Looking at the distribution of the variable might help in answering this question.)"

**Answer.** **No, it is useless.** `region` is a factor with 9 levels, but **all 3,000 workers are in
"2. Middle Atlantic"**; the other 8 levels have zero counts. A predictor with zero variance carries no
information about `wage`, because it cannot separate anyone from anyone else.

It can also break code: `step_dummy()` would create 8 all-zero dummy columns, and `step_normalize()`
would divide by a standard deviation of 0. That is why the lab's tree recipe has `step_rm(region, ...)`.
In general, `step_zv(all_predictors())` (or `step_nzv`) removes zero-variance columns automatically.

**Output.** `table(wage$region)`: 0 0 **3000** 0 0 0 0 0 0. The factor has 9 levels, 1 observed.

---

### Activity 1.3 [L6 Activities after §Data #3]

**Question.** "What patterns or relationships do you notice between marital status, education level, and
average wage?"

**Answer.**
1. **Average wage rises steadily with education**: 84.1 (< HS) → 95.8 (HS) → 108 (some college) → 124
   (college grad) → **151** (advanced degree). That is about an $67k gap from bottom to top.
2. **Married men earn the most** at almost every education level: overall 119 married vs 92.7 never
   married, 103 divorced, 101 separated, 99.5 widowed.
3. **The two effects stack, and roughly add up**: within each marital group, wage climbs with education;
   within each education level, married > never married by roughly $15–30k. The bar chart (bars by
   education, colored by marital status) shows the married bar on top in most education groups.
4. **Do not over-read small cells.** The one big spike, separated men with advanced degrees at 277.8, is
   **a single person**. The widowed cells have 2–8 people each. Those means are noise.
5. Part of the marriage effect is probably **age**: married men are older, and wage rises with age up
   to middle age. So this is association, not causation.

**Output (mean wage, $1000s; counts in brackets):**

```
education            Never Married  Married     Widowed    Divorced    Separated
1. < HS Grad          73.4 [62]     88.1 [174]  58.3 [2]    91.0 [16]   77.5 [14]
2. HS Grad            80.3 [219]   101.5 [651] 101.9 [8]    88.8 [73]  101.0 [20]
3. Some College       91.0 [164]   114.9 [421] 103.4 [2]   105.2 [52]   95.6 [11]
4. College Grad      108.2 [143]   129.9 [487] 103.5 [5]   118.4 [41]  125.8 [9]
5. Advanced Degree   125.9 [60]    156.7 [341] 117.3 [2]   126.3 [22]  277.8 [1]
```

---

### Activity 1.4 [L6 Activities after §Data #4]

**Question.** "Is the proportion of male employees with health insurance the same across levels of job
class?"

**Answer.** **No.** **76.5%** of information-sector workers have health insurance vs **62.8%** of
industrial workers, a gap of about 14 percentage points. The gap is far too large to be chance:
2-sample proportion test, χ² = 66.1, df = 1, p ≈ 4e-16, 95% CI for the difference (industrial minus
information) = (-0.171, -0.104). In the lab's `geom_bar(position = "fill")` plot, the "Yes" segment is
visibly taller in the information bar.

**Code / Output.**

```r
wage %>% count(jobclass, health_ins) %>% group_by(jobclass) %>% mutate(prop = n / sum(n))
prop.test(table(wage$jobclass, wage$health_ins))
#  1. Industrial  : Yes 969 (0.628)  No 575 (0.372)
#  2. Information : Yes 1114 (0.765) No 342 (0.235)
#  X-squared = 66.126, df = 1, p-value = 4.23e-16
```

Interpretation: job class is related to benefits (information-sector jobs are more often salaried
office jobs with insurance). Both `jobclass` and `health_ins` are associated with wage, so each can
partly stand in for the other in a model.

---

## Activities after §Polynomial Regression Tuning

What the lab fits: `recipe(wage ~ age) %>% step_poly(age, degree = tune())` with `linear_reg()`, degrees
1–10, 5 folds, so **50 regressions**. `step_poly()` uses **orthogonal** polynomials by default
(`poly()`), so the coefficients differ from raw `age + age^2 + ...` but the fitted values are the same.

**CV results (5 folds):**

```
degree  1     2     3     4     5     6     7     8     9     10
RMSE   40.4  39.4  39.3  39.3  39.3  39.3  39.4  39.4  39.4  39.4    (SE about 1.3)
R²     .042  .088  .091  .090  .090  .090  .089  .089  .090  .089
select_best(metric = "rmse") -> degree 3     select_by_one_std_err(degree) -> degree 1
```

### Activity 2.1 [L6 Activities after §Polynomial Regression Tuning #1]

**Question.** "Compare the RMSE and R² values from the folds to those for the testing set. How did the
model do on brand new data?"

**Answer.** The degree-3 model did **slightly worse on the test set than CV predicted**, but in line with
it: **CV RMSE 39.3 (SE 1.35), R² 0.091 → test RMSE 41.5, R² 0.071.** The test RMSE is about 2.2 higher,
less than 2 CV standard errors, so it is within what fold-to-fold noise would predict. Training RMSE
(39.4, R² 0.090) is about the same as CV, so this model is **not overfitting**. It is **underfitting**:
it is a high-bias model. Age alone explains only about 7–9% of the variance in wage, and a typical
prediction is off by about $41k. On brand-new data the model is honest but weak.

**Output.**

```
CV (degree 3):  rmse 39.3 (std_err 1.35)   rsq 0.0912 (std_err 0.0067)
train:          rmse 39.4                  rsq 0.0904
test:           rmse 41.5                  rsq 0.0714
```

The test set happens to be a bit harder: one-predictor models of every degree are about 2 RMSE units
worse on it than on the training data (see the table in 2.2).

---

### Activity 2.2 [L6 Activities after §Polynomial Regression Tuning #2]

**Question.** "What do you think would happen to the testing RMSE and R² if we used a model of degree 10
rather than degree 3? Why?"

**Answer (expectation).** A degree-10 polynomial is **more flexible: lower bias, higher variance**. It
would fit the training data a little better, but on new data it would gain little or nothing, and could
be worse. Test RMSE should be about the same or slightly higher, and R² the same or slightly lower.
High-degree polynomials **wiggle, especially at the edges** of the age range, where data are sparse
(very young and very old workers).

**What actually happens (checked for illustration only; picking a model by test error would be
leakage):**

```
degree  1: train RMSE 40.433 R2 0.0406 | test RMSE 42.336 R2 0.0326
degree  2: train RMSE 39.440 R2 0.0872 | test RMSE 41.537 R2 0.0693
degree  3: train RMSE 39.370 R2 0.0904 | test RMSE 41.483 R2 0.0714
degree  4: train RMSE 39.362 R2 0.0908 | test RMSE 41.424 R2 0.0738
degree 10: train RMSE 39.280 R2 0.0945 | test RMSE 41.432 R2 0.0738
predicted wage at age 18 / 20 / 80:  degree 3 = 57.0 / 66.7 / 101  vs  degree 10 = 64.4 / 64.0 / 87.1
```

The difference is **negligible** (41.48 vs 41.43): with n = 2,248 and one predictor, the extra 7
coefficients add very little variance. The CV curve agreed: it was flat from degree 3 to 10. The cost
shows up at the **boundaries**. Degree 10 bends the curve down sharply after about 75 (87 vs 101 at age
80) and makes it non-monotone at 18–20. Those are signs of fitting noise where data are thin. Because
the gain is nil and the model is less stable, the simpler model is preferred (parsimony / one-SE rule).
The one-SE rule would even pick degree 1, though degree 2 captures the clear rise-then-fall of wage with
age.

---

## Activities after §Pruned Decision Trees

What the lab fits: a regression tree (`decision_tree(cost_complexity = tune())`, engine `rpart`).
Recipe: `step_rm(region, logwage)`, then dummies, then normalize. Grid: `cost_complexity(range = c(-3, -1))`,
which is on the **log10 scale**, so cp goes from 0.001 to 0.1 over 10 levels; 5 folds gives 50 trees.

```
cp     0.001  0.00167  0.00278  0.00464  0.00774  0.0129  0.0215  0.0359  0.0599  0.1
RMSE   35.4   35.0     34.6     34.7     35.5     35.8    35.9    36.6    37.2    38.1
R²     .285   .292     .301     .297     .264     .248    .247    .216    .187    .148
select_best -> cp = 0.00278 (22 leaves); test RMSE 35.8, R² 0.307
```

### Activity 3.1 [L6 Activities after §Pruned Decision Trees #1]

**Question.** "Try running the same code but **without** removing `logwage`. What happens? Why does it
happen? Does it make sense to use `logwage` to predict `wage`?"

**Answer.** The model becomes almost "perfect": **CV RMSE ≈ 4.1 and R² ≈ 0.99** (best cp = 0.001), and
**test RMSE 3.47, R² 0.993**, versus 35.8 / 0.307 without it. The fitted tree splits **only on
`logwage`**, every split from root to leaf, and its variable importance for `logwage` (3.79 million)
dwarfs everything else (advanced degree 0.33 million).

*Why:* `logwage` **is** the outcome in disguise: `wage = exp(logwage)` exactly (`all.equal` is TRUE).
Because exp() is monotone, sorting people by `logwage` sorts them by `wage` exactly, so a tree can cut
the wage range into narrow bands using `logwage` alone. The leaves end up as intervals of wage, e.g.
"logwage ≥ 2.89 (standardized)" gives a leaf mean of 308. Even a linear model with `logwage` gets
R² = 0.92 (the relationship is curved, so a straight line can't be perfect, but a tree can approximate
it as closely as its depth allows).

*Does it make sense?* **No. This is target leakage.** You never know a worker's log-wage without knowing
their wage, so the predictor would not exist at prediction time. The near-perfect metrics mean nothing
about how well wage can be predicted from real characteristics. Any variable computed from the outcome
(a transformation, a ratio built from it, a post-outcome measurement) has to be removed. That is why
the lab does `step_rm(logwage)`. (Modeling `logwage` *as the outcome*, instead of `wage`, would be
legitimate.)

**Code / Output.**

```r
rec_tree_lw <- recipe(wage ~ ., data = wage_train) %>% step_rm(region) %>%     # logwage kept
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())
tune_tree_lw <- tune_grid(workflow() %>% add_model(tree_spec) %>% add_recipe(rec_tree_lw),
                          resamples = wage_folds, grid = param_grid)
# CV:  cp 0.001 rmse 4.06 rsq 0.990 | cp 0.00278 5.06 / 0.985 | cp 0.1 14.1 / 0.881
# final tree: every split is "logwage < c"   test: rmse 3.47, rsq 0.993
```

---

### Activity 3.2 [L6 Activities after §Pruned Decision Trees #2]

**Question.** "Explain why we need or want to prune decision trees at all. What tends to happen if we
don't prune them?"

**Answer.** A tree grown without limits keeps splitting until its leaves are tiny, with one or a few
observations each. Such a tree has **very low bias but very high variance**. It memorizes the training
data, including its noise: training error approaches 0, while test error gets *worse*. Small changes in
the data produce a completely different tree. A huge tree is also impossible to interpret.

**Pruning** trades a little bias for a large cut in variance. **Cost-complexity pruning** grows a big
tree T₀, then for each α ≥ 0 finds the subtree T that minimizes

  Σ_leaves m Σ_{i in R_m} (yᵢ - ŷ_{R_m})²  +  α · |T|

where |T| is the number of leaves. α = `cost_complexity` (rpart's `cp`, which is scaled relative to the
root error) penalizes each extra leaf. α = 0 gives the full tree; a large α gives a stump. α is chosen
by **cross-validation**, which is what `tune_grid()` did. ("Grow big, then prune back" beats "stop
early", because a weak split can be followed by a strong one.)

**Demonstration (same recipe, `min_n = 2` so the trees can grow fully):**

```
cp = 0.00000: leaves 2043 | train RMSE  8.92 R2 0.953 | test RMSE 47.22 R2 0.128   <- unpruned: memorizes
cp = 0.00010: leaves  974 | train RMSE 11.61 R2 0.921 | test RMSE 46.30 R2 0.137
cp = 0.00100: leaves  189 | train RMSE 23.20 R2 0.684 | test RMSE 41.39 R2 0.193
cp = 0.00278: leaves   46 | train RMSE 30.40 R2 0.458 | test RMSE 37.70 R2 0.256
cp = 0.01000: leaves    7 | train RMSE 34.94 R2 0.283 | test RMSE 36.54 R2 0.280
cp = 0.10000: leaves    2 | train RMSE 38.11 R2 0.148 | test RMSE 39.86 R2 0.143   <- over-pruned: underfits
CV RMSE of unpruned trees: cp = 0, min_n = 2 -> 49.0 (R² 0.116);  cp = 0, min_n = 20 -> 36.1
CV RMSE of the lab's pruned tree (cp = 0.00278, default min_n): 34.6 (R² 0.301)
```

The unpruned tree has the best training fit (R² 0.95) and the **worst** test RMSE (47.2, worse even than
the age-only polynomial at 41.5). That is overfitting. Training error falls as the tree grows, while
test and CV error trace a U shape with its minimum at a moderately pruned tree.

---

### Activity 3.3 [L6 Activities after §Pruned Decision Trees #3]

**Question.** "What do you think one of the more useful predictors is in this model? What makes you say
so?"

**Answer.** **Education, especially having an advanced degree**, is the most useful predictor. The
evidence:
1. **It is the root split**: `education_X5..Advanced.Degree`. The first split is the one that reduces
   RSS the most out of every possible split. It separates 327 advanced-degree workers (mean wage 149.9)
   from 1,921 others (104.9). The second split is `education_X4..College.Grad` (124.1 vs 98.2), and
   `Some.College` is used 3 more times further down.
2. **Variable importance** (`extract_fit_engine(tree_final_fit)$variable.importance`, the total RSS
   reduction credited to each variable): advanced degree 566k > college grad 247k > health_ins = No
   211k > age 195k > married 130k > some college 51k. Every other variable is under 40k (year,
   divorced, HS grad, health, race).
3. It agrees with the EDA: mean wage rises from 83 to 150 across education levels in the training data.

Next most useful: **`health_ins`** (no insurance means lower wage: 92.3 vs 120), **age** (6 splits), and
**marital status (married)**. Race, `jobclass` and `health` contribute little or nothing.

Note: the split thresholds look odd (`< 1.005`, `>= 0.415`) because the recipe **normalized the dummy
variables**. For example, `education_X5..Advanced.Degree < 1.005` simply means "dummy = 0". Trees don't
need normalization (splits are invariant to monotone rescaling), so skipping `step_normalize()` would
make the printout easier to read (`< 0.5`) without changing the tree.

---

## Key takeaways

* **Nonlinearity through the recipe**: `step_poly(x, degree = tune())` (orthogonal polynomials), plus
  `step_ns()`, `step_bs()` (splines) and `step_discretize()`/`step_cut()` (step functions). Recipe
  arguments can be tuned like model arguments: `degree()` comes from dials, and
  `grid_regular(degree(range = c(1, 10)), levels = 10)`.
* **Polynomial degree is a bias–variance knob.** CV RMSE drops sharply from 1 to 2, then goes flat. High
  degrees wiggle at the data edges. Pick the smallest degree near the minimum. Here CV and test agree
  that degree 3 is about as good as degree 10.
* **Low R² ≠ overfitting.** Train ≈ CV ≈ test with R² ≈ 0.08 means high bias (age alone is a weak
  predictor). Adding predictors (the tree uses all of them) raised test R² to 0.31.
* **Regression trees**: `decision_tree(cost_complexity, tree_depth, min_n)` with `set_engine("rpart")`
  and `set_mode("regression")` or `"classification"`. `cost_complexity()` is on the log10 scale, so
  range c(-3, -1) means 0.001 to 0.1. Larger cp means a smaller tree. Prune by CV; unpruned trees
  memorize (here train R² 0.95 vs test 0.13).
* **Reading rpart output**: `node), split, n, deviance, yval`, where deviance = RSS and yval = mean of
  the node; `*` marks a leaf. `extract_fit_engine()` gives the rpart object for `rpart.plot()`
  (add `roundint = FALSE`) and `$variable.importance`.
* **Leakage**: drop any variable derived from the outcome (`logwage`). Near-perfect metrics are a red
  flag, not a success.
* **Zero-variance predictors** (`region` here) carry no information; remove them with `step_rm()` or
  `step_zv()`.
* **Interpreting categorical EDA**: compare group means *and* group sizes. A single separated
  advanced-degree worker produced a mean of 278.
* `select_best()` now needs an explicit `metric =` (otherwise it warns and uses the first metric).
