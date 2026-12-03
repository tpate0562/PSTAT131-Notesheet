# Lab 7 (Tree-Based Methods): solutions to every Activity

Source: `source/labs/lab7/lab-7.Rmd` (+ knitted `lab-7.html` and the shipped `tune_reg.rda`,
`tune_class.rda`, `tune_bt_reg.rda`, `tune_bt_class.rda`).
Code actually run: `final/solutions/labs/code/lab7.R`. R 4.5.3, tidymodels 1.5.0, ranger 0.18, xgboost 3.2.

**How the tuning results were obtained.** The lab's `tune_grid()` chunks are `eval=FALSE`; the knitted
lab loads saved results instead. I did the same, loading the four provided `.rda` files (125 candidates
× 5 folds each). They load fine in tune 2.1.0 and reproduce the .html exactly: RF wage best RMSE
33.74469 (mtry 4, trees 600, min_n 20); RF penguins best ROC AUC 0.9998485 (mtry 2, 200, 10); BT wage
best RMSE 34.07487 (mtry 1, 200, learn_rate 0.1); BT penguins ROC AUC 1 (mtry 2, 300, 0.1). Those
results were created in 2023 with **xgboost 1.x**, where the initial prediction (`base_score`) is 0.5;
this matters for reading the boosted-tree plots. The final fits were re-run here (with `set.seed(3435)`):
RF test RMSE **34.38** (.html 34.4); BT penguin test ROC AUC **1** with **one Adelie predicted as
Chinstrap**, exactly as in the .html.

Setup (from the lab):

```r
wage <- as_tibble(Wage) %>% clean_names()
set.seed(3435); wage_split <- initial_split(wage, strata = "wage")           # 2248 / 752
wage_folds <- vfold_cv(training(wage_split), v = 5, strata = "wage")
penguins <- as_tibble(palmerpenguins::penguins) %>% drop_na()                 # 344 -> 333 rows
set.seed(3435); penguin_split <- initial_split(penguins, strata = "species")  # 249 / 84
penguin_folds <- vfold_cv(training(penguin_split), v = 5, strata = "species")
rec_wage    <- recipe(wage ~ ., wage_train) %>% step_rm(region, logwage) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())   # 16 predictors
rec_penguin <- recipe(species ~ ., penguin_train) %>% step_rm(year) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())   # 7 predictors
rf_grid <- grid_regular(mtry(range = c(1, 6)), trees(range = c(200, 600)), min_n(range = c(10, 20)), levels = 5)
#   mtry 1 2 3 4 6 | trees 200 300 400 500 600 | min_n 10 12 15 17 20   (125 rows)
bt_grid <- grid_regular(mtry(range = c(1, 6)), trees(range = c(200, 600)), learn_rate(range = c(-10, -1)), levels = 5)
#   learn_rate 1e-10, 1.78e-8, 3.16e-6, 5.62e-4, 0.1
```

(Training class mix: Adelie 43.8%, Gentoo 35.7%, Chinstrap 20.5%. Biscoe has Adelie and Gentoo; Dream
has Adelie and Chinstrap; Torgersen has only Adelie.)

---

## Activities after §Penguin Data (EDA)

### Activity 1.1 [L7 Activities after §Penguin Data #1]

**Question.** "Describe the relationship(s) between body mass, flipper length, and species in the above
picture. Do these predictors seem like they can help differentiate between species?"

**Answer.**
* **Strong positive, roughly linear relationship**: penguins with longer flippers are heavier (overall
  r = 0.87 in training). The relationship also holds *within* each species (r = 0.43 Adelie, 0.61
  Chinstrap, 0.70 Gentoo).
* **Gentoo form a separate cluster** in the upper right: flippers 203–230 mm (mean 217) and mass
  4,150–6,300 g (mean 5,096). Adelie and Chinstrap are smaller (flippers 172–212, mass 2,700–4,775 g).
* **Adelie and Chinstrap overlap almost completely**: mean flipper 190 vs 196 mm, mean mass 3,708 vs
  3,710 g.

So **yes, partly**. These two predictors pick out **Gentoo** almost perfectly, but they **cannot tell
Adelie from Chinstrap**. For that you need **bill length** (Chinstrap 48.6 mm vs Adelie 38.8 mm) and/or
**island** (Chinstrap live only on Dream). Bill depth separates Gentoo (15.0 mm vs about 18.3) as well.

**Check.** A multinomial regression on flipper + mass only: 5-fold CV accuracy 0.81, ROC AUC 0.91.

```
           Truth (training fit)
Prediction  Adelie Chinstrap Gentoo
  Adelie        96        29      0
  Chinstrap     12        19      0
  Gentoo         1         3     89      <- Gentoo 89/89 correct; Adelie vs Chinstrap mostly confused
```

---

### Activity 1.2 [L7 Activities after §Penguin Data #2]

**Question.** "Make a correlation plot of the numeric variables in `penguins`. What relationships do you
see?"

**Code.**

```r
penguins %>% select(where(is.numeric)) %>% cor() %>%
  corrplot(type = "lower", diag = FALSE, method = "number")
```

**Output (333 complete penguins):**

```
                  bill_length bill_depth flipper_length body_mass   year
bill_length_mm          1.000     -0.229          0.653     0.589  0.033
bill_depth_mm          -0.229      1.000         -0.578    -0.472 -0.048
flipper_length_mm       0.653     -0.578          1.000     0.873  0.151
body_mass_g             0.589     -0.472          0.873     1.000  0.022
year                    0.033     -0.048          0.151     0.022  1.000
```

**Answer / interpretation.**
* **Size variables move together**: flipper length and body mass are very strongly correlated (0.87).
  Bill length is moderately positive with both (0.65, 0.59).
* **Bill depth is *negatively* correlated with size** (-0.58 with flipper, -0.47 with mass, -0.23 with
  bill length). This is a **Simpson's paradox**. *Within each species* bill depth is *positively*
  correlated with mass (0.58 / 0.60 / 0.72), flipper (0.31 / 0.58 / 0.71) and bill length
  (0.39 / 0.65 / 0.65). The pooled correlation turns negative only because Gentoo are the biggest
  penguins but have the shallowest bills. Pooled correlations can hide group structure, so species
  should be kept in mind.
* **`year` is essentially uncorrelated** with everything (|r| ≤ 0.15), which supports the lab's choice
  to drop it (`step_rm(year)`).
* The strongly correlated pairs are not a problem for tree ensembles, which do not need uncorrelated
  predictors, but they do share importance in VIP plots.

---

## Activities after §Random Forest Models

### Activity 2.1 [L7 Activities after §Random Forest Models #1]

**Question.** "How many random forest models are we fitting across folds for each data set (that is, how
many are we fitting for the `wage` data? How many for the `penguins` data?)"

**Answer.** **625 for each data set**: 125 hyperparameter combinations (5 mtry × 5 trees × 5 min_n) × 5
folds. That is 1,250 random forests in total, plus one final refit per chosen model. Each forest has
200–600 trees, so per data set that is 5 folds × 25 (mtry, min_n) pairs × (200+300+400+500+600) =
**250,000 individual trees**. Each fold's `.metrics` has 125 × 2 = 250 rows.

---

### Activity 2.2 [L7 Activities after §Random Forest Models #2]

**Question.** "Interpret the `autoplot()` results for the `penguins` data."

**Answer.** The plot has rows for accuracy and ROC AUC, one panel per `min_n`, x = `mtry`, and one line
per `trees`.
1. **Every model is excellent.** CV accuracy is 0.972–0.988 and ROC AUC is 0.993–0.9998, so the y-axis
   range is tiny. Penguin species are easy to separate with bill and flipper measurements and island.
2. **Smaller `mtry` is better.** Accuracy falls steadily as mtry goes up (averaged over the other
   parameters: 0.987, 0.981, 0.980, 0.977, 0.973 for mtry = 1, 2, 3, 4, 6). ROC AUC is flat for mtry 1–3
   and then drops at 4 and 6 (0.9986 → 0.9957). With 7 predictors, mtry = 6 is close to **bagging**: the
   trees all grab the same dominant predictors (bill length, flipper), so they are highly correlated and
   averaging them reduces variance less. Small mtry **decorrelates** the trees.
3. **`trees` has no visible effect**: the five lines lie on top of each other. 200 trees is already
   enough for the averaged prediction to stabilize, and adding more trees does not overfit a random
   forest.
4. **`min_n` has almost no effect**: the panels look the same, with at most a slight edge for
   min_n = 10.
5. Best by ROC AUC: mtry = 2, trees = 200, min_n = 10 (0.99985). Best by accuracy: mtry = 1 (0.988).
   Many configurations tie because the CV differences are within an SE of about 0.0002 for AUC and about
   0.008 for accuracy.

**Output (CV accuracy averaged over trees: rows = mtry, columns = min_n):**

```
mtry   10     12     15     17     20
1    0.9873 0.9873 0.9873 0.9865 0.9865
2    0.9816 0.9799 0.9807 0.9807 0.9799
3    0.9799 0.9799 0.9799 0.9799 0.9799
4    0.9774 0.9766 0.9774 0.9774 0.9766
6    0.9733 0.9725 0.9725 0.9733 0.9741
```

---

### Activity 2.3 [L7 Activities after §Random Forest Models #3]

**Question.** "For both these data sets, which of the three hyperparameters we tuned seems to have the
biggest effect on model performance overall?"

**Answer.** **`mtry`, for both data sets.** It is by far the most influential; `trees` barely matters and
`min_n` matters a little.

Range of the CV metric across each parameter's 5 levels, averaged over the other two parameters:

| | mtry | trees | min_n |
|---|---|---|---|
| wage RMSE | **2.69** (36.50 at mtry 1 → 33.82 at mtry 4) | 0.016 | 0.088 |
| penguins accuracy | **0.0138** | 0.0008 | 0.0007 |
| penguins ROC AUC | **0.0029** | 0.0003 | 0.0008 |

* **Wage**: RMSE drops sharply from mtry 1 (36.5) to 2 (34.3) to 3–4 (33.8), then rises slightly at 6
  (34.1), as the lab text says. With 16 predictors, mtry = 1 forces each split onto a randomly chosen and
  often useless predictor (a race dummy, for example), so the trees underfit. Too large an mtry makes the
  trees more alike. min_n = 20 is slightly better than 10 (bigger leaves make smoother, lower-variance
  trees). `trees` makes no difference.
* **Penguins**: smaller mtry is better (see 2.2); `trees` and `min_n` have no effect.

Why mtry matters: it is the knob that sets the **bias–variance trade-off of the forest**. Small mtry
means more decorrelated trees, so averaging cuts more variance, but each tree is weaker. `trees` only
reduces Monte-Carlo noise: more is never worse, with diminishing returns. `min_n` controls tree depth,
but deep trees are fine in a forest because averaging absorbs their variance.

---

## Activities after §Gradient-Boosted Trees

### Activity 3.1 [L7 Activities after §Gradient-Boosted Trees]

**Question.** "Practice interpreting the results for each of these sets of models."

**Answer: the boosted trees for wage (`tune_bt_reg`).**
1. **The learning rate dominates everything.** Range of the averaged RMSE across learn_rate levels:
   81.5, versus 3.3 across trees and 0.7 across mtry.

   ```
   learn_rate:   1e-10   1.78e-8  3.16e-6  5.62e-4      0.1
   RMSE range:   118.3    118.3    118.1   88.0-107.2  34.1-40.0
   ```

2. **Tiny learning rates (≤ 3e-6) do not learn at all**: RMSE is about 118.3 for every mtry and trees.
   That number is exactly the RMSE of predicting **0.5 for everyone** (118.34), xgboost 1.x's default
   starting value (`base_score`). Each of the 200–600 trees moves the prediction by only learn_rate × (a
   tree's output), so the model never leaves its starting point. It is far worse than just predicting
   the mean (RMSE 41.3). R² is `NaN` at 1e-10 because the predictions are constant.
3. **learn_rate 5.6e-4 is moving, but too slowly**: RMSE falls from 107 (200 trees) toward 88 (600
   trees). It would need thousands of trees. A small learning rate needs many trees, which is the
   classic **learn_rate × trees trade-off**.
4. **learn_rate 0.1 is the only usable rate**, and there **more trees make it worse** (mtry 1: 34.07 at
   200 trees → 34.87 at 600; mtry 6: 36.79 → 39.95). Boosting fits residuals sequentially, so **it can
   overfit as trees are added**, unlike a random forest. **Smaller mtry is also better** here: column
   subsampling acts as a regularizer.

   ```
   RMSE at learn_rate = 0.1     trees: 200    300    400    500    600
   mtry 1                              34.07  34.30  34.51  34.71  34.87
   mtry 2                              34.84  35.46  36.07  36.53  37.02
   mtry 6                              36.79  37.92  38.75  39.39  39.95
   ```

5. Best: **mtry 1, trees 200, learn_rate 0.1, CV RMSE 34.07** (SE 1.02). That is the *edge* of the grid
   (fewest trees, smallest mtry), which suggests trying fewer trees or a smaller rate with tuned trees.
   It is slightly worse than the best random forest (33.74, SE 1.06), but the gap is well within one SE.
6. Trap: **yardstick's `rsq` is the squared correlation** between predictions and truth, not
   1 - SSE/SST. That is why models at learn_rate 5.6e-4 show R² ≈ 0.32 despite RMSE ≈ 90: their
   predictions are badly scaled but well ordered. Use `rsq_trad` for the traditional definition.

**Answer: the boosted trees for penguins (`tune_bt_class`).**
1. Again, **learn_rate is the only parameter that matters**. mtry and trees change the averaged ROC AUC
   by ≤ 0.0004.
2. **learn_rate 1e-10 and 1.78e-8: ROC AUC = 0.500, accuracy = 0.4378.** The probabilities stay at
   exactly 1/3 for each class. Each tree adds roughly learn_rate × (leaf value ≈ 1), about 1e-8, to a
   single-precision margin that starts at 0.5. That is less than float32 can register, so the margin
   never changes and every penguin gets identical scores. A tie gives AUC 0.5, and the class prediction falls back to the first level,
   **Adelie**, whose share of the training data is exactly 0.4378. The model learned nothing.
3. **learn_rate 3.16e-6 and 5.6e-4: ROC AUC ≈ 0.996–0.997, accuracy 0.98–0.988.** The probabilities are
   still barely different from 1/3, but the tiny nudges point the right way. **AUC and argmax depend
   only on the ordering**, so the models already rank and classify almost perfectly, even though their
   probabilities are badly calibrated.
4. **learn_rate 0.1: ROC AUC 0.9996–1.000, accuracy up to 0.992.** The best by ROC AUC is mtry 2,
   trees 300, lr 0.1, with **AUC = 1 (SE 0)**. Many configurations tie at 1, and `select_best()` takes
   the first. Best by accuracy: mtry 1, lr 0.1 (0.992).
5. Comparison with the RF (0.99985): both are essentially perfect. The lab picks BT for penguins only
   because 1 > 0.99985, a difference that is meaningless next to the SEs.

**Model-selection table (CV, matches the .html):** RMSE: RF 33.74469 vs BT 34.07487, so RF is chosen
for wage. ROC AUC: RF 0.9998485 vs BT 1, so BT is chosen for penguins.

---

## Activities after §Model Selection (final models)

Final RF for wage (mtry 4, trees 600, min_n 20, refit on all training data): **test RMSE 34.38**,
R² 0.372 (CV estimate 33.74, so it generalizes as expected). VIP (impurity): advanced degree 400.8k,
age 368.6k, health_ins = No 231.5k, married 133.6k, college grad 122.2k, year 112.6k, HS grad 109.3k, …,
widowed 1.2k. The top three match the .html text. Final BT for penguins: test ROC AUC 1, accuracy
0.988 (83/84). VIP (gain): bill length 0.33, flipper 0.19, bill depth 0.17, body mass 0.15, Dream 0.12,
Torgersen 0.03, male 0.007.

### Activity 4.1 [L7 Activities after §Model Selection > Classification Model #1]

**Question.** "Interpret the scatterplot of predicted vs. actual values for the wage data. Does our model
tend to overpredict or underpredict wage? Do you think excluding those observations with an extremely
high wage might affect model performance? Do you think it might make sense to do so? Why or why not?"

**Answer.**

*What the plot shows.* The points form a cloud that is **much flatter than the 45° line**. The predictions
span only **61–181**, while the actual wages span **31–318**. The slope of predicted on actual is 0.31
(cor = 0.61). A separate **horizontal band of about two dozen workers with wages around 270–320** has
predictions of only about 100–180.

*Over or under?* **Both, depending on the wage level.** The model **overpredicts low wages and
underpredicts high wages**, the usual shrinkage toward the mean of an averaging model like a random
forest. Each leaf predicts a mean, and the forest averages many leaves.

```
true wage band   n   mean wage  mean pred  mean (wage - pred)
(0,60]          38     51.0       89.6       -38.7   over-predicted
(60,80]        103     71.2       95.5       -24.3   over-predicted
(80,100]       190     90.8      102.4       -11.6
(100,125]      203    112.0      113.1        -1.1   about right
(125,150]      125    136.5      122.1       +14.4
(150,200]       67    169.6      135.1       +34.5   under-predicted
(250,400]       24    274.8      144.7      +130.1   badly under-predicted
```

By count, slightly more test workers are over-predicted (54.8%), because most wages sit in the low and
middle range. By size, the **largest errors are under-predictions of the very high earners**.

*Would excluding the extreme wages change performance?* **Yes, a lot, at least on paper.** The 24 test
workers earning > 250 are 3% of the test set but produce **46% of the test SSE**. Dropping them from the
test set lowers the RMSE of the same model from **34.4 to 25.6**. Retraining without the > 250 workers
barely helps the remaining people (RMSE 25.3 on wage ≤ 250), and makes the model worse on the full test
set (35.5), because it can no longer predict any high wage.

*Does it make sense?* **Generally no, not just to make the metrics look better.**
* These are **real, distinct workers**, not obvious errors. 57% have advanced degrees (vs 13% of
  everyone else) and 77% work in information jobs (vs 48%). ISLR even treats `wage > 250` as its own
  "high earner" class.
* Their values look **top-coded**: the 79 wages above 250 take only **19 distinct values** (267.9,
  268.3, 272.3, 276.8, 277.8, … each repeated about 10 times), which is typical of survey data that caps
  high incomes. So the true wages are probably even higher, and the model underpredicts them because the
  predictors simply do not identify who will be a top earner.
* Removing them changes the **population** the model is meant for. The RMSE would then describe "workers
  earning ≤ $250k", and the model would be silently wrong for exactly the people it misses most. You
  would have to remove them from the test set too, and say so.
* Better options: model **`log(wage)`** to reduce skew and the influence of outliers (log wage is the
  legitimate *outcome* version of the variable that was a leaked *predictor* in Lab 6); use a robust
  loss such as MAE or Huber; or model the high-earner group separately (e.g. a classifier for wage > 250
  plus a regression).

Excluding them is defensible only if they are data errors, or if the stated goal is explicitly limited
to non-top-coded earners.

---

### Activity 4.2 [L7 Activities after §Model Selection > Classification Model #2]

**Question.** "Do you think using a different threshold for probabilities would result in the penguin
model's correctly predicting every single observation? What threshold value(s) was used in creating the
confusion matrix here? How do you know?"

**Answer.**

*Threshold used:* **no fixed cutoff. `.pred_class` is the class with the highest predicted probability
(argmax)**, and that is how `predict(type = "class")` works for a multiclass parsnip/xgboost model. For
three classes, a class can win with a probability as low as just above 1/3. The lowest winning
probability in this test set is 0.528. (For two classes, argmax is the same as a 0.5 threshold.)

*How I know:* in the test predictions, `.pred_class` equals the argmax of (`.pred_Adelie`,
`.pred_Chinstrap`, `.pred_Gentoo`) for **all 84 penguins** (checked in code). The misclassified penguin
shows it directly:

```
species  .pred_class  .pred_Adelie  .pred_Chinstrap  .pred_Gentoo
Adelie   Chinstrap        0.4508        0.5279          0.0214      <- Chinstrap wins with 0.528
```

*Could a different threshold get all 84 right?* **Yes, in this test set.** The test ROC AUC (Hand–Till)
is exactly 1, which means that for each class, every true member has a higher probability for that class
than every non-member:

```
Adelie   : lowest p_Adelie among true Adelie       = 0.451 ; highest among others = 0.028
Chinstrap: lowest p_Chinstrap among true Chinstrap = 0.778 ; highest among others = 0.528
Gentoo   : lowest p_Gentoo among true Gentoo       = 0.962 ; highest among others = 0.197
```

So a rule like **"predict Chinstrap only if p(Chinstrap) > 0.6; otherwise take the larger of the other
two"** (any cutoff between 0.528 and 0.778 works), or "predict Adelie whenever p(Adelie) > 0.4", would
classify all 84 correctly.

*But* choosing that threshold by looking at the test set is **data leakage**: it is tuning on the test
set to fix one penguin. A threshold should be chosen on training or CV predictions. It would gain at
most 1/84 in accuracy here, and the misclassified penguin is a genuinely borderline case (0.45 vs 0.53).
The model already ranks every penguin correctly (AUC = 1), and only the cutoff decides that one
label.

---

## Key takeaways

* **Random forest**: `rand_forest(mtry, trees, min_n)`, engine `ranger` (add `importance = "impurity"`
  for `vip()`). Bagged trees plus a random subset of **mtry** predictors at each split, which
  decorrelates the trees. **mtry is the key parameter**; trees only needs to be "enough" (more never
  overfits); min_n controls leaf size. mtry = p means bagging.
* **Boosted trees**: `boost_tree(mtry, trees, learn_rate, tree_depth, min_n, ...)`, engine `xgboost`.
  Trees are fit **sequentially to residuals**, each scaled by **learn_rate** (shrinkage).
  **learn_rate dominates.** It trades off against trees: a small rate needs many trees, and a large rate
  with many trees **overfits**. Too small a rate (≤ 1e-6) means the model never leaves its starting
  value.
* `learn_rate()`, `cost_complexity()` and `penalty()` are on the **log10 scale** in dials:
  `range = c(-10, -1)` means 1e-10 to 0.1. `mtry(range = c(1, 6))` with `levels = 5` gives 1, 2, 3, 4,
  6 (rounded).
* **Model count** = grid size × folds = 125 × 5 = 625 per data set.
* **Multiclass metrics**: `roc_auc(truth, .pred_A:.pred_C)` (Hand–Till by default), `roc_curve(...)`
  gives one curve per class, `conf_mat()` with `autoplot(type = "heatmap")`. Class predictions use
  **argmax**, not a 0.5 cutoff. AUC measures ranking; accuracy depends on the cutoff.
* **yardstick `rsq` = squared correlation**, so it can look fine for badly scaled predictions; use
  `rsq_trad` for 1 - SSE/SST. A constant prediction gives `rsq = NaN` (and a classifier ROC AUC of 0.5).
* **VIP**: `extract_fit_parsnip() %>% vip()`. Impurity importance for RF, gain for xgboost. Correlated
  predictors share importance.
* **Reading prediction plots**: averaging models compress predictions toward the mean, overpredicting
  the low end and underpredicting the high end. Skewed, top-coded outcomes dominate RMSE. Prefer a log
  transform or a robust loss over deleting real observations.
* **EDA traps**: Simpson's paradox (bill depth vs mass is negative pooled, positive within species);
  `drop_na()` removed 11 penguins (mostly missing `sex`).
* Ties at the top (AUC = 1 for many configurations) mean differences are within noise; prefer the
  simpler or cheaper model, or use the one-SE rule.
