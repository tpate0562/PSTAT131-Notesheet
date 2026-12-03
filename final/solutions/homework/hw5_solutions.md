# Homework 5 (Pokémon: elastic net vs. random forest; 231: bootstrap CI, abalone RF): answer key

Source: `source/homework/homework-5/homework-5.Rmd` (+ `homework-5.html`, `data/Pokemon.csv`,
`data/pokemon_codebook.rtf`). The knitted .html has **no code or output** (it is only the question
sheet), so there is nothing to cross-check numbers against. Every number below comes from my own run.

Code actually run: `final/solutions/homework/code/hw5.R`. It has four parts: Exercises 1–10; the 231
Exercises 11–12; and appendices A–C (`pool_check.R`, `extra_checks.R`, `paired_check.R`), the extra checks
quoted in Exercises 3 and 8. Run in `work/tmp/solve_hw5/`; the tuning results are cached there as
`en_tune.rds`, `rf_tune.rds`, `ab_rf_tune.rds`.
R 4.5.3, tidymodels 1.5.0, tune 2.1.0, glmnet 5.2, ranger 0.18.0. Tuning ran in parallel
(`future::plan(multisession, workers = 6)`).

**My choices (the assignment leaves these open):** `set.seed(3435)` before the split (the course's usual
seed); 70/30 split; RF grid `mtry` 1–8, `trees` 100–800, `min_n` 2–37 (8 levels each = 512 combinations,
the full size the assignment asks for, no shrinking). Metrics: `roc_auc` and `accuracy`. A different
seed or split proportion gives slightly different numbers, but the conclusions should not change.

Setup used throughout:

```r
library(tidyverse); library(tidymodels); library(janitor); library(corrplot); library(vip)
tidymodels_prefer()
pokemon <- read_csv("data/Pokemon.csv") %>% clean_names()
```

---

## Exercise 1 [HW5 Q1]

**Question.** "Install and load the `janitor` package. Use its `clean_names()` function on the Pokémon
data, and save the results to work with for the rest of the assignment. What happened to the data? Why do
you think `clean_names()` is useful?"

**Answer.** Only the **column names** changed. The values, the 800 rows and the 13 columns are the same.
`clean_names()` turned every name into **snake_case**: all lower case, spaces and punctuation replaced by
single underscores, and symbols spelled out. So `#` → `number`, `Type 1` → `type_1`, `Sp. Atk` →
`sp_atk`, `Sp. Def` → `sp_def`, `HP` → `hp`, `Legendary` → `legendary`.

**Code.**

```r
pokemon_raw <- read_csv("data/Pokemon.csv", show_col_types = FALSE)
names(pokemon_raw)
pokemon <- clean_names(pokemon_raw)
names(pokemon); dim(pokemon)
```

**Output.**

```
raw:     "#" "Name" "Type 1" "Type 2" "Total" "HP" "Attack" "Defense" "Sp. Atk" "Sp. Def" "Speed" "Generation" "Legendary"
cleaned: "number" "name" "type_1" "type_2" "total" "hp" "attack" "defense" "sp_atk" "sp_def" "speed" "generation" "legendary"
dim: 800 13
```

**Interpretation / why it is useful.**
* The raw names are **not syntactic R names**: they have spaces, periods and a `#`. You would have to
  write `` `Sp. Atk` `` in backticks every time, and formulas such as `type_1 ~ sp_atk + ...` in a
  recipe would not work with the raw names.
* It gives **one consistent style**, so you can guess names without typos (no `Sp. Atk` vs `SpAtk`
  vs `sp.atk`). It also makes names unique (duplicates get `_2`, `_3`).
* `read_csv()` reads `Legendary` as logical (`TRUE`/`FALSE`) and `Generation` as a number. Exercise 2
  turns both into factors.
* Side note: the file has **800 rows**, not the 721 the intro mentions. It also includes Mega evolutions
  and alternate forms (e.g. `VenusaurMega Venusaur`), which share a `#` with their base form.

---

## Exercise 2 [HW5 Q2]

**Question.** "Using the entire data set, create a bar chart of the outcome variable, `type_1`. How many
classes of the outcome are there? Are there any Pokémon types with very few Pokémon? If so, which ones?
For this assignment, we'll handle the rarer classes by grouping them, or 'lumping them,' together into an
'other' category. Using the `forcats` package, determine how to do this, and lump all the other levels
together except for the top 6 most frequent (which are Bug, Fire, Grass, Normal, Water, and Psychic).
Convert `type_1` and `legendary` to factors."

**Answer.**
* There are **18 classes** of `type_1`.
* **Flying is very rare, with only 4 Pokémon.** Next come **Fairy (17)**, **Ice (24)**,
  **Fighting (27)**, **Steel (27)** and **Poison (28)**. The most common is Water (112).
* Lump with **`forcats::fct_lump_n(type_1, n = 6, other_level = "Other")`**. It keeps the 6 most frequent
  levels and recodes everything else to `"Other"`. After lumping there are **7 classes**, and
  **`Other` is the largest class (342 of 800 = 42.8%)**.

**Code.**

```r
pokemon %>% count(type_1, sort = TRUE)                 # table behind the bar chart
ggplot(pokemon, aes(y = fct_infreq(type_1))) + geom_bar() +
  labs(y = "Primary type (type_1)", x = "Count")

pokemon <- pokemon %>%
  mutate(type_1     = fct_lump_n(factor(type_1), n = 6, other_level = "Other"),
         legendary  = factor(legendary),
         generation = factor(generation))      # needed so step_dummy() can dummy-code it (Ex 5)
pokemon %>% count(type_1, sort = TRUE)
```

**Output (the bar heights).**

```
Water 112  Normal 98  Grass 70  Bug 69  Psychic 57  Fire 52  Electric 44  Rock 44
Dragon 32  Ghost 32  Ground 32  Dark 31  Poison 28  Fighting 27  Steel 27  Ice 24  Fairy 17  Flying 4
number of classes: 18

after lumping:  Other 342  Water 112  Normal 98  Grass 70  Bug 69  Psychic 57  Fire 52
levels(type_1): Bug Fire Grass Normal Psychic Water Other
legendary: FALSE 735, TRUE 65        generation: 1:166 2:106 3:160 4:121 5:165 6:82
```

**Interpretation.**
* The bar chart is very uneven. Water and Normal each have about 100 Pokémon, and Flying has 4. A
  model cannot learn a class from 4 examples (about 3 in training, about 1 per CV fold). That is why we
  lump.
* `fct_lump_n()` gives the "Other" level last, so the level order is Bug, Fire, Grass, Normal, Psychic,
  Water, Other. Other options are `fct_lump(type_1, n = 6)` (the older general function) and
  `fct_lump_min()` / `fct_lump_prop()` (lump by a count or proportion threshold). There is no tie at
  rank 6 here (Fire 52 vs Electric/Rock 44), so `n = 6` keeps exactly the 6 listed types.
* Trap: the lumped `Other` class is now the **majority class (about 43%)**. Always predicting "Other"
  already gives about 42% accuracy. Keep that baseline in mind in Exercise 10.
* `generation` is also made a factor, because Exercise 5 asks to dummy-code it. A numeric `generation`
  would be skipped by `step_dummy()`, or the step would fail.

---

## Exercise 3 [HW5 Q3]

**Question.** "Perform an initial split of the data. Stratify by the outcome variable. You can choose a
proportion to use. Verify that your training and test sets have the desired number of observations. Next,
use *v*-fold cross-validation on the training set. Use 5 folds. Stratify the folds by `type_1` as well.
*Hint: Look for a `strata` argument.* Why do you think doing stratified sampling for cross-validation is
useful?"

**Answer.** A 70/30 split gives **559 training and 241 testing** observations (559/800 = 0.699, close to
0.70). Stratified sampling rounds within each stratum, so you get 559 and not exactly 560. The
5 stratified folds each have about **447 analysis / 112 assessment** rows.

**Code.**

```r
set.seed(3435)
pokemon_split <- initial_split(pokemon, prop = 0.70, strata = type_1)
pokemon_train <- training(pokemon_split)
pokemon_test  <- testing(pokemon_split)
nrow(pokemon_train); nrow(pokemon_test); nrow(pokemon_train) / nrow(pokemon)

pokemon_folds <- vfold_cv(pokemon_train, v = 5, strata = type_1)
```

**Output.**

```
total 800  train 559  test 241  train prop 0.6988
  type_1   full train n_train  test n_test
  Bug     0.086 0.084      47 0.091     22
  Fire    0.065 0.061      34 0.075     18
  Grass   0.088 0.082      46 0.1       24
  Normal  0.122 0.116      65 0.137     33
  Psychic 0.071 0.081      45 0.05      12
  Water   0.14  0.143      80 0.133     32
  Other   0.428 0.433     242 0.415    100
#  5-fold cross-validation using stratification
  <split [447/112]> Fold1 ... <split [448/111]> Fold5
```

**Why stratify the folds.**
* The classes are **imbalanced**: Fire is about 6% of the data and Other about 43%. With purely random
  folds, an assessment fold of about 112 rows could by chance get only 1–2 Fire Pokémon, or none. Then
  that fold's per-class ROC curve or accuracy is very noisy, or cannot be computed at all.
* Stratifying makes **each fold's class mix match the training set's mix**. Each fold is then a small
  copy of the population. Every analysis set contains every class, so the model can learn each one, and
  every assessment set can score each one. The fold-to-fold variability goes down, so the
  **CV estimate has lower variance and is more reliable for comparing hyperparameters**.
* Same reason for stratifying the initial split: the test set should have the same class balance as the
  training set.

**Trap worth knowing (rsample's `pool = 0.1`).** `initial_split()` and `vfold_cv()` have a `pool`
argument whose default is 0.1. **Any class with less than 10% of the data is not used as its own
stratum.** Those rows are set to NA in `make_strata()` and then randomly assigned to one of the larger
strata. Here Bug (8.6%), Fire (6.5%), Grass (8.8%) and Psychic (7.1%) are all under 10%. So rsample
really stratifies on only 3 strata: Normal, Water and Other. This explains why Psychic is 8.1% of the
training set but only 5.0% of the test set, and why Fire ranges from 2 to 12 per assessment fold:

```
assessment-set class counts per fold (default pool = 0.1):
  fold Bug Fire Grass Normal Psychic Water Other
  1      9    2    10     12      11    19    49
  2     11    4    11     15       9    16    46
  3     11    8    10     11       7    14    51
  4      5   12     7     14       7    14    53
  5     11    8     8     13      11    17    43
```

With `pool = 0` (my check in `pool_check.R`; rsample warns that this "may be statistically risky"), all 7
classes are stratified and every fold gets 7–8 Fire, 9–10 Bug, and so on. `pool = 0.05` would do the
same here, because the smallest class (Fire) is 6.5% of the data. This key keeps the course
default (`pool = 0.1`), as the assignment's code would. The point for the exam: **`strata =` with
classes under 10% gives only partial stratification.**

---

## Exercise 4 [HW5 Q4]

**Question.** "Create a correlation matrix of the training set, using the `corrplot` package. *Note: You
can choose how to handle the categorical variables for this plot; justify your decision(s).* What
relationships, if any, do you notice?"

**Answer (choices).**
* **Kept:** the six battle stats (`hp`, `attack`, `defense`, `sp_atk`, `sp_def`, `speed`) and `total`.
* **`legendary` kept as a 0/1 number.** A correlation with a binary variable is a valid
  (point-biserial) correlation, and it is interpretable: a positive r means legendaries have higher
  values.
* **`generation` kept as the number 1–6.** It is ordered in time, so r measures a trend across
  generations. (In the model it is dummy-coded instead.)
* **Dropped:** `type_1` and `type_2` (unordered nominal variables with 7 or 18 levels; a correlation
  coefficient has no meaning for them, and `type_2` is often missing), `name` (an identifier), and
  `number` (the Pokédex ID, an arbitrary index).

**Answer (relationships).**
* **All six stats are positively correlated with `total` (r = 0.58–0.74).** This is by construction:
  `total` is their sum. For that reason `total` is not used as a predictor, because it would be
  perfectly collinear with the six stats.
* **Every pair of battle stats has r ≥ 0.** The strongest pairs are **`sp_atk`–`sp_def` (0.53)**,
  **`defense`–`sp_def` (0.49)**, **`attack`–`defense` (0.48)** and **`sp_atk`–`speed` (0.46)**. In short,
  stronger Pokémon tend to be stronger across the board (they evolved or are legendary).
* **`defense`–`speed` ≈ 0.03** (essentially uncorrelated: bulky, defensive Pokémon are not fast), and
  `hp`–`speed` is only 0.16.
* **`legendary` is moderately correlated with `total` (0.49) and `sp_atk` (0.42)**: legendaries have
  higher stats, especially special attack.
* **`generation` is uncorrelated with everything (|r| ≤ 0.09)**: stats did not inflate in later
  generations.
* There are no strong negative correlations.

**Code.**

```r
cor_data <- pokemon_train %>%
  transmute(total, hp, attack, defense, sp_atk, sp_def, speed,
            generation = as.numeric(as.character(generation)),
            legendary  = as.numeric(legendary == "TRUE"))
cor_mat <- cor(cor_data)
corrplot(cor_mat, method = "color", type = "lower", addCoef.col = "black", diag = FALSE)
```

**Output.**

```
           total   hp attack defense sp_atk sp_def speed generation legendary
total       1.00 0.62   0.73    0.62   0.73   0.74  0.58       0.06      0.49
hp          0.62 1.00   0.40    0.26   0.34   0.41  0.16       0.04      0.29
attack      0.73 0.40   1.00    0.48   0.36   0.30  0.35       0.04      0.33
defense     0.62 0.26   0.48    1.00   0.23   0.49  0.03       0.09      0.27
sp_atk      0.73 0.34   0.36    0.23   1.00   0.53  0.46       0.03      0.42
sp_def      0.74 0.41   0.30    0.49   0.53   1.00  0.31       0.06      0.36
speed       0.58 0.16   0.35    0.03   0.46   0.31  1.00      -0.03      0.31
generation  0.06 0.04   0.04    0.09   0.03   0.06 -0.03       1.00      0.07
legendary   0.49 0.29   0.33    0.27   0.42   0.36  0.31       0.07      1.00
```

**Interpretation.** The predictors are moderately correlated with one another (about 0.3–0.5), but no
pair is close to ±1. So there is some multicollinearity. That is one reason a penalized model (the
elastic net in Exercise 6) is reasonable here: ridge especially handles correlated predictors well.

---

## Exercise 5 [HW5 Q5]

**Question.** "Set up a recipe to predict `type_1` with `legendary`, `generation`, `sp_atk`, `attack`,
`speed`, `defense`, `hp`, and `sp_def`. Dummy-code `legendary` and `generation`; Center and scale all
predictors."

**Answer.**

```r
pokemon_recipe <- recipe(type_1 ~ legendary + generation + sp_atk + attack + speed +
                           defense + hp + sp_def, data = pokemon_train) %>%
  step_dummy(legendary, generation) %>%        # or step_dummy(all_nominal_predictors())
  step_normalize(all_predictors())             # = step_center() + step_scale()
```

**Output (prep + bake check).**

```
Number of variables by role:  outcome 1, predictor 8
• Dummy variables from: legendary generation
• Centering and scaling for: all_predictors()
baked columns: sp_atk attack speed defense hp sp_def type_1 legendary_TRUE. generation_X2 ... generation_X6
number of predictor columns after dummies: 12      (every column: mean 0, sd 1)
```

**Interpretation.**
* 8 predictors become **12 model columns**. `legendary` (2 levels) gives 1 dummy. `generation`
  (6 levels) gives 5 dummies, with generation 1 as the baseline. The 6 stats stay as they are.
  (`legendary_TRUE.` has a trailing dot because `make.names("TRUE")` adds one: `TRUE` is a reserved
  word.)
* **Order matters**: `step_dummy()` comes before `step_normalize(all_predictors())` so that the dummies
  are scaled too. A penalty is "fair" only if every coefficient is on the same scale. If you normalize
  first, `all_predictors()` would hit factor columns and fail.
* Normalizing is **needed for the elastic net** (the penalty depends on scale). It is **harmless but
  unnecessary for the random forest**, because tree splits do not change under monotone rescaling. The
  same recipe is reused for both models.

---

## Exercise 6 [HW5 Q6]

**Question.** "We'll be fitting and tuning an elastic net, tuning `penalty` and `mixture` (use
`multinom_reg()` with the `glmnet` engine). Set up this model and workflow. Create a regular grid for
`penalty` and `mixture` with 10 levels each; `mixture` should range from 0 to 1. For this assignment, let
`penalty` range from 0.01 to 3 (this is on the `identity_trans()` scale; note that you'll need to specify
these values in base 10 otherwise)."

**Answer.**

```r
en_spec <- multinom_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet") %>%
  set_mode("classification")
en_wf <- workflow() %>% add_recipe(pokemon_recipe) %>% add_model(en_spec)

en_grid <- grid_regular(penalty(range = c(0.01, 3), trans = identity_trans()),
                        mixture(range = c(0, 1)),
                        levels = 10)
```

**Output.**

```
grid rows: 100
penalty values: 0.01 0.3422 0.6744 1.0067 1.3389 1.6711 2.0033 2.3356 2.6678 3
mixture values: 0 0.1111 0.2222 0.3333 0.4444 0.5556 0.6667 0.7778 0.8889 1
```

**Interpretation.**
* `multinom_reg()` is the multiclass version of `logistic_reg()`. glmnet fits a softmax model with one
  coefficient vector per class (7 here), and the penalty is
  λ[(1−α)/2·‖β‖²₂ + α‖β‖₁], where **`penalty` = λ** (how much to shrink) and **`mixture` = α** (α = 0 is
  ridge, α = 1 is lasso, in between is elastic net).
* **Why `identity_trans()`?** `penalty()` in dials is on the **log10 scale by default**: its range is
  given in log10 units, and the default `c(-10, 0)` means 10⁻¹⁰ to 1. Writing `penalty(range = c(0.01, 3))`
  without the transform would mean 10^0.01 to 10^3 = 1.02 to 1000. With `trans = identity_trans()`, the
  range is in the original units and the 10 values are **equally spaced on the raw scale**. The
  equivalent log-scale call would be `penalty(range = c(log10(0.01), log10(3)))`, which spaces values
  evenly on the log scale instead.
* Grid size = 10 × 10 = **100 candidate models**, each fit on 5 folds = 500 fits. This is fast: about
  7 seconds, because glmnet fits the whole λ path at once for each mixture value.

---

## Exercise 7 [HW5 Q7]

**Question.** "Now set up a random forest model and workflow. Use the `ranger` engine and set
`importance = "impurity"`; we'll be tuning `mtry`, `trees`, and `min_n`. Using the documentation for
`rand_forest()`, explain in your own words what each of these hyperparameters represent. Create a regular
grid with 8 levels each. You can choose plausible ranges for each hyperparameter. Note that `mtry` should
not be smaller than 1 or larger than 8. **Explain why neither of those values would make sense.** What
type of model does `mtry = 8` represent?"

**Answer (setup).**

```r
rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")
rf_wf <- workflow() %>% add_recipe(pokemon_recipe) %>% add_model(rf_spec)

rf_grid <- grid_regular(mtry(range = c(1, 8)),
                        trees(range = c(100, 800)),
                        min_n(range = c(2, 37)),
                        levels = 8)          # 8^3 = 512 combinations
```

```
grid rows: 512
mtry: 1 2 3 4 5 6 7 8      trees: 100 200 ... 800      min_n: 2 7 12 17 22 27 32 37
```

The default range of `mtry()` is `c(1, unknown())`: the upper bound depends on the number of predictors,
so you must supply it. That is why `range = c(1, 8)` is required.

**What the hyperparameters mean.**
* **`mtry`**: the number of predictors **randomly sampled as split candidates at each split** of each
  tree. Small `mtry` makes the trees more different from each other (decorrelated), so averaging them
  reduces variance more, but each tree is weaker. Large `mtry` gives stronger but more similar trees.
* **`trees`**: the **number of trees in the ensemble** (bootstrap samples) whose votes or probabilities
  are averaged. More trees never cause overfitting. The error levels off once there are "enough" trees;
  more trees just cost more computation.
* **`min_n`**: the **minimum number of observations a node must have to be split further** (ranger's
  `min.node.size`). Small `min_n` grows deep, complex trees (low bias, high variance). Large `min_n`
  gives shallower, smoother trees (more bias, less variance).

**Why `mtry` must be between 1 and 8.**
* **`mtry < 1` (i.e. 0)**: the tree would have **no predictor to split on**, so no tree can be grown.
* **`mtry > 8`**: there are only **8 predictors** in the model formula, and you cannot sample more
  predictors than exist. (ranger refuses, and parsnip would cap the value with a warning.)

**What `mtry = 8` represents.** When `mtry` equals the number of predictors, every split considers all
predictors, so there is no random feature subsetting. Only the bootstrap resampling remains. That is
**bagging (bootstrap aggregation of decision trees)**: a random forest with `mtry = p` *is* a bagged tree
model.

**Fine print (good to understand).** The recipe dummy-codes before ranger sees the data, so the forest
actually gets **12 columns**: 6 stats + 1 legendary dummy + 5 generation dummies. Strictly speaking, then,
`mtry = 8` here means 8 of 12 columns, and true bagging on this design matrix would be `mtry = 12`. The
assignment's "1 to 8" counts the 8 original predictors. If the factors were passed to ranger without
dummies (trees can split factors directly), there would be exactly 8 columns and `mtry = 8` would be
exactly bagging.

---

## Exercise 8 [HW5 Q8]

**Question.** "Fit all models to your folded data using `tune_grid()`. [...] Use `autoplot()` on the
results. What do you notice? Do larger or smaller values of `penalty` and `mixture` produce better ROC
AUC? What about values of `min_n`, `trees`, and `mtry`? What elastic net model and what random forest
model perform the best on your folded data? (What specific values of the hyperparameters resulted in the
optimal ROC AUC?)"

**Answer (short).**
* **Elastic net: smaller `penalty` is clearly better, and at a given penalty smaller `mixture` (closer to
  ridge) is better.** Best: **`penalty = 0.01`, `mixture = 0.111`**, mean CV ROC AUC **0.690**
  (SE 0.012), CV accuracy 0.415.
* **Random forest: `mtry = 1` is clearly worst; `mtry` 2–8 are about the same (peak at 3–4). More trees
  helps up to about 300, then it is flat. Larger `min_n` (shallower trees) is slightly better.** Best:
  **`mtry = 8`, `trees = 100`, `min_n = 27`**, mean CV ROC AUC **0.719** (SE 0.011), CV accuracy 0.445.
* **The random forest beats the elastic net by about 0.03 AUC.** Both were tuned on the *same* 5 folds,
  so the right check is a **paired** one, fold by fold. The forest wins in **all 5 folds**: the mean
  difference is 0.030, the SE of the paired difference is 0.0065, and t = 4.5 (`paired_check.R`). 492 of
  the 512 forests beat the best elastic net. So the random forest goes forward to Exercise 9.

**Code.**

```r
library(future); plan(multisession, workers = 6)          # optional: parallel tuning
en_tune <- tune_grid(en_wf, resamples = pokemon_folds, grid = en_grid,
                     metrics = metric_set(roc_auc, accuracy))          # about 7 s
rf_tune <- tune_grid(rf_wf, resamples = pokemon_folds, grid = rf_grid,
                     metrics = metric_set(roc_auc, accuracy))          # about 2 min on 6 cores
saveRDS(en_tune, "en_tune.rds"); saveRDS(rf_tune, "rf_tune.rds")      # load these in the .Rmd
autoplot(en_tune); autoplot(rf_tune)
show_best(en_tune, metric = "roc_auc"); select_best(en_tune, metric = "roc_auc")
show_best(rf_tune, metric = "roc_auc"); select_best(rf_tune, metric = "roc_auc")
```

(The assignment suggests running the tuning once, saving it with `saveRDS()` or `save()`, and in the
.Rmd only calling `readRDS()`/`load()`, so knitting does not re-tune.)

**Output: elastic net, mean CV ROC AUC (rows = penalty, columns = mixture).**

```
 penalty     0 0.111 0.222 0.333 0.444 0.556 0.667 0.778 0.889     1
   0.010 0.688 0.690 0.689 0.689 0.688 0.688 0.687 0.684 0.684 0.681
   0.342 0.657 0.593 0.525 0.500 0.500 0.500 0.500 0.500 0.500 0.500
   0.674 0.648 0.526 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500
   1.007 0.645 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500
   ...     (same pattern; ridge column falls slowly)
   3.000 0.636 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500 0.500
CV accuracy: 0.415-0.429 at penalty 0.01; exactly 0.433 almost everywhere else (0.436 for ridge at 0.342)

Best elastic net:  penalty 0.01, mixture 0.111  roc_auc 0.690 (std_err 0.0124), accuracy 0.415
```

**What the elastic-net autoplot shows.** The x-axis is "Amount of Regularization", drawn on a log10 axis
(0.01, 0.1, 1). There is one coloured line per mixture ("Proportion of Lasso Penalty"), with panels for
accuracy and roc_auc. All lines start at about 0.68–0.69 at penalty 0.01. Every line with mixture ≥ 0.333
**falls to exactly 0.500 by penalty 0.34**. The mixture 0.111 and 0.222 lines get there by penalty 1.0
or 0.67. Only the **ridge line (mixture 0)** stays up, sliding slowly from 0.657 to 0.636.

**Why exactly 0.5?** With an L1 part (mixture > 0) and a large enough λ, glmnet sets **all slope
coefficients to 0**. The model is then intercept-only: every Pokémon gets the same predicted
probabilities (the training class proportions). It cannot rank one Pokémon above another, so AUC = 0.5
(a coin flip), and it always predicts the majority class, so accuracy = 0.433 = the share of `Other` in
the analysis sets. Ridge (mixture = 0) shrinks coefficients but **never sets them exactly to 0**, so
the predictions still vary and the AUC stays above 0.5. In short, the assignment's penalty range 0.01–3 is
**far too large** for this problem: 90 of the 100 grid points are over-penalized. The best value sits on
the **edge** of the grid (0.01), which is a sign that the grid should go lower. My check
(`extra_checks.R`, log grid 10⁻⁵ to 1, same folds) finds the optimum near **penalty ≈ 0.003** (any
mixture) with AUC **0.692**, only +0.002. So the conclusion "the elastic net tops out at about 0.69"
holds.

**Output: random forest.**

```
Top 5 by mean CV roc_auc (of 512):
 mtry trees min_n   mean std_err
    8   100    27  0.7191  0.0114     <- select_best()
    3   700    32  0.7187  0.0154
    4   500    22  0.7183  0.0152
    8   300    27  0.717   0.0144
    3   700    27  0.717   0.0138
Worst: mtry 1, trees 100, min_n 37: 0.673.     Range over the grid: 0.673 - 0.719

Mean CV roc_auc averaged over the other two hyperparameters:
 mtry : 1 0.692 | 2 0.709 | 3 0.711 | 4 0.711 | 5 0.710 | 6 0.709 | 7 0.709 | 8 0.709
 trees: 100 0.702 | 200 0.707 | 300 0.708 | 400 0.708 | 500 0.708 | 600 0.709 | 700 0.709 | 800 0.709
 min_n: 2 0.704 | 7 0.706 | 12 0.707 | 17 0.708 | 22 0.708 | 27 0.709 | 32 0.709 | 37 0.709

Best random forest: mtry 8, trees 100, min_n 27   roc_auc 0.719 (std_err 0.0114), accuracy 0.445
```

**What the random-forest autoplot shows.** There is one panel per `min_n` ("Minimal Node Size", 2 … 37),
with `mtry` ("# Randomly Selected Predictors") on the x-axis, one coloured line per `trees`, and rows for
accuracy and roc_auc.
* **`mtry`**: in every panel the ROC AUC line **jumps up from `mtry = 1` to `mtry = 2`** and then is
  roughly flat, with a mild peak around 3–4. With only one random candidate per split, each split is
  often on a useless variable (for example a generation dummy), so the trees are too weak.
* **`trees`**: the **100-tree line (red) is visibly lower and more jagged** than the others. From about
  300 trees on, the lines lie on top of each other. More trees reduce Monte-Carlo noise and never
  overfit, but after a few hundred trees nothing more is gained.
* **`min_n`**: the AUC level **rises slightly from `min_n = 2` to about 27–37**. Bigger terminal nodes
  give smoother, better-calibrated class probabilities on this small, noisy data set (559 rows), and
  ROC AUC rewards that.
* **Accuracy** jumps around between 0.41 and 0.45 with no clear pattern. That is barely above the 0.433
  you get by always predicting `Other`. Accuracy of the most-probable-class prediction is a poor tuning metric
  here; ROC AUC is much more informative.

**Caveat on "the best".** The top configurations differ by less than 0.001 AUC while the SEs are about
0.011–0.015. **321 of the 512 configurations are within one SE of the best**, so the "winner"
(mtry 8, 100 trees) is partly luck. 100 trees is actually the *worst* `trees` value on average. The
one-standard-error rule (`select_by_one_std_err(rf_tune, mtry, desc(min_n), metric = "roc_auc")`) would
pick a simpler forest: **mtry 2, trees 300, min_n 37**. As the assignment asks, the key uses
`select_best()`.

**Interpretation.** The random forest (about 0.72) beats the best elastic net (about 0.69). The elastic
net is a multinomial *linear* model on the log-odds scale. The forest can use non-linear thresholds and
interactions between stats (e.g. "high sp_atk AND high sp_def → Psychic"), which suits a type-from-stats
problem. Still, both AUCs are only moderate. Battle stats alone do not determine type very well.

---

## Exercise 9 [HW5 Q9]

**Question.** "Select your optimal random forest model in terms of `roc_auc`. Then fit that model to
your training set and evaluate its performance on the testing set. Using the **training** set: Create a
variable importance plot, using `vip()`. [...] What variables were most useful? Which were least
useful? Are these results what you expected, or not? Using the testing set: Create plots of the
different ROC curves, one per level of the outcome variable; Make a heat map of the confusion matrix."

**Code.**

```r
best_rf     <- select_best(rf_tune, metric = "roc_auc")      # mtry 8, trees 100, min_n 27
rf_final_wf <- finalize_workflow(rf_wf, best_rf)
set.seed(3435)
rf_final_fit <- fit(rf_final_wf, data = pokemon_train)     # importance = "impurity" still set in rf_spec

rf_final_fit %>% extract_fit_parsnip() %>% vip()           # VIP (training-set fit)
rf_final_fit %>% extract_fit_parsnip() %>% vip::vi()       # the numbers behind it
# vip::vi(): with tidymodels_prefer()/conflicted loaded, plain vi() clashes with utils::vi (an editor)

rf_test_pred <- augment(rf_final_fit, new_data = pokemon_test)   # .pred_class + 7 .pred_<type> columns
roc_auc(rf_test_pred, truth = type_1, .pred_Bug:.pred_Other)     # multiclass AUC (Hand-Till)
roc_curve(rf_test_pred, truth = type_1, .pred_Bug:.pred_Other) %>% autoplot()   # one ROC curve per class
conf_mat(rf_test_pred, truth = type_1, estimate = .pred_class) %>% autoplot(type = "heatmap")
```

**Output: variable importance (impurity, training fit).**

```
 attack 31.2 | speed 29.2 | sp_atk 27.8 | sp_def 22.2 | hp 21.1 | defense 19.8
 generation_X6 3.92 | generation_X2 2.95 | generation_X5 2.31 | generation_X3 1.59 | legendary_TRUE. 1.09 | generation_X4 1.07
```

**Answer (VIP).**
* **Most useful: `attack`, `speed` and `sp_atk`**, then `sp_def`, `hp` and `defense`. All six battle
  stats are far ahead.
* **Least useful: the generation dummies and `legendary_TRUE.`** (about 1–4, versus 20–31 for the stats).
* **Expected? Mostly yes.**
  * Type is about *how* a Pokémon fights, so the battle stats should carry the signal. Psychic and Fire
    are special attackers (high `sp_atk`), Normal is high `hp` and low `sp_atk`, Bug is low on
    most stats.
  * Every generation introduced Pokémon of every type, so generation should say little about type.
  * Legendary status is rare (65 of 800) and spread over many types.
  * The one mild surprise is that physical `attack` and `speed` edge out `sp_atk`. The top three are
    close, though.
* **Trap:** impurity importance is **biased toward continuous predictors**, because a variable with many
  distinct values offers many more possible split points than a 0/1 dummy. Part of the gap between the
  stats and the dummies is this bias, not only real signal. Permutation importance
  (`importance = "permutation"`) is less biased.

**Output: test set.**

```
roc_auc (hand_till) 0.696      [macro 0.703, macro_weighted 0.691]
accuracy            0.427      no-information rate (always "Other") = 100/241 = 0.415

One-vs-rest test ROC AUC by class:
 Normal 0.811 (n=33) | Psychic 0.783 (12) | Bug 0.678 (22) | Fire 0.673 (18) | Other 0.666 (100) | Water 0.659 (32) | Grass 0.648 (24)

Confusion matrix (rows = Prediction, columns = Truth):
          Bug Fire Grass Normal Psychic Water Other
 Bug        3    0     1      4       0     1     0
 Fire       0    1     0      0       0     0     0
 Grass      0    0     1      0       1     0     1
 Normal     1    0     0      2       1     0     4
 Psychic    0    1     0      0       1     0     0
 Water      0    1     4      3       1     5     5
 Other     18   15    18     24       8    26    90

sensitivity: Bug 0.136 | Fire 0.056 | Grass 0.042 | Normal 0.061 | Psychic 0.083 | Water 0.156 | Other 0.900
"Other" predicted for 199 of 241 test Pokemon.
```

**What the plots show.**
* **ROC curves** (7 panels, one-vs-rest): **Normal** and **Psychic** bow most clearly toward the top-left.
  Normal's curve reaches about 75% sensitivity at only about 25% false-positive rate. **Grass**,
  **Water** and **Other** stay closest to the diagonal. Bug and Fire are in between: good at the very
  start of the curve, then they flatten.
* **Confusion-matrix heat map**: one dark cell at (Prediction = Other, Truth = Other) = 90, and a dark
  **bottom row**. Most Pokémon of *every* true type are predicted as "Other" (18 of 22 Bug, 15 of 18
  Fire, 18 of 24 Grass, 24 of 33 Normal, 26 of 32 Water). The diagonal is light everywhere except for
  Other.

---

## Exercise 10 [HW5 Q10]

**Question.** "How did your best random forest model do on the testing set? Which Pokemon types is the
model best at predicting, and which is it worst at? (Do you have any ideas why this might be?)"

**Answer.**
* **Overall: modestly.** Test ROC AUC = **0.696** (Hand–Till multiclass). This is close to its CV
  estimate of 0.719, so there is no sign of overfitting: the CV estimate was honest. It is clearly better
  than random ranking (0.5), and better than the tuned elastic net on the same test set (AUC 0.667).
  **Accuracy is only 0.427, barely above the 0.415 you would get by always guessing "Other".** The
  model's class probabilities rank Pokémon better than chance, but its hard predictions are dominated
  by the majority class.
* **Best: Normal (one-vs-rest AUC 0.811) and Psychic (0.783).**
* **Worst: Grass (0.648), Water (0.659) and the lumped Other (0.666).**
* If you judge by sensitivity in the confusion matrix instead, "Other" looks best (90% recall). But that
  is only because the model predicts Other for 83% of the test set. Each named type has a recall of only
  4–16% (Grass 1 of 24, Fire 1 of 18, Normal 2 of 33).

**Why.** The mean training-set stats by type explain it:

```
 type_1    n   hp attack defense sp_atk sp_def speed
 Other   242   68     85      80     73     73    68
 Water    80   72     74      74     75     70    64
 Normal   65   81     76      62     58     67    73
 Bug      47   58     74      69     53     64    65
 Grass    46   64     71      68     75     69    60
 Psychic  45   73     72      69     98     89    82
 Fire     34   67     83      68     90     73    74
```

* **Psychic has a distinctive profile**: the highest `sp_atk` (98), `sp_def` (89) and `speed` (82).
  **Normal** also stands out, with the highest `hp` (81) and low `sp_atk` (58) and `defense` (62).
  Distinctive stat profiles are easy to rank, so these two get the highest AUCs.
* **Water and Grass have "average" stat profiles** close to the overall mean. Water is also the most
  varied type in the game (Pokémon of every shape and role are Water), so stats cannot separate it.
* **"Other" is a mixture of 12 different types** (Dragon, Rock, Steel, Ghost, Electric, …). Their
  profiles average out to "middle of everything", so Other is hard to separate one-vs-rest.
* Because Other is **43% of the training data**, an uncertain forest gives it the largest probability
  for most Pokémon. That produces the dark bottom row in the heat map and the low recall for the
  six named types.
* **Ways to improve:** upsample or downsample (`themis::step_upsample()`), use class weights, or move the
  decision thresholds. The underlying limit remains: base stats only weakly determine type (and
  `type_2`, abilities and moves are not used).

---

## For 231 Students

## Exercise 11 [HW5 Q11 (231)]

**Question.** "In the 2020-2021 season, Stephen Curry, an NBA basketball player, made 337 out of 801
three point shot attempts (42.1%). Use bootstrap resampling on a sequence of 337 1's (makes) and 464 0's
(misses). For each bootstrap sample, compute and save the sample mean (e.g. bootstrap FG% for the
player). Use 1000 bootstrap samples to plot a histogram of those values. Compute the 99% bootstrap
confidence interval for Stephen Curry's 'true' end-of-season FG% using the quantile function in R. Print
the endpoints of this interval."

**Answer.** The **99% bootstrap percentile CI is (0.3708, 0.4669)**, i.e. about **37.1% to 46.7%**
(with `set.seed(3435)`; another seed moves the endpoints by a few thousandths).

**Code.**

```r
curry <- c(rep(1, 337), rep(0, 464))                 # 801 shots, mean 0.4207
set.seed(3435)
boot_means <- replicate(1000, mean(sample(curry, size = length(curry), replace = TRUE)))
ggplot(tibble(fg = boot_means), aes(fg)) + geom_histogram(bins = 30) +
  geom_vline(xintercept = quantile(boot_means, c(0.005, 0.995)), linetype = "dashed")
quantile(boot_means, probs = c(0.005, 0.995))       # 99% CI: cut 0.5% from each tail
```

**Output.**

```
n = 801  observed FG% = 0.4207
bootstrap means: mean 0.4205  sd (bootstrap SE) 0.018  min 0.3521  max 0.4732
99% bootstrap percentile CI:
  0.5%  99.5%
0.3708 0.4669
for comparison, normal-approx 99% CI: 0.3758 0.4657  (theoretical SE 0.0174)
histogram counts: ... (0.40,0.41] 131  (0.41,0.42] 214  (0.42,0.43] 228  (0.43,0.44] 167 ...
```

**Interpretation.**
* The histogram is **bell-shaped and centred at the observed 0.421**. This is the CLT at work: a mean of
  801 Bernoulli draws is approximately normal. Its spread, the **bootstrap SE ≈ 0.018**, matches the
  theoretical SE √(p̂(1−p̂)/n) = √(0.421·0.579/801) = 0.0174.
* The **99%** interval uses the **0.005 and 0.995 quantiles** (α/2 = 0.005 in each tail), *not* 0.01 and
  0.99. The latter would be a 98% interval.
* Meaning: the bootstrap treats the observed 801 shots as a stand-in for the population. Resampling them
  *with replacement* (each resample has the same size n = 801) mimics the variation from drawing a new
  season. We are 99% confident that Curry's long-run 3-point percentage is between about 37% and 47%.
  The percentile CI agrees closely with the normal-approximation CI (0.376, 0.466), as expected for
  this large n.

---

## Exercise 12 [HW5 Q12 (231)]

**Question.** "Using the `abalone.txt` data from previous assignments, fit and tune a **random forest**
model to predict `age`. Use stratified cross-validation and select ranges for `mtry`, `min_n`, and
`trees`. Present your results. What was your final chosen model's **RMSE** on your testing set?"

**Answer.** The final model is a random forest with **`mtry = 5`, `trees = 300`, `min_n = 25`** (CV RMSE
2.105, SE 0.041; CV R² 0.559). Its **testing-set RMSE is 2.247 years** (R² 0.547, MAE 1.57).

**Setup.** The data are HW2's `abalone.csv` (`source/homework/homework-2/data/`; the question's
"abalone.txt"): 4177 rows. `age = rings + 1.5` (from the codebook), and `rings` is **dropped** because
it determines age exactly, so keeping it would leak the outcome. The predictors are `type` (M/F/I) and the
7 size/weight measurements.

**Code.**

```r
abalone <- read_csv("data/abalone.csv") %>%
  mutate(age = rings + 1.5, type = factor(type)) %>% select(-rings)
set.seed(3435)
ab_split <- initial_split(abalone, prop = 0.70, strata = age)    # 2922 train / 1255 test
ab_train <- training(ab_split); ab_test <- testing(ab_split)
ab_folds <- vfold_cv(ab_train, v = 5, strata = age)              # stratified CV (age binned into quartiles)

ab_recipe <- recipe(age ~ ., data = ab_train) %>%
  step_dummy(all_nominal_predictors()) %>%                       # 9 predictor columns
  step_normalize(all_predictors())
ab_rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>% set_mode("regression")
ab_rf_wf <- workflow() %>% add_recipe(ab_recipe) %>% add_model(ab_rf_spec)
ab_grid  <- grid_regular(mtry(range = c(1, 9)), trees(range = c(100, 500)),
                         min_n(range = c(5, 45)), levels = 5)    # 125 combinations
ab_tune  <- tune_grid(ab_rf_wf, resamples = ab_folds, grid = ab_grid,
                      metrics = metric_set(rmse, rsq))           # about 1.4 min on 6 cores
show_best(ab_tune, metric = "rmse")
ab_best      <- select_best(ab_tune, metric = "rmse")
ab_final_fit <- fit(finalize_workflow(ab_rf_wf, ab_best), data = ab_train)
augment(ab_final_fit, new_data = ab_test) %>% metric_set(rmse, rsq, mae)(truth = age, estimate = .pred)
```

Ranges: `mtry` 1–9 (9 = all predictor columns after dummies, which is bagging), `trees` 100–500, and
`min_n` 5–45 (ranger's regression default is 5). 5 levels each keeps it to 125 × 5 = 625 fits.

**Output.**

```
Top 5 by CV RMSE:
 mtry trees min_n  rmse std_err
    5   300    25  2.11  0.0413     <- best (2.1054)
    5   300    35  2.11  0.0423
    5   200    45  2.11  0.0436
    5   500    25  2.11  0.0406
    5   400    25  2.11  0.0426
CV RMSE range over the grid: 2.105 - 2.308

mean CV RMSE by mtry (averaged over trees, min_n):  1 2.29 | 3 2.12 | 5 2.11 | 7 2.12 | 9 2.13
mean CV RMSE by trees:  100 2.16 | 200-500 2.15
mtry x min_n:            5     15     25     35     45
              mtry 1  2.272  2.281  2.288  2.296  2.304
              mtry 3  2.124  2.116  2.113  2.120  2.125
              mtry 5  2.130  2.115  2.109  2.109  2.111
              mtry 7  2.138  2.123  2.117  2.113  2.110
              mtry 9  2.151  2.135  2.122  2.118  2.118

Final model on the TEST set:   rmse 2.24733   rsq 0.54716   mae 1.57315
Baseline linear regression (same split/recipe), test:  rmse 2.2655   rsq 0.5402
SD of test-set age: 3.34
Importance (impurity): shell_weight 9632 >> shucked_weight 3310 > whole_weight 2851 > height 2745 > viscera_weight 2059 > diameter > longest_shell > type_I > type_M
```

**Interpretation.**
* **`mtry = 1` is clearly worst** (CV RMSE about 2.29). From 3 to 9 it is flat, with the minimum at 5
  (of 9). Bagging (`mtry = 9`) is slightly worse, because the size and weight variables are highly
  correlated (r = 0.77–0.99), and decorrelating the trees helps.
* **`trees`** matters little once there are 200 or more. **`min_n`** in the range 25–45 is best for
  `mtry` ≥ 5: with noisy ages, bigger leaves average out the noise.
* **Test RMSE = 2.25 years**: a typical prediction misses the true age by about 2¼ years, against an
  age SD of 3.34, and R² ≈ 0.55. The test RMSE is a little higher than the CV RMSE (2.11). That is
  normal: we picked the best of 125 CV estimates (optimistic selection), and it is also split-to-split
  noise.
* The forest beats plain linear regression on the same split only slightly (2.247 vs 2.266). Age is hard
  to predict from shell size because older abalone stop growing. `shell_weight` is by far the most
  important predictor, as in the HW2 linear model.

---

## Key takeaways

**Concepts**
* **Elastic net = λ[(1−α)/2‖β‖² + α‖β‖₁]**. In tidymodels, `penalty` = λ and `mixture` = α (0 = ridge,
  1 = lasso). With any L1 part (α > 0), a big enough λ zeroes **every** slope. The model is then
  intercept-only, so **ROC AUC = 0.5 exactly** and accuracy = the majority-class share. Ridge never
  zeroes coefficients, so its AUC decays slowly instead.
* **If the best value is at the edge of the grid** (penalty 0.01 here), the grid should be extended in
  that direction.
* **Random forest hyperparameters:**
  * `mtry` = the number of predictors sampled at each split. Small `mtry` gives decorrelated trees.
    **`mtry = p` is bagging**. `mtry` must be in [1, p].
  * `trees` = the number of bootstrap trees. More trees **never overfit**; the error just levels off.
  * `min_n` = the minimum node size needed to split. Larger `min_n` gives shallower trees, with more
    bias and less variance.
* **`mtry = 1` is usually bad**: each split is forced onto one random, often useless, variable.
* After `step_dummy()`, the forest sees **dummy columns** (12 here, not 8). `mtry = 8` is then bagging
  only in terms of the original 8 predictors.
* **Stratified splitting/CV** keeps class proportions the same in every fold. This gives
  lower-variance, representative CV estimates, and every class appears in every fold. **Trap:
  rsample's `pool = 0.1`** means classes with less than 10% of the data are *not* stratified on their
  own (they are reassigned at random to bigger strata).
* **Lumping rare classes** with `forcats::fct_lump_n(x, n = 6, other_level = "Other")` can create a
  majority "Other" class. Compare accuracy with the **no-information rate**: here 0.427 vs 0.415.
* **Multiclass ROC AUC**: yardstick's default is **Hand–Till** (an average of pairwise class AUCs).
  `estimator = "macro"` averages the one-vs-rest AUCs. Per-class one-vs-rest curves come from
  `roc_curve(truth, .pred_A:.pred_Z)`.
* **Impurity importance** is fit on the training data and is **biased toward continuous,
  many-split-point variables** over dummies. Permutation importance is the less biased alternative.
* **Comparing two models tuned on the same folds**: use the **paired** fold-by-fold differences (mean,
  SE, how many folds each model wins). Do not just eyeball the two marginal SEs.
* **Many configurations within one SE** means the "best" is mostly noise. `select_by_one_std_err()`
  picks the simplest model that is statistically as good.
* **Bootstrap percentile CI**: resample n with replacement B times and take the
  `quantile(stat, c(α/2, 1−α/2))`. For 99% that is **0.005 / 0.995**. The bootstrap SE ≈
  √(p̂(1−p̂)/n) for a proportion.
* **CV estimate vs test estimate**: the test RMSE/AUC is usually a bit worse than the best CV value,
  because choosing the best of many CV values is optimistic.

**R functions**
* `janitor::clean_names()`, `forcats::fct_lump_n()` and `fct_infreq()`
* `initial_split(prop, strata)`, `vfold_cv(v, strata)`
* `corrplot(cor(...))`
* `recipe() %>% step_dummy() %>% step_normalize()` (dummy first, then normalize)
* `multinom_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet")`
* `rand_forest(mtry, trees, min_n) %>% set_engine("ranger", importance = "impurity") %>% set_mode()`
* `grid_regular(penalty(range, trans = identity_trans()), mixture(), levels = 10)` and
  `mtry(range = c(1, 8))`. The upper bound of `mtry()` is `unknown()` by default.
* `tune_grid()`, `autoplot()`, `show_best()`, `select_best()`, `select_by_one_std_err()`
* `finalize_workflow()`, `fit()`, `augment()`
* `vip()` and `vip::vi()` (watch the `utils::vi` conflict)
* `roc_auc()`, `roc_curve() %>% autoplot()`, `conf_mat() %>% autoplot(type = "heatmap")`
* `saveRDS()`/`readRDS()` to cache slow tuning runs
* `future::plan(multisession)` to tune in parallel
* `replicate()` + `sample(replace = TRUE)` + `quantile()` for a bootstrap CI

**Traps**
* `penalty()` is on the **log10 scale by default**: `range = c(0.01, 3)` without `identity_trans()` means
  10^0.01 to 10^3.
* `generation` must be made a **factor** before `step_dummy()` can dummy-code it.
* For abalone, **drop `rings`** when predicting `age = rings + 1.5`, or the outcome leaks into the
  predictors.
* Don't judge the Pokémon model by per-class sensitivity alone. "Other" gets 90% recall only because it
  is predicted for 83% of the test set.

---

## Differences from the student's submission

I compared this key, after finishing it, with the submission in `~/Downloads/homework-5/`
(`homework-5.Rmd`/`.pdf`, `model_results/`). I only read those files. I checked the student's numbers
against their saved `en_tune.rds`/`rf_tune.rds`, and I re-fit their final forest on their split: test
ROC AUC 0.737, accuracy 0.436, "Other" predicted 234 of 243 times. **All of the student's quoted numbers
reproduce.** The submission answers Exercises 1–10. The 231-only Exercises 11–12 were not attempted, so
there is nothing to compare there.

**Real disagreements (the key is right):**

1. **Ex 7: why `mtry` cannot be larger than 8.** The student wrote that "over 8 the model would be
   overdetermined." **That is the wrong reason.** "Overdetermined" is a linear-algebra idea (more
   equations than unknowns) and has nothing to do with random forests. The correct reason: `mtry` is the
   number of predictors **sampled at each split**, and you cannot sample 9 distinct predictors when only
   8 exist. (ranger refuses; parsnip caps `mtry` at the number of columns with a warning.) The student's
   other two points (`mtry = 0` leaves nothing to split on; `mtry = 8` = bagging) are correct.
2. **Ex 8: "the gap is within 1 SE, so it's not really conclusive."** **The arithmetic is wrong.** With the
   student's own numbers, the gap is 0.691 − 0.659 = **0.032**. The SEs are 0.019 (elastic net) and 0.013
   (forest). The gap is **1.7× and 2.4×** those SEs, so it is not within 1 SE. The better comparison is a
   **paired** one, because both models used the same folds. On the student's folds, the forest wins 4 of 5,
   with mean difference 0.032, paired SE 0.018, t ≈ 1.7. That is *suggestive but not decisive* evidence.
   So "not fully conclusive" is a fair conclusion, but for a different reason than the one given. (On my
   split the forest wins 5 of 5 folds, t ≈ 4.5.)

**Minor disagreement in emphasis:**

3. **Ex 10: why the test AUC (0.737) beat the CV AUC (0.691).** The student says "This is because the final
   model trained on all 557 … instead of about 446," and adds that part is luck. **The main driver is
   sampling noise; the extra training data plays only a small part.** On the student's own folds, the best
   forest's AUC ranged from 0.645 to 0.725 across folds. A single 243-row test set landing 0.046 above the
   CV mean is well within that spread. Training on 25% more rows usually helps a little, but it rarely
   adds about 0.05 AUC. (In my run the test AUC came out *below* the CV AUC: 0.696 vs 0.719. Same
   lesson.)

**Differences that are not errors (they come from different, legitimate choices):**

4. **Split and folds: `pool = 0.05` (student) vs the default `pool = 0.1` (key).** The student's 557/243
   vs my 559/241, and all the downstream numbers (best EN 0.659 vs 0.690; best RF mtry 2 / 300 trees /
   min_n 35 at 0.691 vs mtry 8 / 100 / 27 at 0.719; test AUC 0.737 vs 0.696), differ mainly because of
   this. The student's choice is actually **better stratification**: every class is at least 6.5%, so
   `pool = 0.05` stratifies all 7 classes, while the default only stratifies Normal, Water and Other (see
   Ex 3). But the submission never says *why* `pool = 0.05` was used. It should, because rsample warns that
   this "may be statistically risky", and `warning = FALSE` hides the warning. Notice too that just
   changing the split moved the elastic net's CV AUC by about 0.03. **Split-to-split noise is as large as
   the EN-vs-RF gap**, which supports point 2.
5. **RF recipe without dummies (student) vs the shared recipe (key).** Both are fine. The student's version
   makes "`mtry` ≤ 8, `mtry = 8` = bagging" literally true (8 columns). The key's version gives 12 columns,
   and the key explains that nuance in Ex 7. One knock-on effect: in the student's VIP, `generation` is a
   single variable (7.8), while in mine it is split into 5 dummies.
6. **Ex 8: direction of the `min_n` effect.** The student found smaller `min_n` slightly better (0.683 at
   5–15 vs 0.676 at 40). I found larger slightly better (0.704 at 2 vs 0.709 at 27–37). **Both describe
   their own runs correctly** (I verified the student's from `rf_tune.rds`). Both effects are ≤ 0.007,
   below the SEs of about 0.01–0.015. The right exam takeaway is that `min_n` had **little effect** here,
   not a universal direction.

**Agreements worth noting:**
* Smallest penalty is best, and mixture barely matters at 0.01.
* AUC = 0.5 exactly once the lasso part zeroes every slope.
* Ridge decays slowly instead.
* The best penalty sits at the edge of the grid.
* `mtry = 1` is worst, and 100 trees is noisiest.
* The top forests are statistically tied.
* The forest beats the elastic net.
* The battle stats dominate the VIP, with legendary least useful.
* "Other" swamps the confusion matrix.
* Psychic and Normal are the best-predicted types, and Water and Other are among the worst.
