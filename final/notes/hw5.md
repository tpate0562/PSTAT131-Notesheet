# Homework 5 — Pokémon primary type: elastic net (multinomial) vs random forest

- **Source:** `source/homework/homework-5/homework-5.Rmd` and `source/homework/homework-5/homework-5.html` (the knitted
  HTML contains only the question text and the Vulpix image — no code or output). Data folder:
  `source/homework/homework-5/data/Pokemon.csv` and `data/pokemon_codebook.rtf`; image folder:
  `source/homework/homework-5/images/vulpix.png`.
- **What it is:** PSTAT 131/231 Homework 5 (Week 10). 10 exercises for everyone (Ex 1–10) plus 2 "For 231 Students"
  (Ex 11–12). Multiclass classification of a Pokémon's **primary type** (`type_1`) from generation, legendary status
  and six battle statistics, comparing a tuned **elastic net multinomial regression** with a tuned **random forest**.
- **Main topics:**
  - Data cleaning: `janitor::clean_names()`; lumping rare factor levels with `forcats` (keep top 6 types + "Other");
    converting to factors
  - Stratified initial split and stratified 5-fold CV; correlation matrix with `corrplot`
  - Recipe with dummy coding and centering/scaling; `multinom_reg(penalty, mixture)` with `glmnet`; `penalty` on the
    `identity_trans()` scale
  - `rand_forest(mtry, trees, min_n)` with `ranger`, `importance = "impurity"`; meaning of the hyperparameters; valid
    `mtry` range and what `mtry = 8` (all predictors) means
  - `tune_grid()`, `autoplot()`, selecting by `roc_auc`, final fit, `vip()`, per-class ROC curves, confusion-matrix
    heat map; (231) bootstrap percentile confidence interval; random forest regression for abalone age (RMSE)

**No solutions are written here** (other agents solve the homework); every exercise is transcribed in full, followed by
the concepts it tests. Tag convention: `[HW5 Exn]`.

---

## Preamble [HW5 intro]

> For this assignment, we will be working with the file `"pokemon.csv"`, found in `/data`. The file is from Kaggle:
> <https://www.kaggle.com/abcsds/pokemon>.
>
> The Pokémon franchise encompasses video games, TV shows, movies, books, and a card game. This data set was drawn
> from the video game series and contains statistics about 721 Pokémon, or "pocket monsters." In Pokémon games, the
> user plays as a trainer who collects, trades, and battles Pokémon to (a) collect all the Pokémon and (b) become the
> champion Pokémon trainer.
>
> Each Pokémon has a primary type (some even have secondary types). Based on their type, a Pokémon is strong against
> some types, and vulnerable to others. (Think rock, paper, scissors.) A Fire-type Pokémon, for example, is vulnerable
> to Water-type Pokémon, but strong against Grass-type.
>
> *Fig 1. Vulpix, a Fire-type fox Pokémon from Generation 1 (also my favorite Pokémon!)*
>
> The goal of this assignment is to build a statistical learning model that can predict the **primary type** of a
> Pokémon based on its generation, legendary status, and six battle statistics. *This is an example of a
> **classification problem**, but these models can also be used for **regression problems***.
>
> Read in the file and familiarize yourself with the variables using `pokemon_codebook.txt`.

- Figure 1 is just a picture of Vulpix (an orange-brown fox with curled tails); no data content.
- The codebook is shipped as `pokemon_codebook.rtf` (the prompt calls it `.txt`); the file is `Pokemon.csv` (capital P;
  the prompt says `"pokemon.csv"`).

### Data reference (from the CSV header and codebook)
- `Pokemon.csv`: **800 rows** × 13 columns. The prompt says 721 Pokémon; the extra rows are alternate forms (e.g. Mega
  evolutions such as "VenusaurMega Venusaur") that share the same `#` ID as the base Pokémon.
- Original column names (before `clean_names()`): `#`, `Name`, `Type 1`, `Type 2`, `Total`, `HP`, `Attack`, `Defense`,
  `Sp. Atk`, `Sp. Def`, `Speed`, `Generation`, `Legendary` (values `True`/`False`). Later exercises refer to the
  snake_case names `type_1`, `sp_atk`, `sp_def`, `hp`, `attack`, `defense`, `speed`, `generation`, `legendary`.
- Codebook definitions:
  - `#`: ID for each Pokémon. `Name`: name of each Pokémon.
  - `Type 1`: each Pokémon has a type; this determines weakness/resistance to attacks. **(Outcome.)**
  - `Type 2`: some Pokémon are dual type and have 2 (blank for single-type Pokémon).
  - `Total`: sum of all stats that come after this; a general guide to how strong a Pokémon is.
  - `HP`: hit points, or health; how much damage a Pokémon can withstand before fainting.
  - `Attack`: base modifier for normal attacks (e.g. Scratch, Punch). `Defense`: base damage resistance against normal
    attacks.
  - `SP Atk`: special attack, base modifier for special attacks (e.g. fire blast, bubble beam). `SP Def`: base damage
    resistance against special attacks.
  - `Speed`: determines which Pokémon attacks first each round.
  - (`Generation` and `Legendary` are in the CSV but not described in the codebook: generation number 1–6 and a
    True/False legendary flag.)
- Note: `Total` = HP + Attack + Defense + Sp. Atk + Sp. Def + Speed exactly, so it is a linear combination of the six
  battle stats (perfectly collinear with them); the recipe in Ex 5 does not use it.

---

### Exercise 1 [HW5 Ex1]
> Install and load the `janitor` package. Use its `clean_names()` function on the Pokémon data, and save the results to
> work with for the rest of the assignment. What happened to the data? Why do you think `clean_names()` is useful?

- Tests: `janitor::clean_names()` — converts column names to a consistent syntactic format (snake_case, lower case,
  special characters/spaces/periods replaced, e.g. names with spaces or symbols become valid R names). Usefulness: no
  backticks needed for names with spaces/punctuation, consistent naming for recipes/formulas. (Also used in Lab 7 on
  `Wage`.)

### Exercise 2 [HW5 Ex2]
> Using the entire data set, create a bar chart of the outcome variable, `type_1`.
>
> How many classes of the outcome are there? Are there any Pokémon types with very few Pokémon? If so, which ones?
>
> For this assignment, we'll handle the rarer classes by grouping them, or "lumping them," together into an 'other'
> category. Using the `forcats` package, determine how to do this, and **lump all the other levels together except for
> the top 6 most frequent** (which are Bug, Fire, Grass, Normal, Water, and Psychic).
>
> Convert `type_1` and `legendary` to factors.

- Tests: EDA of a categorical outcome (`ggplot() + geom_bar()`); recognizing **class imbalance** / rare classes in a
  multiclass outcome; `forcats` lumping functions (`fct_lump_n(x, n = 6)` keeps the n most frequent levels and lumps
  the rest into "Other"; related: `fct_lump()`, `fct_lump_prop()`, `fct_lump_min()`, `fct_other()`); `factor()` /
  `as.factor()` / `mutate()`. After lumping the outcome has 7 levels (6 named types + Other).

### Exercise 3 [HW5 Ex3]
> Perform an initial split of the data. Stratify by the outcome variable. You can choose a proportion to use. Verify
> that your training and test sets have the desired number of observations.
>
> Next, use *v*-fold cross-validation on the training set. Use 5 folds. Stratify the folds by `type_1` as well. *Hint:
> Look for a `strata` argument.*
>
> Why do you think doing stratified sampling for cross-validation is useful?

- Tests: `initial_split(data, prop = , strata = type_1)`, `training()`, `testing()`, `nrow()`/`dim()` to verify sizes;
  `vfold_cv(train, v = 5, strata = type_1)`. Why stratify: keeps the class proportions (including the rare/"Other"
  classes) roughly the same in every fold and in train vs test, so each assessment set contains every class and fold
  estimates are less variable [S4; L7].

### Exercise 4 [HW5 Ex4]
> Create a correlation matrix of the training set, using the `corrplot` package. *Note: You can choose how to handle the
> categorical variables for this plot; justify your decision(s).*
>
> What relationships, if any, do you notice?

- Tests: `cor()` on numeric columns (`select(where(is.numeric))`) and `corrplot()` (methods, e.g. `method = "number"`,
  `type = "lower"`); handling of categorical variables (drop them, or convert/dummy-code) and justifying it;
  interpreting positive/negative correlations among the battle stats (and noting `Total` is their sum, and `#` is an
  ID).

### Exercise 5 [HW5 Ex5]
> Set up a recipe to predict `type_1` with `legendary`, `generation`, `sp_atk`, `attack`, `speed`, `defense`, `hp`, and
> `sp_def`.
>
> - Dummy-code `legendary` and `generation`;
> - Center and scale all predictors.

- Tests: `recipe(type_1 ~ legendary + generation + sp_atk + attack + speed + defense + hp + sp_def, data = train)`;
  `step_dummy()` (requires factor/character columns — `generation` is stored as an integer, so it must be a factor for
  dummy coding); `step_center(all_predictors())` + `step_scale(all_predictors())` or `step_normalize()`. Scaling is
  needed for penalized regression (the penalty treats all coefficients on the same scale) [S5].
- 8 predictors total (this is why `mtry` ≤ 8 in Ex 7; counted before dummy coding).

### Exercise 6 [HW5 Ex6]
> We'll be fitting and tuning an elastic net, tuning `penalty` and `mixture` (use `multinom_reg()` with the `glmnet`
> engine).
>
> Set up this model and workflow. Create a regular grid for `penalty` and `mixture` with 10 levels each; `mixture`
> should range from 0 to 1. For this assignment, let `penalty` range from 0.01 to 3 (this is on the `identity_trans()`
> scale; note that you'll need to specify these values in base 10 otherwise).

- Tests: `multinom_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet") %>% set_mode("classification")`
  (multinomial logistic regression for a >2-class outcome); `workflow() %>% add_recipe() %>% add_model()`.
- Elastic net penalty [S5]: $\lambda\left[\alpha\sum_j|\beta_j| + \frac{1-\alpha}{2}\sum_j\beta_j^2\right]$ (glmnet
  form), `penalty` = $\lambda$ (overall amount of shrinkage), `mixture` = $\alpha$: 0 = ridge, 1 = lasso, in between =
  elastic net.
- `grid_regular(penalty(...), mixture(range = c(0, 1)), levels = 10)` → 10 × 10 = 100 candidate models. The dials
  `penalty()` parameter is on the **log10 scale by default** (default range `c(-10, 0)` means $10^{-10}$ to $10^0$);
  giving `trans = identity_trans()` lets the range be written in raw units (0.01 to 3); otherwise the endpoints must be
  given as base-10 exponents ($\log_{10}0.01=-2$, $\log_{10}3\approx0.477$). Note: a regular grid in raw units spaces
  the 10 penalties evenly between 0.01 and 3 (not log-evenly).

### Exercise 7 [HW5 Ex7]
> Now set up a random forest model and workflow. Use the `ranger` engine and set `importance = "impurity"`; we'll be
> tuning `mtry`, `trees`, and `min_n`. Using the documentation for `rand_forest()`, explain in your own words what each
> of these hyperparameters represent.
>
> Create a regular grid with 8 levels each. You can choose plausible ranges for each hyperparameter. Note that `mtry`
> should not be smaller than 1 or larger than 8. **Explain why neither of those values would make sense.**
>
> What type of model does `mtry = 8` represent?

- Tests: `rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>% set_engine("ranger", importance =
  "impurity") %>% set_mode("classification")` [L7]. Hyperparameter meanings (from `rand_forest()` docs): `mtry` =
  number of predictors randomly sampled as split candidates at each split; `trees` = number of trees in the ensemble;
  `min_n` = minimum number of data points in a node required for the node to be split further [S6; L7].
- `grid_regular(mtry(range = c(lo, hi)), trees(range = ), min_n(range = ), levels = 8)` → 8³ = 512 candidates. `mtry()`
  has an unknown upper bound by default, so its range must be supplied.
- Valid `mtry` range: must be at least 1 (a split needs at least one candidate variable) and at most the number of
  predictors, $p = 8$ (cannot sample more predictors than exist). `mtry` = $m$ in the random forest algorithm; the
  special case $m = p$ is the RF/bagging relationship [S6.27–S6.28].

### Exercise 8 [HW5 Ex8]
> Fit all models to your folded data using `tune_grid()`.
>
> **Note: Tuning your random forest model will take a few minutes to run, anywhere from 5 minutes to 15 minutes and up.
> Consider running your models outside of the .Rmd, storing the results, and loading them in your .Rmd to minimize time
> to knit. We'll go over how to do this in lecture.**
>
> Use `autoplot()` on the results. What do you notice? Do larger or smaller values of `penalty` and `mixture` produce
> better ROC AUC? What about values of `min_n`, `trees`, and `mtry`?
>
> What elastic net model and what random forest model perform the best on your folded data? (What specific values of
> the hyperparameters resulted in the optimal ROC AUC?)

- Tests: `tune_grid(wflow, resamples = folds, grid = grid)` (default metrics for classification include `roc_auc` and
  `accuracy`; can set `metrics = metric_set(roc_auc)`); saving/loading results (`save(res, file = "x.rda")` /
  `load("x.rda")`, or `write_rds()`/`read_rds()` — the approach Lab 7 used with `tune_reg.rda` etc.);
  `autoplot()` interpretation (x = penalty, color = mixture for the elastic net; facets by `trees`/`min_n`/`mtry`
  for the RF); `show_best(metric = "roc_auc")`, `select_best()`, `collect_metrics()`.
- Concept: larger `penalty` → more shrinkage (too much → all coefficients ≈ 0 → poor AUC, worse with larger
  `mixture`/lasso, which zeroes coefficients at smaller $\lambda$); more `trees` → performance stabilizes (no
  overfitting from more trees in RF); `min_n` controls tree depth; `mtry` trades off decorrelation vs strength
  [S5; S6].
- Multiclass ROC AUC = Hand–Till generalization (`hand_till` estimator) [L7].

### Exercise 9 [HW5 Ex9]
> Select your optimal **random forest model** in terms of `roc_auc`. Then fit that model to your training set and
> evaluate its performance on the testing set.
>
> Using the **training** set:
>
> - Create a variable importance plot, using `vip()`. *Note that you'll still need to have set `importance =
>   "impurity"` when fitting the model to your entire training set in order for this to work.*
>   - What variables were most useful? Which were least useful? Are these results what you expected, or not?
>
> Using the testing set:
>
> - Create plots of the different ROC curves, one per level of the outcome variable;
> - Make a heat map of the confusion matrix.

- Tests: `select_best(res, metric = "roc_auc")`, `finalize_workflow()`, `fit(train)`; `extract_fit_parsnip() %>%
  vip()` (impurity-based importance = total decrease in Gini index from splits on each variable, averaged over trees
  [S6.24]); `augment(fit, test)`; `roc_auc(truth, .pred_Bug:.pred_Other)` (multiclass, one probability column
  per class); `roc_curve(truth, .pred_...) %>% autoplot()` gives one one-vs-all ROC curve per class;
  `conf_mat(truth, .pred_class) %>% autoplot(type = "heatmap")` [L7].

### Exercise 10 [HW5 Ex10]
> How did your best random forest model do on the testing set?
>
> Which Pokemon types is the model best at predicting, and which is it worst at? (Do you have any ideas why this might
> be?)

- Tests: interpreting test ROC AUC vs CV ROC AUC; per-class ROC curves and the confusion matrix to see which classes
  are predicted well (high per-class AUC, large diagonal counts) or poorly; reasons such as class size/imbalance
  (the lumped "Other" class mixes many types; small classes have little data), overlapping stat profiles between types.

---

## For 231 Students

### Exercise 11 [HW5 Ex11]
> In the 2020-2021 season, Stephen Curry, an NBA basketball player, made 337 out of 801 three point shot attempts
> (42.1%). Use bootstrap resampling on a sequence of 337 1's (makes) and 464 0's (misses). For each bootstrap sample,
> compute and save the sample mean (e.g. bootstrap FG% for the player). Use 1000 bootstrap samples to plot a histogram
> of those values. Compute the 99% bootstrap confidence interval for Stephen Curry's "true" end-of-season FG% using the
> quantile function in R. Print the endpoints of this interval.

- Tests: the **bootstrap** (sample $n = 801$ values **with replacement** from the data, recompute the statistic,
  repeat $B = 1000$ times) [S4]; `rep(c(1, 0), c(337, 464))`, `sample(x, replace = TRUE)`, `replicate()`/loop or
  `rsample::bootstraps()`; histogram of bootstrap means; **percentile bootstrap CI**: the 0.5% and 99.5% quantiles of
  the bootstrap distribution, `quantile(boot_means, probs = c(0.005, 0.995))`. Sample proportion $\hat p = 337/801
  \approx 0.421$; bootstrap SE ≈ $\sqrt{\hat p(1-\hat p)/n}$.

### Exercise 12 [HW5 Ex12]
> Using the `abalone.txt` data from previous assignments, fit and tune a **random forest** model to predict `age`. Use
> stratified cross-validation and select ranges for `mtry`, `min_n`, and `trees`. Present your results. What was your
> final chosen model's **RMSE** on your testing set?

- Data: abalone (from HW2/HW4; shipped there as `abalone.csv`): `type` (M/F/I), `longest_shell`, `diameter`, `height`,
  `whole_weight`, `shucked_weight`, `viscera_weight`, `shell_weight`, `rings`; outcome `age = rings + 1.5`; `rings`
  must be excluded as a predictor (it determines age exactly). See `final/notes/hw4.md`.
- Tests: `rand_forest(...) %>% set_mode("regression") %>% set_engine("ranger")`; `vfold_cv(strata = age)` (stratifying
  a numeric outcome uses its quartile bins); `grid_regular()` with chosen ranges (`mtry` between 1 and the number of
  predictors); `tune_grid()`, `autoplot()`, `show_best(metric = "rmse")`, `finalize_workflow()`, `fit()`,
  `augment()` + `rmse()` on the test set; $\text{RMSE}=\sqrt{\frac1n\sum(y_i-\hat y_i)^2}$ [L7 regression example].

---

## Likely exam points

- **Multiclass outcome workflow:** lump rare classes (`forcats::fct_lump_n(n = 6)` style), stratify the split and the
  folds on the outcome, use multiclass ROC AUC (Hand–Till) and per-class one-vs-all ROC curves.
- **Elastic net for multiclass:** `multinom_reg(penalty, mixture)` + `glmnet`; `mixture` 0 = ridge, 1 = lasso;
  `penalty` = λ. Predictors must be centered and scaled; factors must be dummy-coded.
- **dials scales:** `penalty()` is log10-transformed by default (range in exponents); `trans = identity_trans()` lets
  you give raw values. `mixture()` is on [0, 1]. `mtry()` needs its upper bound set (`range = c(1, p)`).
- **Random forest hyperparameters:** `mtry` (predictors sampled at each split, between 1 and p), `trees` (number of
  trees), `min_n` (minimum node size to split). `mtry = p` → every split considers all predictors → bagging.
  `importance = "impurity"` must be set in `set_engine()` for `vip()` to work.
- **Counting fits:** grid size × folds — e.g. 10 × 10 = 100 elastic net candidates and 8³ = 512 RF candidates; with 5
  folds that is 500 and 2,560 model fits (plus one final fit each). This is why the RF tuning is slow and results are
  saved and loaded.
- **Why stratified CV:** keeps class proportions similar across folds/test set, especially important with rare
  classes.
- **Variable importance (impurity):** total decrease in node impurity (Gini for classification, RSS for regression) due
  to splits on a variable, averaged over all trees; computed on the training fit.
- **Collinearity trap:** `Total` is the exact sum of the six battle stats; `#` is an ID, not a predictor.
- **Bootstrap percentile CI:** sample with replacement n times, B = 1000 replicates, CI = (α/2, 1 − α/2) quantiles of the
  bootstrap statistics (99% → 0.005 and 0.995).
- **RF regression:** `set_mode("regression")`, evaluate with RMSE on the test set; exclude `rings` when predicting abalone
  `age`.

---

## Terms

- Pokémon data: `#`, `Name`, `type_1` (primary type, outcome), `type_2`, `total`, `hp`, `attack`, `defense`, `sp_atk`,
  `sp_def`, `speed`, `generation`, `legendary`; Mega evolution / alternate form rows
- Classification problem; multiclass classification; class imbalance; rare classes; lumping levels; "Other" category
- Stratified sampling; initial split; training set; testing set; *v*-fold cross-validation; folds
- Correlation matrix; collinearity
- Dummy coding; centering; scaling; standardization
- Elastic net; multinomial (logistic) regression; penalty (λ); mixture (α); ridge; lasso; shrinkage; regular grid;
  identity transformation vs log10 transformation
- Random forest; bagging; `mtry`; `trees`; `min_n`; impurity; Gini index; variable importance; VIP plot
- ROC curve (one per class, one-vs-all); ROC AUC; Hand–Till multiclass AUC; confusion matrix; heat map
- Bootstrap; resampling with replacement; bootstrap sample mean; bootstrap distribution; histogram; percentile bootstrap
  confidence interval; quantile; field-goal percentage
- RMSE; regression random forest; abalone `age = rings + 1.5`
- R packages: `janitor`, `forcats`, `corrplot`, `tidymodels`, `glmnet`, `ranger`, `vip`, `tidyverse`
- R functions/arguments: `read_csv()`/`read.csv()`, `clean_names()`, `ggplot()`, `geom_bar()`, `fct_lump_n()`,
  `fct_lump()`, `factor()`, `as.factor()`, `mutate()`, `initial_split(prop = , strata = )`, `training()`, `testing()`,
  `nrow()`, `vfold_cv(v = , strata = )`, `cor()`, `corrplot()`, `recipe()`, `step_dummy()`, `step_center()`,
  `step_scale()`, `step_normalize()`, `all_predictors()`, `multinom_reg(penalty = , mixture = )`,
  `set_engine("glmnet")`, `set_mode("classification")`, `workflow()`, `add_recipe()`, `add_model()`, `tune()`,
  `grid_regular(levels = )`, `penalty(range = , trans = )`, `identity_trans()`, `mixture(range = )`,
  `rand_forest(mtry = , trees = , min_n = )`, `set_engine("ranger", importance = "impurity")`, `mtry()`, `trees()`,
  `min_n()`, `tune_grid()`, `save()`/`load()`, `write_rds()`/`read_rds()`, `autoplot()`, `collect_metrics()`,
  `show_best()`, `select_best(metric = "roc_auc")`, `finalize_workflow()`, `fit()`, `extract_fit_parsnip()`, `vip()`,
  `augment()`, `roc_auc()`, `roc_curve()`, `conf_mat()`, `autoplot(type = "heatmap")`, `rep()`,
  `sample(replace = TRUE)`, `replicate()`, `hist()`, `quantile(probs = )`, `rmse()`
