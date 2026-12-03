# PSTAT 131 Final Practice Exam — transcription with concept tags (no solutions)

- **Source:** `source/practice_final/PSTAT 131 Final Practice Exam.pdf` (7 pages; has a text layer). Text taken from the
  text layer and checked against renders of every page (`work/tmp/notes_trees/pf/p01–p07.png`). The text layer prints
  the Greek letter in Q3 as "!"; the rendered page shows **λ**. Tables in Q10, Q11 and Q13 and the code in Q19 and Q20
  were rebuilt from the rendered pages.
- **What it is:** a 30-question practice final. There is no title, header or instructions on the PDF — page 1 starts
  with Question 1. Mix of multiple choice (4 or 5 options, a–d or a–e) and short-answer/explain questions
  (Q12, Q13, Q14, Q15, Q19, Q20, Q21). **No answer key is provided, and none is written here** (other agents solve it).
- **Main topics:**
  - Cross-validation mechanics, stratification, class imbalance, test set purpose, data leakage in preprocessing
  - Regularization: ridge vs lasso vs elastic net, effect of the penalty λ, reading a CV table, correlated predictors
  - Decision trees: `min_n`, depth, pruning, flexibility; `decision_tree()` / `tune_grid()` code
  - Random forests (`mtry`, number of trees, diversity among trees) and gradient boosting (sequential, shallow trees)
  - Model comparison with accuracy vs ROC AUC, CV standard deviation; counting model fits; up-sampling
- **Coverage note:** no question touches unsupervised learning (k-means, hierarchical clustering, PCA) or SVMs, even
  though Slide Set 7 and Lab 8 cover them.

Tag convention: `[PF Qn]`. Cross-references point to the other notes files: Slide Set 4 `[S4.n]`, Slide Set 5
`[S5.n]`, Slide Set 6 `[S6.n]`, Labs `[L4]`–`[L8]`, HW4 `[HW4 Qn]`, HW5 `[HW5 Exn]`.

---

## Questions 1–6 (page 1)

### Question 1 [PF Q1]
> A dataset contains 1,000 observations, of which only 40 belong to the positive class. A student uses 10-fold
> cross-validation without stratification. Why might stratified cross-validation be especially useful?
> - a. It will guarantee that every fold contains exactly 100 observations
> - b. It will help prevent some assessment folds from containing very few or no positive observations
> - c. It ensures that every observation appears in the training data exactly 10 times
> - d. It makes the positive and negative classes equally common in every fold

- Type: multiple choice.
- Numbers: 40/1000 = 4% positive; 10 folds of 100 → about 4 positives per assessment fold on average.
- Tests: **stratified k-fold CV** (what it preserves: the class proportions in each fold) vs what it does not do
  (it does not rebalance classes — that is up/down-sampling); **class imbalance**; how many times each observation is
  used for analysis vs assessment in k-fold CV. [S4.24–S4.26; S4.15; L4; HW4]

### Question 2 [PF Q2]
> A student performs 5-fold cross-validation. Observation 317 is assigned to Fold 4. Which statement correctly
> describes how Observation 317 is used during cross-validation?
> - a. It is used for training exactly once and assessment four times
> - b. It is used for training four times and assessment once
> - c. It is used only for assessment and never for training
> - d. It is used for both training and assessment in each of the five model fits

- Type: multiple choice.
- Tests: **k-fold CV algorithm** — each fold is held out once as the assessment set while the model is fit on the
  other k − 1 folds (analysis set); how often a single observation is in the analysis vs assessment set. [S4.14–S4.15;
  L4]

### Question 3 [PF Q3]
> Suppose a ridge regression model is fit repeatedly using increasingly large values of the penalty parameter λ. What
> generally happens as λ increases?
> - a. The model becomes more flexible and coefficients become larger
> - b. The model becomes less regularized
> - c. Predictor coefficients are shrunk more strongly toward zero
> - d. More predictors will be assigned coefficients exactly equal to zero

- Type: multiple choice. (Text layer shows "!" for λ.)
- Tests: **ridge regression** objective $\text{RSS}+\lambda\sum_{j}\beta_j^2$; effect of increasing λ on coefficient
  size, flexibility and amount of regularization; ridge coefficient paths; ridge vs lasso on exact zeros. [S5.12–S5.16;
  S5.22; S5.28; L5]

### Question 4 [PF Q4]
> Which statement correctly distinguishes ridge and lasso regression?
> - a. Ridge can set coefficients exactly to zero, while lasso generally shrinks them toward zero without setting them
>   exactly to zero
> - b. Lasso can set coefficients exactly to zero, while ridge generally shrinks them toward zero without setting them
>   exactly to zero
> - c. Ridge performs regularization, but lasso does not
> - d. Lasso can only be used when there is one predictor

- Type: multiple choice.
- Tests: **ridge ($\ell_2$, $\sum\beta_j^2$) vs lasso ($\ell_1$, $\sum|\beta_j|$) penalties**; variable selection /
  sparsity; constraint-region geometry (diamond vs circle). [S5.21–S5.22; S5.25–S5.28; L5]

### Question 5 [PF Q5]
> A student increases min_n, the minimum number of observations required to continue splitting a node. What would you
> generally expect?
> - a. The resulting tree will become more flexible
> - b. The resulting tree will become less flexible
> - c. The tree will necessarily contain more terminal nodes
> - d. min_n affects only computation time and not the fitted tree

- Type: multiple choice.
- Tests: **`min_n`** (minimum node size to split; a stopping rule for recursive binary splitting) and its effect on
  tree size, number of terminal nodes, flexibility and bias–variance. [S6.9 (stopping criterion: minimum node size);
  S6.11–S6.12 (Algorithm 8.1: grow until each terminal node has fewer than some minimum number of observations); L7;
  HW5 Ex7]

### Question 6 [PF Q6]
> What is the key additional source of randomness used by a random forest beyond fitting trees to bootstrap samples?
> - a. Each tree uses a randomly selected outcome variable
> - b. At each split, only a randomly selected subset of predictors is considered
> - c. Each tree uses a different classification threshold
> - d. Some outcome values are randomly changed before each tree is fit

- Type: multiple choice (question starts on page 1, choices on page 2).
- Tests: **random forest vs bagging** — bootstrap samples (bagging) plus the random predictor subset of size $m$
  (`mtry`) at each split, which decorrelates the trees. [S6.20–S6.21; S6.27–S6.28; L7]

---

## Questions 7–10 (page 2)

### Question 7 [PF Q7]
> Suppose you increase the number of trees in a random forest from 100 to 2,000. Which statement is most accurate?
> - a. The forest will severely overfit because it contains too many trees
> - b. Increasing the number of trees will generally stabilize the forest's predictions, although computational cost
>   increases
> - c. Each individual tree will become shallower, with fewer terminal nodes
> - d. The forest will underfit and bias will increase substantially

- Type: multiple choice.
- Tests: role of **`trees` (B)** in bagging/random forests — averaging more trees reduces variance (Var of average
  $=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$) and does not cause overfitting in RF/bagging; B does not control the depth of
  each tree; contrast with boosting, where too large B can overfit. [S6.20; S6.27; S6.30; S6.33; L7]

### Question 8 [PF Q8]
> Which statement best distinguishes gradient boosting from random forests?
> - a. Random-forest trees are built sequentially; boosted trees are independent
> - b. Boosted trees are built sequentially; random-forest trees are independent
> - c. Gradient boosting does not use decision trees
> - d. Random forests can perform classification but boosted trees cannot
> - e. Boosted trees can perform classification but random forests cannot

- Type: multiple choice (5 options).
- Tests: **boosting (sequential; each tree fit to the residuals of the current model) vs random forests (trees grown
  independently on bootstrap samples)**; both handle regression and classification. [S6.31–S6.32; S6.35; L7]

### Question 9 [PF Q9]
> Why are relatively shallow trees useful as the individual learners in gradient boosting?
> - a. Each individual tree makes a relatively limited contribution, while the sequence of trees builds a more complex
>   model
> - b. Shallow trees always achieve zero testing error
> - c. It is mathematically not possible for gradient boosting to combine deep trees
> - d. More shallow trees do not require tuning hyperparameters

- Type: multiple choice.
- Tests: boosting as **slow learning** — small trees (interaction depth $d$, often $d = 1$ stumps), shrinkage λ
  (`learn_rate`), and many trees B; tuning parameters of boosting. [S6.32–S6.34 (Fig 8.11: depth-1 and depth-2 boosting
  beat RF); L7]

### Question 10 [PF Q10]
> A lasso model produces:
>
> | Penalty | Mean CV RMSE |
> |---|---|
> | 0.0001 | 12.42 |
> | 0.001 | 11.91 |
> | 0.01 | 10.83 |
> | 0.10 | 10.87 |
> | 1.00 | 15.36 |
>
> Which conclusion is most reasonable?
> - a. Larger penalties always improve performance
> - b. The smallest penalty is clearly optimal
> - c. Moderate regularization appears beneficial, while very strong regularization hurts performance
> - d. Very strong regularization appears beneficial, while moderate regularization hurts performance
> - e. The penalty should be 1.00 because larger penalties produce simpler models

- Type: multiple choice (5 options; choices c–e continue on page 3).
- Tests: reading a **CV tuning table** (lower RMSE = better); the **U-shaped test error vs λ** curve (bias–variance:
  small λ ≈ least squares/high variance, large λ = heavy shrinkage/high bias); choosing λ by CV. [S5.15–S5.16;
  S5.23–S5.24; S5.33; S4.15; L5]

---

## Questions 11–15 (page 3, Q15 continues on page 4)

### Question 11 [PF Q11]
> Three models produce:
>
> | Model | Mean CV Accuracy | Mean CV ROC AUC |
> |---|---|---|
> | A | 0.95 | 0.61 |
> | B | 0.91 | 0.84 |
> | C | 0.89 | 0.80 |
>
> The outcome is highly imbalanced: approximately 95% of observations belong to the negative class. A student selects
> Model A because it has the highest accuracy. Which is the best assessment of this decision?
> - a. Model A is best because accuracy should always be maximized
> - b. Model C is best because it has the smallest difference between accuracy and ROC AUC
> - c. Model B is best because its ROC AUC is the highest, and the outcome is imbalanced
> - d. All models are overfitting

- Type: multiple choice.
- Numbers: a classifier that always predicts "negative" has accuracy ≈ 0.95 on this outcome (no-information rate);
  ROC AUC = 0.5 is random ranking.
- Tests: **accuracy vs ROC AUC under class imbalance** (accuracy paradox / no-information rate); what ROC AUC measures
  (ranking of predicted probabilities across all thresholds); choosing the selection metric. [S4.26; L4; L7; L8 (radial
  SVM at tiny cost: accuracy ≈0.42 but AUC ≈0.92); HW4]

### Question 12 [PF Q12]
> A student proposes tuning a ridge model over 20 penalty values, tuning a lasso model over the same 20 penalty values,
> and tuning an elastic net model, again over the same penalty values. Will any of these model fits be redundant? Why?

- Type: short answer.
- Tests: **elastic net as a family containing ridge and lasso** — `mixture` α = 0 is ridge, α = 1 is lasso
  (`linear_reg(penalty, mixture)` with `glmnet`); what a `mixture` grid from 0 to 1 includes; counting grid
  combinations. [S5.29; S5.31–S5.32; L5; HW4 Q3; HW5 Ex6]

### Question 13 [PF Q13]
> Using *k*-fold cross-validation, three classifiers produce:
>
> | Model | Mean CV ROC AUC | SD of CV ROC AUC |
> |---|---|---|
> | A | 0.841 | 0.061 |
> | B | 0.837 | 0.018 |
> | C | 0.779 | 0.022 |
>
> A student says, "Model A is clearly the best because it has the highest mean ROC AUC." Explain why that conclusion is
> too strong.

- Type: short answer.
- Numbers: difference A − B = 0.004 in mean AUC; A's fold-to-fold SD (0.061) is over 3× B's (0.018).
- Tests: **variability of CV estimates** — fold-to-fold SD and standard error ($\text{SE}=\text{SD}/\sqrt{k}$, the
  `std_err` column of `collect_metrics()`); judging whether differences are meaningful; stability/consistency across
  folds; the one-standard-error rule (`select_by_one_std_err()`) and preferring simpler/more stable models.
  [S4.15; S4.21; L4; L5; L7 (show_best std_err); HW4 Q5]

### Question 14 [PF Q14]
> Consider the statement: "Why bother with cross-validation? We already set aside 20% of the data as a test set. We can
> try all of our models on the test set and choose whichever performs best." Explain what, if anything, is wrong with
> this approach.

- Type: short answer.
- Tests: **roles of training / validation (CV) / test sets**; using the test set for model selection makes the test
  estimate optimistically biased (information leakage, overfitting to the test set); CV estimates test error using
  only the training data and gives a variability measure; the test set is for one final evaluation. [S4.4–S4.7;
  S4.13; S4.35; L4; HW4 Q2]

### Question 15 [PF Q15]
> With 5-fold cross-validation, a student tunes a gradient boosted tree using:
> - 4 values of tree_depth
> - 5 values of learn_rate
> - 3 values of min_n
>
> How many different hyperparameter combinations are being evaluated? How many boosted-tree models are being fit
> across the entire tuning procedure? Explain how you determined each number.

- Type: short answer / computation.
- Tests: **counting the size of a regular grid** (product of the numbers of levels of each tuned parameter, as in
  `grid_regular()`), and **total model fits = (number of combinations) × (number of folds)** (plus the final refit on
  the full training set if asked); `boost_tree(tree_depth, learn_rate, min_n)` hyperparameters. [S6.33; L7; HW4 Q3
  (same counting question for KNN/elastic net); HW5 Ex6–Ex7]

---

## Questions 16–19 (page 4, Q19 continues on page 5)

### Question 16 [PF Q16]
> A training dataset contains 950 negative observations and 50 positive observations. The student uses up-sampling
> before fitting a classifier. Which statement best describes up-sampling?
> - a. Randomly removing observations from the majority class
> - b. Randomly duplicating/sampling observations from the minority class
> - c. Moving minority-class observations from the testing set into the training set
> - d. Changing the classification threshold until both classes have equal predicted frequencies

- Type: multiple choice.
- Tests: **up-sampling (oversampling) vs down-sampling (undersampling)** vs threshold changes; `themis::step_upsample()`
  (`over_ratio`), `step_downsample()`; subsampling applied only to the training data (`skip = TRUE`), never the test
  set. [S4.26–S4.29; L4; HW4 (Titanic `step_upsample()`)]

### Question 17 [PF Q17]
> What does the "mtry" hyperparameter control in a random forest?
> - a. The number of trees in the forest
> - b. The number of observations randomly included in each CV fold
> - c. The number of predictors randomly considered as candidates at each split
> - d. The maximum number of terminal nodes across the entire forest

- Type: multiple choice.
- Tests: **`rand_forest()` hyperparameters** `mtry` (= $m$), `trees` (= $B$), `min_n`; typical $m\approx\sqrt p$
  (classification) and $m = p$ = bagging. [S6.28–S6.29; L7; HW5 Ex7]

### Question 18 [PF Q18]
> Since cross-validation can identify a final model and its hyperparameters, what is the purpose of the test set?
> - a. To provide a final evaluation using observations that were not involved in selecting the model or its
>   hyperparameters
> - b. To provide additional observations for selecting the hyperparameters
> - c. To determine which CV folds should be discarded
> - d. To repeatedly compare alternative models until one performs especially well

- Type: multiple choice.
- Tests: **model assessment vs model selection**; test set as an untouched hold-out for the final, unbiased estimate of
  performance (`last_fit()` / `fit()` + `augment()` on the test set once). [S4.4–S4.6; L4; L5; L7]

### Question 19 [PF Q19]
> ```r
> tree_spec <-
>   decision_tree(
>     cost_complexity = 0.01,
>     tree_depth = 8,
>     min_n = 10
>   ) %>%
>   set_engine("rpart") %>%
>   set_mode("classification")
>
> tree_results <- tune_grid(
>   tree_spec,
>   resamples = folds
> )
> ```
> A student runs the above code and expects tune_grid() to determine the best values of cost_complexity, tree_depth,
> and min_n. Will that happen? Why or why not?

- Type: short answer (code reading). The code is laid out on the page with irregular indentation; reformatted here.
- Tests: **`tune()` placeholders** — `tune_grid()` only searches over arguments marked `tune()`; fixed numeric values
  are not tuned. Also: `decision_tree(cost_complexity, tree_depth, min_n)` arguments (cost_complexity = the
  cost-complexity pruning parameter α; tree_depth = maximum depth; min_n = minimum node size); `tune_grid()` normally
  takes a workflow (or a model spec plus a preprocessor/formula) and a `grid`. [S6.11–S6.12 (α); L4; L5; L7]

---

## Questions 20–23 (page 5, Q23 continues on page 6)

### Question 20 [PF Q20]
> Consider the following code:
> ```r
> set.seed(123)
> folds <- vfold_cv(
>   train_data,
>   v = 10
> )
> ```
> The response, "default," has two levels, "yes" and "no." In the training dataset, there are 9,720 "no"s and 280
> "yes"s.
>
> Modify the code so that the folds are constructed appropriately, given the distribution of the response. Then
> briefly explain what your modification accomplishes.

- Type: short answer (code modification).
- Numbers: 280/10,000 = 2.8% "yes"; about 28 "yes" per assessment fold of 1,000 on average.
- Tests: **`vfold_cv(data, v =, strata =)`** — stratified CV on the outcome for an imbalanced response; what
  stratification guarantees (similar class proportions in each fold). [S4.25; L4; L7; L8; HW4 Q1; HW5 Ex3]

### Question 21 [PF Q21]
> Suppose square_feet and number_bedrooms are strongly correlated predictors of house price. Why might ridge
> regression be preferable to OLS when predictors are strongly correlated?

- Type: short answer.
- Tests: **multicollinearity** — OLS coefficient estimates have high variance/instability when predictors are highly
  correlated; ridge's $\ell_2$ penalty shrinks and stabilizes coefficients (trades a little bias for a large reduction
  in variance) and handles correlated predictors by shrinking them together. [S5.2–S5.3; S5.11–S5.16; S5.28; L5]

### Question 22 [PF Q22]
> Which of the following is a potential disadvantage of upsampling?
> - a. It requires throwing away majority-class observations
> - b. It can increase the risk of overfitting to the minority class
> - c. It can increase the risk of overfitting to the majority class
> - d. It requires throwing away minority-class observations

- Type: multiple choice.
- Tests: **drawbacks of oversampling (duplicated minority rows)** vs undersampling (discarding majority data);
  SMOTE as an alternative that synthesizes new minority points. [S4.26–S4.29; L4]

### Question 23 [PF Q23]
> Suppose two predictors contain essentially the same information. Compared with lasso, ridge is generally more likely
> to:
> - a. retain both predictors with shrunken coefficients
> - b. set both coefficients equal to zero
> - c. retain only one of the two predictors, setting the other's coefficient equal to zero
> - d. produce a sparse model

- Type: multiple choice (choice d on page 6).
- Tests: **ridge vs lasso behavior with highly correlated/redundant predictors** (grouping vs selection), sparsity, and
  the elastic net motivation. [S5.26–S5.29; S5.31]

---

## Questions 24–29 (page 6, Q29 continues on page 7)

### Question 24 [PF Q24]
> Which change would generally make a decision tree **more** flexible?
> - a. Increasing min_n
> - b. Restricting maximum tree depth
> - c. Decreasing min_n
> - d. Increasing the amount of pruning

- Type: multiple choice ("more" is bold in the original).
- Tests: tree complexity controls — **`min_n`, `tree_depth`, pruning (`cost_complexity` α)** — and their direction of
  effect on flexibility (number of terminal nodes |T|). [S6.9–S6.13; L7; PF Q5 is the mirror question]

### Question 25 [PF Q25]
> A random forest's individual trees have noticeably different predictions for the same observation. Will this
> necessarily be a problem?
> - a. Yes; trees in a valid forest should make identical predictions
> - b. No; diversity among trees is part of what allows averaging to reduce variance
> - c. Yes; it proves that the outcome was incorrectly coded
> - d. No; because only a randomly selected subset of trees are ultimately used

- Type: multiple choice.
- Tests: **decorrelation / diversity of trees** in random forests; variance of an average of correlated variables
  $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$; all B trees are used in the final average/majority vote. [S6.20; S6.26–S6.28]

### Question 26 [PF Q26]
> Which hyperparameter would most directly control how small a node can become before further splitting is
> restricted?
> - a. mtry
> - b. min_n
> - c. trees
> - d. None of the above

- Type: multiple choice.
- Tests: definitions of **`mtry`, `min_n`, `trees`** in `rand_forest()` / `decision_tree()` / `boost_tree()`.
  [S6.9; L7; HW5 Ex7; PF Q17]

### Question 27 [PF Q27]
> Which of the following is the primary reason why the trees in a boosted ensemble are not independent of one another?
> - a. Later trees are fit in the context of the ensemble produced by earlier trees
> - b. Every tree uses exactly the same number of terminal nodes
> - c. Every tree has access to the same predictors at each split
> - d. All trees in a boosted ensemble must have identical predictions

- Type: multiple choice.
- Tests: **Algorithm 8.2 (boosting)** — each tree $\hat f^b$ is fit to the current residuals $r_i$, then
  $\hat f\leftarrow\hat f+\lambda\hat f^b$, $r_i\leftarrow r_i-\lambda\hat f^b(x_i)$; sequential dependence. [S6.31–S6.32;
  PF Q8]

### Question 28 [PF Q28]
> A student normalizes all predictors using the means and standard deviations from the entire training dataset and
> **then** creates CV folds. Why would this be problematic?
> - a. Information from observations that later serve as assessment data has influenced the preprocessing applied to
>   the corresponding analysis data
> - b. Normalization is mathematically incompatible with CV
> - c. CV requires all predictors to have their original units
> - d. Normalization automatically balances the outcome classes

- Type: multiple choice ("then" is bold in the original).
- Tests: **data leakage in preprocessing** — preprocessing must be estimated inside each resample (analysis set only);
  this is why tidymodels puts `step_normalize()` in a recipe inside a workflow so that `tune_grid()`/`fit_resamples()`
  re-`prep()` the recipe on each fold's analysis set. [S4.13; S5.30 (standardization); L4; L5]

### Question 29 [PF Q29]
> A predictor never appears in a fitted decision tree. What should you conclude?
> - a. The predictor has zero linear correlation with the outcome
> - b. The algorithm did not select that predictor for any of the splits in the fitted tree
> - c. The model recipe was specified incorrectly
> - d. The predictor must have had missing values

- Type: multiple choice (choices c–d on page 7).
- Tests: **greedy recursive binary splitting** chooses, at each node, the predictor/cut point with the biggest
  reduction in RSS/Gini/entropy; implicit variable selection in trees; absence from the tree ≠ no relationship (e.g.
  masked by a correlated predictor, nonlinear, or pruned away). [S6.9–S6.10; S6.13; S6.17 (Heart tree); S6.24]

---

## Question 30 (page 7)

### Question 30 [PF Q30]
> As the strength of regularization becomes extremely large, what would you generally expect?
> - a. Training error becomes zero
> - b. Testing error increases as bias increases excessively
> - c. Testing error increases as variance increases excessively
> - d. Model flexibility continually increases

- Type: multiple choice.
- Tests: **bias–variance trade-off as a function of λ** (as λ → ∞ coefficients → 0, the model approaches the null /
  intercept-only model); training vs test error behavior. [S5.15–S5.16 (ISLR Fig. 6.5); S5.24; L5]

---

## Question index by topic

| Topic | Questions | Main notes to study |
|---|---|---|
| k-fold CV mechanics, test set role, selection vs assessment | Q2, Q13, Q14, Q18 | slides4, lab4, hw4 |
| Stratified sampling / stratified CV | Q1, Q20 | slides4 [S4.24–S4.25] |
| Class imbalance, metrics, up/down-sampling | Q1, Q11, Q16, Q20, Q22 | slides4 [S4.26–S4.29], lab4 |
| Data leakage in preprocessing | Q28 | slides4, lab4/lab5 recipes |
| Ridge / lasso / elastic net, effect of λ | Q3, Q4, Q10, Q12, Q21, Q23, Q30 | slides5, lab5 |
| Single decision trees (min_n, depth, pruning, splitting) | Q5, Q19, Q24, Q26, Q29 | slides6 [S6.4–S6.18], lab7 |
| Random forests (mtry, trees, decorrelation) | Q6, Q7, Q17, Q25 | slides6 [S6.20–S6.30], lab7, hw5 |
| Gradient boosting (sequential, shallow trees, tuning) | Q8, Q9, Q15, Q27 | slides6 [S6.31–S6.34], lab7 |
| tidymodels code (`tune()`, `vfold_cv(strata =)`, grid counting) | Q15, Q19, Q20 | lab4, lab5, lab7 |
| Unsupervised learning (k-means, hierarchical, PCA), SVM | none | slides7, lab8 (still examinable) |

---

## Likely exam points

(General study points drawn from what this practice exam emphasizes; not an answer key.)

- **CV bookkeeping:** in k-fold CV each observation is in the assessment set exactly once and in the analysis set
  k − 1 times; total fits = (grid combinations) × k; a regular grid has (levels₁ × levels₂ × …) combinations.
- **Stratification:** `vfold_cv(train, v = 10, strata = outcome)` and `initial_split(data, strata = outcome)` keep the
  outcome distribution similar across folds/splits; it does not balance the classes.
- **Imbalance:** know accuracy's weakness when one class dominates (compare with the no-information rate), why ROC AUC
  is threshold-free, and the trade-offs of up-sampling (duplicates minority rows, may overfit them) vs down-sampling
  (throws away majority data). `step_upsample()` / `step_downsample()` from themis, training data only.
- **Test set:** one final, untouched evaluation; selecting models on it biases its estimate. Preprocessing (e.g.
  normalization) must be learned inside each resample → put it in the recipe/workflow.
- **Comparing CV results:** look at mean **and** spread (SD/SE across folds); small differences within a standard error
  are not convincing; one-standard-error rule.
- **Regularization:** ridge ($\ell_2$) shrinks all coefficients toward 0 but not exactly 0; lasso ($\ell_1$) can set
  coefficients exactly to 0 (variable selection, sparse models); elastic net mixes them (`mixture` 0 = ridge, 1 =
  lasso). Know the effect of λ on flexibility, bias, variance, training error and test error, and how correlated
  predictors are handled by OLS, ridge and lasso. Read CV-vs-λ tables as U-shaped curves.
- **Trees:** flexibility is controlled by `min_n`, `tree_depth`, and pruning (`cost_complexity`); know the direction of
  each. Trees choose split variables greedily, so a predictor can be absent from the tree.
- **Random forests:** bootstrap + random subset of `mtry` predictors at each split; `trees` = number of trees (more
  trees = more stable, more computation); diverse trees are what make averaging reduce variance.
- **Boosting:** trees grown sequentially, each fit to residuals of the current ensemble; small trees + small
  `learn_rate` = slow learning; tuning `trees`, `tree_depth`, `learn_rate`, `min_n`.
- **tidymodels code reading:** only arguments set to `tune()` are tuned by `tune_grid()`; `strata =` in `vfold_cv()`;
  `decision_tree(cost_complexity, tree_depth, min_n)`, `rand_forest(mtry, trees, min_n)`,
  `boost_tree(trees, tree_depth, learn_rate, min_n, mtry)`.
- **Not on this practice exam but in the course:** k-means, hierarchical clustering, PCA (Slide Set 7), SVMs (Lab 8) —
  prepare them from `slides7_unsupervised.md` and `lab8_clustering_svm.md`.

---

## Terms

- Cross-validation; k-fold CV; 5-fold; 10-fold; fold; analysis (training) set; assessment set; mean CV RMSE; mean CV
  accuracy; mean CV ROC AUC; SD of CV ROC AUC; standard error; test set; training set; model selection; model
  assessment; data leakage; hyperparameter; hyperparameter combination; grid
- Stratified cross-validation; stratification; `strata`; class imbalance; positive/negative class; minority/majority
  class; up-sampling (oversampling); down-sampling (undersampling); classification threshold; overfitting
- Accuracy; ROC AUC; RMSE
- Ridge regression; lasso; elastic net; penalty parameter λ; regularization; shrinkage; sparse model; OLS; correlated
  predictors (multicollinearity); bias; variance; flexibility; training error; testing error
- Decision tree; node; terminal node; split; `min_n`; maximum tree depth (`tree_depth`); pruning; `cost_complexity`;
  `rpart` engine
- Random forest; bootstrap sample; random subset of predictors; `mtry`; `trees`; diversity among trees; averaging;
  variance reduction
- Gradient boosting; boosted trees; sequential fitting; shallow trees; `learn_rate`; `tree_depth`; ensemble
- R functions/arguments: `decision_tree(cost_complexity = , tree_depth = , min_n = )`, `set_engine("rpart")`,
  `set_mode("classification")`, `tune_grid(object, resamples = )`, `tune()`, `set.seed()`,
  `vfold_cv(data, v = , strata = )`, `step_normalize()`, `step_upsample()`, `rand_forest()`, `boost_tree()`,
  `linear_reg(penalty = , mixture = )`
