# Slide Set 6 — Trees and Tree-based Methods (Decision Trees, Bagging, Random Forests, Boosting)

- **Source:** `source/slides/Slide Set 6 - Decision Trees Random Forests Gradient Boosting.pdf`
- **What it is:** PSTAT 131/231 lecture slides, Week 8 (post-midterm). Image-only PDF; every slide was rendered
  (`work/render/slides6/p001.png` ... `p036.png`) and looked at. Figures are mostly from ISLR Ch. 8
  (Hitters regression tree, Heart classification tree, bagging/RF/boosting error curves).
- **Slide count:** 36
- **Main topics:**
  - Regression trees: partitioning predictor space into regions, predicting the region mean; Hitters example (Years, Hits → log Salary)
  - Recursive binary splitting (top-down, greedy) and cost-complexity pruning with tuning parameter $\alpha$ chosen by CV (Algorithm 8.1)
  - Classification trees: predict the region mode; node-impurity measures (classification error rate, Gini index, cross-entropy); Heart example
  - Pros/cons of a single tree; multiple trees trade interpretability for accuracy
  - Bagging (bootstrap aggregation), out-of-bag (OOB) error, variable importance plots
  - Random forests (decorrelating trees with $m<p$, typically $m\approx\sqrt p$), RF vs bagging error curves
  - Boosting (Algorithm 8.2: sequential fitting to residuals, shrinkage $\lambda$, depth $d$, number of trees $B$); boosting vs RF; summary; list of models fit so far

---

## Title and road map [S6.1–S6.3]

### [S6.1] Title slide
- "Trees and Tree-based Methods", PSTAT 131/231 (picture of a single tree in a field).

### [S6.2] "The road so far" (course map)
- Box labeled **Parametric method** containing:
  - **Linear regression (least-squares)** (regression).
  - **Logistic regression**, **LDA/QDA** (classification).
  - **Extensions** (pink box): **Subset selection**, **Regularization methods**, **Generalized additive model**.
- Box labeled **Evaluation**: **Training/test**, **Bias-variance tradeoff**, **Cross-validation**, **Bootstrap**.
- Takeaway: everything so far was parametric (assumes a functional form for $f$); trees are the first
  non-parametric, highly flexible method of this part of the course.

### [S6.3] "Beyond linearity with trees"
- A horizontal double-headed arrow labeled **model complexity / flexibility**: left end = **linear model**,
  right end = **highly nonlinear models**.
- Left side is good for **interpretation and inference**; right side is good for **predictive power**.
- Two arrows mark where tree methods fall:
  - **A single tree** (boxed on this slide; nearer the linear/interpretable end): *simple*, *interpretable*,
    *so-so prediction accuracy*.
  - **Multiple trees** (further toward the flexible end): *more complicated*, *less interpretable*,
    *much better prediction accuracy*.
- Takeaway: the interpretability vs. accuracy tradeoff; ensembles (bagging, RF, boosting) give up
  interpretability for accuracy.

---

## Regression trees: the Hitters example [S6.4–S6.7]

### [S6.4] Regression tree example — the data
- Scatterplot of the (ISLR) **Hitters** baseball data: x-axis **Years** (years in the major leagues, ~1–24),
  y-axis **Hits** (hits in the previous season, 0–~240). Points are **colored by salary** (blue/purple = low,
  yellow/green = middle, orange/red = high; the response is log Salary in ISLR).
- What you can see: players with few Years (< ~5) are almost all low salary (blue/purple), regardless of Hits;
  among experienced players, those with more Hits tend to be redder (higher salary).
  This motivates splitting first on Years, then on Hits.

### [S6.5] The fitted tree and its vocabulary
- Tree diagram:
  - Root split: **Years < 4.5** → left branch ends in a leaf with value **5.11**.
  - Right branch (Years ≥ 4.5) splits on **Hits < 117.5** → left leaf **6.00**, right leaf **6.74**.
- Vocabulary (labels on slide):
  - **Internal nodes** (blue boxes): the points where the predictor space is split (here the split points
    "4.5" on Years and "117.5" on Hits).
  - **Terminal nodes (leaf / leaves)** (red boxes): the final regions; the number shown is the prediction
    (mean response of training observations in that region): 5.11, 6.00, 6.74.
  - (Standard ISLR terminology also used later: **branches** = segments of the tree connecting nodes.)
- Convention: at a split "$X_j < s$", observations satisfying the condition go to the **left** branch.
- The values are mean **log salary** (in ISLR, log of salary in \$1000s). E.g. $e^{5.11}\approx 166$, i.e.
  ~\$166k for players with < 4.5 years; $e^{6.00}\approx 403$ (\$403k); $e^{6.74}\approx 845$ (\$845k).

### [S6.6] The same tree as a partition of predictor space
- Same Hitters scatter (all points orange), x = Years (1 to 24), y = Hits (1 to 238).
- A vertical line at **Years = 4.5** and, only to the right of it, a horizontal line at **Hits = 117.5**,
  dividing the plane into three rectangles:
  - $R_1 = \{X : \text{Years} < 4.5\}$ → prediction **5.11**
  - $R_2 = \{X : \text{Years} \ge 4.5,\ \text{Hits} < 117.5\}$ → prediction **6.00**
  - $R_3 = \{X : \text{Years} \ge 4.5,\ \text{Hits} \ge 117.5\}$ → prediction **6.74**
- Internal nodes correspond to the split lines (4.5, 117.5); terminal nodes to the rectangles $R_1,R_2,R_3$.
- Interpretation (ISLR): Years is the most important factor in determining salary (it is the first split);
  among less-experienced players, Hits plays little role; among players with ≥ 4.5 years, more hits → higher salary.

### [S6.7] Tree and partition side by side
- Left: the tree (Years < 4.5; Hits < 117.5; leaves 5.11, 6.00, 6.74). Right: the partitioned scatterplot
  with $R_1$, $R_2$, $R_3$. Emphasizes the one-to-one correspondence: each leaf = one rectangle (box) in
  predictor space; each internal node = one cut.

---

## Building a regression tree [S6.8–S6.10]

### [S6.8] Building a regression tree (two steps)
1. Divide the **predictor space** (the set of possible values of $X_1,\dots,X_p$) into $J$ distinct and
   **non-overlapping regions** $R_1,\dots,R_J$.
2. If an observation falls into a given region $R_k$, assign it (predict) the **mean of the response for the
   training observations in $R_k$**:
   $$\hat y_{R_k} = \frac{1}{|\{i: x_i\in R_k\}|}\sum_{i:\,x_i\in R_k} y_i .$$
- So every observation in the same region gets the same prediction.

### [S6.9] Constructing regions
- Goal (in principle): find boxes $R_1,\dots,R_J$ minimizing the residual sum of squares
  $$\text{SSR} = \sum_{j=1}^{J}\ \sum_{i:\,x_i\in R_j} (y_i - \hat y_{R_j})^2 ,$$
  where $\hat y_{R_j}$ = mean training response in box $j$. (On the slide this formula is **crossed out in red**.)
- Why crossed out: considering every possible partition into $J$ boxes is **computationally infeasible**
  (especially with > 1 tree).
- Instead use **recursive binary splitting**, which is:
  - **Top-down**: starts at the top of the tree (all observations in one region) and successively splits;
    each split creates two new branches further down.
  - **Greedy**: at each step the *best split at that step* is made, rather than looking ahead and picking a
    split that would lead to a better tree in some future step.
- Details of each step (ISLR 8.1.1, standard): for every predictor $X_j$ and every cutpoint $s$, define the
  half-planes $R_1(j,s)=\{X\mid X_j<s\}$ and $R_2(j,s)=\{X\mid X_j\ge s\}$, and choose $(j,s)$ minimizing
  $$\sum_{i:\,x_i\in R_1(j,s)}(y_i-\hat y_{R_1})^2+\sum_{i:\,x_i\in R_2(j,s)}(y_i-\hat y_{R_2})^2 .$$
  Then repeat within each resulting region (split only one of the current regions per step), until a stopping
  criterion is met (e.g. no region contains more than 5 observations / a minimum node size).

### [S6.10] Recursive binary splitting illustrated
- The Hitters tree with the **First split** (Years < 4.5) boxed at the top, and the **Second split**
  (Hits < 117.5) boxed lower down (applied only to the Years ≥ 4.5 region). Leaves 5.11, 6.00, 6.74.
- Takeaway: the first split is the single best split over all predictors/cutpoints; the second split is the
  best split *within one of the two resulting regions*.

---

## Pruning [S6.11–S6.13]

### [S6.11] Pruning (cost-complexity / weakest-link pruning)
- Problem: a large tree grown by recursive binary splitting tends to **overfit** (good training fit, poor test
  performance). A smaller tree with fewer splits (fewer regions) may have lower variance and better
  interpretation at the cost of a little bias.
- Strategy: grow a very large tree $T_0$, then **prune** it back to a subtree.
- Slide text: "**for each value of $\alpha$, there is a subtree $T \subseteq T_0$ that minimizes**"
  $$\sum_{j=1}^{|T|}\ \sum_{i:\,x_i\in R_j}(y_i-\hat y_{R_j})^2 \;+\; \alpha\,|T|$$
  - $T_0$ = the large (full) tree; $T$ = a subtree of $T_0$.
  - $|T|$ = **number of terminal nodes** (leaves) of $T$.
  - $R_j$ = region (rectangle) for the $j$-th terminal node; $\hat y_{R_j}$ = mean training response in $R_j$.
  - $\alpha \ge 0$ = tuning parameter (boxed in orange): "**controls a tradeoff between tree complexity v.s. fit
    to the training data**".
  - "**cross-validation to select the optimal $\alpha$**" (red).
- Behavior of $\alpha$:
  - $\alpha = 0$: no penalty → $T = T_0$ (the full, unpruned tree).
  - As $\alpha$ increases, there is a price to pay for having many terminal nodes → the minimizing subtree gets
    **smaller** (branches are pruned in a nested, predictable way). Large $\alpha$ → very small tree
    (eventually just the root).
  - Analogy: like the lasso penalty, which controls the complexity of a linear model.
  - Larger $\alpha$ → simpler tree → higher bias, lower variance; smaller $\alpha$ → bigger tree → lower bias,
    higher variance.
- In tidymodels this $\alpha$ is `cost_complexity` in `decision_tree()` (rpart's `cp`, scaled).

### [S6.12] Algorithm 8.1 — Building a Regression Tree (verbatim from ISLR)
1. Use recursive binary splitting to grow a large tree on the training data, stopping only when each terminal
   node has fewer than some minimum number of observations.
2. Apply cost complexity pruning to the large tree in order to obtain a sequence of best subtrees, as a function
   of $\alpha$.
3. Use $K$-fold cross-validation to choose $\alpha$. That is, divide the training observations into $K$ folds.
   For each $k = 1,\dots,K$:
   - (a) Repeat Steps 1 and 2 on all but the $k$th fold of the training data.
   - (b) Evaluate the mean squared prediction error on the data in the left-out $k$th fold, as a function of $\alpha$.

   Average the results for each value of $\alpha$, and pick $\alpha$ to minimize the average error.
4. Return the subtree from Step 2 that corresponds to the chosen value of $\alpha$.

### [S6.13] Unpruned vs pruned Hitters tree, and error vs tree size
- **Left: "unpruned ($\alpha = 0$)"** — the full Hitters regression tree (12 leaves):
  - Root: Years < 4.5
    - Left: RBI < 60.5
      - Left: Putouts < 82 → leaf 5.487 | Years < 3.5 → leaves 4.622, 5.183
      - Right: Years < 3.5 → leaves 5.394, 6.189
    - Right: Hits < 117.5
      - Left: Walks < 43.5 → (Runs < 47.5 → leaves 6.015, 5.571) | leaf 6.407
      - Right: Walks < 52.5 → leaf 6.549 | (RBI < 80.5 → (Years < 6.5 → leaves 6.459, 7.007) | leaf 7.289)
- **Top right: plot of Mean Squared Error (y, 0 to 1.0) vs Tree Size (x, number of terminal nodes 1–10)**,
  with ±1 SE error bars, three curves:
  - **Training** (black): decreases monotonically as tree size grows (≈0.73 at size 1 → ≈0.22 at size 10).
  - **Cross-Validation** (green): drops sharply to a minimum around **size 3** (≈0.41), then rises/flattens
    (≈0.5 at sizes 7–10).
  - **Test** (orange): drops to ≈0.36 at size 3, stays ≈0.35–0.39 (lowest around 3–4 and again at 10).
  - Takeaway: training error always falls with complexity; CV error estimates test error reasonably well and
    is minimized by a **3-leaf tree** — so the CV-chosen $\alpha$ gives the small tree.
- **Bottom right: "pruned ($\alpha$ selected by CV)"** — the 3-leaf tree: Years < 4.5 → 5.11; else
  Hits < 117.5 → 6.00 / 6.74. I.e. the earlier example tree *is* the pruned tree.

---

## Classification trees [S6.14–S6.17]

### [S6.14] Building a classification tree
1. Divide the **predictor space** into $J$ distinct and non-overlapping regions $R_1,\dots,R_J$ (same as before).
2. If an observation falls into region $R_k$, assign it the **mode** of the response for training observations
   in $R_k$ (the **most commonly occurring class**), instead of the mean.
- Also of interest: the **class proportions** among training observations in that terminal node (they give
  predicted class probabilities).
- Growing is again by recursive binary splitting, but RSS cannot be used as the splitting criterion; use one of
  the impurity measures below.

### [S6.15] Classification error rate and Gini index
- **Classification error rate** (fraction of training observations in the region not belonging to the most
  common class):
  $$E = 1 - \max_k\ \hat p_{jk}$$
  - $\hat p_{jk}$ = **"the proportion of training observations in the $j$-th region that are from the $k$-th class"**.
  - Not sufficiently sensitive for tree growing (ISLR); preferred for **pruning** if prediction accuracy of the
    final pruned tree is the goal.
- **Gini index**:
  $$G = \sum_{k=1}^{K}\hat p_{jk}\,(1-\hat p_{jk})$$
  - $K$ = number of classes. A measure of total variance across the $K$ classes.
  - Small when all $\hat p_{jk}$ are close to 0 or 1 → measure of **node purity**: small $G$ means the node
    contains predominantly observations from a single class.
  - Two classes: $G = 2p(1-p)$, max 0.5 at $p=0.5$, 0 at $p\in\{0,1\}$.

### [S6.16] Cross-entropy (deviance)
- **Cross-entropy**:
  $$D = -\sum_{k=1}^{K}\hat p_{jk}\,\log \hat p_{jk}$$
  - $\hat p_{jk}$ as above (proportion of training observations in region $j$ from class $k$); $0\le \hat p_{jk}\le1$
    so $-\hat p_{jk}\log\hat p_{jk}\ge 0$.
  - Takes a value near 0 when all $\hat p_{jk}$ are near 0 or 1 → also small for a **pure** node. Gini and
    cross-entropy are numerically quite similar.
- Gini or cross-entropy is typically used to evaluate splits when **growing** a classification tree (more
  sensitive to node purity than error rate); any of the three can be used for **pruning**, but classification
  error rate is preferable if prediction accuracy is the goal.
- Worked check (not on slide): node with class proportions (0.5, 0.5): $E=0.5$, $G=0.5$, $D=\log 2\approx0.693$;
  pure node (1, 0): $E=G=D=0$.

### [S6.17] Heart data classification tree (ISLR Fig. 8.6)
- Data: **Heart** (303 patients with chest pain); binary response **AHD** (heart disease Yes/No); 13 predictors
  including Age, Sex, Chol, ChestPain, Thal, Ca, MaxHR, RestBP, Oldpeak, Slope, RestECG, ExAng, Fbs.
- **Top-left: unpruned tree** (≈17 leaves). Root split **Thal:a** (qualitative predictor: left branch = Thal
  takes its first value "a" (normal)). Next splits **Ca < 0.5** on both sides. Further splits include
  MaxHR < 161.5, RestBP < 157, Chol < 244, MaxHR < 156, MaxHR < 145.5, ChestPain:bc, Chol < 244, Sex < 0.5,
  Slope < 1.5, Age < 52, Thal:b, ChestPain:a, Oldpeak < 1.1, RestECG < 1. Leaves labeled Yes/No.
  - Splits on a **qualitative predictor** are written like "ChestPain:bc" = left branch gets the levels b and c
    (i.e. trees split categorical variables by assigning some levels to each branch — no dummy variables needed).
- **Right: plot of Error (classification error, 0–0.6) vs Tree Size (1–17)** with ±1 SE bars:
  - **Training** (black): falls steadily to ≈0.11.
  - **Cross-Validation** (orange): drops to ≈0.22–0.25 by size ~4–6, minimum near **size 6**, roughly flat afterward.
  - **Test** (green): ≈0.23–0.29, roughly flat after size 2.
- **Bottom: pruned tree (6 leaves)** chosen by CV: Thal:a → (Ca < 0.5 → (MaxHR < 161.5 → No | No) |
  (ChestPain:bc → No | Yes)); else (Ca < 0.5 → Yes | Yes).
  - **Notice the splits that give two leaves with the same predicted class** (MaxHR < 161.5 → No/No;
    right Ca < 0.5 → Yes/Yes). The split is still made because it **increases node purity** (Gini/entropy go down,
    the class proportions differ, so we are more confident in one leaf), even though it does not reduce the
    classification error. This is why Gini/entropy are used for growing.

---

## Pros and cons; moving to multiple trees [S6.18–S6.19]

### [S6.18] Single decision trees: pros and cons
- **Pros** (green trees):
  - Very easy to explain (even easier than linear regression).
  - Mirror human thought processes (decision-making) more closely than regression/classification approaches.
  - Graphical displays — easy to display and interpret by non-experts.
  - Easily handle categorical (qualitative) predictors without creating dummy variables.
- **Cons** (red trees):
  - **Overfitting** (a deep tree has low bias but very high variance).
  - **Lower predictive accuracy** than other regression/classification approaches.
  - **Non-robust**: a small change in the data can cause a large change in the final estimated tree (high variance).
- These cons motivate aggregating many trees (bagging, random forests, boosting).

### [S6.19] "Beyond linearity with trees" again
- Same complexity-axis graphic as [S6.3] but now **Multiple trees** is boxed: more complicated, less
  interpretable, much better prediction accuracy. Transition to ensembles.

---

## Bagging [S6.20–S6.25]

### [S6.20] Bagging — the variance-reduction idea
- Boxed fact: "**Given a set of $B$ independent random variables, $V_1,\dots,V_B$, each with variance $\sigma^2$,**"
  $$\operatorname{Var}\!\left(\frac{1}{B}\sum_{i=1}^{B}V_i\right)=\frac{\sigma^2}{B}$$
  - The quantity in the orange box is the **average**; "**the variance of the average decreases with $B$**".
- Idea: averaging a set of observations reduces variance. Decision trees have high variance, so if we could train
  many trees on separate training sets and average them, variance would drop. We don't have many training sets
  → use the **bootstrap** to create them.
- **Bagging = bootstrap aggregation**: a general-purpose procedure for reducing the variance of a statistical
  learning method; particularly useful for trees.

### [S6.21] Bagging diagram
- **Original Data ($Z$)**: 3 observations: (Obs 1: X=4.3, Y=2.4), (Obs 2: X=2.1, Y=1.1), (Obs 3: X=5.3, Y=2.8).
- **Bootstrap samples** $Z^{*1}, Z^{*2},\dots,Z^{*B}$, each of size $n=3$ drawn **with replacement**:
  - $Z^{*1}$ = obs {3, 1, 3} (obs 3 appears twice, obs 2 missing).
  - $Z^{*2}$ = obs {2, 3, 1}.
  - $Z^{*B}$ = obs {2, 2, 1} (obs 2 twice, obs 3 missing).
- Fit a model (tree) to each bootstrap sample → $\hat f^{*1},\hat f^{*2},\dots,\hat f^{*B}$.
- Combine:
  - **Regression**: average the predictions
    $$\hat f_{\text{bag}}(x)=\frac{1}{B}\sum_{b=1}^{B}\hat f^{*b}(x).$$
  - **Classification**: majority vote
    $$\hat f_{\text{bag}}(x)=\operatorname{mode}\big(\hat f^{*1}(x),\dots,\hat f^{*B}(x)\big)$$
    (the overall prediction is the most commonly occurring class among the $B$ predictions).
- Trees in bagging are grown **deep and not pruned** → each has high variance, low bias; averaging reduces the
  variance. $B$ is not a critical parameter: using a very large $B$ does **not** lead to overfitting; use $B$
  large enough that the error has settled down (e.g. $B=100$ performs well in ISLR).

### [S6.22] Bagging — original tree vs bootstrap trees (ESL Fig. 8.9)
- Six small classification trees (0/1 leaves): **Original Tree** (orange) with root split $x.1 < 0.395$, and
  bootstrap trees **b = 1** ($x.1 < 0.555$), **b = 2** ($x.2 < 0.205$), **b = 3** ($x.2 < 0.285$),
  **b = 4** ($x.3 < 0.985$), **b = 5** ($x.4 < -1.36$).
- Takeaway: trees grown on different bootstrap samples differ a lot — different root variables, different
  cutpoints, different shapes → trees are **high-variance / non-robust**, which is exactly what averaging fixes.
  (Also foreshadows the correlation issue: if one predictor is strong, many bagged trees look alike.)

### [S6.23] Out-of-bag (OOB) error estimation
- Each bagged tree uses on average about **two-thirds** of the observations; the remaining ~one-third not used
  to fit a given tree are its **out-of-bag (OOB)** observations. (Probability an observation is not in a
  bootstrap sample of size $n$: $(1-1/n)^n\to e^{-1}\approx0.368$.)
- Slide: "**For each observation $i$ ($i = 1,2,\dots,n$)**: Predict the response for the $i$th observation using
  **each of the trees in which this observation was OOB**" — about **$B/3$ trees** (orange note).
- "**OOB prediction for the response of the $i$th observation** = Average these predictions (regression) or take a
  majority vote (classification)."
- The OOB MSE (regression) or OOB classification error (classification) computed from these $n$ OOB predictions is
  a valid estimate of the **test error** of the bagged model, because each prediction uses only trees not fit using
  that observation. With large $B$, OOB error is essentially equivalent to leave-one-out CV error; it is very
  convenient for large data sets where CV would be computationally expensive.

### [S6.24] Variable importance plots (Heart data, ISLR Fig. 8.9)
- Horizontal bar chart, x-axis **Variable Importance** (0–100, scaled relative to the maximum), predictors sorted:
  - Thal (100) > Ca (~55) > ChestPain (~44) > Oldpeak (~36) > MaxHR (~31) > RestBP (~25) > Age (~22) ≈ Chol (~22)
    > Slope (~19) > Sex (~11) > ExAng (~9) > RestECG (~6) > Fbs (~1).
- Why needed: bagging (many trees) improves accuracy but sacrifices interpretability — you can no longer draw a
  single tree. Variable importance summarizes predictor contributions.
- How computed (ISLR): record the **total amount the RSS (regression) or the Gini index (classification) is
  decreased due to splits over a given predictor, averaged over all $B$ trees**. Large value = important predictor.
- Here: mean decrease in Gini index for each variable, relative to the largest. Thal, Ca, ChestPain most important.

### [S6.25] Bagging — the independence caveat
- Same boxed formula as [S6.20], $\operatorname{Var}(\frac1B\sum V_i)=\sigma^2/B$, but the word **independent** is
  underlined in red.
- Point: bagged trees are **not independent** — they are fit on overlapping bootstrap samples of the same data, and
  if there is one strong predictor, most trees use it for the top split → trees are similar → predictions are
  **highly correlated** → averaging correlated quantities does not reduce variance as much as $\sigma^2/B$.

### [S6.26] Bagged trees are correlated (11 bootstrap trees)
- Grid: **Original Tree** ($x.1<0.395$) plus bootstrap trees b = 1 … 11. Root splits:
  b=1: $x.1<0.555$; b=2: $x.2<0.205$; b=3: $x.2<0.285$; b=4: $x.3<0.985$; b=5: $x.4<-1.36$;
  **b=6: $x.1<0.395$; b=7: $x.1<0.395$**; b=8: $x.3<0.985$; **b=9: $x.1<0.395$; b=10: $x.1<0.555$; b=11: $x.1<0.555$**.
- The trees whose root split is on **$x.1$** (b = 1, 6, 7, 9, 10, 11) are **outlined in red boxes**: more than half the
  bootstrap trees split first on the same strong predictor $x.1$, often at the same cutpoint, so they look alike.
- Takeaway: the bagged trees are **positively correlated**; the "independent" assumption behind $\sigma^2/B$ fails.

---

## Random forests [S6.27–S6.30]

### [S6.27] "What does the problem really look like?" — variance of an average of correlated variables
- Boxed: "**Given a set of $B$ random variables, $V_1,\dots,V_B$, each with variance $\sigma^2$ and positive pairwise
  correlation $\rho$,**" (the correlation phrase is underlined in red)
  $$\operatorname{Var}\!\left(\frac{1}{B}\sum_{i=1}^{B}V_i\right)=\rho\,\sigma^2+\frac{1-\rho}{B}\,\sigma^2 .$$
  - The term **$\rho\sigma^2$** is boxed in red: it **does not shrink as $B$ grows**. Increasing $B$ only kills the
    second term $\frac{1-\rho}{B}\sigma^2$.
  - So with highly correlated trees ($\rho$ large) averaging helps little. To reduce variance further we must reduce
    the correlation $\rho$ between trees → random forests.
  - Special cases: $\rho=0$ → $\sigma^2/B$ (bagging ideal, [S6.20]); $\rho=1$ → $\sigma^2$ (no reduction at all).
  - Derivation (for reference): $\operatorname{Var}(\bar V)=\frac{1}{B^2}\big[B\sigma^2+B(B-1)\rho\sigma^2\big]
    =\frac{\sigma^2}{B}+\frac{B-1}{B}\rho\sigma^2=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$.

### [S6.28] Random forests!
- Header: "**Random forests!**   $m < p$    Typically, $m \le \sqrt{p}$" (picture of a forest).
- Definition (ISLR): as in bagging, build many decision trees on bootstrapped training samples; but **each time a split
  in a tree is considered, a random sample of $m$ predictors is chosen as split candidates from the full set of $p$
  predictors**; the split may use only one of those $m$. A fresh sample of $m$ predictors is taken **at each split**.
  - $p$ = total number of predictors; $m$ = number of predictors randomly sampled as candidates at each split
    (`mtry` in R/tidymodels).
  - Typically $m\approx\sqrt{p}$ for classification (e.g. Heart: $p=13$ → $m=4$); ISLR also uses $m=p/3$ for regression.
  - $m = p$ → random forest **is** bagging (bagging is the special case $m=p$).
- Why it works: in bagging a strong predictor dominates the top split of most trees → correlated trees. In a random
  forest, on average $(p-m)/p$ of the splits will not even consider the strong predictor, so other predictors get a
  chance → trees are **decorrelated** → lower $\rho$ → averaging reduces variance more → more reliable, lower test error.
- Small $m$ is especially helpful when there are many correlated predictors.
- Like bagging, RF does not overfit as $B$ (number of trees) increases; use $B$ large enough for the error to settle.

### [S6.29] Random forests vs. bagging — effect of $m$ (ISLR Fig. 8.10, gene-expression data)
- Data (ISLR): high-dimensional gene expression data, $p=500$ genes (predictors), 15 classes (normal or one of 14
  cancer types).
- Plot: **Test Classification Error** (y, ~0.2–0.5) vs **Number of Trees** (x, 0–500), three curves:
  - **$m=p$** (orange, = bagging): settles ≈ 0.24–0.25.
  - **$m=p/2$** (blue): settles ≈ 0.25.
  - **$m=\sqrt p$** (green): lowest, settles ≈ 0.20–0.21.
- All curves drop sharply in the first ~50 trees and then flatten (no overfitting as trees increase).
- Takeaway: **random forests ($m<p$) give an improvement over bagging ($m=p$)**; $m=\sqrt p$ best here.
  (ISLR: a single classification tree has an error rate of 45.7% on these data.)

### [S6.30] Random forests vs. bagging — test and OOB error (ISLR Fig. 8.8, Heart data)
- Plot: **Error** (y, 0.10–0.30) vs **Number of Trees** $B$ (x, 0–300), four curves:
  - **Test: Bagging** (black): ≈ 0.245–0.255.
  - **Test: RandomForest** (orange, $m=\sqrt p$): ≈ 0.22 (lower than bagging).
  - **OOB: Bagging** (green): ≈ 0.18–0.20.
  - **OOB: RandomForest** (blue): ≈ 0.16–0.17.
  - **Dashed horizontal line** at ≈ 0.255 = test error of a **single classification tree**.
- Takeaways: (1) both ensembles beat a single tree; (2) RF beats bagging (both test and OOB); (3) OOB error is a
  usable estimate of test error (here, by chance, considerably lower than the test error); (4) error stabilizes after
  ~100 trees; more trees do not hurt.

---

## Boosting [S6.31–S6.34]

### [S6.31] Single tree vs bagging vs boosting (schematic)
- **Single decision tree iteration: All samples** — all five observations $(X_1,y_1),\dots,(X_5,y_5)$ (pink) feed one
  Decision Tree.
- **Bagging: Parallel tree growing with subsamples** — three different (bootstrap) subsamples, e.g.
  {(X1,y1),(X3,y3),(X4,y4)}, {(X2,y2),(X3,y3),(X5,y5)}, {(X1,y1),(X4,y4),(X5,y5)}, each grows its own tree
  (Decision Tree 1, 2, 3) **independently / in parallel**.
- **Boosting: Sequential tree growing with weighted samples** — all five observations feed Decision Tree 1; then the
  observations are re-weighted (green = well predicted / down-weighted, dark red = poorly predicted / emphasized), e.g.
  X1, X3 green before Tree 2; X2, X5 green before Tree 3; arrows show each tree depends on the previous one
  (**sequential**).
- Key contrast: bagging fits trees independently on bootstrap samples and averages; boosting fits trees **sequentially**,
  each one using information from previously grown trees, and does **not** use bootstrap sampling (each tree is fit on a
  modified version of the original data — the residuals).

### [S6.32] Algorithm 8.2 — Boosting for Regression Trees (with slide annotations)
1. Set $\hat f(x)=0$ and $r_i=y_i$ for all $i$ in the training set.
2. For $b=1,2,\dots,B$, repeat:
   - (a) Fit a tree $\hat f^{b}$ with $d$ splits ($d+1$ terminal nodes) to the training data $(X, r)$.
   - (b) Update $\hat f$ by adding in a shrunken version of the new tree:
     $$\hat f(x)\leftarrow \hat f(x)+\lambda\,\hat f^{b}(x). \qquad (8.10)$$
   - (c) Update the residuals,
     $$r_i\leftarrow r_i-\lambda\,\hat f^{b}(x_i). \qquad (8.11)$$
3. Output the boosted model,
   $$\hat f(x)=\sum_{b=1}^{B}\lambda\,\hat f^{b}(x). \qquad (8.12)$$
- Slide annotations:
  - $B$ (purple box): "**not to be confused with the number of bootstrap samples**" — here $B$ = number of trees /
    boosting iterations (and, unlike bagging/RF, boosting **can overfit if $B$ is too large**, though slowly).
  - "$d$ splits ($d+1$ terminal nodes)" (green box): "**Each tree is rather small: learn slowly**".
  - $(X, r)$ (red box): trees are fit to the **current residuals $r$**, not to $y$.
  - (8.10) (blue box): "**add new decision tree into the final model**".
  - (8.11) (red box): "**sequentially build tree to fit the residual: learn where it does not perform well**".
  - $\lambda$ (orange boxes): "**shrinkage parameter $\lambda$ controls the learning speed**".
- Idea: unlike fitting one large tree (fitting the data hard, overfitting), boosting **learns slowly**: given the current
  model, fit a small tree to its residuals, add a shrunken version of it, update the residuals; each new tree improves
  $\hat f$ in areas where it does not perform well. Trees can be very small (a few terminal nodes); $d$ is a parameter.

### [S6.33] Tuning parameters for boosted trees
- **Number of trees, $B$.** Unlike bagging and RF, boosting **can overfit if $B$ is too large** (overfitting tends to
  occur slowly); use **cross-validation** to select $B$.
- **Shrinkage parameter, $\lambda$** (small positive number; typical values 0.01 or 0.001; the **learning rate**).
  Controls the rate at which boosting learns. Very small $\lambda$ can require a very large $B$ to achieve good
  performance. (tidymodels: `learn_rate`.)
- **Number of splits allowed per tree, $d$** — controls the complexity of the boosted ensemble (the **interaction
  depth**). Often $d=1$ works well: each tree is a **stump** (single split) and the boosted ensemble is an **additive
  model** (each term involves a single variable). More generally $d$ splits can involve at most $d$ variables, so $d$ is
  the interaction depth. (tidymodels: `tree_depth`.)
- Directions: $B\uparrow$ → lower training error, eventually overfitting; $\lambda\uparrow$ → faster learning, needs fewer
  trees, more risk of overfitting; $d\uparrow$ → more complex trees, captures interactions, more variance.

### [S6.34] Boosting vs random forest (ISLR Fig. 8.11, gene-expression data)
- Plot: **Test Classification Error** (y, 0.05–0.25) vs **Number of Trees** (x, 0–5000), three curves:
  - **Boosting: depth=1** (orange, stumps): starts ≈ 0.245, drops slowly, best overall ≈ **0.08** after ~1300+ trees.
  - **Boosting: depth=2** (blue): drops faster at first, settles ≈ **0.10**.
  - **RandomForest: $m=\sqrt p$** (green): drops quickly to ≈ 0.14 by ~100 trees, settles ≈ **0.13**.
- Takeaways (ISLR): with $\lambda=0.01$, depth-1 trees (stumps) slightly outperform depth-2 trees, and **both boosted
  models outperform the random forest** (though SEs ≈ 0.02 so differences are not significant). Boosting's error
  decreases slowly because it learns slowly; smaller trees can suffice because each tree accounts for what earlier trees
  missed. (ISLR: single tree test error 24% here.)

---

## Summary [S6.35–S6.36]

### [S6.35] In summary
- **Bagging** and **Boosting** (boxed together): ideas that "**work more generally for a wide range of statistical
  learning procedures**" and "**especially well for high-variance, low-bias procedures, such as trees**".
- Arrow from Bagging → **Random forests** (a modification of bagging for trees): "**simpler to train and tune, compared
  with Boosting**" (RF essentially only needs $m$; boosting needs $B$, $\lambda$, $d$ tuned jointly and can overfit in $B$).

### [S6.36] What models could you fit now?
- **Regression problem:** Linear regression; Regularized regressions (Ridge, Lasso, Elastic net); Generalized additive
  model; Boosting; Random forest.
- **Classification problem:** Logistic regression; Regularized regressions (Ridge, Lasso, Elastic net); LDA and/or QDA;
  Generalized additive model; Boosting; Random forest.
- (Trees/RF/boosting work for both regression and classification.)

---

## Comparison table (synthesized from S6.20–S6.35)

| | Single tree | Bagging | Random forest | Boosting |
|---|---|---|---|---|
| Training samples | full training set | $B$ bootstrap samples | $B$ bootstrap samples | full data, sequentially re-fit to residuals (no bootstrap) |
| Trees grown | grow large, then prune ($\alpha$ by CV) | deep, unpruned, independent (parallel) | deep, unpruned, independent (parallel) | small ($d$ splits), sequential, each depends on previous |
| Predictors per split | all $p$ | all $p$ ($m=p$) | random subset of $m<p$ (typ. $\sqrt p$), new subset each split | all $p$ |
| Combine | — | average (reg.) / majority vote (class.) | average / majority vote | weighted sum $\sum_b\lambda\hat f^b(x)$ |
| Main effect | interpretable, high variance | reduces variance | reduces variance more (decorrelates trees) | reduces bias (and variance) by learning slowly |
| Overfit as $B\uparrow$? | n/a | no | no | yes (slowly) — choose $B$ by CV |
| Tuning | $\alpha$ (cost complexity), min node size | $B$ (not critical) | $m$ (mtry), $B$, min node size | $B$, $\lambda$, $d$ |
| Interpretability | high | low (use variable importance) | low (variable importance) | low (variable importance) |
| Test error estimate | CV | OOB or CV | OOB or CV | CV |

---

## Likely exam points

- **Regression tree prediction** = mean of training responses in the terminal node; **classification tree** = mode
  (most common class); class proportions in the leaf give predicted probabilities. [S6.8, S6.14]
- Reading a tree: at "$X_j<s$", observations satisfying the condition go **left**. Be able to drop an observation down a
  tree and read off its prediction; be able to sketch the partition of predictor space (rectangles) from a tree and vice
  versa. E.g. Hitters: Years = 3 → 5.11; Years = 6, Hits = 150 → 6.74; Years = 10, Hits = 100 → 6.00. [S6.5–S6.7]
- Number of regions = number of terminal nodes = (number of splits) + 1 for a binary tree.
- **Recursive binary splitting** is **top-down** and **greedy**; it does not guarantee the globally optimal tree;
  minimizing SSR over all partitions is computationally infeasible. [S6.9]
- **Cost-complexity pruning objective:** $\sum_{j=1}^{|T|}\sum_{i:x_i\in R_j}(y_i-\hat y_{R_j})^2+\alpha|T|$;
  $\alpha=0$ → full tree $T_0$; $\alpha\uparrow$ → fewer leaves (simpler tree, more bias, less variance); choose $\alpha$
  by K-fold CV. Know Algorithm 8.1's four steps. [S6.11–S6.12]
- Training error **always decreases** with tree size; CV/test error is U-shaped or flattens — pick the size minimizing CV
  error (Hitters: 3 leaves; Heart: 6 leaves). [S6.13, S6.17]
- **Impurity measures** with $\hat p_{jk}$ = proportion of training obs in region $j$ from class $k$:
  error $E=1-\max_k\hat p_{jk}$; Gini $G=\sum_k\hat p_{jk}(1-\hat p_{jk})$; cross-entropy $D=-\sum_k\hat p_{jk}\log\hat p_{jk}$.
  All are 0 for a pure node, maximal for equal proportions. Gini/entropy preferred for **growing** (more sensitive to node
  purity); error rate preferred for **pruning** when accuracy is the goal. [S6.15–S6.16]
- Why a split can produce two leaves with the **same predicted class**: it increases node purity (lowers Gini/entropy)
  even though it doesn't change the classification error. [S6.17]
- Trees handle **qualitative predictors** directly (split "ChestPain:bc" sends levels b, c left). [S6.17, S6.18]
- **Pros of trees:** easy to explain, mirror human decision-making, graphical, handle categorical predictors.
  **Cons:** overfitting, lower predictive accuracy, non-robust (small data change → very different tree). [S6.18]
- **Bagging** = bootstrap aggregation: fit $B$ deep unpruned trees to $B$ bootstrap samples, average (regression)
  or majority vote (classification): $\hat f_{bag}(x)=\frac1B\sum_b\hat f^{*b}(x)$. Reduces **variance**. Large $B$ does not
  overfit. [S6.20–S6.21]
- $\operatorname{Var}(\bar V)=\sigma^2/B$ for independent $V_i$; with pairwise correlation $\rho$:
  $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$ → the $\rho\sigma^2$ floor doesn't vanish as $B\to\infty$. Bagged trees are
  correlated because strong predictors dominate the top splits. [S6.20, S6.25–S6.27]
- **OOB error:** each observation is OOB for about $1/3$ of trees ($\approx B/3$); predict it with those trees only,
  average/vote, compute error over all $n$ → valid test-error estimate, free (no CV needed); ≈ LOOCV for large $B$.
  $P(\text{obs not in a bootstrap sample}) = (1-1/n)^n\approx e^{-1}\approx 0.368$. [S6.23]
- **Variable importance:** total decrease in RSS (regression) or Gini (classification) from splits on a predictor,
  averaged over all trees (often scaled to max = 100). Heart: Thal, Ca, ChestPain most important. [S6.24]
- **Random forest:** at each split consider only a random subset of $m$ of the $p$ predictors (fresh subset at every
  split); $m=p$ is bagging; typically $m\approx\sqrt p$ (slide: "$m<p$, typically $m\le\sqrt p$"). Decorrelates trees →
  lower variance than bagging. Smaller $m$ helps with many correlated predictors. [S6.28–S6.30]
- **Boosting (Alg. 8.2):** start $\hat f=0$, $r_i=y_i$; for $b=1..B$: fit a tree with $d$ splits to $(X,r)$;
  $\hat f\leftarrow\hat f+\lambda\hat f^b$; $r_i\leftarrow r_i-\lambda\hat f^b(x_i)$; output $\hat f=\sum_b\lambda\hat f^b$.
  Sequential, slow learning, no bootstrap. [S6.32]
- **Boosting tuning parameters:** $B$ (number of trees; **can overfit** → CV), $\lambda$ (shrinkage/learning rate,
  0.01 or 0.001; smaller λ needs larger B), $d$ (splits per tree / interaction depth; $d=1$ stumps → additive model). [S6.33]
- Trap: "$B$" in boosting is the number of trees, not the number of bootstrap samples (boosting uses no bootstrap). [S6.32]
- Trap: increasing the number of trees **never** causes overfitting for bagging/RF, but **can** for boosting.
- Boosting with stumps beat RF in the gene-expression example (0.08 vs 0.13). RF is simpler to train and tune than
  boosting. Bagging/boosting work for many methods, especially high-variance, low-bias ones like trees. [S6.34–S6.35]
- Single tree = interpretable, so-so accuracy; multiple trees = less interpretable, much better accuracy. [S6.3, S6.19]
- tidymodels mapping (from labs): `decision_tree(cost_complexity = , tree_depth = , min_n = )` (engine `"rpart"`),
  `rand_forest(mtry = , trees = , min_n = )` (engine `"ranger"`, `importance = "impurity"`),
  `boost_tree(trees = , learn_rate = , tree_depth = , mtry = , min_n = )` (engine `"xgboost"`); `bag_tree()` for bagging
  (or `rand_forest(mtry = p)`).

## Terms

trees and tree-based methods; decision tree; regression tree; classification tree; parametric method; linear regression;
least squares; logistic regression; LDA; QDA; subset selection; regularization methods; generalized additive model (GAM);
training/test; bias-variance tradeoff; cross-validation; bootstrap; model complexity; flexibility; interpretation;
inference; predictive power; single tree; multiple trees; ensemble; Hitters data; Years; Hits; log salary; internal node;
terminal node; leaf; branch; split; cutpoint $s$; predictor space; region $R_j$; non-overlapping regions; rectangles/boxes;
region mean $\hat y_{R_j}$; region mode; SSR / RSS; recursive binary splitting; top-down; greedy approach; first split;
second split; stopping criterion; minimum node size; pruning; cost complexity pruning; weakest link pruning; subtree
$T\subseteq T_0$; $|T|$ number of terminal nodes; tuning parameter $\alpha$; tree complexity vs fit; unpruned tree;
pruned tree; Algorithm 8.1; K-fold cross-validation; mean squared error; tree size; training error; CV error; test error;
standard error bars; Heart data; AHD; Thal; Ca; ChestPain; MaxHR; RestBP; Chol; Sex; Slope; Age; Oldpeak; RestECG; ExAng;
Fbs; qualitative predictor split; classification error rate $E=1-\max_k\hat p_{jk}$; $\hat p_{jk}$ class proportion;
Gini index; node purity; cross-entropy; deviance; impurity; pros and cons; overfitting; non-robust; high variance;
bagging; bootstrap aggregation; variance of the average $\sigma^2/B$; independent random variables; bootstrap sample
$Z^{*b}$; sampling with replacement; $\hat f^{*b}$; $\hat f_{bag}$; average; majority vote; mode; number of bootstrap
samples $B$; out-of-bag (OOB) observations; OOB error estimation; OOB prediction; ~B/3 trees; two-thirds; $e^{-1}$;
LOOCV equivalence; variable importance plot; mean decrease in Gini; mean decrease in RSS; correlated trees; pairwise
correlation $\rho$; $\rho\sigma^2+\frac{1-\rho}{B}\sigma^2$; random forest; $m$ predictors per split; $m<p$; $m\le\sqrt p$;
$m=p/2$; $m=p/3$; mtry; decorrelating trees; gene expression data; test classification error; number of trees;
boosting; sequential tree growing; weighted samples; parallel tree growing; subsamples; Algorithm 8.2; residuals $r_i$;
$d$ splits; $d+1$ terminal nodes; shrinkage parameter $\lambda$; learning rate; learn slowly; boosted model
$\sum\lambda\hat f^b$; tuning parameters for boosted trees; number of trees $B$; interaction depth; stump; additive model;
depth=1; depth=2; regularized regressions; ridge; lasso; elastic net; `decision_tree()`; `cost_complexity`; `tree_depth`;
`min_n`; `rand_forest()`; `trees`; `bag_tree()`; `boost_tree()`; `learn_rate`; rpart; ranger; xgboost.
