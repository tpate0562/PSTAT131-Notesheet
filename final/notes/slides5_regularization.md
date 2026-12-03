# Slide Set 5 — Regularization Methods

- **Source:** `source/slides/Slide Set 5 - Regularization.pdf`
- **What it is:** PSTAT 131/231 lecture slides, Week 7 (post-midterm). Title slide reads "Regularization Methods". Image-only PDF; every page rendered to `work/render/slides5/pNNN.png` and inspected visually. Several slides are StatQuest-style "Size vs Weight" cartoons explaining ridge regression.
- **Page count:** 33 slides.
- **Main topics:**
  - Why alternatives to least squares: prediction accuracy (variance explodes when $p$ is close to $n$) and model interpretability (feature selection).
  - Two alternative approaches: subset selection and regularization (shrinkage).
  - Ridge regression: penalized SSR with $\lambda\sum\beta_j^2$, intuition with two data points, bias–variance trade-off, effect of $\lambda$.
  - Lasso: $\lambda\sum|\beta_j|$ penalty, shrinks coefficients exactly to zero (variable selection); constrained-form geometry (diamond vs circle).
  - Ridge vs lasso comparisons, elastic net, choosing $\lambda$ by cross-validation; standardizing predictors.

Tag convention: `[S5.n]` = Slide Set 5, slide (PDF page) n.

---

## 1. Motivation (slides 1–6)

### [S5.1] Title slide
- "Regularization Methods", PSTAT 131/231.

### [S5.2] Alternative fitting procedures — why?
- Why consider alternatives to ordinary least squares (OLS) for the linear model?
  1. **Prediction accuracy.**
  2. **Model interpretability.**

### [S5.3] Prediction accuracy
- **Assume** the true model is linear:
$$y_0 = f(\mathbf{x}_0) + \varepsilon = \beta_0 + \beta_1 x_{01} + \dots + \beta_p x_{0p} + \varepsilon.$$
  - $\mathbf{x}_0 = (x_{01},\dots,x_{0p})$ = a new (test) predictor vector; $y_0$ = its response; $\varepsilon$ = irreducible noise with mean 0.
- **Bias–variance decomposition of the expected test MSE at $\mathbf{x}_0$:**
$$E\Big[\big(y_0 - \hat f(\mathbf{x}_0)\big)^2\Big] = \underbrace{\text{Var}\big(\hat f(\mathbf{x}_0)\big)}_{\text{can be very large}} + \underbrace{\Big[\text{Bias}\big(\hat f(\mathbf{x}_0)\big)\Big]^2}_{=\,0} + \text{Var}(\varepsilon).$$
  - For least squares when the true model is linear, **bias = 0** (OLS is unbiased), but the **variance can be very large** — especially when the number of predictors $p$ is close to the number of observations $n$ (and infinite/undefined when $p > n$: no unique least-squares solution).
- **Plots (simulated, $n = 20$ observations), x-axis = Number of Variables (1 to ~19):**
  - **Left — Training MSE** (y, 0 to ~0.9): decreases steadily (roughly linearly) from ≈ 0.93 with 1 variable to **0** with ~19 variables (with $p+1 = n$ parameters the fit interpolates the data).
  - **Right — Test MSE** (y on a **log scale**: 1, 5, 50, 500): increases slowly at first (≈ 1 → ≈ 2 by 10 variables), then grows rapidly (≈ 5 at 15, ≈ 50 at 18) and explodes (> 500) as $p \to n$.
  - Takeaway: adding (irrelevant) variables always lowers training MSE but can make test MSE enormous — the variance term blows up. Reducing variance (at the cost of a little bias) can improve prediction accuracy.

### [S5.4] Feature selection vs. interpretability
- Linear model: $Y = \beta_0 + \beta_1 X_1 + \dots + \beta_p X_p + \varepsilon$.
- (Point made orally / ISLR §6: often many of the $X_j$ are irrelevant; including them adds complexity. Setting their coefficients to zero — **feature (variable) selection** — gives a simpler, more **interpretable** model. OLS essentially never produces coefficients exactly equal to zero.)

### [S5.5] Alternative approaches
- **Subset selection** (identify a subset of the $p$ predictors believed related to the response; fit OLS on the reduced set — e.g., best subset, forward/backward stepwise).
- **Regularization** (fit a model with all $p$ predictors but *shrink* the coefficient estimates; also called shrinkage).

### [S5.6] Regularization
- **Shrink the coefficient estimates toward zero (relative to least squares).**
- Two main types:
  - **Lasso** — **can shrink estimates *to* zero** (exactly zero → variable selection).
  - **Ridge** — shrinks toward zero but (generally) not exactly to zero.

---

## 2. Ridge regression intuition: Size vs Weight cartoon (slides 7–12)

### [S5.7] Least-squares line for Size vs Weight
- Left: scatter of 8 mice(?) points — **Size** (y) vs **Weight** (x), positively related.
- Right: least-squares fitted line **$\text{Size} = 0.9 + 0.75 \times \text{Weight}$**, with dotted vertical residuals from each (faded) point to the line. Least squares minimizes the sum of squared residuals.

### [S5.8] But what if we only have two measurements?
- Left: the least-squares line through the full data (8 points with residuals).
- Right: **"But what if we only have two measurements?"** — only 2 red points (Size vs Weight).

### [S5.9] Least squares on two points overfits
- The least-squares **"New Line"** (red) passes exactly through both points: **"Since the New Line overlaps the two data points, the minimum sum of squared residuals = 0."**
- Zero training error, but the line is steep — fit entirely to two points.

### [S5.10] Compare with the original data
- Red line (fit to the 2 red points) vs gray **original line** fit to all the **original data** (green points).
- The red (two-point) line is much steeper than the original line; on the green points (≈ new/test data) its residuals would be large → **high variance / overfitting** (training SSR = 0 but large test error).

### [S5.11] Ridge line: a little bias for a lot less variance
- Left: with the same 2 red points, a **blue line** (the ridge regression line) is less steep than the pink least-squares line; it does **not** pass exactly through the red points (small residuals → some bias on training data).
- Right: on the green (original/test) data, the blue line's residuals (dotted) are overall **smaller** than those of the steep pink line.
- Takeaway: by introducing a small amount of **bias** (not fitting the training data perfectly), ridge regression gets a large drop in **variance**, so it predicts new data better.

### [S5.12] Least squares vs ridge regression objective
- **Least squares** minimizes the **sum of squared residuals**:
$$\text{SSR} = \sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}\Big)^2.$$
  "When Least Squares determines values for the parameters in this equation ($\text{Size} = \text{y-axis intercept} + \text{slope} \times \text{Weight}$) … it minimizes the sum of the squared residuals."
- **Ridge regression** minimizes:
$$\boxed{\text{SSR} + \lambda\sum_{j=1}^{p}\beta_j^2 = \sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}\Big)^2 + \lambda\sum_{j=1}^{p}\beta_j^2}$$
  - **$\lambda \ge 0$ is the tuning parameter** (boxed in red on the slide).
  - "In contrast, when Ridge Regression determines values for the parameters … it minimizes **the sum of the squared residuals + $\lambda \times$ the slope$^2$**."
  - $\lambda\sum_{j}\beta_j^2$ = **ridge (shrinkage / $\ell_2$) penalty**; note the intercept $\beta_0$ is **not** penalized (sum starts at $j=1$).
  - $y_i$ = response of obs $i$; $x_{ij}$ = value of predictor $j$ for obs $i$; $n$ = # observations; $p$ = # predictors.

---

## 3. Ridge regression: penalty, coefficient paths, bias–variance (slides 13–16)

### [S5.13] The shrinkage penalty
- Ridge objective again:
$$\text{SSR} + \lambda\sum_{j=1}^{p}\beta_j^2 = \sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}\Big)^2 + \underbrace{\lambda\sum_{j=1}^{p}\beta_j^2}_{\text{shrinkage penalty}}.$$
- The boxed term $\lambda\sum_{j=1}^{p}\beta_j^2$ is labeled **"shrinkage penalty"**: it is small when $\beta_1, \dots, \beta_p$ are close to zero, so it has the effect of **shrinking** the estimates of $\beta_j$ toward zero.
- Second line: the same objective written in braces, $\Big\{\sum_{i=1}^n\big(y_i - \beta_0 - \sum_{j=1}^p\beta_jx_{ij}\big)^2 + \lambda\,\cancel{\sum_{j=1}^p}\,\beta_j^2\Big\}$, with **only the summation sign $\sum_{j=1}^p$ of the penalty crossed out** by a red X (the $\lambda$ and $\beta_j^2$ remain). The slide gives no caption. Most likely reading: with a single predictor (the Size-vs-Weight cartoon), the penalty sum collapses to one term, $\lambda\beta_1^2$ = "$\lambda \times$ the slope$^2$" from [S5.12]. [Uncertain; an alternative reading is a reminder that the penalty covers only the slopes $\beta_1,\dots,\beta_p$. Either way, the standard ISLR point holds: the shrinkage penalty is applied to $\beta_1,\dots,\beta_p$ but **not** to the intercept $\beta_0$.]
- Two criteria balanced: (1) fit the data well (small SSR); (2) keep coefficients small (small penalty). $\lambda$ controls the relative impact.
- $\lambda = 0$: penalty has no effect → ridge = least squares. $\lambda \to \infty$: penalty dominates → all $\hat\beta_j^R \to 0$ (model with only the intercept, $\hat\beta_0 = \bar y$ if predictors are centered).
- Ridge produces a different set of coefficient estimates $\hat\beta_\lambda^R$ for each value of $\lambda$; selecting a good $\lambda$ is critical (done by cross-validation).

### [S5.14] Ridge coefficient paths (ISLR Fig. 6.4, Credit data)
- **Left plot:** Standardized Coefficients (y, ≈ −300 to 400) vs **$\lambda$** (x, log scale, $10^{-2}$ to $10^{4}$+). Each curve is one predictor's ridge coefficient as a function of $\lambda$. Highlighted (ISLR Credit data: income = black solid, limit = red dashed, rating = blue dotted, student = orange dash-dot; other predictors gray):
  - At small $\lambda$ (≈ least squares): limit ≈ 440, rating ≈ 180, student ≈ 125, income ≈ −270; gray curves near 0.
  - As $\lambda$ increases, all coefficients shrink toward 0; by $\lambda \approx 10^4$ all are ≈ 0.
  - The shrinkage is **not monotone for every coefficient**: rating (blue) first *increases* to ≈ 280 near $\lambda \approx 10$ before shrinking; income (black) goes from −270 up through 0 to slightly positive (≈ +20 around $\lambda \approx 10^3$) before going to 0.
  - Coefficients approach zero but **never become exactly zero** (ridge does not do variable selection).
- **Right plot:** the same coefficients vs **$\|\hat\beta_\lambda^R\|_2 / \|\hat\beta\|_2$** (x from 0 to 1), where $\|\beta\|_2 = \sqrt{\sum_{j=1}^p\beta_j^2}$ is the **$\ell_2$ norm** and $\hat\beta$ is the least-squares estimate.
  - x = 1 ↔ $\lambda = 0$ (ridge = least squares); x = 0 ↔ $\lambda = \infty$ (all coefficients 0). So the right plot is the left plot mirrored: moving right = less shrinkage.
  - The ratio measures **how much the ridge estimates have been shrunk toward zero**: small ratio = heavily shrunk.

### [S5.15] How does ridge regression improve? — the $\lambda$ axis
- A number line for $\lambda$ from **0** to **$\infty$**:
  - $\lambda = 0$ end: **Low Bias, High Variance** (least squares).
  - $\lambda \to \infty$ end: **High Bias, Low Variance** (coefficients shrunk to zero, close to a constant model).
- **As $\lambda$ increases: flexibility ↓, variance ↓, bias ↑.** Ridge improves over least squares through the **bias–variance trade-off**: a small increase in bias buys a large decrease in variance.

### [S5.16] Bias–variance as a function of $\lambda$ (ISLR Fig. 6.5, simulated: $n = 50$, $p = 45$, all coefficients nonzero)
- Same "Low Bias/High Variance ← $\lambda$ → High Bias/Low Variance" arrow on top.
- **Left plot:** Mean Squared Error (0–60) vs **$\lambda$** (log scale, $10^{-1}$ to $10^{3}$+):
  - **Black = squared bias:** ≈ 0 for small $\lambda$, rises sharply after $\lambda \approx 10$ to ≈ 33 for large $\lambda$.
  - **Green = variance:** ≈ 22 at small $\lambda$, decreases to ≈ 0 as $\lambda$ grows.
  - **Purple/pink = test MSE** (= bias$^2$ + variance + Var($\varepsilon$)): ≈ 47 at small $\lambda$ (least squares), U-shaped, **minimum ≈ 36 at $\lambda \approx 30$ (marked ×)**, then rises to ≈ 59 for very large $\lambda$ (null model).
  - **Dashed horizontal line ≈ 25 = minimum possible test MSE** (the irreducible error $\text{Var}(\varepsilon)$).
- **Right plot:** the same curves vs $\|\hat\beta_\lambda^R\|_2/\|\hat\beta\|_2$ (0 to 1; mirrored): squared bias high (≈ 33) at ratio 0 and drops to 0 by ≈ 0.4; variance increases from 0 to ≈ 23 at ratio 1; test MSE ≈ 59 at 0, minimum ≈ 36 at ratio ≈ 0.18–0.2 (×), ≈ 47 at ratio 1.
- **Takeaway:** least squares ($\lambda = 0$) has zero bias but high variance; a moderate $\lambda$ reduces variance a lot with little bias increase → lower test MSE. Too large $\lambda$ → underfitting (bias dominates).

---

## 4. Lasso intuition: Size vs Weight cartoon (slides 17–20)

### [S5.17] Lasso vs ridge on the two training points
- "To see what makes **Lasso Regression** different from **Ridge Regression**, let's go back to the two sample **Training Data**."
- Lasso minimizes **the sum of the squared residuals + $\lambda \times |\text{the slope}|$**.
- Figure: the 2 red training points, the faint pink least-squares line through them, and an orange (lasso) line that is less steep.
- Lasso objective in general:
$$\sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}\Big)^2 + \lambda\sum_{j=1}^{p}|\beta_j| = \text{SSR} + \lambda\sum_{j=1}^p|\beta_j|.$$

### [S5.18] $\lambda = 0$
- **"When $\lambda = 0$, then the Lasso Regression Line will be the same as the Least Squares Line…"** — the orange line coincides with the line through both red points.

### [S5.19] $\lambda$ increasing
- **"As $\lambda$ increases in value, the slope gets smaller…"** — with **SSR + 10 × |the slope|** the orange line is much flatter than the least-squares line.

### [S5.20] $\lambda$ large: slope exactly 0
- **"…until the slope = 0."** — with **SSR + 10000 × |the slope|**, the orange line is **horizontal** (slope exactly 0; the prediction is just the intercept ≈ mean Size).
- Key difference from ridge: **lasso can shrink a coefficient all the way to exactly 0** for a finite (large enough) $\lambda$; ridge only makes it asymptotically close to 0.

---

## 5. Lasso: formula, coefficient paths, bias–variance (slides 21–24)

### [S5.21] Lasso objective
$$\boxed{\text{SSR} + \lambda\sum_{j=1}^{p}|\beta_j| = \sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_j x_{ij}\Big)^2 + \lambda\sum_{j=1}^{p}|\beta_j|}$$
- **$\lambda \ge 0$ = tuning parameter** (boxed in red).
- Lasso = **L**east **A**bsolute **S**hrinkage and **S**election **O**perator. Penalty $\lambda\sum_j|\beta_j|$ = **$\ell_1$ penalty**; intercept not penalized.

### [S5.22] Lasso vs. ridge — the only difference is the penalty
- Lasso: $\text{SSR} + \lambda\sum_{j=1}^p|\beta_j|$ — boxed penalty term $\sum_{j=1}^p|\beta_j| = \|\beta\|_1$ (the **$\ell_1$ norm**, annotated "$\|\beta\|_1$").
- Ridge: $\text{SSR} + \lambda\sum_{j=1}^p\beta_j^2$ — boxed penalty term $\lambda\sum_{j=1}^p\beta_j^2$ (squared **$\ell_2$ norm**, $\|\beta\|_2^2$).
- Same loss (SSR), different penalty: $\ell_1$ (absolute values) vs $\ell_2$ (squares).
- Because of the absolute value, the $\ell_1$ penalty forces some coefficients to be **exactly zero** when $\lambda$ is large enough → lasso performs **variable selection** and yields **sparse** models (involving only a subset of the variables), which are easier to interpret.

### [S5.23] Tuning lambda for lasso (lasso coefficient paths, ISLR Fig. 6.6, Credit data)
- **Left plot:** Standardized Coefficients (≈ −250 to 430) vs **$\lambda$** (log scale, 20 to ≈ 8000). Same color code as ridge (limit red dashed, rating blue dotted, student orange dash-dot, income black solid; others gray).
  - At $\lambda = 20$: limit ≈ 430, rating ≈ 180, student ≈ 125, income ≈ −250.
  - As $\lambda$ increases, coefficients shrink and **hit exactly zero one by one**: gray predictors reach 0 by $\lambda \approx 400$; income (black) hits 0 at $\lambda \approx 1000$; limit and student hit 0 at $\lambda \approx 2000$–2200; rating (blue) is the last nonzero predictor (it increases to ≈ 310 around $\lambda \approx 400$, ≈ 280 until ≈ 2000, then drops to 0 at $\lambda \approx 7000$).
  - For very large $\lambda$ the lasso gives the **null model** (all coefficients 0).
- **Right plot:** coefficients vs **$\|\hat\beta_\lambda^L\|_1 / \|\hat\beta\|_1$** (0 to 1), where $\|\beta\|_1 = \sum_j|\beta_j|$.
  - At 0: all zero. First **rating** enters (rising steeply to ≈ 280 by 0.27), then **student and limit** enter at ≈ 0.27, then **income** at ≈ 0.37; the gray variables enter only near 0.75+. At 1: least-squares values.
  - Depending on $\lambda$ (or the ratio) the lasso can produce a model with any number of variables — "**variable selection**" happens along the path.
- Ridge paths (slide 14) are smooth and never exactly 0; lasso paths are piecewise linear in the ratio and hit 0 exactly.

### [S5.24] How does lasso improve vs. OLS?
- Same $\lambda$ number line: **$\lambda = 0$: Low Bias, High Variance** (lasso = OLS) ↔ **$\lambda \to \infty$: High Bias, Low Variance** (all coefficients 0).
- Lasso improves over OLS through the same bias–variance trade-off as ridge **plus** variable selection (more interpretable model).

---

## 6. Constrained formulations and geometry (slides 25–27)

### [S5.25] Another formulation of ridge & lasso (budget / constraint form)
- **Ridge:**
$$\min_{\beta_0,\beta_1,\dots,\beta_p}\left\{\sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^p\beta_j x_{ij}\Big)^2\right\} \quad\text{subject to}\quad \sum_{j=1}^p\beta_j^2 \le s$$
  — "**A budget $s$ for how large $\sum_{j=1}^p\beta_j^2$ can be.**"
- **Lasso:**
$$\min_{\beta_0,\beta_1,\dots,\beta_p}\left\{\sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^p\beta_j x_{ij}\Big)^2\right\} \quad\text{subject to}\quad \sum_{j=1}^p|\beta_j| \le s$$
  — "**A budget $s$ for how large $\sum_{j=1}^p|\beta_j|$ can be.**"
- For every $\lambda$ in the penalized form there is a budget $s$ giving the same solution (Lagrangian duality). **Large $\lambda$ ↔ small $s$** (tight budget, heavy shrinkage); **$\lambda = 0$ ↔ $s$ large enough to contain the least-squares solution** (no shrinkage).

### [S5.26] Geometry: why lasso gives exact zeros (ISLR Fig. 6.7, $p = 2$)
- Two panels in the $(\beta_1, \beta_2)$ plane:
  - $\hat\beta$ (black dot) = **RSS (least squares) coefficients**; red ellipses = **contours of RSS as it moves away from the minimum** (each ellipse = set of $\beta$ with the same RSS).
  - Cyan region = **the penalty term (budget) shown as a constraint region**.
- **LASSO (left):** constraint $|\beta_1| + |\beta_2| \le s$ is a **diamond** (square rotated 45°) with **corners on the axes**. The solution (red dot, "**the lasso coefficients**") is where the smallest RSS ellipse first touches the diamond — here at the **corner on the $\beta_2$-axis**, so **$\hat\beta_1 = 0$**.
  $$\min_{\beta_0,\beta_1,\beta_2}\sum_{i=1}^n(y_i - \beta_0 - \beta_1x_{i1} - \beta_2x_{i2})^2 \ \text{ subject to } |\beta_1| + |\beta_2| \le s$$
- **RIDGE REGRESSION (right):** constraint $\beta_1^2 + \beta_2^2 \le s$ is a **circle (disk)** with no corners. The ellipse touches the circle at a point (red dot, "**the ridge regression coefficients**") that is generally **not on an axis**, so both coefficients are nonzero (just shrunk).
  $$\min_{\beta_0,\beta_1,\beta_2}\sum_{i=1}^n(y_i - \beta_0 - \beta_1x_{i1} - \beta_2x_{i2})^2 \ \text{ subject to } \beta_1^2 + \beta_2^2 \le s$$
- **Takeaway:** the $\ell_1$ constraint region has sharp corners on the axes, so the RSS contours often hit it at a corner → some coefficients exactly 0 (sparsity). In higher dimensions the $\ell_1$ ball (polytope) has many corners/edges → many coefficients can be 0 simultaneously. If $s$ is large enough to contain $\hat\beta$, both give the least-squares solution.

### [S5.27] Lasso and best subset selection
- **Lasso (constraint form):** $\min_{\beta}\left\{\sum_{i=1}^n\big(y_i - \beta_0 - \sum_{j=1}^p\beta_jx_{ij}\big)^2\right\}$ subject to $\sum_{j=1}^p|\beta_j| \le s$ — *a budget $s$ for how large $\sum_{j=1}^p|\beta_j|$ can be.*
- **Best subset selection (constraint form):**
$$\min_{\beta_0,\beta_1,\dots,\beta_p}\left\{\sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^p\beta_jx_{ij}\Big)^2\right\}\quad\text{subject to}\quad\sum_{j=1}^p I(\beta_j \ne 0) \le s$$
  — "**A budget $s$ on the number of non-zero coefficients.**" ($I(\beta_j \ne 0)$ = 1 if $\beta_j \ne 0$, else 0; this is the "$\ell_0$ norm".)
- Best subset with budget $s$ = the best model using at most $s$ predictors; computationally infeasible for large $p$ (must search $2^p$ subsets, non-convex). The lasso replaces the count of nonzero coefficients by the convex $\ell_1$ norm → a **computationally feasible relaxation of best subset selection** that still performs variable selection.

---

## 7. Lasso vs ridge comparison (slide 28)

### [S5.28] Lasso vs ridge regression
| | **Lasso** | **Ridge regression** |
|---|---|---|
| **Variable selection** | ✓ (can set coefficients exactly to 0) | ✗ (shrinks but keeps all $p$ predictors) |
| **Prediction accuracy** | **Neither will universally dominate the other** | |
| **Computation** | **There are very efficient algorithms for fitting both** (e.g., coordinate descent in `glmnet`, computing the whole path of $\lambda$ at once) | |
- (ISLR guidance) Lasso tends to do better when only a relatively small number of predictors have substantial coefficients (sparse truth); ridge tends to do better when the response depends on many predictors, all with coefficients of roughly similar size. Since the truth is unknown, use **cross-validation** to choose between them.

---

## 8. Elastic net, standardization, R implementation, CV (slides 29–33)

### [S5.29] Elastic net
- "Altogether, **Elastic Net Regression** combines the strengths of **Lasso** and **Ridge Regression**."
- StatQuest form (red box): **the sum of the squared residuals + $\lambda_1 \times (|\text{variable}_1| + \dots + |\text{variable}_X|)$ + $\lambda_2 \times (\text{variable}_1^2 + \dots + \text{variable}_X^2)$** — i.e., SSR + a lasso penalty with its own $\lambda_1$ + a ridge penalty with its own $\lambda_2$ ("variable" here means the coefficient of each variable).
- glmnet / tidymodels parameterization (bottom formula):
$$\boxed{\sum_{i=1}^{n}\Big(y_i - \beta_0 - \sum_{j=1}^{p}\beta_jx_{ij}\Big)^2 + \lambda\Big[(1-\alpha)\,\|\beta\|_2^2/2 + \alpha\,\|\beta\|_1\Big]}$$
  - $\lambda \ge 0$ = overall amount of regularization (**`penalty`** in tidymodels).
  - $\alpha \in [0, 1]$ = mixing proportion of the $\ell_1$ penalty (**`mixture`** in tidymodels): $\alpha = 1$ → lasso; $\alpha = 0$ → ridge (with a factor 1/2); $0 < \alpha < 1$ → elastic net.
  - $\|\beta\|_2^2 = \sum_{j=1}^p\beta_j^2$; $\|\beta\|_1 = \sum_{j=1}^p|\beta_j|$.
  - Equivalent to $\lambda_1 = \lambda\alpha$, $\lambda_2 = \lambda(1-\alpha)/2$.
  - (Note: this $\alpha$ is the glmnet mixing parameter, unrelated to the bootstrap $\alpha$ of Slide Set 4.)

### [S5.30] Standardization
- **Least squares coefficient estimates are *scale equivariant*:**
  - **Multiplying $X_j$ by a constant $c$ → scaling of $\hat\beta_j^{LS}$ by a factor of $1/c$.**
  - **$X_j\hat\beta_j^{LS}$ remains the same, regardless of how $X_j$ is scaled.** (Predictions do not change.)
- **Regularized estimates are *not* scale equivariant:** the penalty $\lambda\sum\beta_j^2$ (or $\lambda\sum|\beta_j|$) treats all coefficients on the same scale, so $X_j\hat\beta_{j,\lambda}^R$ depends on $\lambda$, on the scaling of $X_j$, and even on the scaling of the other predictors (e.g., measuring income in dollars vs thousands of dollars changes the fit).
- Therefore **standardize the predictors before fitting ridge/lasso** so they are all on the same scale:
$$\tilde x_{ij} = \frac{x_{ij}}{\sqrt{\frac1n\sum_{i=1}^{n}(x_{ij} - \bar x_j)^2}}$$
  - $\bar x_j$ = mean of predictor $j$ (written $\bar x$ on the slide); denominator = (population-version) standard deviation of predictor $j$. After this, every predictor has standard deviation 1. (The "Standardized Coefficients" in [S5.14]/[S5.23] are coefficients on standardized predictors.)
  - In tidymodels: `step_normalize(all_predictors())` (centers and scales) in the recipe; `glmnet` also standardizes internally by default.

### [S5.31] Ridge vs. lasso vs. elastic net
- **Lasso:**
  - Good for **irrelevant variables**;
  - **Feature selection**;
  - **Shrinks some (coefficients) all the way down to zero.**
- **Ridge:**
  - Good for **multicollinearity** (correlated predictors: ridge shares the effect among them and stabilizes the estimates);
  - **No feature selection**;
  - **Tends to shrink features by approximately the same amount** (proportional shrinkage).
- **Elastic net:**
  - **Can "solve" limitations of both, while including them as special cases** (ridge: mixture = 0; lasso: mixture = 1). E.g., with correlated predictors the lasso tends to pick one arbitrarily; elastic net tends to keep/drop groups together.
  - **Computationally more expensive (a second hyperparameter)** — must tune both $\lambda$ and $\alpha$ (mixture).

### [S5.32] R implementation (tidymodels / parsnip)
```r
tune_spec <- linear_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet")

en_grid <- grid_regular(penalty(), mixture(), levels = 20)
```
- `linear_reg(penalty =, mixture =)`: parsnip linear regression model specification.
  - **`penalty`** — "A non-negative number representing the total amount of regularization (specific engines only)." = $\lambda$.
  - **`mixture`** — "A number between zero and one (inclusive) denoting the proportion of L1 regularization (i.e. lasso) in the model."
    - **`mixture = 1` specifies a pure lasso model,**
    - **`mixture = 0` specifies a ridge regression model, and**
    - **`0 < mixture < 1` specifies an elastic net model, interpolating lasso and ridge.**
    - "Available for specific engines only."
- `tune()`: placeholder marking the argument as a **tuning parameter** to be chosen by resampling (e.g., `tune_grid()`).
- `set_engine("glmnet")`: fit with the glmnet package (penalized regression via coordinate descent; `lm` engine cannot use penalty).
- `grid_regular(penalty(), mixture(), levels = 20)`: a **regular grid** of candidate values — 20 values of `penalty()` (dials default range $10^{-10}$ to $10^{0}$, equally spaced on the **log10** scale) × 20 values of `mixture()` (0 to 1) = **400 candidate combinations**.
- (Typical continuation, as in Lab 5: build a `workflow()` with a recipe that normalizes predictors, `tune_grid(object, resamples = folds, grid = en_grid)`, `autoplot()`, `select_best(metric = "rmse")`, `finalize_workflow()`, `fit()`/`last_fit()`.)

### [S5.33] Cross-validation
- **Use cross-validation to tune `lambda` (penalty) and `mixture` (find optimal value).**
- I.e., for each grid combination compute the $k$-fold CV estimate of the test error (e.g., RMSE or $R^2$ for regression, accuracy/ROC AUC for classification), choose the combination with the best CV metric, refit on the whole training set, and evaluate once on the test set.

---

## Likely exam points

**Definitions / formulas**
- Bias–variance decomposition: $E[(y_0 - \hat f(\mathbf{x}_0))^2] = \text{Var}(\hat f(\mathbf{x}_0)) + [\text{Bias}(\hat f(\mathbf{x}_0))]^2 + \text{Var}(\varepsilon)$; OLS under a true linear model: bias 0, variance can be very large (esp. $p \approx n$). [S5.3]
- Ridge: minimize $\text{SSR} + \lambda\sum_{j=1}^p\beta_j^2$; lasso: minimize $\text{SSR} + \lambda\sum_{j=1}^p|\beta_j|$; $\lambda \ge 0$ tuning parameter; intercept not penalized. [S5.12, S5.21, S5.22]
- Constraint forms: ridge $\sum\beta_j^2 \le s$, lasso $\sum|\beta_j| \le s$, best subset $\sum I(\beta_j \ne 0) \le s$ (budget $s$). [S5.25, S5.27]
- Elastic net: $\text{SSR} + \lambda[(1-\alpha)\|\beta\|_2^2/2 + \alpha\|\beta\|_1]$; $\alpha$ = `mixture`, $\lambda$ = `penalty`. [S5.29]
- Standardization: $\tilde x_{ij} = x_{ij}/\sqrt{\frac1n\sum_i(x_{ij} - \bar x_j)^2}$. [S5.30]
- $\|\beta\|_1 = \sum|\beta_j|$ ($\ell_1$ norm); $\|\beta\|_2 = \sqrt{\sum\beta_j^2}$ ($\ell_2$ norm).

**"What happens when $\lambda$ …"**
- $\lambda = 0$: ridge/lasso = least squares (low bias, high variance). [S5.15, S5.18]
- $\lambda \uparrow$: coefficients shrink toward 0, flexibility ↓, variance ↓, bias ↑; test MSE is U-shaped in $\lambda$. [S5.15–16]
- $\lambda \to \infty$: all slope coefficients → 0 (null/intercept-only model; high bias, low variance). Lasso reaches exactly 0 at finite $\lambda$; ridge only approaches 0. [S5.20, S5.14, S5.23]
- Large $\lambda$ ↔ small budget $s$.
- Training MSE of OLS decreases to 0 as #variables → $n$, but test MSE explodes. [S5.3]
- Individual ridge coefficients need not shrink monotonically (rating/income curves). [S5.14]
- $\|\hat\beta_\lambda^R\|_2/\|\hat\beta\|_2$ goes from 1 ($\lambda = 0$) to 0 ($\lambda = \infty$). [S5.14]

**Comparisons**
- Lasso: variable selection ✓, sparse, good with many irrelevant variables. Ridge: no selection, good with multicollinearity, shrinks all features by about the same proportion. Prediction accuracy: neither dominates. Computation: both efficient. [S5.28, S5.31]
- Geometry: lasso diamond has corners on axes → exact zeros; ridge circle has no corners → no exact zeros. [S5.26]
- Lasso = convex (feasible) relaxation of best subset selection. [S5.27]
- Elastic net includes both as special cases, but has 2 hyperparameters (more expensive). [S5.31]
- OLS is scale equivariant; ridge/lasso are not → standardize predictors first. [S5.30]

**R**
- `linear_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet")`; `mixture = 0` ridge, `1` lasso, in between elastic net. [S5.32]
- `grid_regular(penalty(), mixture(), levels = 20)` → 20 × 20 = 400 combos; `penalty()` on log10 scale. [S5.32]
- Tune `penalty` and `mixture` by cross-validation. [S5.33]

**Traps**
- Ridge never sets coefficients exactly to 0 (except $\lambda = \infty$); "shrinks toward zero" ≠ "to zero".
- The penalty excludes $\beta_0$.
- `mixture` is the proportion of **L1** (lasso), not L2.
- Forgetting to normalize predictors before regularization changes which variables are shrunk.
- Bigger $\lambda$ = simpler (less flexible) model; smaller $\lambda$ = more flexible (like a higher polynomial degree or a smaller $K$ in KNN).

---

## Terms
regularization; regularization methods; alternative fitting procedures; prediction accuracy; model interpretability; least squares (OLS); bias–variance decomposition; $\text{Var}(\hat f(\mathbf{x}_0))$; $\text{Bias}(\hat f(\mathbf{x}_0))$; $\text{Var}(\varepsilon)$; irreducible error; training MSE; test MSE; number of variables; $p$ close to $n$; feature selection; variable selection; interpretability; subset selection; best subset selection; shrinkage; shrink toward zero; shrink to zero; lasso (least absolute shrinkage and selection operator); ridge regression; sum of squared residuals (SSR); RSS; tuning parameter $\lambda \ge 0$; shrinkage penalty; ridge penalty / $\ell_2$ penalty; lasso penalty / $\ell_1$ penalty; intercept $\beta_0$ not penalized; Size vs Weight example; two measurements / two training points; new line; overfitting; standardized coefficients; coefficient path; $\|\hat\beta_\lambda^R\|_2/\|\hat\beta\|_2$; $\|\hat\beta_\lambda^L\|_1/\|\hat\beta\|_1$; $\ell_1$ norm $\|\beta\|_1$; $\ell_2$ norm $\|\beta\|_2$; Credit data (income, limit, rating, student); low bias / high variance; high bias / low variance; squared bias; variance; minimum possible MSE; null model; sparse model; constrained formulation; budget $s$; subject to; contours of RSS; constraint region; diamond; circle; lasso coefficients; ridge regression coefficients; $I(\beta_j \ne 0)$; number of non-zero coefficients; $\ell_0$; neither universally dominates; efficient algorithms; coordinate descent; elastic net (elastic net regression); $\lambda_1$, $\lambda_2$; mixing parameter $\alpha$; standardization; scale equivariant; not scale equivariant; $\tilde x_{ij}$; standard deviation; multicollinearity; irrelevant variables; second hyperparameter; R implementation; `linear_reg()`; `penalty`; `mixture`; `mixture = 1` (lasso); `mixture = 0` (ridge); `0 < mixture < 1` (elastic net); `tune()`; `set_engine("glmnet")`; glmnet; `grid_regular()`; `penalty()`; `mixture()`; `levels`; `tune_spec`; `en_grid`; `step_normalize()`; cross-validation to tune lambda and mixture.
