## Lab 5 supplement: what does penalty = 0 mean for glmnet in parsnip? + unpenalized CV baselines
suppressPackageStartupMessages({library(tidymodels); library(ISLR); library(janitor); library(glmnet); library(themis); library(modeldata)})
tidymodels_prefer()
hitters <- as_tibble(Hitters) %>% clean_names()
set.seed(3435)
hitters_split <- initial_split(hitters, strata = "salary", prop = 0.75)
hitters_train <- training(hitters_split); hitters_test <- testing(hitters_split)
hitters_fold <- vfold_cv(hitters_train, v = 10)
hitters_recipe <- recipe(salary ~ . , data = hitters_train) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors()) %>%
  step_impute_linear(salary, impute_with = imp_vars(c_hits, c_runs, crbi, c_walks, c_at_bat), skip = TRUE) %>%
  step_pca(hits, hm_run, runs, rbi, walks, num_comp = 1, prefix = "first_pc") %>%
  step_pca(years, c_hits, c_runs, crbi, c_walks, c_at_bat, num_comp = 1, prefix = "second_pc")
X <- juice(prep(hitters_recipe))
xm <- as.matrix(select(X, -salary)); y <- X$salary
r0 <- glmnet(xm, y, alpha = 0); l1 <- glmnet(xm, y, alpha = 1); e5 <- glmnet(xm, y, alpha = 0.5)
cat("default glmnet lambda path ranges (salary in $1000s):\n")
cat(" ridge  alpha=0  : max", max(r0$lambda), " min", min(r0$lambda), "\n")
cat(" enet   alpha=0.5: max", max(e5$lambda), " min", min(e5$lambda), "\n")
cat(" lasso  alpha=1  : max", max(l1$lambda), " min", min(l1$lambda), "\n")
cat("ridge coef at s=0 equals coef at smallest path lambda? ",
    isTRUE(all.equal(as.numeric(coef(r0, s = 0)), as.numeric(coef(r0, s = min(r0$lambda))))), "\n")
cat("lm vs ridge(s=0) vs lasso(s=0) coefficients:\n")
print(round(cbind(lm = coef(lm(y ~ xm)), ridge_s0 = as.numeric(coef(r0, s = 0)), lasso_s0 = as.numeric(coef(l1, s = 0))), 2))

## CV RMSE of plain lm with the same recipe/folds
lm_cv <- workflow() %>% add_recipe(hitters_recipe) %>% add_model(linear_reg() %>% set_engine("lm")) %>%
  fit_resamples(hitters_fold)
cat("\nCV of plain lm (same recipe, same folds):\n"); print(collect_metrics(lm_cv))
## Ridge with penalties on a sensible (log) scale
rg <- tune_grid(workflow() %>% add_recipe(hitters_recipe) %>%
                  add_model(linear_reg(penalty = tune(), mixture = 0) %>% set_engine("glmnet")),
                hitters_fold, grid = tibble(penalty = c(0, 1, 10, 30, 60, 100, 200, 400, 1000)))
cat("\nRidge CV RMSE over a wider penalty range:\n")
print(collect_metrics(rg) %>% filter(.metric == "rmse") %>% select(penalty, mean, std_err))
