# Run from work/tmp/solve_hw4/ (needs data/abalone.csv and data/titanic.csv): Rscript --vanilla hw4_check_student.R
# Verification only (not part of the key): re-create the two setup choices that differ in the
# student's submission, to explain why some numbers differ from the key.
#  (1) abalone: set.seed(174), prop = 0.85 -> linear-regression CV vs test RMSE, fold spread
#  (2) titanic: same split as the key, but step_upsample(..., seed = 3435)
options(width = 110, pillar.sigfig = 5)
suppressPackageStartupMessages({ library(tidyverse); library(tidymodels); library(themis); library(glmnet) })
tidymodels_prefer()

abalone <- read_csv("data/abalone.csv", show_col_types = FALSE) %>% mutate(age = rings + 1.5) %>% select(-rings)
set.seed(174)
sp <- initial_split(abalone, prop = 0.85, strata = age)
tr <- training(sp); te <- testing(sp)
folds <- vfold_cv(tr, v = 5, strata = age)
rec <- recipe(age ~ ., data = tr) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(terms = ~ starts_with("type"):shucked_weight + longest_shell:diameter +
                  shucked_weight:shell_weight) %>%
  step_center(all_predictors()) %>% step_scale(all_predictors())
wf <- workflow() %>% add_recipe(rec) %>% add_model(linear_reg() %>% set_engine("lm"))
res <- fit_resamples(wf, folds, metrics = metric_set(rmse))
print(collect_metrics(res))
fr <- collect_metrics(res, summarize = FALSE)
print(fr %>% select(id, .estimate))
cat("sd of fold RMSEs =", round(sd(fr$.estimate), 4), "\n")
test_rmse <- fit(wf, tr) %>% augment(te) %>% rmse(age, .pred)
print(test_rmse)
cat("max age in test set =", max(te$age), "| in training set =", max(tr$age), "\n")

titanic <- read_csv("data/titanic.csv", show_col_types = FALSE) %>%
  mutate(survived = factor(survived, levels = c("Yes", "No")), pclass = factor(pclass))
set.seed(3435)
tsp <- initial_split(titanic, prop = 0.70, strata = survived)
ttr <- training(tsp); tte <- testing(tsp)
tfolds <- vfold_cv(ttr, v = 5, strata = survived)
trec <- recipe(survived ~ pclass + sex + age + sib_sp + parch + fare, data = ttr) %>%
  step_impute_linear(age, impute_with = imp_vars(pclass, sex, sib_sp, parch, fare)) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(terms = ~ starts_with("sex"):fare + age:fare) %>%
  step_upsample(survived, over_ratio = 1, seed = 3435)
lres <- fit_resamples(workflow() %>% add_recipe(trec) %>% add_model(logistic_reg() %>% set_engine("glm")),
                      tfolds, metrics = metric_set(roc_auc))
print(collect_metrics(lres))
en_grid <- grid_regular(penalty(), mixture(range = c(0, 1)), levels = 10)
eres <- tune_grid(workflow() %>% add_recipe(trec) %>%
                    add_model(logistic_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet")),
                  tfolds, grid = en_grid, metrics = metric_set(roc_auc))
print(show_best(eres, metric = "roc_auc", n = 3))
