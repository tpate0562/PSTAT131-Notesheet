# PSTAT 131 Homework 4 (Resampling) -- answer-key code.
# Run from work/tmp/solve_hw4/:
#   Rscript --vanilla hw4.R > out.txt 2>&1
# Data files: data/abalone.csv (from HW2) and data/titanic.csv (from HW3).

options(width = 110, pillar.sigfig = 4)
hdr <- function(s) cat("\n\n################ ", s, " ################\n", sep = "")

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(kknn)      # engine for nearest_neighbor()
  library(glmnet)    # engine for elastic net
  library(themis)    # step_upsample()
})
tidymodels_prefer()

set.seed(3435)     # one seed at the top of the document (re-set before Section 2, see below)

# ======================================================================
# Load data
# ======================================================================
hdr("Load data")
abalone <- read_csv("data/abalone.csv", show_col_types = FALSE) %>%
  mutate(age = rings + 1.5) %>%   # age = rings + 1.5
  select(-rings)                  # rings is a deterministic function of age -> must not be a predictor
titanic <- read_csv("data/titanic.csv", show_col_types = FALSE) %>%
  mutate(survived = factor(survived, levels = c("Yes", "No")),  # "Yes" first = event level
         pclass   = factor(pclass))
glimpse(abalone)
glimpse(titanic)
print(levels(titanic$survived))

# ======================================================================
# SECTION 1: REGRESSION (abalone age)
# ======================================================================

# ---------------------------------------------------------------- Q1
hdr("Q1: split, folds, recipe")
abalone_split <- initial_split(abalone, prop = 0.75, strata = age)
abalone_train <- training(abalone_split)
abalone_test  <- testing(abalone_split)
print(dim(abalone_train)); print(dim(abalone_test))
print(summary(abalone_train$age)); print(summary(abalone_test$age))

abalone_folds <- vfold_cv(abalone_train, v = 5, strata = age)
print(abalone_folds)

abalone_recipe <- recipe(age ~ ., data = abalone_train) %>%
  step_dummy(all_nominal_predictors()) %>%                 # type -> type_I, type_M (F = baseline)
  step_interact(terms = ~ starts_with("type"):shucked_weight +
                          longest_shell:diameter +
                          shucked_weight:shell_weight) %>%
  step_center(all_predictors()) %>%
  step_scale(all_predictors())
print(abalone_recipe)
baked_ab <- prep(abalone_recipe) %>% bake(new_data = NULL)
cat("Baked predictor columns:\n"); print(names(baked_ab))
print(round(sapply(select(baked_ab, -age), function(x) c(mean = mean(x), sd = sd(x))), 3))

# ---------------------------------------------------------------- Q3
hdr("Q3: workflows and grids")
knn_reg_spec <- nearest_neighbor(neighbors = tune()) %>%
  set_mode("regression") %>%
  set_engine("kknn")
lm_spec <- linear_reg() %>%
  set_mode("regression") %>%
  set_engine("lm")
en_reg_spec <- linear_reg(penalty = tune(), mixture = tune()) %>%
  set_mode("regression") %>%
  set_engine("glmnet")

knn_reg_wf <- workflow() %>% add_model(knn_reg_spec) %>% add_recipe(abalone_recipe)
lm_wf      <- workflow() %>% add_model(lm_spec)      %>% add_recipe(abalone_recipe)
en_reg_wf  <- workflow() %>% add_model(en_reg_spec)  %>% add_recipe(abalone_recipe)

neighbors_grid <- grid_regular(neighbors(range = c(1, 10)), levels = 10)
en_grid <- grid_regular(penalty(),                    # default: 10^-10 to 10^0 on log10 scale
                        mixture(range = c(0, 1)),
                        levels = 10)
print(neighbors_grid, n = Inf)
print(en_grid, n = 12)
cat("distinct penalty values:\n"); print(signif(unique(en_grid$penalty), 3))
cat("distinct mixture values:\n"); print(round(unique(en_grid$mixture), 3))
n_folds <- nrow(abalone_folds)
n_models <- c(knn = nrow(neighbors_grid), lm = 1, en = nrow(en_grid))
print(n_models)
cat("Total model fits across folds =", n_folds, "x", sum(n_models), "=", n_folds * sum(n_models), "\n")

# ---------------------------------------------------------------- Q4
hdr("Q4: fit to folds")
t0 <- Sys.time()
knn_reg_res <- tune_grid(knn_reg_wf, resamples = abalone_folds, grid = neighbors_grid,
                         metrics = metric_set(rmse, rsq))
lm_res      <- fit_resamples(lm_wf, resamples = abalone_folds,
                             metrics = metric_set(rmse, rsq))
en_reg_res  <- tune_grid(en_reg_wf, resamples = abalone_folds, grid = en_grid,
                         metrics = metric_set(rmse, rsq))
print(Sys.time() - t0)
print(knn_reg_res)

# ---------------------------------------------------------------- Q5
hdr("Q5: collect_metrics (RMSE)")
knn_rmse <- collect_metrics(knn_reg_res) %>% filter(.metric == "rmse")
lm_rmse  <- collect_metrics(lm_res)      %>% filter(.metric == "rmse")
en_rmse  <- collect_metrics(en_reg_res)  %>% filter(.metric == "rmse")
cat("--- KNN ---\n");         print(knn_rmse %>% select(neighbors, .metric, mean, n, std_err), n = Inf)
cat("--- Linear reg ---\n");  print(lm_rmse  %>% select(.metric, mean, n, std_err))
cat("--- Elastic net (all 100) ---\n")
print(en_rmse %>% select(penalty, mixture, .metric, mean, n, std_err), n = Inf)
cat("--- Elastic net: mean RMSE, rows = penalty, cols = mixture ---\n")
print(en_rmse %>%
        mutate(penalty = signif(penalty, 2), mixture = round(mixture, 2)) %>%
        select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean) %>%
        mutate(across(-penalty, ~ round(.x, 4))) %>%
        as.data.frame())
cat("--- Elastic net: std_err, rows = penalty, cols = mixture ---\n")
print(en_rmse %>%
        mutate(penalty = signif(penalty, 2), mixture = round(mixture, 2)) %>%
        select(penalty, mixture, std_err) %>%
        pivot_wider(names_from = mixture, values_from = std_err) %>%
        mutate(across(-penalty, ~ round(.x, 4))) %>%
        as.data.frame())

cat("--- show_best per model ---\n")
print(show_best(knn_reg_res, metric = "rmse", n = 3))
print(show_best(en_reg_res,  metric = "rmse", n = 5))
cat("--- best of each model type, side by side ---\n")
best_each_reg <- bind_rows(
  knn_rmse %>% slice_min(mean, n = 1, with_ties = FALSE) %>%
    transmute(model = paste0("KNN (k=", neighbors, ")"), mean, std_err),
  lm_rmse %>% transmute(model = "Linear regression", mean, std_err),
  en_rmse %>% slice_min(mean, n = 1, with_ties = FALSE) %>%
    transmute(model = paste0("Elastic net (penalty=", signif(penalty, 3),
                             ", mixture=", round(mixture, 3), ")"), mean, std_err)
) %>% arrange(mean)
print(best_each_reg)
cat("--- R^2 of the best of each ---\n")
print(show_best(knn_reg_res, metric = "rsq", n = 1))
print(collect_metrics(lm_res))
print(show_best(en_reg_res, metric = "rsq", n = 1))
cat("--- one-SE rule for the elastic net (simplest = largest penalty) ---\n")
print(select_by_one_std_err(en_reg_res, desc(penalty), metric = "rmse"))
cat("--- one-SE rule for KNN (simplest = largest k) ---\n")
print(select_by_one_std_err(knn_reg_res, desc(neighbors), metric = "rmse"))

# ---------------------------------------------------------------- Q6
hdr("Q6: finalize, fit on training set, evaluate on testing set")
best_en_reg <- select_best(en_reg_res, metric = "rmse")
print(best_en_reg)
final_reg_wf  <- finalize_workflow(en_reg_wf, best_en_reg)
print(final_reg_wf)
final_reg_fit <- fit(final_reg_wf, data = abalone_train)
print(tidy(final_reg_fit), n = Inf)

reg_metrics <- metric_set(rmse, rsq, mae)
abalone_test_res <- augment(final_reg_fit, new_data = abalone_test)
print(abalone_test_res %>% select(age, .pred) %>% head())
test_reg <- reg_metrics(abalone_test_res, truth = age, estimate = .pred)
print(test_reg)
cv_rmse_best <- en_rmse %>% filter(.config == best_en_reg$.config)
cat(sprintf("CV mean RMSE = %.4f (SE %.4f) | test RMSE = %.4f | diff (test - CV) = %.4f | diff in SEs = %.2f\n",
            cv_rmse_best$mean, cv_rmse_best$std_err,
            test_reg$.estimate[test_reg$.metric == "rmse"],
            test_reg$.estimate[test_reg$.metric == "rmse"] - cv_rmse_best$mean,
            (test_reg$.estimate[test_reg$.metric == "rmse"] - cv_rmse_best$mean) / cv_rmse_best$std_err))
# For reference only (NOT used to choose): test RMSE of the plain linear model and KNN k=10
lm_test <- fit(lm_wf, abalone_train) %>% augment(new_data = abalone_test) %>% rmse(age, .pred)
cat("Reference only: plain lm test RMSE =", round(lm_test$.estimate, 4), "\n")
print(collect_metrics(lm_res) %>% filter(.metric == "rmse") %>% select(mean, std_err))

# ======================================================================
# SECTION 2: CLASSIFICATION (Titanic survival)
# ======================================================================
set.seed(3435)   # re-set so Section 2 is reproducible on its own (tune_grid consumes RNG draws)

# ---------------------------------------------------------------- Q7
hdr("Q7: split and folds")
titanic_split <- initial_split(titanic, prop = 0.70, strata = survived)
titanic_train <- training(titanic_split)
titanic_test  <- testing(titanic_split)
print(dim(titanic_train)); print(dim(titanic_test))
print(titanic_train %>% count(survived) %>% mutate(prop = n / sum(n)))
print(titanic_test  %>% count(survived) %>% mutate(prop = n / sum(n)))
print(colSums(is.na(titanic_train)))
titanic_folds <- vfold_cv(titanic_train, v = 5, strata = survived)
print(titanic_folds)
print(titanic_folds %>% mutate(n_analysis = map_int(splits, ~ nrow(analysis(.x))),
                               n_assess   = map_int(splits, ~ nrow(assessment(.x))),
                               yes_rate_assess = map_dbl(splits, ~ mean(assessment(.x)$survived == "Yes"))) %>%
        select(-splits))

# ---------------------------------------------------------------- Q8
hdr("Q8: recipe with step_upsample")
titanic_recipe <- recipe(survived ~ pclass + sex + age + sib_sp + parch + fare,
                         data = titanic_train) %>%
  step_impute_linear(age, impute_with = imp_vars(pclass, sex, sib_sp, parch, fare)) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_interact(terms = ~ starts_with("sex"):fare + age:fare) %>%
  step_upsample(survived, over_ratio = 1)        # skip = TRUE by default -> only applied when training
print(titanic_recipe)
cat("Class counts before upsampling (training set):\n")
print(count(titanic_train, survived))
cat("Class counts after prep() (bake(new_data = NULL) returns the processed TRAINING data, upsampled):\n")
titanic_prep <- prep(titanic_recipe)
baked_ti <- bake(titanic_prep, new_data = NULL)
print(count(baked_ti, survived))
print(names(baked_ti))
cat("bake() on NEW data (testing set) -- upsampling is skipped:\n")
print(count(bake(titanic_prep, new_data = titanic_test), survived))
cat("Any NA left in age after imputation? ", anyNA(baked_ti$age), "\n")

# ---------------------------------------------------------------- Q9
hdr("Q9: workflows (same grids as Q3)")
knn_cls_spec <- nearest_neighbor(neighbors = tune()) %>%
  set_mode("classification") %>%
  set_engine("kknn")
log_spec <- logistic_reg() %>%
  set_mode("classification") %>%
  set_engine("glm")
en_cls_spec <- logistic_reg(penalty = tune(), mixture = tune()) %>%
  set_mode("classification") %>%
  set_engine("glmnet")

knn_cls_wf <- workflow() %>% add_model(knn_cls_spec) %>% add_recipe(titanic_recipe)
log_wf     <- workflow() %>% add_model(log_spec)     %>% add_recipe(titanic_recipe)
en_cls_wf  <- workflow() %>% add_model(en_cls_spec)  %>% add_recipe(titanic_recipe)
cat("Total model fits across folds =", nrow(titanic_folds), "x",
    nrow(neighbors_grid) + 1 + nrow(en_grid), "=",
    nrow(titanic_folds) * (nrow(neighbors_grid) + 1 + nrow(en_grid)), "\n")

# ---------------------------------------------------------------- Q10
hdr("Q10: fit to folds")
cls_metrics <- metric_set(roc_auc, accuracy)
t0 <- Sys.time()
knn_cls_res <- tune_grid(knn_cls_wf, resamples = titanic_folds, grid = neighbors_grid,
                         metrics = cls_metrics)
log_res     <- fit_resamples(log_wf, resamples = titanic_folds, metrics = cls_metrics)
en_cls_res  <- tune_grid(en_cls_wf, resamples = titanic_folds, grid = en_grid,
                         metrics = cls_metrics)
print(Sys.time() - t0)
cat("Any notes/warnings from tuning?\n")
print(collect_notes(knn_cls_res)); print(collect_notes(log_res)); print(collect_notes(en_cls_res))

# ---------------------------------------------------------------- Q11
hdr("Q11: collect_metrics (ROC AUC)")
knn_auc <- collect_metrics(knn_cls_res) %>% filter(.metric == "roc_auc")
log_auc <- collect_metrics(log_res)     %>% filter(.metric == "roc_auc")
en_auc  <- collect_metrics(en_cls_res)  %>% filter(.metric == "roc_auc")
cat("--- KNN ---\n");        print(knn_auc %>% select(neighbors, .metric, mean, n, std_err), n = Inf)
cat("--- Logistic ---\n");   print(log_auc %>% select(.metric, mean, n, std_err))
cat("--- Elastic net logistic (all 100) ---\n")
print(en_auc %>% select(penalty, mixture, .metric, mean, n, std_err), n = Inf)
cat("--- Elastic net: mean ROC AUC, rows = penalty, cols = mixture ---\n")
print(en_auc %>%
        mutate(penalty = signif(penalty, 2), mixture = round(mixture, 2)) %>%
        select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean) %>%
        mutate(across(-penalty, ~ round(.x, 4))) %>%
        as.data.frame())
cat("--- show_best per model ---\n")
print(show_best(knn_cls_res, metric = "roc_auc", n = 3))
print(show_best(en_cls_res,  metric = "roc_auc", n = 8))
best_each_cls <- bind_rows(
  knn_auc %>% slice_max(mean, n = 1, with_ties = FALSE) %>%
    transmute(model = paste0("KNN (k=", neighbors, ")"), mean, std_err),
  log_auc %>% transmute(model = "Logistic regression", mean, std_err),
  en_auc %>% slice_max(mean, n = 1, with_ties = FALSE) %>%
    transmute(model = paste0("Elastic net (penalty=", signif(penalty, 3),
                             ", mixture=", round(mixture, 3), ")"), mean, std_err)
) %>% arrange(desc(mean))
print(best_each_cls)
cat("--- accuracy of the same candidates ---\n")
print(show_best(knn_cls_res, metric = "accuracy", n = 1))
print(collect_metrics(log_res))
print(show_best(en_cls_res, metric = "accuracy", n = 1))
cat("--- one-SE rule for the elastic net (simplest = largest penalty) ---\n")
print(select_by_one_std_err(en_cls_res, desc(penalty), metric = "roc_auc"))

# ---------------------------------------------------------------- Q12
hdr("Q12: finalize, fit on training set, evaluate on testing set")
best_en_cls <- select_best(en_cls_res, metric = "roc_auc")
print(best_en_cls)
final_cls_wf  <- finalize_workflow(en_cls_wf, best_en_cls)
print(final_cls_wf)
final_cls_fit <- fit(final_cls_wf, data = titanic_train)
print(tidy(final_cls_fit), n = Inf)

titanic_test_res <- augment(final_cls_fit, new_data = titanic_test)
print(titanic_test_res %>% select(survived, .pred_class, .pred_Yes, .pred_No) %>% head())
test_auc <- roc_auc(titanic_test_res, truth = survived, .pred_Yes)
print(test_auc)
print(accuracy(titanic_test_res, truth = survived, estimate = .pred_class))
print(conf_mat(titanic_test_res, truth = survived, estimate = .pred_class))
cv_auc_best <- en_auc %>% filter(.config == best_en_cls$.config)
cat(sprintf("CV mean ROC AUC = %.4f (SE %.4f) | test ROC AUC = %.4f | diff (test - CV) = %.4f | diff in SEs = %.2f\n",
            cv_auc_best$mean, cv_auc_best$std_err, test_auc$.estimate,
            test_auc$.estimate - cv_auc_best$mean,
            (test_auc$.estimate - cv_auc_best$mean) / cv_auc_best$std_err))
# For reference only (NOT used to choose): plain logistic regression test AUC
log_test <- fit(log_wf, titanic_train) %>% augment(new_data = titanic_test) %>%
  roc_auc(survived, .pred_Yes)
cat("Reference only: plain glm logistic test ROC AUC =", round(log_test$.estimate, 4), "\n")

# ======================================================================
# 231: Q13-Q14 numerical check (intercept-only model, LOOCV covariance)
# ======================================================================
hdr("Q13/Q14 simulation check")
set.seed(131)
n <- 8; sigma <- 2; beta <- 5; reps <- 200000
Y  <- matrix(beta + rnorm(n * reps, 0, sigma), nrow = reps)
b1 <- rowMeans(Y[, -1])            # LS estimate leaving out obs 1 (training set = all but fold 1)
b2 <- rowMeans(Y[, -2])            # LS estimate leaving out obs 2
cat(sprintf("n = %d, sigma^2 = %g\n", n, sigma^2))
cat(sprintf("simulated Cov(b1, b2) = %.4f | formula (n-2) sigma^2 / (n-1)^2 = %.4f\n",
            cov(b1, b2), (n - 2) * sigma^2 / (n - 1)^2))
cat(sprintf("simulated Var(b1)     = %.4f | formula sigma^2 / (n-1)          = %.4f\n",
            var(b1), sigma^2 / (n - 1)))
cat(sprintf("simulated Cor(b1, b2) = %.4f | formula (n-2)/(n-1)              = %.4f\n",
            cor(b1, b2), (n - 2) / (n - 1)))
# LS estimate = sample mean: check with lm() on one sample
y <- Y[1, ]
cat("lm(y ~ 1) coefficient =", coef(lm(y ~ 1)), "| mean(y) =", mean(y), "\n")

# ======================================================================
# Supplementary checks used in the explanations
# ======================================================================
hdr("Supplement A: fold-level metrics of the chosen models")
cat("Regression, chosen elastic net, RMSE per fold:\n")
print(collect_metrics(en_reg_res, summarize = FALSE) %>%
        filter(.metric == "rmse", .config == best_en_reg$.config) %>%
        select(id, .estimate))
cat("Classification, chosen elastic net, ROC AUC per fold:\n")
fold_auc <- collect_metrics(en_cls_res, summarize = FALSE) %>%
  filter(.metric == "roc_auc", .config == best_en_cls$.config) %>%
  select(id, .estimate)
print(fold_auc)
cat("sd of fold AUCs =", round(sd(fold_auc$.estimate), 4),
    "| std_err = sd/sqrt(5) =", round(sd(fold_auc$.estimate) / sqrt(5), 4), "\n")

hdr("Supplement B: why mixture = 0 (ridge) gives the same result for every small penalty")
# glmnet fits a whole lambda path; predictions at a penalty below the smallest lambda on the
# path are clamped to that smallest lambda. For alpha = 0 the path stops far above 1e-3.
x_ab <- prep(abalone_recipe) %>% bake(new_data = NULL) %>% select(-age) %>% as.matrix()
y_ab <- abalone_train$age
for (a in c(0, 0.2222, 1)) {
  g <- glmnet(x_ab, y_ab, alpha = a)
  cat(sprintf("abalone, alpha = %.4f: lambda path from %.4g down to %.4g (%d values)\n",
              a, max(g$lambda), min(g$lambda), length(g$lambda)))
}
x_ti <- bake(titanic_prep, new_data = NULL) %>% select(-survived) %>% as.matrix()
y_ti <- bake(titanic_prep, new_data = NULL)$survived
for (a in c(0, 0.1111, 1)) {
  g <- glmnet(x_ti, y_ti, alpha = a, family = "binomial")
  cat(sprintf("titanic, alpha = %.4f: lambda path from %.4g down to %.4g (%d values)\n",
              a, max(g$lambda), min(g$lambda), length(g$lambda)))
}

hdr("Supplement C: what tune_grid actually fits per fold (submodel trick)")
cat("KNN grid -> min_grid():\n")
print(min_grid(knn_reg_spec, neighbors_grid))
cat("Elastic net grid -> min_grid() (one glmnet fit per mixture value):\n")
mg <- min_grid(en_reg_spec, en_grid)
print(mg)
cat("distinct fits per fold: KNN =", nrow(min_grid(knn_reg_spec, neighbors_grid)),
    "| EN =", nrow(mg), "| LM = 1\n")

hdr("Supplement D: kknn scales predictors itself")
print(formals(kknn::train.kknn)$scale)

hdr("Supplement E: glm/glmnet model P(second factor level) = P(No)")
print(levels(titanic_train$survived))
print(tidy(fit(log_wf, titanic_train)) %>% filter(term %in% c("sex_male", "pclass_X3")))

hdr("Supplement F (Q2 illustration): training-set RMSE vs 5-fold CV RMSE")
knn1_fit <- finalize_workflow(knn_reg_wf, tibble(neighbors = 1)) %>% fit(abalone_train)
knn10_fit <- finalize_workflow(knn_reg_wf, tibble(neighbors = 10)) %>% fit(abalone_train)
lm_fit_tr <- fit(lm_wf, abalone_train)
train_cmp <- tibble(
  model = c("KNN k=1", "KNN k=10", "Linear regression"),
  train_rmse = c(augment(knn1_fit,  abalone_train) %>% rmse(age, .pred) %>% pull(.estimate),
                 augment(knn10_fit, abalone_train) %>% rmse(age, .pred) %>% pull(.estimate),
                 augment(lm_fit_tr, abalone_train) %>% rmse(age, .pred) %>% pull(.estimate)),
  cv_rmse = c(knn_rmse$mean[knn_rmse$neighbors == 1], knn_rmse$mean[knn_rmse$neighbors == 10],
              lm_rmse$mean))
print(train_cmp)
cat("sd(age) in the abalone test set =", round(sd(abalone_test$age), 3), "\n")

hdr("sessionInfo")
print(sessionInfo())
