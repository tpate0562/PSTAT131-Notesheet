## Lab 5: Regularized Regression -- lab code (in order) + all activities
suppressPackageStartupMessages({
  library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(glmnet)
  library(modeldata); library(ggthemes); library(janitor); library(naniar); library(corrplot); library(themis)
})
tidymodels_prefer()
options(width = 110, pillar.sigfig = 4)

hitters <- as_tibble(Hitters) %>% clean_names()
cat("\n===== ACT1.1: ?Hitters help page =====\n")
tools::Rd2txt(tools::Rd_db("ISLR")[["Hitters.Rd"]], options = list(underline_titles = FALSE))
glimpse(hitters)

set.seed(3435)
hitters_split <- initial_split(hitters, strata = "salary", prop = 0.75)
hitters_train <- training(hitters_split)
hitters_test <- testing(hitters_split)
hitters_fold <- vfold_cv(hitters_train, v = 10)
print(hitters_fold)

cat("\n===== Missingness (ACT1.3) =====\n")
print(colSums(is.na(hitters)))
print(miss_var_summary(hitters) %>% head(3))
cat("NA salary: full", sum(is.na(hitters$salary)), "of", nrow(hitters),
    "| train", sum(is.na(hitters_train$salary)), "of", nrow(hitters_train),
    "| test", sum(is.na(hitters_test$salary)), "of", nrow(hitters_test), "\n")
## are NA-salary players different?
print(hitters %>% mutate(miss = is.na(salary)) %>% group_by(miss) %>%
        summarise(n = n(), years = mean(years), c_hits = mean(c_hits), hits = mean(hits), at_bat = mean(at_bat)))

cat("\n===== ACT1.2: correlations with salary (training, pairwise complete) =====\n")
cmat <- hitters_train %>% select(where(is.numeric)) %>% cor(use = "pairwise.complete.obs")
print(round(sort(cmat[, "salary"], decreasing = TRUE), 3))
cat("\n===== ACT1.4: full correlation matrix (rounded) =====\n")
print(round(cmat, 2))
cat("\n lowest correlations overall:\n")
ut <- which(upper.tri(cmat), arr.ind = TRUE)
pairs <- tibble(v1 = rownames(cmat)[ut[,1]], v2 = colnames(cmat)[ut[,2]], r = cmat[ut])
print(pairs %>% arrange(r) %>% head(8))
print(pairs %>% arrange(desc(r)) %>% head(12))
## salary by categorical
print(hitters_train %>% group_by(league) %>% summarise(mean_sal = mean(salary, na.rm = TRUE), n = n()))
print(hitters_train %>% group_by(division) %>% summarise(mean_sal = mean(salary, na.rm = TRUE), n = n()))

hitters_recipe <- recipe(salary ~ . , data = hitters_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_impute_linear(salary, impute_with = imp_vars(c_hits, c_runs, crbi, c_walks, c_at_bat), skip = TRUE) %>%
  step_pca(hits, hm_run, runs, rbi, walks, num_comp = 1, prefix = "first_pc") %>%
  step_pca(years, c_hits, c_runs, crbi, c_walks, c_at_bat, num_comp = 1, prefix = "second_pc")
print(prep(hitters_recipe) %>% bake(new_data = hitters_train))
cat("NA salary after bake(new_data=train):", sum(is.na(bake(prep(hitters_recipe), new_data = hitters_train)$salary)),
    "| after bake(new_data=NULL):", sum(is.na(bake(prep(hitters_recipe), new_data = NULL)$salary)), "\n")

## churn data
mlc_churn <- modeldata::mlc_churn %>% as_tibble()
set.seed(3435)
mlc_churn <- mlc_churn %>% select(-c(total_day_charge, total_eve_charge, total_night_charge, total_intl_charge))
mlc_split <- initial_split(mlc_churn, strata = "churn", prop = 0.75)
mlc_train <- training(mlc_split); mlc_test <- testing(mlc_split)
mlc_fold <- vfold_cv(mlc_train, v = 10)
print(mlc_train %>% group_by(churn) %>% summarise(prop = n()/(dim(mlc_train)[1])))

set.seed(3435)
mlc_churn <- mlc_churn %>%
  mutate(region = forcats::fct_collapse(state,
    west = c("CA","OR","WA","ID","MT","NV","WY","UT","CO","AZ","NM","AK","HI"),
    midwest = c("ND","SD","NE","KS","MN","IA","MO","WI","IL","MI","IN","OH"),
    northeast = c("ME","VT","NH","MA","CT","RI","NY","PA","NJ"),
    south = c("TX","OK","AR","LA","KY","TN","MS","AL","WV","DE","MD","VA","NC","SC","GA","FL","DC"))) %>%
  select(-state)
mlc_split <- initial_split(mlc_churn, strata = "churn", prop = 0.75)
mlc_train <- training(mlc_split); mlc_test <- testing(mlc_split)
mlc_fold <- vfold_cv(mlc_train, v = 10)
print(table(mlc_train$region)); print(table(mlc_train$churn)); print(table(mlc_test$churn))

churn_recipe_demo <- recipe(churn ~ ., data = mlc_train) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors()) %>%
  step_upsample(churn, over_ratio = 0.5, skip = FALSE)
print(prep(churn_recipe_demo) %>% bake(new_data = mlc_train) %>% group_by(churn) %>% summarise(count = n()))
churn_recipe <- recipe(churn ~ ., data = mlc_train) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors()) %>%
  step_upsample(churn, over_ratio = 1)

en_spec_hitters <- linear_reg(mixture = tune(), penalty = tune()) %>% set_mode("regression") %>% set_engine("glmnet")
en_spec_churn <- logistic_reg(mixture = tune(), penalty = tune()) %>% set_mode("classification") %>% set_engine("glmnet")
en_workflow_churn <- workflow() %>% add_recipe(churn_recipe) %>% add_model(en_spec_churn)
en_workflow_hitters <- workflow() %>% add_recipe(hitters_recipe) %>% add_model(en_spec_hitters)
en_grid <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = 10)
cat("\n en_grid: ", nrow(en_grid), "rows\n"); print(en_grid, n = 12)
print(sort(unique(en_grid$penalty))); print(sort(unique(en_grid$mixture)))

t0 <- Sys.time()
tune_res_hitters <- tune_grid(en_workflow_hitters, resamples = hitters_fold, grid = en_grid)
tune_res_churn <- tune_grid(en_workflow_churn, resamples = mlc_fold, grid = en_grid)
cat("tuning time:", format(Sys.time() - t0), "\n")
print(tune_res_hitters)
saveRDS(list(h = tune_res_hitters, c = tune_res_churn), "tune_res.rds")
ggsave("autoplot_hitters.png", autoplot(tune_res_hitters), width = 8, height = 5)
ggsave("autoplot_churn.png", autoplot(tune_res_churn), width = 8, height = 5)
print(collect_metrics(tune_res_hitters))
print(collect_metrics(tune_res_churn))

############ ACTIVITIES SET 2 ############
cat("\n===== ACT2.1: en_grid with levels = 100 / 50 =====\n")
g100 <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = 100)
g50 <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = 50)
cat("levels=100:", nrow(g100), "rows;", length(unique(g100$penalty)), "penalties, step", diff(sort(unique(g100$penalty)))[1], "\n")
cat("levels=50: ", nrow(g50), "rows;", length(unique(g50$penalty)), "penalties, step", diff(sort(unique(g50$penalty)))[1], "\n")
print(head(g50, 3))
g_mixed <- grid_regular(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), levels = c(penalty = 20, mixture = 5))
cat("levels = c(penalty=20, mixture=5):", nrow(g_mixed), "rows\n")
cat("default penalty() range is log10 scale:\n"); print(penalty()); print(grid_regular(penalty(), levels = 5))

cat("\n===== ACT2.2: other grid functions =====\n")
set.seed(131)
gr <- grid_random(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 100)
cat("grid_random size=100:", nrow(gr), "rows; unique penalties:", length(unique(gr$penalty)), "\n"); print(head(gr, 5))
set.seed(131)
glh <- grid_latin_hypercube(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 10)
print(glh %>% arrange(penalty))
cat("each of 10 equal-width penalty bins hit once?\n"); print(table(cut(glh$penalty, seq(0,1,0.1), include.lowest=TRUE)))
cat("each of 10 equal-width mixture bins hit once?\n"); print(table(cut(glh$mixture, seq(0,1,0.1), include.lowest=TRUE)))
set.seed(131)
gsf <- grid_space_filling(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 10)
print(gsf %>% arrange(penalty))
set.seed(131)
gme <- grid_max_entropy(penalty(range = c(0, 1), trans = identity_trans()), mixture(range = c(0, 1)), size = 10)
print(gme %>% arrange(penalty))
## tune hitters with the latin hypercube grid (default log penalty) for comparison
set.seed(131)
glh2 <- grid_latin_hypercube(penalty(), mixture(), size = 25)
tr_lh <- tune_grid(en_workflow_hitters, resamples = hitters_fold, grid = glh2)
print(show_best(tr_lh, metric = "rmse"))

cat("\n===== ACT2.3: number of models =====\n")
cat("grid rows:", nrow(en_grid), " x folds:", nrow(hitters_fold), " =", nrow(en_grid)*nrow(hitters_fold), "fits per data set\n")
print(dim(tune_res_hitters$.metrics[[1]])); print(dim(tune_res_churn$.metrics[[1]]))

cat("\n===== ACT2.4: churn tuning results =====\n")
cm_churn <- collect_metrics(tune_res_churn)
print(cm_churn %>% filter(.metric == "roc_auc") %>% select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean, names_prefix = "mix_") %>% mutate(across(everything(), ~round(.x, 3))))
print(cm_churn %>% filter(.metric == "accuracy") %>% select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean, names_prefix = "mix_") %>% mutate(across(everything(), ~round(.x, 3))))
print(show_best(tune_res_churn, metric = "roc_auc"))
print(show_best(tune_res_churn, metric = "accuracy"))
cm_hit <- collect_metrics(tune_res_hitters)
print(cm_hit %>% filter(.metric == "rmse") %>% select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean, names_prefix = "mix_") %>% mutate(across(everything(), ~round(.x, 2))))
print(cm_hit %>% filter(.metric == "rsq") %>% select(penalty, mixture, mean) %>%
        pivot_wider(names_from = mixture, values_from = mean, names_prefix = "mix_") %>% mutate(across(everything(), ~round(.x, 4))))

############ Model selection (lab) ############
best_en_hitters <- select_by_one_std_err(tune_res_hitters, metric = "rmse", penalty, mixture)
print(best_en_hitters)
best_en_churn <- select_by_one_std_err(tune_res_churn, metric = "roc_auc", penalty, mixture)
print(best_en_churn)

############ ACTIVITIES SET 3 ############
cat("\n===== ACT3.1: select_best =====\n")
print(select_best(tune_res_hitters, metric = "rmse"))
print(show_best(tune_res_hitters, metric = "rmse", n = 8))
print(select_best(tune_res_churn, metric = "roc_auc"))
cat("\n===== ACT3.2: parsimonious direction =====\n")
print(select_by_one_std_err(tune_res_hitters, metric = "rmse", desc(penalty), desc(mixture)))
print(select_by_one_std_err(tune_res_churn, metric = "roc_auc", desc(penalty), desc(mixture)))
print(select_by_one_std_err(tune_res_churn, metric = "roc_auc", desc(penalty)))
cat("number of nonzero coefs along a lasso path (hitters, train):\n")
hp <- prep(hitters_recipe); Xh <- juice(hp)
fit_path <- glmnet(as.matrix(select(Xh, -salary)), Xh$salary, alpha = 1, lambda = c(100, 50, 20, 10, 5, 1, 0.5, 0))
print(data.frame(lambda = fit_path$lambda, df = fit_path$df))

cat("\n===== ACT3.3: compare to unpenalized fits =====\n")
## hitters: glmnet with penalty 0 vs lm on same baked training data
en_final_hitters <- finalize_workflow(en_workflow_hitters, best_en_hitters) %>% fit(data = hitters_train)
lm_wf_h <- workflow() %>% add_recipe(hitters_recipe) %>% add_model(linear_reg() %>% set_engine("lm")) %>% fit(hitters_train)
coef_cmp <- tidy(en_final_hitters) %>% select(term, glmnet_pen0 = estimate) %>%
  left_join(tidy(lm_wf_h) %>% select(term, lm = estimate), by = "term")
print(coef_cmp)
## ridge with a big penalty for contrast
ridge_big <- finalize_workflow(en_workflow_hitters, tibble(penalty = 100, mixture = 0)) %>% fit(hitters_train)
lasso_big <- finalize_workflow(en_workflow_hitters, tibble(penalty = 20, mixture = 1)) %>% fit(hitters_train)
print(tidy(ridge_big) %>% select(term, ridge_pen100 = estimate) %>% left_join(tidy(lasso_big) %>% select(term, lasso_pen20 = estimate), by = "term"))

############ Model generalizability (lab) ############
cat("\n===== Lab: hitters test RMSE =====\n")
print(augment(en_final_hitters, new_data = hitters_test) %>% rmse(truth = salary, estimate = .pred))
en_final_churn <- finalize_workflow(en_workflow_churn, best_en_churn) %>% fit(data = mlc_train)
cat("\n===== Lab: churn TRAINING roc_auc =====\n")
print(augment(en_final_churn, new_data = mlc_train) %>% roc_auc(churn, .pred_yes))

############ ACTIVITIES SET 4 ############
cat("\n===== ACT4.1: test-set performance =====\n")
mset_reg <- metric_set(rmse, rsq, mae)
h_test <- augment(en_final_hitters, new_data = hitters_test)
cat("hitters test rows:", nrow(h_test), "; rows with observed salary:", sum(!is.na(h_test$salary)), "\n")
print(h_test %>% mset_reg(truth = salary, estimate = .pred))
c_test <- augment(en_final_churn, new_data = mlc_test)
mset_cls <- metric_set(roc_auc, accuracy, sensitivity, specificity)
print(c_test %>% mset_cls(truth = churn, estimate = .pred_class, .pred_yes))
print(c_test %>% conf_mat(truth = churn, estimate = .pred_class))
cat("\n===== ACT4.2: training-set performance =====\n")
h_train <- augment(en_final_hitters, new_data = hitters_train)
print(h_train %>% mset_reg(truth = salary, estimate = .pred))
c_train <- augment(en_final_churn, new_data = mlc_train)
print(c_train %>% mset_cls(truth = churn, estimate = .pred_class, .pred_yes))
cat("CV estimates: hitters RMSE", best_en_hitters$mean, " churn roc_auc", best_en_churn$mean, "\n")
## variability of hitters test RMSE: dominated by a few big salaries?
print(h_test %>% filter(!is.na(salary)) %>% mutate(err = salary - .pred) %>% arrange(desc(abs(err))) %>%
        select(salary, .pred, err) %>% head(5))
cat("salary sd train:", sd(hitters_train$salary, na.rm = TRUE), " test:", sd(hitters_test$salary, na.rm = TRUE), "\n")
