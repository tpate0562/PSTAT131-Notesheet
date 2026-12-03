# PSTAT 131 Homework 5 -- answer key code (Pokemon elastic net + random forest; 231: bootstrap, abalone RF)
# Run from a folder containing data/Pokemon.csv and data/abalone.csv (work/tmp/solve_hw5/):
#   Rscript --vanilla hw5.R > out.txt 2>&1      Tuning results are cached in *.rds so re-runs are fast.
# Sections: Part 1 = Ex 1-10; "For 231 students" = Ex 11-12; Appendix A/B = extra checks used in the write-up.

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(janitor)
  library(corrplot)
  library(vip)
})
tidymodels_prefer()
options(width = 120, pillar.width = 120)

cat("R", R.version$major, ".", R.version$minor, " tidymodels", as.character(packageVersion("tidymodels")),
    " tune", as.character(packageVersion("tune")), " glmnet", as.character(packageVersion("glmnet")),
    " ranger", as.character(packageVersion("ranger")), "\n")

## ---------------------------------------------------------------- Exercise 1
pokemon_raw <- read_csv("data/Pokemon.csv", show_col_types = FALSE)
cat("\n== Ex1: raw names ==\n"); print(names(pokemon_raw))
pokemon <- clean_names(pokemon_raw)
cat("\n== Ex1: cleaned names ==\n"); print(names(pokemon))
cat("dim:", dim(pokemon), "\n")
glimpse(pokemon)

## ---------------------------------------------------------------- Exercise 2
cat("\n== Ex2: type_1 counts (all data) ==\n")
type_counts <- pokemon %>% count(type_1, sort = TRUE)
print(type_counts, n = Inf)
cat("number of classes:", n_distinct(pokemon$type_1), "\n")

p_bar <- ggplot(pokemon, aes(y = fct_infreq(type_1))) + geom_bar() +
  labs(y = "Primary type (type_1)", x = "Count", title = "Pokemon primary types")
ggsave("ex2_bar.png", p_bar, width = 6, height = 5)

pokemon <- pokemon %>%
  mutate(type_1 = fct_lump_n(factor(type_1), n = 6, other_level = "Other"),
         legendary = factor(legendary),
         generation = factor(generation))
cat("\n== Ex2: lumped type_1 ==\n")
print(pokemon %>% count(type_1, sort = TRUE))
cat("levels(type_1):", levels(pokemon$type_1), "\n")
cat("levels(legendary):", levels(pokemon$legendary), "\n")
print(table(pokemon$legendary))
print(table(pokemon$generation))

## ---------------------------------------------------------------- Exercise 3
set.seed(3435)
pokemon_split <- initial_split(pokemon, prop = 0.70, strata = type_1)
pokemon_train <- training(pokemon_split)
pokemon_test  <- testing(pokemon_split)
cat("\n== Ex3: split sizes ==\n")
cat("total", nrow(pokemon), " train", nrow(pokemon_train), " test", nrow(pokemon_test),
    " train prop", round(nrow(pokemon_train) / nrow(pokemon), 4), "\n")
cat("class proportions (full / train / test):\n")
print(bind_cols(
  pokemon %>% count(type_1) %>% mutate(full = round(n / sum(n), 3)) %>% select(type_1, full),
  pokemon_train %>% count(type_1) %>% transmute(train = round(n / sum(n), 3), n_train = n),
  pokemon_test %>% count(type_1) %>% transmute(test = round(n / sum(n), 3), n_test = n)))

pokemon_folds <- vfold_cv(pokemon_train, v = 5, strata = type_1)
cat("\nfolds:\n"); print(pokemon_folds)
cat("assessment-set class counts per fold:\n")
print(map_dfr(pokemon_folds$splits, ~ assessment(.x) %>% count(type_1), .id = "fold") %>%
        pivot_wider(names_from = type_1, values_from = n))

## ---------------------------------------------------------------- Exercise 4
cor_data <- pokemon_train %>%
  transmute(total, hp, attack, defense, sp_atk, sp_def, speed,
            generation = as.numeric(as.character(generation)),
            legendary = as.numeric(legendary == "TRUE"))
cor_mat <- cor(cor_data)
cat("\n== Ex4: correlation matrix (training set) ==\n")
print(round(cor_mat, 2))
png("ex4_corrplot.png", width = 800, height = 800)
corrplot(cor_mat, method = "color", type = "lower", addCoef.col = "black", diag = FALSE,
         tl.col = "black", number.cex = 0.8)
dev.off()

## ---------------------------------------------------------------- Exercise 5
pokemon_recipe <- recipe(type_1 ~ legendary + generation + sp_atk + attack + speed + defense + hp + sp_def,
                         data = pokemon_train) %>%
  step_dummy(legendary, generation) %>%
  step_normalize(all_predictors())
cat("\n== Ex5: recipe ==\n"); print(pokemon_recipe)
baked <- prep(pokemon_recipe) %>% bake(new_data = NULL)
cat("baked training columns:", names(baked), "\n")
cat("number of predictor columns after dummies:", ncol(baked) - 1, "\n")
print(round(sapply(select(baked, -type_1), function(x) c(mean = mean(x), sd = sd(x))), 3))

## ---------------------------------------------------------------- Exercise 6
en_spec <- multinom_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet") %>%
  set_mode("classification")
en_wf <- workflow() %>% add_recipe(pokemon_recipe) %>% add_model(en_spec)
en_grid <- grid_regular(penalty(range = c(0.01, 3), trans = identity_trans()),
                        mixture(range = c(0, 1)),
                        levels = 10)
cat("\n== Ex6: elastic net grid ==\n")
cat("grid rows:", nrow(en_grid), "\n")
cat("penalty values:", round(unique(en_grid$penalty), 4), "\n")
cat("mixture values:", round(unique(en_grid$mixture), 4), "\n")

## ---------------------------------------------------------------- Exercise 7
rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")
rf_wf <- workflow() %>% add_recipe(pokemon_recipe) %>% add_model(rf_spec)
rf_grid <- grid_regular(mtry(range = c(1, 8)),
                        trees(range = c(100, 800)),
                        min_n(range = c(2, 37)),
                        levels = 8)
cat("\n== Ex7: random forest grid ==\n")
cat("grid rows:", nrow(rf_grid), "\n")
cat("mtry:", unique(rf_grid$mtry), "\n")
cat("trees:", unique(rf_grid$trees), "\n")
cat("min_n:", unique(rf_grid$min_n), "\n")

## ---------------------------------------------------------------- Exercise 8
library(future)
plan(multisession, workers = 6)

if (file.exists("en_tune.rds")) {
  en_tune <- readRDS("en_tune.rds")
} else {
  t0 <- Sys.time()
  en_tune <- tune_grid(en_wf, resamples = pokemon_folds, grid = en_grid,
                       metrics = metric_set(roc_auc, accuracy))
  cat("elastic net tuning time:", format(Sys.time() - t0), "\n")
  saveRDS(en_tune, "en_tune.rds")
}
if (file.exists("rf_tune.rds")) {
  rf_tune <- readRDS("rf_tune.rds")
} else {
  t0 <- Sys.time()
  rf_tune <- tune_grid(rf_wf, resamples = pokemon_folds, grid = rf_grid,
                       metrics = metric_set(roc_auc, accuracy))
  cat("random forest tuning time:", format(Sys.time() - t0), "\n")
  saveRDS(rf_tune, "rf_tune.rds")
}

ggsave("ex8_en_autoplot.png", autoplot(en_tune), width = 9, height = 5)
ggsave("ex8_rf_autoplot.png", autoplot(rf_tune), width = 12, height = 7)

en_metrics <- collect_metrics(en_tune)
rf_metrics <- collect_metrics(rf_tune)

cat("\n== Ex8: elastic net -- top 10 by roc_auc ==\n")
print(show_best(en_tune, metric = "roc_auc", n = 10))
cat("\nElastic net mean CV roc_auc, rows = penalty, cols = mixture:\n")
en_tab <- en_metrics %>% filter(.metric == "roc_auc") %>%
  mutate(penalty = round(penalty, 3), mixture = round(mixture, 3), mean = round(mean, 3)) %>%
  select(penalty, mixture, mean) %>%
  pivot_wider(names_from = mixture, values_from = mean)
print(as.data.frame(en_tab))
cat("\nElastic net mean CV accuracy, rows = penalty, cols = mixture:\n")
print(as.data.frame(en_metrics %>% filter(.metric == "accuracy") %>%
  mutate(penalty = round(penalty, 3), mixture = round(mixture, 3), mean = round(mean, 3)) %>%
  select(penalty, mixture, mean) %>% pivot_wider(names_from = mixture, values_from = mean)))
best_en <- select_best(en_tune, metric = "roc_auc")
cat("\nBest elastic net:\n"); print(best_en)

cat("\n== Ex8: random forest -- top 10 by roc_auc ==\n")
print(show_best(rf_tune, metric = "roc_auc", n = 10))
cat("\nRandom forest worst 5 by roc_auc:\n")
print(rf_metrics %>% filter(.metric == "roc_auc") %>% arrange(mean) %>% head(5))
rf_auc <- rf_metrics %>% filter(.metric == "roc_auc")
cat("\nRF mean CV roc_auc averaged over the other two hyperparameters:\n")
print(rf_auc %>% group_by(mtry) %>% summarise(mean_auc = round(mean(mean), 4), max_auc = round(max(mean), 4)))
print(rf_auc %>% group_by(trees) %>% summarise(mean_auc = round(mean(mean), 4), max_auc = round(max(mean), 4)))
print(rf_auc %>% group_by(min_n) %>% summarise(mean_auc = round(mean(mean), 4), max_auc = round(max(mean), 4)))
cat("\nRF roc_auc by mtry x min_n (averaged over trees):\n")
print(as.data.frame(rf_auc %>% group_by(mtry, min_n) %>% summarise(m = round(mean(mean), 3), .groups = "drop") %>%
  pivot_wider(names_from = min_n, values_from = m)))
cat("range of RF mean roc_auc:", round(range(rf_auc$mean), 4), "\n")
cat("std_err range:", round(range(rf_auc$std_err), 4), "\n")
best_rf <- select_best(rf_tune, metric = "roc_auc")
cat("\nBest random forest:\n"); print(best_rf)
cat("\nBest RF accuracy row:\n")
print(rf_metrics %>% filter(.config == best_rf$.config))
cat("\nBest EN metrics rows:\n")
print(en_metrics %>% filter(.config == best_en$.config))

## ---------------------------------------------------------------- Exercise 9
rf_final_wf <- finalize_workflow(rf_wf, best_rf)
set.seed(3435)
rf_final_fit <- fit(rf_final_wf, data = pokemon_train)

cat("\n== Ex9: variable importance (impurity), training-set fit ==\n")
vi_tbl <- rf_final_fit %>% extract_fit_parsnip() %>% vip::vi()
print(vi_tbl, n = Inf)
ggsave("ex9_vip.png", rf_final_fit %>% extract_fit_parsnip() %>% vip(num_features = 12), width = 6, height = 5)

rf_test_pred <- augment(rf_final_fit, new_data = pokemon_test)
prob_cols <- paste0(".pred_", levels(pokemon$type_1))
cat("\n== Ex9/10: testing-set performance ==\n")
print(roc_auc(rf_test_pred, truth = type_1, all_of(prob_cols)))                   # Hand-Till (default)
print(roc_auc(rf_test_pred, truth = type_1, all_of(prob_cols), estimator = "macro"))
print(roc_auc(rf_test_pred, truth = type_1, all_of(prob_cols), estimator = "macro_weighted"))
print(accuracy(rf_test_pred, truth = type_1, estimate = .pred_class))
cat("No-information rate (always predict the most common class in test):",
    round(max(table(pokemon_test$type_1)) / nrow(pokemon_test), 4), "\n")

cat("\nOne-vs-rest test ROC AUC by class:\n")
per_class_auc <- map_dfr(levels(pokemon$type_1), function(lv) {
  d <- rf_test_pred %>% mutate(y = factor(type_1 == lv, levels = c(TRUE, FALSE)))
  tibble(class = lv, n_test = sum(pokemon_test$type_1 == lv),
         auc = roc_auc_vec(d$y, d[[paste0(".pred_", lv)]]))
}) %>% arrange(desc(auc))
print(per_class_auc)

ggsave("ex9_roc.png", roc_curve(rf_test_pred, truth = type_1, all_of(prob_cols)) %>% autoplot(), width = 8, height = 6)

cm <- conf_mat(rf_test_pred, truth = type_1, estimate = .pred_class)
cat("\nConfusion matrix (rows = Prediction, cols = Truth):\n"); print(cm)
ggsave("ex9_confmat.png", autoplot(cm, type = "heatmap"), width = 7, height = 6)
cat("\nPer-class sensitivity (recall) and precision on the test set:\n")
cm_tab <- cm$table
print(tibble(class = colnames(cm_tab),
             n_true = colSums(cm_tab),
             correct = diag(cm_tab),
             sensitivity = round(diag(cm_tab) / colSums(cm_tab), 3),
             n_predicted = rowSums(cm_tab),
             precision = round(diag(cm_tab) / pmax(rowSums(cm_tab), 1), 3)))

cat("\nFor comparison: best elastic net on the test set\n")
en_final_fit <- fit(finalize_workflow(en_wf, best_en), data = pokemon_train)
en_test_pred <- augment(en_final_fit, new_data = pokemon_test)
print(roc_auc(en_test_pred, truth = type_1, all_of(prob_cols)))
print(accuracy(en_test_pred, truth = type_1, estimate = .pred_class))

cat("\nMean battle stats by lumped type (training set):\n")
print(pokemon_train %>% group_by(type_1) %>%
        summarise(n = n(), across(c(hp, attack, defense, sp_atk, sp_def, speed), ~ round(mean(.x)))) %>%
        arrange(desc(n)))

plan(sequential)


## ================================================================ For 231 students
suppressPackageStartupMessages({
  library(tidyverse)
  library(tidymodels)
  library(vip)
})
tidymodels_prefer()
options(width = 120, pillar.width = 120)

## ---------------------------------------------------------------- Exercise 11
curry <- c(rep(1, 337), rep(0, 464))
cat("== Ex11 ==\nn =", length(curry), " observed FG% =", round(mean(curry), 4), "\n")
set.seed(3435)
boot_means <- replicate(1000, mean(sample(curry, size = length(curry), replace = TRUE)))
cat("bootstrap means: mean", round(mean(boot_means), 4), " sd (bootstrap SE)", round(sd(boot_means), 4),
    " min", round(min(boot_means), 4), " max", round(max(boot_means), 4), "\n")
ci99 <- quantile(boot_means, probs = c(0.005, 0.995))
cat("99% bootstrap percentile CI:\n"); print(round(ci99, 4))
p_hat <- mean(curry); se <- sqrt(p_hat * (1 - p_hat) / length(curry))
cat("for comparison, normal-approx 99% CI:", round(p_hat + c(-1, 1) * qnorm(0.995) * se, 4),
    " (theoretical SE", round(se, 4), ")\n")
p_hist <- ggplot(tibble(fg = boot_means), aes(fg)) +
  geom_histogram(bins = 30, colour = "white") +
  geom_vline(xintercept = ci99, linetype = "dashed", colour = "red") +
  labs(x = "Bootstrap 3-point FG%", y = "Count", title = "1000 bootstrap means, Stephen Curry 2020-21")
ggsave("ex11_hist.png", p_hist, width = 6, height = 4)
cat("histogram bin counts (cut at 0.01):\n")
print(table(cut(boot_means, breaks = seq(0.35, 0.50, by = 0.01))))

## ---------------------------------------------------------------- Exercise 12
abalone <- read_csv("data/abalone.csv", show_col_types = FALSE) %>%
  mutate(age = rings + 1.5, type = factor(type)) %>%
  select(-rings)
cat("\n== Ex12 ==\ndim:", dim(abalone), "\n")
print(summary(abalone$age))

set.seed(3435)
ab_split <- initial_split(abalone, prop = 0.70, strata = age)
ab_train <- training(ab_split); ab_test <- testing(ab_split)
cat("train", nrow(ab_train), " test", nrow(ab_test), "\n")
ab_folds <- vfold_cv(ab_train, v = 5, strata = age)

ab_recipe <- recipe(age ~ ., data = ab_train) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_normalize(all_predictors())
cat("predictor columns after dummies:", ncol(bake(prep(ab_recipe), new_data = NULL)) - 1, "\n")

ab_rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("regression")
ab_rf_wf <- workflow() %>% add_recipe(ab_recipe) %>% add_model(ab_rf_spec)
ab_grid <- grid_regular(mtry(range = c(1, 9)),
                        trees(range = c(100, 500)),
                        min_n(range = c(5, 45)),
                        levels = 5)
cat("grid rows:", nrow(ab_grid), " mtry:", unique(ab_grid$mtry), " trees:", unique(ab_grid$trees),
    " min_n:", unique(ab_grid$min_n), "\n")

library(future)
plan(multisession, workers = 6)
if (file.exists("ab_rf_tune.rds")) {
  ab_tune <- readRDS("ab_rf_tune.rds")
} else {
  t0 <- Sys.time()
  ab_tune <- tune_grid(ab_rf_wf, resamples = ab_folds, grid = ab_grid, metrics = metric_set(rmse, rsq))
  cat("abalone RF tuning time:", format(Sys.time() - t0), "\n")
  saveRDS(ab_tune, "ab_rf_tune.rds")
}
plan(sequential)
ggsave("ex12_autoplot.png", autoplot(ab_tune), width = 10, height = 6)

cat("\nTop 10 by CV RMSE:\n"); print(show_best(ab_tune, metric = "rmse", n = 10))
ab_rmse <- collect_metrics(ab_tune) %>% filter(.metric == "rmse")
cat("CV RMSE range:", round(range(ab_rmse$mean), 4), "\n")
print(ab_rmse %>% group_by(mtry) %>% summarise(mean_rmse = round(mean(mean), 4), min_rmse = round(min(mean), 4)))
print(ab_rmse %>% group_by(trees) %>% summarise(mean_rmse = round(mean(mean), 4), min_rmse = round(min(mean), 4)))
print(ab_rmse %>% group_by(min_n) %>% summarise(mean_rmse = round(mean(mean), 4), min_rmse = round(min(mean), 4)))
cat("\nmtry x min_n mean CV RMSE (averaged over trees):\n")
print(as.data.frame(ab_rmse %>% group_by(mtry, min_n) %>% summarise(m = round(mean(mean), 3), .groups = "drop") %>%
  pivot_wider(names_from = min_n, values_from = m)))

ab_best <- select_best(ab_tune, metric = "rmse")
cat("\nBest abalone RF:\n"); print(ab_best)
print(collect_metrics(ab_tune) %>% filter(.config == ab_best$.config))

set.seed(3435)
ab_final_fit <- fit(finalize_workflow(ab_rf_wf, ab_best), data = ab_train)
ab_test_pred <- augment(ab_final_fit, new_data = ab_test)
cat("\nTest-set performance of the final RF:\n")
print(as.data.frame(metric_set(rmse, rsq, mae)(ab_test_pred, truth = age, estimate = .pred)), digits = 5)
cat("\nRF variable importance (impurity):\n")
print(ab_final_fit %>% extract_fit_parsnip() %>% vip::vi())

# baseline for context: ordinary linear regression on the same split / recipe
ab_lm_fit <- fit(workflow() %>% add_recipe(ab_recipe) %>% add_model(linear_reg()), data = ab_train)
cat("\nBaseline linear regression, test set:\n")
print(as.data.frame(metric_set(rmse, rsq, mae)(augment(ab_lm_fit, new_data = ab_test), truth = age, estimate = .pred)), digits = 5)
cat("SD of test-set age:", round(sd(ab_test$age), 4), "\n")


## ================================================================ Appendix A: pool_check.R
## rsample's pool = 0.1 default and what pool = 0 would do (Ex 3 discussion)
suppressPackageStartupMessages({library(tidyverse); library(tidymodels); library(janitor)})
pokemon <- read_csv("data/Pokemon.csv", show_col_types = FALSE) %>% clean_names() %>%
  mutate(type_1 = fct_lump_n(factor(type_1), n = 6, other_level = "Other"),
         legendary = factor(legendary), generation = factor(generation))
cat("strata rsample actually uses with the default pool = 0.1:\n")
print(table(rsample::make_strata(pokemon$type_1)))
set.seed(3435)
sp0 <- initial_split(pokemon, prop = 0.70, strata = type_1, pool = 0)
cat("\nwith pool = 0: train", nrow(training(sp0)), " test", nrow(testing(sp0)), "\n")
print(round(prop.table(table(testing(sp0)$type_1)), 3))
set.seed(3435)
f0 <- vfold_cv(training(sp0), v = 5, strata = type_1, pool = 0)
print(map_dfr(f0$splits, ~ assessment(.x) %>% count(type_1), .id = "fold") %>% pivot_wider(names_from = type_1, values_from = n))

## ================================================================ Appendix B: extra_checks.R
## RF ties / one-SE pick, EN on a lower log-scale penalty grid (Ex 8 discussion)
# Extra checks for the write-up (not required by the assignment)
suppressPackageStartupMessages({library(tidyverse); library(tidymodels); library(janitor)})
tidymodels_prefer(); options(width = 120, pillar.width = 120)
rf_tune <- readRDS("rf_tune.rds"); en_tune <- readRDS("en_tune.rds")
cat("RF top 5 with more digits:\n")
print(show_best(rf_tune, metric = "roc_auc", n = 5) %>% mutate(mean = round(mean, 5)) %>% select(mtry, trees, min_n, mean, std_err))
cat("\nRF one-SE choice (simplest = fewest predictors, then largest min_n):\n")
print(select_by_one_std_err(rf_tune, mtry, desc(min_n), metric = "roc_auc"))
cat("\nhow many RF configs within 1 SE of the best:",
    { b <- show_best(rf_tune, metric = "roc_auc", n = 1); sum(collect_metrics(rf_tune) %>% filter(.metric == "roc_auc") %>% pull(mean) >= b$mean - b$std_err) }, "of 512\n")

# Does the elastic net improve with penalties below the assignment's 0.01 floor?
pokemon <- read_csv("data/Pokemon.csv", show_col_types = FALSE) %>% clean_names() %>%
  mutate(type_1 = fct_lump_n(factor(type_1), n = 6, other_level = "Other"),
         legendary = factor(legendary), generation = factor(generation))
set.seed(3435)
pokemon_split <- initial_split(pokemon, prop = 0.70, strata = type_1)
pokemon_train <- training(pokemon_split)
pokemon_folds <- vfold_cv(pokemon_train, v = 5, strata = type_1)
rec <- recipe(type_1 ~ legendary + generation + sp_atk + attack + speed + defense + hp + sp_def, data = pokemon_train) %>%
  step_dummy(legendary, generation) %>% step_normalize(all_predictors())
wf <- workflow() %>% add_recipe(rec) %>% add_model(multinom_reg(penalty = tune(), mixture = tune()) %>% set_engine("glmnet"))
g <- grid_regular(penalty(range = c(-5, 0)), mixture(), levels = c(11, 5))
res <- tune_grid(wf, pokemon_folds, grid = g, metrics = metric_set(roc_auc))
cat("\nEN on a log-scale penalty grid 1e-5..1 (same folds):\n")
print(show_best(res, metric = "roc_auc", n = 5))
# same folds as main script? compare fold ids
main_folds <- en_tune$splits
cat("same folds as main run:", identical(map(main_folds, ~ .x$in_id), map(pokemon_folds$splits, ~ .x$in_id)), "\n")
cat("\nNumber of nonzero coefficients for the best EN (penalty .01, mixture .111) fit to training:\n")
fit_en <- fit(finalize_workflow(wf, tibble(penalty = 0.01, mixture = 1/9)), pokemon_train)
b <- coef(extract_fit_engine(fit_en), s = 0.01)
print(sapply(b, function(m) sum(m[-1] != 0)))

## ================================================================ Appendix C: paired_check.R
## paired fold-by-fold comparison of the best RF vs the best elastic net (Ex 8 discussion)
# Paired fold-by-fold comparison of the best RF vs the best elastic net (same 5 folds)
suppressPackageStartupMessages({library(tidyverse); library(tidymodels)})
en <- readRDS("en_tune.rds"); rf <- readRDS("rf_tune.rds")
best_en <- select_best(en, metric = "roc_auc"); best_rf <- select_best(rf, metric = "roc_auc")
cat("same folds:", identical(map(en$splits, ~ .x$in_id), map(rf$splits, ~ .x$in_id)), "\n")
fe <- collect_metrics(en, summarize = FALSE) %>% filter(.metric == "roc_auc", .config == best_en$.config) %>% select(id, en = .estimate)
fr <- collect_metrics(rf, summarize = FALSE) %>% filter(.metric == "roc_auc", .config == best_rf$.config) %>% select(id, rf = .estimate)
d <- inner_join(fe, fr, by = "id") %>% mutate(diff = rf - en); print(d)
cat("mean diff", round(mean(d$diff), 4), " SE of paired diff", round(sd(d$diff) / sqrt(nrow(d)), 4),
    " t =", round(mean(d$diff) / (sd(d$diff) / sqrt(nrow(d))), 2), " folds RF > EN:", sum(d$diff > 0), "of", nrow(d), "\n")
cat("RF configs beating the best EN:", sum(collect_metrics(rf) %>% filter(.metric == "roc_auc") %>% pull(mean) >
    max(collect_metrics(en) %>% filter(.metric == "roc_auc") %>% pull(mean))), "of 512\n")
