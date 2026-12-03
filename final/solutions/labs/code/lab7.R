## Lab 7: Tree-Based Methods -- lab code (tuning results loaded from the provided .rda files) + activities
suppressPackageStartupMessages({
  library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(glmnet); library(modeldata)
  library(ggthemes); library(janitor); library(naniar); library(xgboost); library(ranger); library(vip)
  library(corrplot); library(palmerpenguins)
})
tidymodels_prefer()
options(width = 110, pillar.sigfig = 4)

wage <- as_tibble(Wage) %>% clean_names()
set.seed(3435)
wage_split <- initial_split(wage, strata = "wage")
wage_train <- training(wage_split); wage_test <- testing(wage_split)
wage_folds <- vfold_cv(wage_train, v = 5, strata = "wage")

penguins <- as_tibble(palmerpenguins::penguins)
print(colSums(is.na(penguins)))
penguins <- penguins %>% drop_na()
cat("penguins after drop_na:", nrow(penguins), "\n")
set.seed(3435)
penguin_split <- initial_split(penguins, strata = "species")
penguin_train <- training(penguin_split); penguin_test <- testing(penguin_split)
penguin_folds <- vfold_cv(penguin_train, v = 5, strata = "species")
cat("penguin train", nrow(penguin_train), "test", nrow(penguin_test), "\n")
print(penguin_train %>% count(species) %>% mutate(prop = n/sum(n)))
print(penguin_train %>% count(island, species) %>% pivot_wider(names_from = species, values_from = n, values_fill = 0))

cat("\n===== ACT1.1: body mass / flipper length by species (training) =====\n")
print(penguin_train %>% group_by(species) %>%
        summarise(n = n(), flipper_min = min(flipper_length_mm), flipper_mean = mean(flipper_length_mm),
                  flipper_max = max(flipper_length_mm), mass_min = min(body_mass_g), mass_mean = mean(body_mass_g),
                  mass_max = max(body_mass_g), bill_len_mean = mean(bill_length_mm), bill_dep_mean = mean(bill_depth_mm)))
cat("overall cor(flipper, mass) =", cor(penguin_train$flipper_length_mm, penguin_train$body_mass_g), "\n")
print(penguin_train %>% group_by(species) %>% summarise(r_flipper_mass = cor(flipper_length_mm, body_mass_g)))
## how well do flipper + mass alone separate species? quick 5-fold CV of a small multinomial model
mn_fit <- workflow() %>% add_formula(species ~ flipper_length_mm + body_mass_g) %>%
  add_model(multinom_reg() %>% set_engine("nnet")) %>% fit_resamples(penguin_folds)
print(collect_metrics(mn_fit))
mn_full <- workflow() %>% add_formula(species ~ flipper_length_mm + body_mass_g) %>%
  add_model(multinom_reg() %>% set_engine("nnet")) %>% fit(penguin_train)
print(augment(mn_full, penguin_train) %>% conf_mat(species, .pred_class))

cat("\n===== ACT1.2: correlation matrix of numeric variables in penguins =====\n")
num <- penguins %>% select(where(is.numeric))
print(round(cor(num), 3))
png("penguin_corrplot.png", 700, 700); corrplot(cor(num), type = "lower", diag = FALSE, method = "number"); dev.off()
cat("within-species correlations (bill_depth vs body_mass, bill_depth vs flipper):\n")
print(penguins %>% group_by(species) %>% summarise(r_depth_mass = cor(bill_depth_mm, body_mass_g),
        r_depth_flipper = cor(bill_depth_mm, flipper_length_mm), r_len_mass = cor(bill_length_mm, body_mass_g),
        r_flipper_mass = cor(flipper_length_mm, body_mass_g)))

## ---- Recipes & specs ----
rec_wage <- recipe(wage ~ ., data = wage_train) %>% step_rm(region, logwage) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())
rec_penguin <- recipe(species ~ ., data = penguin_train) %>% step_rm(year) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())
cat("number of predictors after recipe: wage", ncol(bake(prep(rec_wage), NULL)) - 1,
    " penguins", ncol(bake(prep(rec_penguin), NULL)) - 1, "\n")
print(names(bake(prep(rec_penguin), NULL)))
rf_reg_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>% set_mode("regression")
rf_reg_wf <- workflow() %>% add_model(rf_reg_spec) %>% add_recipe(rec_wage)
rf_class_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>% set_engine("ranger") %>% set_mode("classification")
rf_class_wf <- workflow() %>% add_model(rf_class_spec) %>% add_recipe(rec_penguin)
rf_grid <- grid_regular(mtry(range = c(1, 6)), trees(range = c(200, 600)), min_n(range = c(10, 20)), levels = 5)
cat("rf_grid rows:", nrow(rf_grid), "\n"); cat("mtry:", unique(rf_grid$mtry), " trees:", unique(rf_grid$trees), " min_n:", unique(rf_grid$min_n), "\n")

load("tune_reg.rda"); load("tune_class.rda")
ggsave("rf_reg_autoplot.png", autoplot(tune_reg) + theme_minimal(), width = 10, height = 6)
ggsave("rf_class_autoplot.png", autoplot(tune_class) + theme_minimal(), width = 10, height = 6)
print(show_best(tune_reg, metric = "rmse", n = 1)); best_rf_reg <- select_best(tune_reg, metric = "rmse")
print(show_best(tune_class, metric = "roc_auc", n = 1)); best_rf_class <- select_best(tune_class, metric = "roc_auc")

cat("\n===== ACT2.1: model counts =====\n")
cat("rows of .metrics per fold (wage):", nrow(tune_reg$.metrics[[1]]), " folds:", nrow(tune_reg), "\n")
cat("rows of .metrics per fold (penguin):", nrow(tune_class$.metrics[[1]]), " folds:", nrow(tune_class), "\n")
cat("unique configs:", nrow(distinct(collect_metrics(tune_reg), mtry, trees, min_n)), "\n")

marg <- function(res, met) {
  cm <- collect_metrics(res) %>% filter(.metric == met)
  pars <- setdiff(names(cm), c(".metric", ".estimator", "mean", "n", "std_err", ".config"))
  for (p in pars) {
    m <- cm %>% group_by(.data[[p]]) %>% summarise(avg = mean(mean), best = if (met %in% c("rmse","mn_log_loss")) min(mean) else max(mean), .groups = "drop")
    cat(sprintf("  %-10s levels: %s\n      avg over others: %s   (range %.4f)\n      best at level:   %s\n", p,
                paste(signif(m[[p]], 3), collapse = " "), paste(sprintf("%.4f", m$avg), collapse = " "),
                diff(range(m$avg)), paste(sprintf("%.4f", m$best), collapse = " ")))
  }
}
cat("\n===== ACT2.2/2.3: penguin RF results =====\n")
cm_c <- collect_metrics(tune_class)
print(cm_c %>% group_by(.metric) %>% summarise(min = min(mean), max = max(mean), median = median(mean)))
cat(" roc_auc:\n"); marg(tune_class, "roc_auc"); cat(" accuracy:\n"); marg(tune_class, "accuracy")
print(cm_c %>% filter(.metric == "accuracy") %>% arrange(mean) %>% head(5))
print(cm_c %>% filter(.metric == "accuracy") %>% arrange(desc(mean)) %>% head(5))
print(cm_c %>% filter(.metric == "accuracy") %>% group_by(mtry, min_n) %>% summarise(acc = mean(mean), .groups = "drop") %>%
        pivot_wider(names_from = min_n, values_from = acc, names_prefix = "min_n_") %>% mutate(across(-mtry, ~round(.x, 4))))
print(cm_c %>% filter(.metric == "roc_auc") %>% group_by(mtry, min_n) %>% summarise(auc = mean(mean), .groups = "drop") %>%
        pivot_wider(names_from = min_n, values_from = auc, names_prefix = "min_n_") %>% mutate(across(-mtry, ~round(.x, 5))))
cat("\n===== wage RF results =====\n")
cat(" rmse:\n"); marg(tune_reg, "rmse"); cat(" rsq:\n"); marg(tune_reg, "rsq")
print(collect_metrics(tune_reg) %>% filter(.metric == "rmse") %>% group_by(mtry, min_n) %>% summarise(rmse = mean(mean), .groups = "drop") %>%
        pivot_wider(names_from = min_n, values_from = rmse, names_prefix = "min_n_") %>% mutate(across(-mtry, ~round(.x, 3))))
print(show_best(tune_reg, metric = "rmse", n = 5))

## ---- Boosted trees ----
bt_reg_spec <- boost_tree(mtry = tune(), trees = tune(), learn_rate = tune()) %>% set_engine("xgboost") %>% set_mode("regression")
bt_reg_wf <- workflow() %>% add_model(bt_reg_spec) %>% add_recipe(rec_wage)
bt_class_spec <- boost_tree(mtry = tune(), trees = tune(), learn_rate = tune()) %>% set_engine("xgboost") %>% set_mode("classification")
bt_class_wf <- workflow() %>% add_model(bt_class_spec) %>% add_recipe(rec_penguin)
bt_grid <- grid_regular(mtry(range = c(1, 6)), trees(range = c(200, 600)), learn_rate(range = c(-10, -1)), levels = 5)
cat("learn_rate levels:", format(unique(bt_grid$learn_rate)), "\n")
load("tune_bt_reg.rda"); load("tune_bt_class.rda")
ggsave("bt_reg_autoplot.png", autoplot(tune_bt_reg) + theme_minimal(), width = 10, height = 6)
ggsave("bt_class_autoplot.png", autoplot(tune_bt_class) + theme_minimal(), width = 10, height = 6)
print(show_best(tune_bt_reg, metric = "rmse", n = 1)); best_bt_reg <- select_best(tune_bt_reg, metric = "rmse")
print(show_best(tune_bt_class, metric = "roc_auc", n = 1)); best_bt_class <- select_best(tune_bt_class, metric = "roc_auc")

cat("\n===== ACT3.1: boosted results =====\n")
cat(" wage rmse:\n"); marg(tune_bt_reg, "rmse"); cat(" wage rsq:\n"); marg(tune_bt_reg, "rsq")
print(collect_metrics(tune_bt_reg) %>% filter(.metric == "rmse", learn_rate == 0.1) %>% select(mtry, trees, mean) %>%
        pivot_wider(names_from = trees, values_from = mean, names_prefix = "trees_") %>% mutate(across(-mtry, ~round(.x, 2))))
print(collect_metrics(tune_bt_reg) %>% filter(.metric == "rmse") %>% group_by(learn_rate) %>%
        summarise(min = min(mean), max = max(mean)))
print(collect_metrics(tune_bt_reg) %>% filter(.metric == "rsq") %>% group_by(learn_rate) %>%
        summarise(min = min(mean, na.rm=TRUE), max = max(mean, na.rm=TRUE)))
cat("sd of wage_train:", sd(wage_train$wage), "; RMSE of predicting 0.5 for everyone:", sqrt(mean((wage_train$wage - 0.5)^2)),
    "; RMSE of predicting the mean:", sqrt(mean((wage_train$wage - mean(wage_train$wage))^2)), "\n")
print(show_best(tune_bt_reg, metric = "rmse", n = 5))
cat(" penguin roc_auc:\n"); marg(tune_bt_class, "roc_auc"); cat(" penguin accuracy:\n"); marg(tune_bt_class, "accuracy")
print(collect_metrics(tune_bt_class) %>% group_by(.metric, learn_rate) %>% summarise(min = min(mean), max = max(mean), .groups = "drop"))
print(show_best(tune_bt_class, metric = "roc_auc", n = 5))
print(show_best(tune_bt_class, metric = "accuracy", n = 5))

cat("\n===== Model selection table =====\n")
cat("RF RMSE", show_best(tune_reg, metric = "rmse", n = 1)$mean, " BT RMSE", show_best(tune_bt_reg, metric = "rmse", n = 1)$mean, "\n")
cat("RF AUC", show_best(tune_class, metric = "roc_auc", n = 1)$mean, " BT AUC", show_best(tune_bt_class, metric = "roc_auc", n = 1)$mean, "\n")

## ---- Final regression model ----
set.seed(3435)
final_rf_model <- finalize_workflow(rf_reg_wf, best_rf_reg) %>% fit(wage_train)
vi_rf <- final_rf_model %>% extract_fit_parsnip() %>% vip::vi()
print(vi_rf)
final_rf_model_test <- augment(final_rf_model, wage_test)
cat("\n===== Lab: RF test RMSE =====\n")
print(rmse(final_rf_model_test, truth = wage, .pred))
print(rsq(final_rf_model_test, truth = wage, .pred))
ggsave("rf_pred_vs_actual.png", final_rf_model_test %>% ggplot(aes(x = wage, y = .pred)) + geom_point(alpha = 0.5) +
         geom_abline(lty = 2) + theme_minimal(), width = 6, height = 5)

cat("\n===== ACT4.1: predicted vs actual =====\n")
d <- final_rf_model_test %>% mutate(resid = wage - .pred)
print(summary(d$.pred)); print(summary(d$wage))
print(d %>% mutate(band = cut(wage, c(0, 60, 80, 100, 125, 150, 200, 250, 400))) %>% group_by(band) %>%
        summarise(n = n(), mean_wage = mean(wage), mean_pred = mean(.pred), mean_resid = mean(resid)))
cat("share over-predicted:", mean(d$.pred > d$wage), "\n")
cat("cor(pred, wage):", cor(d$.pred, d$wage), "; slope of pred on wage:", coef(lm(.pred ~ wage, d))[2], "\n")
hi <- d$wage > 250
cat("test rows with wage > 250:", sum(hi), " share of test SSE from them:", sum(d$resid[hi]^2) / sum(d$resid^2), "\n")
cat("test RMSE excluding wage > 250 rows (same model):", sqrt(mean(d$resid[!hi]^2)), "\n")
print(sort(round(wage$wage[wage$wage > 250], 1)) %>% table() %>% head(20))
cat("distinct wage values > 250:", n_distinct(round(wage$wage[wage$wage > 250], 3)), "of", sum(wage$wage > 250), "\n")
print(wage %>% mutate(hi = wage > 250) %>% group_by(hi) %>% summarise(n = n(), adv = mean(education == "5. Advanced Degree"),
        col = mean(education == "4. College Grad"), info = mean(jobclass == "2. Information"), age = mean(age), ins = mean(health_ins == "1. Yes")))
## refit without the > 250 workers in training
set.seed(3435)
rf_no_hi <- finalize_workflow(rf_reg_wf, best_rf_reg) %>% fit(wage_train %>% filter(wage <= 250))
d2 <- augment(rf_no_hi, wage_test) %>% mutate(resid = wage - .pred)
cat("model trained without >250: test RMSE all rows", sqrt(mean(d2$resid^2)), "; on rows <= 250:", sqrt(mean(d2$resid[!hi]^2)), "\n")

## ---- Final classification model ----
set.seed(3435)
final_bt_model <- finalize_workflow(bt_class_wf, best_bt_class) %>% fit(penguin_train)
print(final_bt_model %>% extract_fit_parsnip() %>% vip::vi())
final_bt_model_test <- augment(final_bt_model, penguin_test) %>% select(species, starts_with(".pred"))
cat("\n===== Lab: BT test ROC AUC / confusion matrix =====\n")
print(roc_auc(final_bt_model_test, truth = species, .pred_Adelie:.pred_Gentoo))
print(conf_mat(final_bt_model_test, truth = species, .pred_class))
print(accuracy(final_bt_model_test, truth = species, .pred_class))

cat("\n===== ACT4.2: thresholds =====\n")
pt <- final_bt_model_test %>% mutate(row = row_number(), maxp = pmax(.pred_Adelie, .pred_Chinstrap, .pred_Gentoo),
  argmax = c("Adelie","Chinstrap","Gentoo")[max.col(cbind(.pred_Adelie, .pred_Chinstrap, .pred_Gentoo))])
cat(".pred_class identical to argmax of probabilities:", all(as.character(pt$.pred_class) == pt$argmax), "\n")
print(pt %>% filter(species != .pred_class))
print(pt %>% arrange(maxp) %>% head(6))
cat("min max-prob:", min(pt$maxp), "\n")
## per-class separation: is every true-class prob above every other-class prob for that column?
for (cl in c("Adelie","Chinstrap","Gentoo")) {
  p <- pt[[paste0(".pred_", cl)]]
  cat(sprintf("%-9s: min p among true %-9s = %.4f ; max p among others = %.4f\n", cl, cl,
              min(p[pt$species == cl]), max(p[pt$species != cl])))
}
## RF classification model on test for comparison
set.seed(3435)
final_rf_class <- finalize_workflow(rf_class_wf, best_rf_class) %>% fit(penguin_train)
rt <- augment(final_rf_class, penguin_test)
print(roc_auc(rt, truth = species, .pred_Adelie:.pred_Gentoo)); print(conf_mat(rt, species, .pred_class))

## within-species bill length vs depth (added for Activity 1.2)
print(penguins %>% group_by(species) %>% summarise(r_len_depth = cor(bill_length_mm, bill_depth_mm)))
