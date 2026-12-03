## Lab 6: Beyond Linearity -- lab code (in order) + all activities
suppressPackageStartupMessages({
  library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(glmnet); library(modeldata)
  library(ggthemes); library(janitor); library(naniar); library(corrplot); library(patchwork); library(rpart.plot)
})
tidymodels_prefer()
options(width = 110)
wage <- as_tibble(Wage) %>% clean_names()

cat("\n===== ACT1.1: ?Wage help =====\n")
tools::Rd2txt(tools::Rd_db("ISLR")[["Wage.Rd"]], options = list(underline_titles = FALSE))
glimpse(wage)
cat("missing values:", sum(is.na(wage)), "\n")
print(round(cor(wage %>% select(where(is.numeric), -logwage)), 3))

cat("\n===== ACT1.2: region =====\n")
print(table(wage$region))
cat("levels of region factor:", nlevels(wage$region), "; observed levels:", n_distinct(wage$region), "\n")

cat("\n===== ACT1.3: mean wage by education x marital status =====\n")
print(wage %>% group_by(education) %>% summarise(n = n(), mean_wage = mean(wage)))
print(wage %>% group_by(maritl) %>% summarise(n = n(), mean_wage = mean(wage)))
tab <- wage %>% group_by(education, maritl) %>% summarise(mean_wage = round(mean(wage), 1), .groups = "drop") %>%
  pivot_wider(names_from = maritl, values_from = mean_wage)
print(as.data.frame(tab))
print(as.data.frame(wage %>% count(education, maritl) %>% pivot_wider(names_from = maritl, values_from = n)))

cat("\n===== ACT1.4: health insurance by job class =====\n")
print(wage %>% count(jobclass, health_ins) %>% group_by(jobclass) %>% mutate(prop = round(n/sum(n), 3)))
print(prop.test(table(wage$jobclass, wage$health_ins)))
print(summary(wage$wage)); print(summary(wage$age))
cat("wage > 250:", sum(wage$wage > 250), "\n")

## ---- Initial split ----
set.seed(3435)
wage_split <- initial_split(wage, strata = "wage")
wage_train <- training(wage_split); wage_test <- testing(wage_split)
wage_folds <- vfold_cv(wage_train, v = 5, strata = "wage")
cat("train", nrow(wage_train), "test", nrow(wage_test), "\n")

## ---- Polynomial regression tuning ----
rec_poly <- recipe(wage ~ age, data = wage_train) %>% step_poly(age, degree = tune())
lm_spec <- linear_reg() %>% set_mode("regression") %>% set_engine("lm")
poly_wf <- workflow() %>% add_model(lm_spec) %>% add_recipe(rec_poly)
degree_grid <- grid_regular(degree(range = c(1, 10)), levels = 10)
print(degree_grid$degree)
poly_tune <- tune_grid(poly_wf, resamples = wage_folds, grid = degree_grid)
ggsave("poly_autoplot.png", autoplot(poly_tune), width = 7, height = 4)
cat("\n===== Lab: poly CV metrics =====\n")
print(collect_metrics(poly_tune) %>% select(degree, .metric, mean, std_err) %>%
        pivot_wider(names_from = .metric, values_from = c(mean, std_err)), n = 10)
best_degree <- select_best(poly_tune)
print(best_degree)
print(select_best(poly_tune, metric = "rsq"))
print(select_by_one_std_err(poly_tune, degree, metric = "rmse"))
poly_final <- finalize_workflow(poly_wf, best_degree)
poly_final_fit <- fit(poly_final, data = wage_train)
wage_metrics <- metric_set(rmse, rsq)
cat("\n===== Lab: poly test metrics =====\n")
print(augment(poly_final_fit, new_data = wage_test) %>% wage_metrics(wage, .pred))

## ---- ACT2.1: folds vs test, and training ----
cat("\n===== ACT2.1 =====\n")
print(collect_metrics(poly_tune) %>% filter(degree == best_degree$degree))
print(augment(poly_final_fit, new_data = wage_train) %>% wage_metrics(wage, .pred))

## ---- ACT2.2: degree 10 vs best degree on test (illustration) ----
cat("\n===== ACT2.2 =====\n")
for (d in c(1, 2, 3, 4, 10)) {
  f <- fit(finalize_workflow(poly_wf, tibble(degree = d)), wage_train)
  te <- augment(f, new_data = wage_test) %>% wage_metrics(wage, .pred)
  tr <- augment(f, new_data = wage_train) %>% wage_metrics(wage, .pred)
  cat(sprintf("degree %2d: train RMSE %.3f R2 %.4f | test RMSE %.3f R2 %.4f\n", d,
      tr$.estimate[1], tr$.estimate[2], te$.estimate[1], te$.estimate[2]))
}
## predictions at the age extremes for degree 3 vs 10
f3 <- fit(finalize_workflow(poly_wf, tibble(degree = 3)), wage_train)
f10 <- fit(finalize_workflow(poly_wf, tibble(degree = 10)), wage_train)
ages <- tibble(age = c(18, 20, 25, 40, 60, 75, 80))
print(ages %>% mutate(pred_deg3 = predict(f3, ages)$.pred, pred_deg10 = predict(f10, ages)$.pred))
cat("age range train:", range(wage_train$age), " test:", range(wage_test$age), "\n")

## ---- Pruned decision trees ----
rec_tree <- recipe(wage ~ ., data = wage_train) %>% step_rm(region, logwage) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())
tree_spec <- decision_tree(cost_complexity = tune()) %>% set_engine("rpart") %>% set_mode("regression")
tree_wf <- workflow() %>% add_model(tree_spec) %>% add_recipe(rec_tree)
param_grid <- grid_regular(cost_complexity(range = c(-3, -1)), levels = 10)
tune_tree <- tune_grid(tree_wf, resamples = wage_folds, grid = param_grid)
ggsave("tree_autoplot.png", autoplot(tune_tree), width = 7, height = 4)
cat("\n===== Lab: tree CV metrics =====\n")
print(collect_metrics(tune_tree) %>% select(cost_complexity, .metric, mean, std_err) %>%
        pivot_wider(names_from = .metric, values_from = c(mean, std_err)), n = 10)
best_complexity <- select_best(tune_tree)
print(best_complexity)
tree_final <- finalize_workflow(tree_wf, best_complexity)
tree_final_fit <- fit(tree_final, data = wage_train)
png("tree_plot.png", width = 1400, height = 900); rpart.plot(extract_fit_engine(tree_final_fit)); dev.off()
print(extract_fit_engine(tree_final_fit))
cat("number of leaves:", sum(extract_fit_engine(tree_final_fit)$frame$var == "<leaf>"), "\n")
cat("\n===== Lab: tree test metrics =====\n")
print(augment(tree_final_fit, new_data = wage_test) %>% wage_metrics(wage, .pred))

## ---- ACT3.1: keep logwage ----
cat("\n===== ACT3.1: keep logwage =====\n")
rec_tree_lw <- recipe(wage ~ ., data = wage_train) %>% step_rm(region) %>%
  step_dummy(all_nominal_predictors()) %>% step_normalize(all_predictors())
tree_wf_lw <- workflow() %>% add_model(tree_spec) %>% add_recipe(rec_tree_lw)
tune_tree_lw <- tune_grid(tree_wf_lw, resamples = wage_folds, grid = param_grid)
print(collect_metrics(tune_tree_lw) %>% select(cost_complexity, .metric, mean) %>%
        pivot_wider(names_from = .metric, values_from = mean), n = 10)
best_lw <- select_best(tune_tree_lw, metric = "rmse"); print(best_lw)
fit_lw <- fit(finalize_workflow(tree_wf_lw, best_lw), wage_train)
print(extract_fit_engine(fit_lw))
print(round(extract_fit_engine(fit_lw)$variable.importance, 0))
print(augment(fit_lw, new_data = wage_test) %>% wage_metrics(wage, .pred))
cat("cor(wage, logwage) =", cor(wage$wage, wage$logwage), "; all.equal(wage, exp(logwage)):",
    isTRUE(all.equal(wage$wage, exp(wage$logwage))), "\n")
## also: linear regression with logwage
lmlw <- workflow() %>% add_recipe(rec_tree_lw) %>% add_model(lm_spec) %>% fit(wage_train)
print(augment(lmlw, new_data = wage_test) %>% wage_metrics(wage, .pred))

## ---- ACT3.2: unpruned tree ----
cat("\n===== ACT3.2: unpruned vs pruned =====\n")
for (cp in c(0, 1e-4, 1e-3, best_complexity$cost_complexity, 0.01, 0.1)) {
  spec <- decision_tree(cost_complexity = cp, min_n = 2) %>% set_engine("rpart") %>% set_mode("regression")
  f <- workflow() %>% add_recipe(rec_tree) %>% add_model(spec) %>% fit(wage_train)
  nl <- sum(extract_fit_engine(f)$frame$var == "<leaf>")
  tr <- augment(f, new_data = wage_train) %>% wage_metrics(wage, .pred)
  te <- augment(f, new_data = wage_test) %>% wage_metrics(wage, .pred)
  cat(sprintf("cp = %.5f, min_n = 2: leaves %4d | train RMSE %.2f R2 %.3f | test RMSE %.2f R2 %.3f\n",
      cp, nl, tr$.estimate[1], tr$.estimate[2], te$.estimate[1], te$.estimate[2]))
}
## CV of an unpruned tree (cp = 0, default min_n = 20 and min_n = 2)
for (mn in c(20, 2)) {
  spec <- decision_tree(cost_complexity = 0, min_n = mn) %>% set_engine("rpart") %>% set_mode("regression")
  r <- workflow() %>% add_recipe(rec_tree) %>% add_model(spec) %>% fit_resamples(wage_folds)
  cat("CV, cp = 0, min_n =", mn, ":\n"); print(collect_metrics(r))
}

## ---- ACT3.3: useful predictors ----
cat("\n===== ACT3.3: variable importance (rpart, final pruned tree) =====\n")
print(round(extract_fit_engine(tree_final_fit)$variable.importance, 0))
cat("\n split variables used:\n")
print(table(extract_fit_engine(tree_final_fit)$frame$var))
print(wage_train %>% group_by(education) %>% summarise(mean_wage = mean(wage), n = n()))
print(wage_train %>% group_by(health_ins) %>% summarise(mean_wage = mean(wage), n = n()))
