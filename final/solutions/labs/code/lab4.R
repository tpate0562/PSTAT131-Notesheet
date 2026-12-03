## Lab 4: Resampling -- lab code (in order) + all activities
suppressPackageStartupMessages({
  library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(ggthemes)
})
tidymodels_prefer()
options(width = 100)

Auto <- tibble(ISLR::Auto) %>% mutate(origin = factor(origin))

## ---- Activity 1: help page for Auto ----
cat("\n===== ACT1: ?Auto help page =====\n")
rd <- tools::Rd_db("ISLR")[["Auto.Rd"]]
tools::Rd2txt(rd, options = list(underline_titles = FALSE))
glimpse(Auto)
print(summary(Auto$mpg))

## ---- Initial split ----
set.seed(3435)
Auto_split <- initial_split(Auto, strata = mpg, prop = 0.7)
print(Auto_split)
Auto_train <- training(Auto_split)
Auto_test <- testing(Auto_split)
print(dim(Auto_train)); print(dim(Auto_test))

## ---- Validation set ----
Auto_valid <- validation_split(Auto_train, prop = .75, strata = mpg)
print(Auto_valid)

Auto_recipe <- recipe(mpg ~ horsepower + displacement + weight + origin, data = Auto_train) %>%
  step_dummy(origin)
lm_mod <- linear_reg() %>% set_mode("regression") %>% set_engine("lm")
lm_wkflow <- workflow() %>% add_model(lm_mod) %>% add_recipe(Auto_recipe)
lm_fit_val <- lm_wkflow %>% fit_resamples(resamples = Auto_valid)
cat("\n===== Lab: MLR on validation set =====\n")
print(collect_metrics(lm_fit_val))

knn_mod <- nearest_neighbor(neighbors = 5) %>% set_mode("regression") %>% set_engine("kknn")
knn_wkflow <- workflow() %>% add_model(knn_mod) %>% add_recipe(Auto_recipe)
knn_fit_val <- knn_wkflow %>% fit_resamples(resamples = Auto_valid)
cat("\n===== Lab: KNN(5), 4 predictors, validation set =====\n")
print(collect_metrics(knn_fit_val))
final_val_fit <- fit(knn_wkflow, Auto_train)
print(augment(final_val_fit, new_data = Auto_test) %>% rmse(truth = mpg, estimate = .pred))

## ---- k-fold CV ----
knn_mod_cv <- nearest_neighbor(neighbors = tune()) %>% set_mode("regression") %>% set_engine("kknn")
knn_wkflow_cv <- workflow() %>% add_model(knn_mod_cv) %>% add_recipe(Auto_recipe)
Auto_folds <- vfold_cv(Auto_train, v = 10)
print(Auto_folds)
neighbors_grid <- grid_regular(neighbors(range = c(1, 10)), levels = 10)
tune_res <- tune_grid(object = knn_wkflow_cv, resamples = Auto_folds, grid = neighbors_grid)
cat("\n===== Lab: CV k = 1..10 =====\n")
print(collect_metrics(tune_res), n = 20)
print(show_best(tune_res, metric = "rmse"))
best_neighbors <- select_by_one_std_err(tune_res, desc(neighbors), metric = "rmse")
print(best_neighbors)
final_wf <- finalize_workflow(knn_wkflow_cv, best_neighbors)
final_fit <- fit(final_wf, Auto_train)
print(augment(final_fit, new_data = Auto_test) %>% rmse(truth = mpg, estimate = .pred))

## ---- Bootstrap ----
Auto_boots <- bootstraps(Auto)
boot_fn <- function(split) {
  lm_fit <- linear_reg() %>% set_engine("lm") %>% fit(mpg ~ horsepower, data = analysis(split))
  return(tidy(lm_fit))
}
boot_res <- Auto_boots %>% mutate(models = map(splits, boot_fn))
cat("\n===== Lab: bootstrap summary (25 resamples of full Auto) =====\n")
boot_summ <- boot_res %>% unnest(models) %>% group_by(term) %>%
  summarise(mean = mean(estimate), sd = sd(estimate))
print(boot_summ)

############################ ACTIVITIES ############################
## ---- Activity 2: SLR mpg ~ horsepower on validation set ----
cat("\n===== ACT2: SLR mpg ~ horsepower, validation set =====\n")
slr_recipe <- recipe(mpg ~ horsepower, data = Auto_train)
slr_wkflow <- workflow() %>% add_model(lm_mod) %>% add_recipe(slr_recipe)
slr_fit_val <- slr_wkflow %>% fit_resamples(resamples = Auto_valid)
print(collect_metrics(slr_fit_val))

## ---- Activity 3: KNN(5), mpg ~ horsepower on validation set ----
cat("\n===== ACT3: KNN(5), mpg ~ horsepower, validation set =====\n")
knn_slr_wkflow <- workflow() %>% add_model(knn_mod) %>% add_recipe(slr_recipe)
knn_slr_fit_val <- knn_slr_wkflow %>% fit_resamples(resamples = Auto_valid)
print(collect_metrics(knn_slr_fit_val))

## ---- Activity 4a: grid k = 5..20 ----
cat("\n===== ACT4a: CV k = 5..20 =====\n")
neighbors_grid2 <- grid_regular(neighbors(range = c(5, 20)), levels = 16)
print(neighbors_grid2$neighbors)
## ---- Activity 4b: add MAE via metric_set ----
tune_res2 <- tune_grid(object = knn_wkflow_cv, resamples = Auto_folds, grid = neighbors_grid2,
                       metrics = metric_set(rmse, rsq, mae))
print(collect_metrics(tune_res2) %>% filter(.metric == "rmse") %>% select(neighbors, mean, std_err), n = 16)
print(show_best(tune_res2, metric = "rmse"))
print(select_best(tune_res2, metric = "rmse"))
print(select_by_one_std_err(tune_res2, desc(neighbors), metric = "rmse"))
print(show_best(tune_res2, metric = "rsq"))
cat("\n===== ACT4b: MAE by k =====\n")
print(collect_metrics(tune_res2) %>% filter(.metric == "mae") %>% select(neighbors, mean, std_err), n = 16)
print(show_best(tune_res2, metric = "mae"))
p_mae <- autoplot(tune_res2, metric = "mae")
ggsave("act4b_mae.png", p_mae, width = 6, height = 4)
## finalize with best-rmse k and the one-SE k, for test RMSE (illustration only)
for (kk in unique(c(select_best(tune_res2, metric = "rmse")$neighbors,
                    select_by_one_std_err(tune_res2, desc(neighbors), metric = "rmse")$neighbors))) {
  wf <- finalize_workflow(knn_wkflow_cv, tibble(neighbors = kk))
  cat("test RMSE with k =", kk, ":",
      augment(fit(wf, Auto_train), new_data = Auto_test) %>% rmse(mpg, .pred) %>% pull(.estimate), "\n")
}

## ---- Activity 5a: density of bootstrapped slope ----
cat("\n===== ACT5a: slope density =====\n")
slope_mean <- boot_summ %>% filter(term == "horsepower") %>% pull(mean)
p_slope <- boot_res %>% unnest(models) %>% filter(term == "horsepower") %>%
  ggplot(aes(x = estimate)) + geom_density() +
  geom_vline(xintercept = slope_mean) + theme_bw()
ggsave("act5a_slope_density.png", p_slope, width = 6, height = 4)
print(boot_res %>% unnest(models) %>% filter(term == "horsepower") %>% pull(estimate) %>% summary())

## ---- Activity 5b: compare bootstrap SDs to lm SEs ----
cat("\n===== ACT5b: lm on Auto_train =====\n")
lm_train <- lm(mpg ~ horsepower, data = Auto_train)
print(summary(lm_train)$coefficients)
cat("\n lm on full Auto (same data the bootstrap resampled) \n")
print(summary(lm(mpg ~ horsepower, data = Auto))$coefficients)
cat("\n 1000 bootstrap resamples (set.seed(131)) for a stabler SD \n")
set.seed(131)
boot1000 <- bootstraps(Auto, times = 1000) %>% mutate(models = map(splits, boot_fn)) %>%
  unnest(models) %>% group_by(term) %>% summarise(mean = mean(estimate), sd = sd(estimate))
print(boot1000)
