## Robustness check for Activity 4a: best k over k = 5..20 for different fold assignments
suppressPackageStartupMessages({library(tidymodels); library(ISLR)})
tidymodels_prefer()
Auto <- tibble(ISLR::Auto) %>% mutate(origin = factor(origin))
set.seed(3435)
Auto_split <- initial_split(Auto, strata = mpg, prop = 0.7)
Auto_train <- training(Auto_split)
rec <- recipe(mpg ~ horsepower + displacement + weight + origin, data = Auto_train) %>% step_dummy(origin)
wf <- workflow() %>% add_recipe(rec) %>%
  add_model(nearest_neighbor(neighbors = tune()) %>% set_mode("regression") %>% set_engine("kknn"))
grid <- grid_regular(neighbors(range = c(5, 20)), levels = 16)
for (sd in c(1, 2, 3, 131, 2023)) {
  set.seed(sd); folds <- vfold_cv(Auto_train, v = 10)
  r <- tune_grid(wf, folds, grid = grid, metrics = metric_set(rmse, rsq, mae))
  cm <- collect_metrics(r) %>% filter(.metric == "rmse")
  cat(sprintf("seed %4d: best-RMSE k = %2d (RMSE %.3f); RMSE at k=10 = %.3f; one-SE k = %2d; best-MAE k = %2d\n",
      sd, select_best(r, metric = "rmse")$neighbors, min(cm$mean), cm$mean[cm$neighbors == 10],
      select_by_one_std_err(r, desc(neighbors), metric = "rmse")$neighbors,
      select_best(r, metric = "mae")$neighbors))
}
