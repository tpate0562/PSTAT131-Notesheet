## Lab 8: Clustering and SVM -- lab code (in order) + worked walk-through checks
suppressPackageStartupMessages({
  library(tidymodels); library(ISLR); library(ISLR2); library(tidyverse); library(glmnet); library(modeldata)
  library(kernlab); library(tidyclust); library(corrplot); library(palmerpenguins)
})
tidymodels_prefer()
options(width = 110, pillar.sigfig = 4)
cat("tidyclust", as.character(packageVersion("tidyclust")), " kernlab", as.character(packageVersion("kernlab")), "\n")

penguins <- as_tibble(palmerpenguins::penguins) %>% drop_na()
set.seed(3435)
penguin_split <- initial_split(penguins, strata = "species")
penguin_train <- training(penguin_split); penguin_test <- testing(penguin_split)
penguin_folds <- vfold_cv(penguin_train, v = 5, strata = "species")
penguin_pal <- c("#fb7504", "#c65ccc", "#047374")
print(penguin_train %>% group_by(species) %>% summarise(n = n(), mass = mean(body_mass_g), sd_mass = sd(body_mass_g),
                                                          bill = mean(bill_length_mm), sd_bill = sd(bill_length_mm)))
cat("overall sd: mass", sd(penguin_train$body_mass_g), " bill", sd(penguin_train$bill_length_mm), "\n")

## ---- k-means ----
kmeans_spec <- k_means(num_clusters = tune())
kmeans_rec <- recipe(~ body_mass_g + bill_length_mm, data = penguin_train)
kmeans_wflow <- workflow(kmeans_rec, kmeans_spec)
clust_num_grid <- grid_regular(num_clusters(), levels = 10)
print(clust_num_grid$num_clusters)
kmeans_res <- tune_cluster(kmeans_wflow, penguin_folds, clust_num_grid,
                           metrics = cluster_metric_set(sse_within_total, sse_total, sse_ratio))
ggsave("kmeans_autoplot.png", autoplot(kmeans_res), width = 9, height = 4)
cat("\n===== k-means CV metrics (mean over 5 folds) =====\n")
km <- collect_metrics(kmeans_res) %>% select(num_clusters, .metric, mean) %>% pivot_wider(names_from = .metric, values_from = mean)
km <- km %>% mutate(drop_in_ratio = dplyr::lag(sse_ratio) - sse_ratio)
print(km, n = 10)
print(collect_metrics(kmeans_res) %>% filter(.metric == "sse_ratio") %>% select(num_clusters, mean, std_err))

## k = 3 on the full training set, as in the lab's (unscaled) recipe, compared with species
set.seed(3435)
km3 <- finalize_workflow(kmeans_wflow, tibble(num_clusters = 3)) %>% fit(penguin_train)
cat("\n===== k = 3, UNSCALED (lab recipe) =====\n")
print(extract_centroids(km3))
cl3 <- extract_cluster_assignment(km3)$.cluster
print(table(cluster = cl3, species = penguin_train$species))
print(sse_ratio(km3))
## same but with normalized features
kmeans_rec_n <- recipe(~ body_mass_g + bill_length_mm, data = penguin_train) %>% step_normalize(all_predictors())
set.seed(3435)
km3n <- workflow(kmeans_rec_n, k_means(num_clusters = 3)) %>% fit(penguin_train)
cat("\n===== k = 3, NORMALIZED =====\n")
print(extract_centroids(km3n))
print(table(cluster = extract_cluster_assignment(km3n)$.cluster, species = penguin_train$species))
## agreement summary: best one-to-one match accuracy
match_acc <- function(cl, sp) { t <- table(cl, sp); sum(apply(t, 1, max)) / sum(t) }
cat("purity unscaled:", match_acc(cl3, penguin_train$species), " normalized:",
    match_acc(extract_cluster_assignment(km3n)$.cluster, penguin_train$species), "\n")
## predict clusters for test penguins (normalized model)
print(table(cluster = predict(km3n, penguin_test)$.pred_cluster, species = penguin_test$species))

## ---- SVM ----
print(penguin_train %>% count(sex))
print(penguin_train %>% group_by(sex) %>% summarise(mass = mean(body_mass_g), bill = mean(bill_length_mm)))
svm_rec <- recipe(sex ~ bill_length_mm + body_mass_g, data = penguin_train) %>% step_normalize(all_predictors())
svm_linear_spec <- svm_poly(degree = 1, cost = tune()) %>% set_mode("classification") %>% set_engine("kernlab")
svm_linear_wkflow <- workflow() %>% add_recipe(svm_rec) %>% add_model(svm_linear_spec)
svm_linear_grid <- grid_regular(cost(), degree(), levels = 5)
cat("\nsvm_linear_grid:", nrow(svm_linear_grid), "rows\n"); print(svm_linear_grid, n = 6)
print(cost())
svm_linear_res <- tryCatch(tune_grid(svm_linear_wkflow, penguin_folds, svm_linear_grid),
                           error = function(e) { cat("tune_grid ERROR with degree in grid:\n", conditionMessage(e), "\n"); NULL })
if (is.null(svm_linear_res)) {
  cat("-> re-running with grid_regular(cost(), levels = 5)\n")
  svm_linear_grid <- grid_regular(cost(), levels = 5)
  svm_linear_res <- tune_grid(svm_linear_wkflow, penguin_folds, svm_linear_grid)
}
ggsave("svm_linear_autoplot.png", autoplot(svm_linear_res), width = 8, height = 4)
cat("\n===== linear SVM CV =====\n")
print(collect_metrics(svm_linear_res) %>% select(cost, .metric, mean, std_err) %>% arrange(.metric, cost), n = 30)
svm_best_linear <- select_best(svm_linear_res, metric = "roc_auc"); print(svm_best_linear)
svm_final_linear_fit <- finalize_workflow(svm_linear_wkflow, svm_best_linear) %>% fit(penguin_train)
print(extract_fit_engine(svm_final_linear_fit))
png("svm_linear_plot.png", 700, 600); plot(extract_fit_engine(svm_final_linear_fit)); dev.off()

svm_rbf_spec <- svm_rbf(cost = tune()) %>% set_mode("classification") %>% set_engine("kernlab")
svm_rbf_wkflow <- workflow() %>% add_recipe(svm_rec) %>% add_model(svm_rbf_spec)
svm_rbf_grid <- grid_regular(cost(), levels = 5)
print(svm_rbf_grid$cost)
svm_rbf_res <- tune_grid(svm_rbf_wkflow, penguin_folds, svm_rbf_grid)
ggsave("svm_rbf_autoplot.png", autoplot(svm_rbf_res), width = 8, height = 4)
cat("\n===== radial SVM CV =====\n")
print(collect_metrics(svm_rbf_res) %>% select(cost, .metric, mean, std_err) %>% arrange(.metric, cost), n = 30)
svm_best_radial <- select_best(svm_rbf_res, metric = "roc_auc"); print(svm_best_radial)
svm_final_radial_fit <- finalize_workflow(svm_rbf_wkflow, svm_best_radial) %>% fit(penguin_train)
print(extract_fit_engine(svm_final_radial_fit))
png("svm_rbf_plot.png", 700, 600); plot(extract_fit_engine(svm_final_radial_fit)); dev.off()

cat("\n===== radial SVM on test =====\n")
te <- augment(svm_final_radial_fit, penguin_test) %>% select(sex, starts_with(".pred"))
print(head(te))
print(roc_auc(te, sex, .pred_female))
print(conf_mat(te, sex, .pred_class))
print(metric_set(accuracy, sensitivity, specificity)(te, truth = sex, estimate = .pred_class))
ggsave("svm_rbf_roc.png", roc_curve(te, sex, .pred_female) %>% autoplot(), width = 5, height = 5)
cat("\n===== linear SVM on test (comparison only) =====\n")
tl <- augment(svm_final_linear_fit, penguin_test)
print(roc_auc(tl, sex, .pred_female)); print(accuracy(tl, sex, .pred_class)); print(conf_mat(tl, sex, .pred_class))
cat("\n===== adding species as a predictor (radial, cost from above; illustration) =====\n")
rec_sp <- recipe(sex ~ bill_length_mm + body_mass_g + species, data = penguin_train) %>%
  step_dummy(species) %>% step_normalize(all_predictors())
r_sp <- workflow() %>% add_recipe(rec_sp) %>% add_model(svm_rbf(cost = svm_best_radial$cost) %>% set_mode("classification") %>% set_engine("kernlab")) %>%
  fit_resamples(penguin_folds)
print(collect_metrics(r_sp))
