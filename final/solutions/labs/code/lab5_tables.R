## Lab 5: compact penalty x mixture tables from the saved tuning results
suppressPackageStartupMessages(library(tidymodels))
r <- readRDS("tune_res.rds")
tab <- function(res, met, d = 3) {
  m <- collect_metrics(res) %>% filter(.metric == met) %>%
    mutate(penalty = round(penalty, 3), mixture = round(mixture, 2), mean = round(mean, d)) %>%
    select(penalty, mixture, mean) %>% pivot_wider(names_from = mixture, values_from = mean)
  cat("\n", met, " (rows = penalty, cols = mixture)\n"); print(as.data.frame(m), row.names = FALSE)
}
tab(r$c, "roc_auc"); tab(r$c, "accuracy"); tab(r$c, "brier_class"); tab(r$h, "rmse", 1)
print(collect_metrics(r$c) %>% filter(.metric == "roc_auc") %>% arrange(desc(mean)) %>% slice(1) )
