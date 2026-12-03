# Final cheat sheet — guide for section-writing agents

Project root: the repository root (the folder holding `main.tex`; quote paths, they may contain spaces).
The midterm sheet (`main.tex` + `cheatsheet.sty` + `sections/*.tex`) is being extended into the FINAL
sheet. The midterm material stays as Part I (distilled) and Part II (raw). The post-midterm material
goes in **Part III (distilled)** and **Part IV (raw)**, followed by ONE combined figure atlas and ONE
combined index.

Final exam: Tue Dec 8 2026, 7:30-10:30 pm, cumulative with emphasis on post-midterm material. The
practice final has 30 questions: multiple choice plus short explain/code questions. Paper notes.

## Read first
1. `work/AGENT_GUIDE.md`: the macros, document conventions, index rules and canonical vocabulary.
   They all apply. IGNORE its project-root line (it is stale; use the root above) and its midterm-only
   source list.
2. `work/LABEL_GUIDE.md`: the semantic index labels.
3. Look at the midterm sections for the house style, and copy it: `sections/d1_concepts.tex`,
   `sections/d3_evaluation.tex`, `sections/d4_rcode.tex`, `sections/d5_exam.tex`,
   `sections/d6_practice_exam.tex`. Render a page or two of `main.pdf` (pages 1-25) to see the look.

## Sources for the final material
- Detailed notes (PRIMARY): `final/notes/*.md`. Slide Sets 4-7 = `slides4_resampling_tuning.md`,
  `slides5_regularization.md`, `slides6_trees_ensembles.md`, `slides7_unsupervised.md`; labs =
  `lab4_resampling.md` ... `lab8_clustering_svm.md`; `hw4.md`, `hw5.md`, `practice_final.md`.
- Answer keys (actually run in R): `final/solutions/labs/lab{4..8}_solutions.md`,
  `final/solutions/homework/hw{4,5}_solutions.md` (code in `.../code/`).
- Slide images, to verify anything unclear and to crop figures: `work/render/slides{4,5,6,7}/pNNN.png`
  (110 dpi; for a figure crop, re-render the page at 220 dpi from `source/slides/Slide Set N - ....pdf`).
  Lab/HW plots extracted from the knitted HTML: `work/tmp/notes_a1/img_lab-{4,5,6}/`,
  `work/tmp/notes_a1/img_hw4/`, `work/tmp/notes_trees/{lab7img,lab8img,hw5img}/`.
- Citation tags: `\src{S4.12}` (Slide Set 4, slide 12), `\src{Lab 5}`, `\src{HW4 Q3}`, `\src{PF Q7}`.

## What to keep and what to toss (judgement calls, modelled on the midterm sheet)
KEEP (Part III distilled): every definition, in words and notation; every formula with its symbols
defined; algorithms as short numbered steps; assumptions; pros/cons; "what happens when parameter X goes
up/down" (bias/variance consequences); comparisons as compact tables (ridge vs lasso, bagging vs RF vs
boosting, k-means vs hierarchical ...); tidymodels code templates with what each argument does;
how to read the printed output and plots; small worked numeric examples; traps (`trap` boxes); results
from the labs/HW that teach something.
TOSS: proofs and derivation algebra (keep the final result); motivation filler; StatQuest-style
cartoon storytelling (keep only the point it makes); repeated restatements; package-loading boilerplate;
RStudio UI instructions; ISLR background that the course never covers. Exception: SVMs are covered only
by Lab 8, so a compact SVM summary IS kept, marked as ISLR background where it goes beyond the lab.
Lab-text mistakes the notes/keys found (e.g. Lab 8 tuning grids silently ignored, `penalty = 0` is not
OLS in glmnet, the backwards one-SE sort in Lab 5, unscaled k-means in Lab 8, yardstick `rsq` =
squared correlation) are exam-relevant traps: put them in `trap` boxes.
Density: terse exam-sheet style, like the midterm. Bullets and fragments, no paragraphs of prose.

## Figures (topic agents only)
The combined figure atlas continues the midterm's F1-F32. You own a number range (given in your task).
Pick up to 8 KEY charts for your topic, the ones a student would want to look at during the exam
(curves, diagrams, trees, dendrograms, coefficient paths, CV-error plots). Number them contiguously
from the start of your range; fewer is fine. For each one:
- Save a tight crop as `figs/FNN.png` (two digits, e.g. `figs/F41.png`), ~900-1300 px wide, with no
  slide title bar, logos or empty margins. Crop with PyMuPDF (`page.get_pixmap(dpi=220, clip=rect)`)
  or PIL. Run Python that reads the sources with `-I`; keep scripts in `work/tmp/<your-name>/`.
- Add an entry to YOUR atlas fragment `sections/figs_<topic>.tex`, using the existing command:
  `\atlasfig{41}{figs/F41.png}{Caption: what is plotted (axes, curves, colours) and the takeaway, \src{S5.20}, with \ix<...>{...} on the key terms.}`
  The atlas fragment contains ONLY `\atlasfig` lines (and % comments); `sections/figs_atlas.tex` already
  `\input`s it at its end (`\atlasfig` is defined there). To check it, make a scratch wrapper
  `work/tmp/<name>/atlas_check.tex` that contains the `\newcommand{\atlasfig}...` definition copied from
  the top of `sections/figs_atlas.tex`, followed by `\input{"<absolute path of your fragment>"}`, and run
  `tools/check_fragment.sh work/tmp/<name>/atlas_check.tex distilled`. Then look at the PDF it reports:
  8 figures per page, each image readable and its caption fitting under it.
- Refer to each figure from your distilled text with `\fref{41}` where it helps.
  (`\fref` warnings about undefined labels are expected in the standalone check.)

## Index (required)
- Index densely with the canonical vocabulary (work/AGENT_GUIDE.md), plus new final-topic terms in
  the same style, e.g.: cross-validation, k-fold cross-validation, leave-one-out cross-validation (LOOCV),
  validation set approach, bootstrap, out-of-bag (OOB) error, stratified cross-validation, up-sampling,
  down-sampling, hyperparameter tuning, grid search, one-standard-error rule, subset selection,
  best subset selection, forward stepwise selection, backward stepwise selection, shrinkage,
  regularization, ridge regression, lasso, elastic net, penalty, mixture, L1 penalty, L2 penalty,
  polynomial regression, step function, decision tree, regression tree, classification tree,
  recursive binary splitting, terminal node, internal node, cost-complexity pruning, Gini index,
  entropy, classification error rate, bagging, random forest, boosting, gradient boosting, learning
  rate, variable importance, principal component analysis (PCA), principal component, loading,
  scree plot, proportion of variance explained (PVE), k-means clustering, hierarchical clustering,
  dendrogram, linkage, complete linkage, single linkage, average linkage, centroid linkage,
  within-cluster variation, support vector machine (SVM), support vector classifier, maximal margin
  classifier, support vector, margin, kernel, radial kernel, polynomial kernel, cost.
  Functions/args with \ixc: vfold_cv(), v, loo_cv(), validation_split(), bootstraps(), tune(),
  grid_regular(), levels, tune_grid(), collect_metrics(), autoplot(), show_best(), select_best(),
  select_by_one_std_err(), finalize_workflow(), last_fit(), collect_predictions(), penalty, mixture,
  glmnet, step_upsample(), step_downsample(), over_ratio, under_ratio, themis, decision_tree(),
  cost_complexity, tree_depth, min_n, rpart, rpart.plot(), rand_forest(), mtry, trees, ranger,
  importance, boost_tree(), learn_rate, xgboost, vip(), k_means(), num_clusters, tidyclust,
  tune_cluster(), svm_linear(), svm_rbf(), svm_poly(), kernlab, step_poly(), degree, extract_fit_engine().
- **Give EVERY index call you write a semantic label** from LABEL_GUIDE.md (`\ix<definition>{lasso}`,
  `\ixc<in R>{tune\_grid()}`, `(*@\ixch<in R>{vfold\_cv()}@*)`). Labelling is cheapest while you write.
- If a new term is a spelling variant of an existing one, do NOT edit index_aliases.tex; list it in
  your final report and the coordinator will add the alias.

## Files and checks
- Edit ONLY the files named in your task (+ your `figs/FNN.png` range). Scratch in `work/tmp/<name>/`.
  Do not edit main.tex, cheatsheet.sty, index_aliases.tex, other agents' files, or anything in final/ or source/.
- Compile check: `tools/check_fragment.sh sections/<file>.tex distilled` (or `raw`). Fix ALL errors and
  overfull boxes > 10pt. Render a page of the reported PDF to eyeball the layout. Delete only the
  chk.XXXXXX dirs your runs printed.
- Every index call must carry a label: `grep -nE '\\(ixch|ixc|ixh|ix)[[{]' sections/<file>.tex` must print nothing.
- Do not run git or latexmk on main.tex.
- Final report: files written, page count from the check, figures added (numbers and topics), new index
  terms or aliases, anything uncertain.
