# CLAUDE.md

## Project
Group project for the Machine Learning course (1st year MEI/MEB, Coimbra Engineering Academy, 2026/27).
- M1: prepare a dataset for binary classification (description, visualisation, cleaning, transformation, encoding, pipelines).
- M2: supervised learning (shortlist of classifiers, cross-validation, fine-tuning, metrics chosen from the data) and unsupervised learning (test whether clustering as a preprocessing step improves the classifiers, evaluated with unsupervised metrics).
- The assignment texts in `docs/` are the source of truth. When a change relates to a requirement, name the point (for example "M1 point 3", "M2 2.2").
- Lecture slides are in `docs/` too: `capIV_Validation_1_59.pdf` (validation and metrics), `capV_Supervised_01_Regression_01.pdf` (75 slides), `capV_Supervised_02_Classification_02.pdf` (99), `capV_Supervised_03_Classification.pdf` (90). Cite slide numbers from these files, checked against the PDF, never from memory. Useful capIV slides: cross-validation 8-9, FN vs FP 27-29, accuracy and imbalance 30-31 and 58, sensitivity/specificity/GM 32-34, precision and recall 36-38, F1 39, ROC-AUC 44-48. PR-AUC is not in the lecture (source: scikit-learn).
- Status (10 December 2026): M1 is finished and reviewed. M2: step 0 (shared setup) is done. 2.1a (Karlo) and 2.1b models (Petar: Random Forest, HistGradientBoosting, MLP) are done, merged into one notebook and pushed; `BEST_MODELS` holds five tuned, unfitted pipelines (results under "2.1a results" and "2.1b results" below), so Jakub can work on them now. Latest notebook changes (10 December): 2.1b stores `clone(...)` in `BEST_MODELS`; the comparison section starts with the results table and a note on CV optimism; the final evaluation section has placeholders for the threshold choice and the check over time. Next: 2.2 (Jakub); Petar: shortlist justification, the 2.1 comparison, the threshold, the decision on the check over time, and the final test on 12 December. See "Open items" below.

## M2 requirements (`docs/Practical_Project_M2_26_27.docx`)
- 2.1 Supervised: justified shortlist of classifiers for a binary problem; data prepared for the classifiers; cross-validation when comparing candidates; fine-tuning; metrics chosen from the data; justified comparison.
- 2.2 Unsupervised: test whether clustering as a pre-processing step improves the 2.1 classifiers (`annex1_M2.pdf`: KMeans inside a `Pipeline` before the classifier, k chosen with `GridSearchCV`); several clustering algorithms (`annex2_M2.pdf`, scikit-learn clustering page); data prepared for clustering; evaluation with unsupervised metrics (silhouette, Davies-Bouldin, Calinski-Harabasz, inertia).
- Deliverables: Jupyter notebook, report (max. 10 pages, concise and objective), 10-minute ppt with equal participation of all members. Zip (`*.ipynb`, `*.csv`, `*.doc`, `*.ppt`) on nonio by 13 December 2026, 23:59, named `FirstLast_number_FirstLast_number`. Presentation on 14 or 15 December 2026. Groups stay as in M1. M2 is 25% of the grade.
- Open question for the professor (not asked yet): the M2 text speaks of "the two elements of the group" (equal participation in the presentation) and gives a zip name for two students, but our group has three members. Ask how the zip is named for three (presumably `FirstLast_number_FirstLast_number_FirstLast_number`) and confirm the presentation split for three.

## Dataset
Hotel Booking Demand (Antonio, Almeida and Nunes 2019, Data in Brief 22), `data/raw/hotel_bookings.csv`.
Target: `is_canceled` (1 = cancelled). Moment of prediction: before arrival.

Decisions already made in M1 (do not change without the team agreeing):
- Removed as leakage: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country`, `required_car_parking_spaces`. `days_in_waiting_list` is kept (known before arrival; team decision, December 2026).
- Time split: arrivals 2015-2016 = train, 2017 = test. The test set is only used for the final evaluation in M2.
- Exact duplicate rows removed from train and test; invalid rows (0 guests, adr > 1000) removed from train only.
- All fitted preprocessing lives in the scikit-learn `ColumnTransformer` from Part 3 and must be fitted on training data only (inside the CV `Pipeline` in M2).

Facts M2 builds on (outputs of the M1 notebook):
- Input for M2: `data/interim/train_clean.csv` (52,430 rows) and `test_clean.csv` (30,628 rows), 23 features + `is_canceled`. The preprocessor (`data/processed/preprocessor.joblib`, or the definition in M1 sections 17 "Features and target" and 18 "Sub-pipelines and `ColumnTransformer`") produces 43 columns.
- Row counts to use everywhere (M1 notebook outputs after the review fix, commit 31a6045; report, slides and M2 must agree): 119,390 rows in the raw data, split by year into train 78,703 (2015-2016) and test 40,687 (2017); 83,162 after removing exact duplicates (train 52,534 + test 30,628); train 52,534 after removing duplicates (25.9% cancelled, M1 section 10 "Duplicates"), then 52,430 after removing invalid rows (M1 section 12 "Invalid rows") = final train; test 30,628 (no invalid-row removal on test). Older plans and drafts written before the review use 83,157 / 52,531 / 52,427: these are outdated (keeping `days_in_waiting_list` made a few rows no longer duplicates). The 25.9% is the same at 52,534 and 52,430 rows after rounding.
- Class balance: 25.9% cancelled in train, 32.5% in test. The shift is not seasonal (train January-August: 26.4%). Accuracy alone is misleading (Dummy reaches 0.741); use ROC-AUC, F1, precision/recall, PR-AUC.
- Baseline (5-fold `StratifiedKFold`, shuffle, `RANDOM_STATE`): LogReg accuracy 0.803, ROC-AUC 0.785, F1 0.497. M2 models are compared against it with the same CV. Full row from step 0 (all M2 metrics): ROC-AUC 0.785, PR-AUC 0.626, F1 0.497, precision 0.731, recall 0.377, accuracy 0.803, GM 0.599; Dummy: PR-AUC 0.259, accuracy 0.741, all others 0 (ROC-AUC 0.5).
- Every CV and hyperparameter search in M2, including clustering as pre-processing, runs on `train_clean.csv` through a `Pipeline` (preprocessor + optional clustering + model). `data/processed/*_prepared.csv` is for inspection and plots only, never inside CV, because it was scaled on the whole training set.
- DBSCAN and AgglomerativeClustering have no `predict` for new data, so they can only be used for analysis, not as a pre-processing step evaluated on the test set.
- Known limitations to mention in the report: month is encoded as a linear ordinal; `log1p(adr = 0)` gives outliers; the paper (p. 45-46) notes that guests, nights and meal can change at check-in.

## Team and ownership
- Part 1 (Petar Car): dataset selection, description, quality report, target, leakage, split, EDA.
- Part 2 (Karlo Vlašić): cleaning and feature engineering (`prepare_features`).
- Part 3 (Jakub Cerny): pipelines, encoding, scaling, baseline, saving for M2.
One shared notebook, `notebooks/m1_data_preparation.ipynb`; each part has its own `# Part N` header. Do not rewrite another member's part without being asked.
M2: see "M2 plan" below.

## M2 plan (agreed 9 December 2026)
Everything for M2 (code and text) goes into ONE notebook: `notebooks/m2_models.ipynb`. It already has a section for every part, each with an owner and a short to-do note. It reads the M1 outputs and never changes the M1 notebook or its decisions. The to-do notes are working notes: replace each one with real text when the section is written, and none may remain in the handed-in notebook.

### Who does what
| Part | Owner | Content |
|---|---|---|
| Step 0, shared setup | Petar Car | Due 9 December. Everything the other parts reuse (details below). |
| 2.1a | Karlo Vlašić | Logistic Regression (baseline, tuned), Decision Tree, kNN, Naive Bayes, SVM. |
| 2.1b | Petar Car | Random Forest, HistGradientBoosting, MLP; the shortlist justification under "# 2.1"; the comparison of all 2.1 models; the decision threshold (chosen on train); the decision on the check over time; the one final evaluation on the test set. |
| 2.2 | Jakub Cerny | Clustering analysis and clustering as pre-processing. |
| Conclusions, report, slides | everyone | Each member writes and presents their own part. |

The parts run in parallel. The only dependency: 2.2 needs the best 2.1 models. This is resolved: since 10 December `BEST_MODELS` holds the tuned pipelines of 2.1a and 2.1b, and Jakub can use them directly.

### Timeline
- 9 December: step 0 done and checked against the M1 baseline, pushed.
- 10 December: 2.1a and 2.1b models finished (earlier than planned), merged and pushed, `BEST_MODELS` filled.
- 11 December: Jakub runs clustering as pre-processing on `BEST_MODELS`; Petar writes the shortlist justification and the 2.1 comparison and finishes the threshold choice.
- 12 December: Petar runs the final test evaluation; Restart & Run All of the whole notebook; report and slides written.
- 13 December: final check and submission by 23:59 (zip `*.ipynb`, `*.csv`, `*.doc`, `*.ppt`, named `FirstLast_number_FirstLast_number`).
- 14 or 15 December: presentation, 10 minutes, equal time for every member.

### Step 0, shared setup (Petar), what it contains
Done on 9 December; every point below is in the notebook (sections 0.1 to 0.6). Running step 0 takes a few seconds.
1. Imports, `RANDOM_STATE = 42`, relative paths (`../data/interim`, `../report/figures`), the `MONTHS` list (as in the first code cell of M1).
2. Load `train_clean.csv` and `test_clean.csv`; `TARGET = "is_canceled"`; `X_train`, `y_train`, `X_test`, `y_test`. Assert the shapes: 52,430 and 30,628 rows, 23 features.
3. The preprocessor: copy the column lists (M1 section 17 "Features and target") and the `ColumnTransformer` (M1 section 18 "Sub-pipelines and `ColumnTransformer`") unchanged, so the code is readable in the M2 notebook. Check that it produces 43 columns. Do not use `*_prepared.csv` for anything that is cross-validated.
4. `cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)`: the same folds as the M1 baseline. Every part uses this `cv` object and nothing else.
5. `SCORING` dict: `roc_auc`, `average_precision` (PR-AUC), `f1`, `precision`, `recall`, `accuracy` and `gm` (geometric mean = sqrt(sensitivity x specificity), lecture capIV slides 32-34, built with `make_scorer`). `precision` uses `zero_division=0` so models that never predict a cancellation give 0 instead of a warning.
6. `PRIMARY_METRIC = "roc_auc"`: used as `refit` in every `GridSearchCV`/`RandomizedSearchCV` and to rank models. Reason: threshold-independent, works with imbalance, and the M1 baseline uses it. F1, GM and PR-AUC are reported next to it. (If Petar decides otherwise, change it here and in this file.)
7. Helpers:
   - `make_pipeline_for(model)`: returns `Pipeline([("prep", clone(preprocessor)), ("model", model)])`.
   - `evaluate(name, model)`: runs `cross_validate(make_pipeline_for(model), X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)`, stores mean and std of each metric plus fit time in the shared `RESULTS` dict under `name`, and returns the row. As built: if `model` is already a `Pipeline` (e.g. `search.best_estimator_`, or a pipeline with KMeans in 2.2), it is used as it is, without adding a second preprocessor.
   - `results_table()`: `RESULTS` as a DataFrame sorted by `PRIMARY_METRIC`, rounded to 3 decimals. `results_table(with_std=True)` also shows the standard deviations.
   - `BEST_MODELS = {}`: name -> tuned pipeline (unfitted, e.g. `search.best_estimator_` or a pipeline with the best params), filled by 2.1a and 2.1b for 2.2 and the final test.
8. A short markdown cell on the metric choice (M2 2.1 "metrics selected based on the characteristics of the data"): 25.9% / 32.5% cancelled, Dummy accuracy 0.741 with F1 0, cost of a false negative (empty room, lost revenue) vs a false positive (overbooking, guest without a room), lecture capIV slides 27-39 and 44-48.
9. Check: `evaluate("Dummy (most frequent)", DummyClassifier(strategy="most_frequent"))` and `evaluate("LogReg (M1 baseline)", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))` must give accuracy 0.741 / 0.803, ROC-AUC 0.785 and F1 0.497 for LogReg, as in M1. If not, the setup differs from M1 and must be fixed before anyone builds on it.

### Rules for 2.1a and 2.1b
- Every model: first `evaluate(...)` with default or sensible settings, then a small search (`GridSearchCV` or `RandomizedSearchCV` with `cv=cv`, `scoring=SCORING`, `refit=PRIMARY_METRIC`, `n_jobs=-1`) on the whole pipeline, parameter names `model__<param>`. Store the tuned version with `evaluate("<Model> (tuned)", ...)` so default vs tuned is visible.
- Keep grids small (about 10 to 30 combinations) because the train set has 52k rows. Print the best params and the best CV score.
- Each model gets one markdown cell: why it is on the shortlist and what its weak points are, with the lecture as source (capV_01: LogReg, odds ratios; capV_02: SVM, kNN, NB, trees; capV_03: bagging, Random Forest, boosting, MLP). Examples: kNN and SVM need scaled data and are slow on 52k rows (use `LinearSVC` or an RBF SVM on a stratified subsample, and say so); Naive Bayes assumes independent features although `adults` and `total_guests` correlate at 0.83; Decision Tree overfits without `max_depth` / `min_samples_leaf`; MLP grid from capV_03 slide 89 (the slide says typically 1 to 5 hidden layers; we use 1 to 3 to keep the grid small, 10 to 100 neurons, ReLU, `early_stopping=True`).
- Class imbalance: `class_weight="balanced"` may be tried as a hyperparameter where the model supports it; say what it does to precision and recall.
- Figures saved as `report/figures/m2_<part>_<name>.png` (e.g. `m2_21b_rf_importances.png`).
- 2.1b also does: the comparison table of all 2.1 models (`results_table()`) with a short justified ranking; feature importances of the best tree ensemble; and the final test evaluation.

### 2.1a results (Karlo, 10 December)
Mean of the 5 shared folds, best ROC-AUC first (ROC-AUC / PR-AUC / F1 / precision / recall):
- Decision Tree (tuned: `max_depth=15`, `min_samples_leaf=100`): 0.804 / 0.654 / 0.558 / 0.719 / 0.455. Default tree only 0.673 (overfits).
- kNN (tuned: `n_neighbors=31`, uniform): 0.800 / 0.635 / 0.553 / 0.710 / 0.453. Runs on all 52k rows in a few seconds, no subsample needed.
- RBF SVM (default): 0.788 / 0.652 / 0.572 / 0.719 / 0.475, but about 45 s per fit. Its grid ran on a stratified 10k subsample; the best subsample params (`C=0.1`, `gamma=0.01`) were worse on all rows (0.784, recall 0.088), so the default is kept.
- LogReg (tuned: `C=1`, `class_weight="balanced"`): 0.785, same as the baseline; balanced moves recall 0.377 -> 0.709 and precision 0.731 -> 0.462. Linear SVM behaves the same (0.783-0.784).
- Naive Bayes (tuned: `var_smoothing=0.1`): 0.739, below the baseline.
- `BEST_MODELS`: "Decision Tree (tuned)" and "kNN (tuned)" (unfitted clones of `search.best_estimator_`).
- Section 2.1a defines helpers `grid_search(model, param_grid, X, y)` and `search_table(search, top)`, and hides the scikit-learn 1.10 FutureWarning about `C` in LogisticRegression (renamed to `alpha`; `C` is kept so the code runs on older versions). Run time of 2.1a: about 3 minutes, mostly the RBF SVM. A joblib "worker stopped" UserWarning may appear in the LinearSVC search cell; it is harmless.
- Figures: `m2_21a_logreg_odds_ratios.png`, `m2_21a_dt_depth.png`, `m2_21a_knn_k.png`.

### 2.1b results (Petar, 10 December)
Mean of the 5 shared folds (ROC-AUC / PR-AUC / F1 / precision / recall):
- HistGradientBoosting (tuned: `learning_rate=0.03`, `max_iter=300`, `max_leaf_nodes=127`, `min_samples_leaf=20`, `l2_regularization=0`, `class_weight=None`; early stopping uses 183 trees): 0.832 / 0.699 / 0.586 / 0.746 / 0.482. Default 0.826. Search about 1 min.
- Random Forest (tuned: `n_estimators=300`, `max_depth=30`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced"`): 0.831 / 0.692 / 0.624 / 0.600 / 0.650. Default 0.818. Search about 3 to 3.5 min.
- MLP (tuned: `hidden_layer_sizes=(50, 50)`, `alpha=0.001`, `early_stopping=True`): 0.819 / 0.679 / 0.567 / 0.736 / 0.462. Default (with early stopping) 0.816. Grid of 24, under 1 min.
- Finding: tuned RF and HGB are tied on ROC-AUC. `class_weight="balanced"` barely changes ROC-AUC but trades precision for recall (HGB balanced: 0.831, precision 0.558, recall 0.690), so it is treated as a threshold choice for the final model (chosen on train with `cross_val_predict`), not as a difference between models.
- `BEST_MODELS`: "Random Forest (tuned)", "HistGradientBoosting (tuned)", "MLP (tuned)" (`search.best_estimator_`).
- Known issue (seen twice on 10 December): a Random Forest search or CV with `n_jobs=-1` sometimes hangs for 10 to 20+ minutes with only one joblib worker left busy (always in `Tree.predict`); other models are not affected so far. The 2.1b RF search cell still uses `n_jobs=-1` and usually runs in about 3 minutes; if it hangs, restart the kernel and run again. Workaround that worked every time: for RF set `n_jobs=-1` on the model and `n_jobs=None` on the search (folds one after another, trees in parallel threads); RF + KMeans searches over 4 values of k then take about 1 minute. 2.1b also silences the joblib "worker stopped" UserWarning.
- Clustering as pre-processing, a quick check outside the notebook (10 December, k in 2/4/8/16, ROC-AUC): replace variant HGB 0.783, RF 0.777, Decision Tree 0.742 (all best at k=16, the edge of the grid); FeatureUnion variant HGB 0.829, RF 0.828, Decision Tree 0.801, LogReg 0.787 (all best at k=2 or tied). Only for orientation (a check that the code works, not the expected answer): the numbers and the conclusion in the report must come from section 2.2 of the notebook. Each `clustering_search` row is the best k on the same folds, so it is slightly optimistic, like the tuned rows in 2.1; differences within the CV noise (std about 0.003 to 0.005) must not be presented as an improvement. Column counts in 2.2 text are printed from the data (`get_feature_names_out()` of the preprocessor, shape of the FeatureUnion output), not typed in. Jakub got helper functions `make_replace_pipeline`, `make_union_pipeline` and `clustering_search` (stores the best row of each search in `RESULTS` from `cv_results_`, same folds, no extra CV run).
- Run time of the whole notebook after 2.1a + 2.1b (10 December, 10-core laptop): about 8.5 minutes (2.1a about 3 min, 2.1b about 6 min; slowest cell the RF search, about 3 min). Shared variables `param_cols` and `score_cols` are defined in the RF cells and reused by HGB.

### Open items for 2.1 (checked against the M2 text on 10 December)
Two M2 2.1 requirements are not yet covered: the justified shortlist and the justified comparison.
- Shortlist justification (Petar, nobody else fills it): a short text under the shared header "# 2.1 Supervised learning" (cell `m2-08`, now empty): why these eight models as a whole (every model family from the lecture: linear, instance-based, probabilistic, tree, kernel, bagging, boosting, neural network; all give a probability for the binary output; LogReg is the baseline). The M2 text asks for a "properly justified" selection "bearing in mind that this is a binary classification problem".
- The 2.1 comparison (Petar, 11 December), section "2.1 Comparison of all models" (`m2-19`). Already there: `results_table(with_std=True)` (`m2-21-cmp-table`) and a note (`m2-21-cmp-note`) that tuned rows were scored on the folds they were tuned on, so they are slightly optimistic, and that RF 0.831 and HGB 0.832 (std 0.003 each) are within the CV noise. Still to write: a justified ranking, feature importances of the best tree ensemble (first 2.1b figure, `report/figures/m2_21b_<model>_importances.png`), the point that `class_weight` is a threshold question, and which 1 to 3 models go to the final test.
- Final evaluation section (`m2-20`), placeholders for Petar: the threshold (`m2-21-thr-md`, `m2-21-thr-code`: `cross_val_predict(..., method="predict_proba")` on train with `cv`, then the F1-maximising threshold; the selection loop is left as TODO and the cell does nothing while `threshold_model_name = None`), and the check over time (`m2-21-time-md`) with two options waiting for Petar's decision. For option 1: `data/interim/train_raw.csv` has 78,703 rows and `train_clean.csv` 52,430, so the year cannot be joined by row position. Do not implement either part without Petar.
- Done (10 December): 2.1b stores unfitted `clone(search.best_estimator_)` in `BEST_MODELS`, the same as 2.1a.
- The to-do notes and TODO comments in the comparison and final test sections must be gone before submission.

### Final test evaluation (Petar, 12 December)
- Only after all choices are made. Fit the 1 to 3 best pipelines from `BEST_MODELS` (and the LogReg baseline for reference) on the whole `X_train`, evaluate once on `X_test` with the same metrics, plus confusion matrix and ROC/PR curves.
- If a decision threshold other than 0.5 is used, choose it on the training data (`cross_val_predict` with `cv`), never on the test set.
- Comparing test and CV: ROC-AUC does not depend on the share of cancellations, so it is the metric to compare. If it is lower on the test set, the reason is a change in booking behaviour over time (2017 bookings differ from 2015-2016), not the higher share of cancellations by itself. PR-AUC, F1, precision and recall do depend on that share (32.5% in test vs 25.9% in train; the PR-AUC of a random model equals the share, 0.325 instead of 0.259, and precision tends to rise with more positives), so they are not directly comparable between CV and test. Comment on the differences instead of tuning against the test set.

### Rules for 2.2 (Jakub)
- Data prepared for clustering: the same preprocessor (scaled, one-hot). Fitting KMeans on a fitted-on-train transform for the analysis part is fine; anything that is cross-validated goes through a `Pipeline`.
- Clustering analysis (annex 2): KMeans for several k (inertia elbow, silhouette, Davies-Bouldin, Calinski-Harabasz); Agglomerative and DBSCAN on a stratified sample (for example 5,000 rows) because they do not scale to 52k rows; compare with the same metrics. Describe the clusters: cancellation rate and the main features per cluster.
- Clustering as pre-processing (annex 1): `Pipeline([("prep", preprocessor), ("kmeans", KMeans(random_state=RANDOM_STATE, n_init=10)), ("scale", StandardScaler()), ("model", ...)])`, `k` tuned with `GridSearchCV(cv=cv, scoring=SCORING, refit=PRIMARY_METRIC)`, compared with the same model without clustering using the same `cv`. The `StandardScaler` after KMeans is needed: without it Logistic Regression does not converge on the distance features (seen in a smoke test: ROC-AUC 0.747 vs 0.785 without clustering). A second variant: add the cluster distances to the original features instead of replacing them (`FeatureUnion` of the preprocessor and preprocessor + KMeans). Recommended for RF and HGB, because replacing the 43 features with k distances throws most of the information away, so a "no" would only show that loss, not whether clustering helps. Agreed with Jakub (10 December): the FeatureUnion variant is obligatory for RF and HGB, with their already tuned parameters from `BEST_MODELS`, tuning only k.
- DBSCAN and AgglomerativeClustering have no `predict`, so they are only used in the analysis, not as pre-processing.
- Every `BEST_MODELS` entry is a full pipeline (prep + model). For clustering as pre-processing take only the model, `clone(BEST_MODELS[name].named_steps["model"])`, and build the KMeans pipeline above around it. `evaluate()` accepts a full pipeline, so the results land in the same `RESULTS` table. RF and HGB searches are slow: start with the fast models (kNN, Decision Tree, MLP) and keep the k grid small.
- First with Logistic Regression, then from 11 December with the models in `BEST_MODELS`. Result: a table with and without clustering per model, and a clear answer to the M2 question "does clustering improve the classifiers?". A "no" is a valid answer if the numbers show it.

### Working in one notebook without git conflicts
- Edit only your own section. Do not change step 0 after 9 December without telling the others, because everyone's numbers depend on it.
- Keep this file up to date: every change to the project (a finished section, a new decision, a changed setting, new results the others build on, a new file in `docs/`) is written into CLAUDE.md in the same commit, including the "Status" line at the top. If the notebook and this file disagree, fix the file before pushing.
- `git pull` before opening the notebook, commit and push as soon as you stop, and tell the others in the group chat. Never edit the notebook at the same time as someone else.
- Before committing, Restart & Run All at least up to your section, so the outputs in the notebook match the code.
- On a conflict: keep the remote version and add your cells again; do not merge `.ipynb` files by hand.
- Long searches: set `n_jobs=-1`, and mention the run time in the markdown so the others know what to expect on Restart & Run All.

## Conventions
- `RANDOM_STATE = 42` everywhere (`random_state=RANDOM_STATE`).
- Relative paths from `notebooks/`: `../data/raw`, `../data/interim`, `../data/processed`, `../report/figures`. No absolute paths.
- Figures are saved to `report/figures/` with the prefix of the part (`p1_`, `p2_`, `p3_`, later `m2_`).
- Everything that is handed in (notebook text, code comments, report, slides) is in English.
- Writing style: plain, concrete sentences. No em-dashes. No inflated phrases that sound machine-written. Explain why a decision was made, not only what was done.
- The team is at a beginner-to-intermediate level: keep code simple and readable, prefer scikit-learn and pandas over extra libraries.
- Never invent facts about the dataset. Back claims with an output in the notebook or a source (paper page/table). Mark assumptions as assumptions.
- `data/interim/` and `data/processed/` are generated by the notebook and not committed. `data/raw/` is never modified.

## Running
`pip install -r requirements.txt` (or use the existing `.venv`), then Restart & Run All on the M1 notebook (or `jupyter nbconvert --to notebook --execute --inplace notebooks/m1_data_preparation.ipynb`). The M1 notebook must be run before the M2 notebook (`notebooks/m2_models.ipynb`), because it creates `data/interim/` and `data/processed/`.
