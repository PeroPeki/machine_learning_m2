# CLAUDE.md

## Project
Group project for the Machine Learning course (1st year MEI/MEB, Coimbra Engineering Academy, 2026/27).
- M1: prepare a dataset for binary classification (description, visualisation, cleaning, transformation, encoding, pipelines).
- M2: supervised learning (shortlist of classifiers, cross-validation, fine-tuning, metrics chosen from the data) and unsupervised learning (test whether clustering as a preprocessing step improves the classifiers, evaluated with unsupervised metrics).
- The assignment texts in `docs/` are the source of truth. When a change relates to a requirement, name the point (for example "M1 point 3", "M2 2.2").
- Lecture slides are in `docs/` too: `capIV_Validation_1_59.pdf` (validation and metrics), `capV_Supervised_01_Regression_01.pdf` (75 slides), `capV_Supervised_02_Classification_02.pdf` (99), `capV_Supervised_03_Classification.pdf` (90). Cite slide numbers from these files, checked against the PDF, never from memory. Useful capIV slides: cross-validation 8-9, FN vs FP 27-29, accuracy and imbalance 30-31 and 58, sensitivity/specificity/GM 32-34, precision and recall 36-38, F1 39, ROC-AUC 44-48. PR-AUC is not in the lecture (source: scikit-learn).
- Status (12 December 2026, afternoon): M1 is finished and reviewed. M2: step 0, 2.1 (everything except the final test) and 2.2 are done. 2.2 (Jakub, written with Claude) is in cells `m2-21` to `m2-24-result`: clustering analysis (KMeans, Agglomerative, DBSCAN with unsupervised metrics, cluster profiles) and clustering as pre-processing for all six models; answer: clustering does not improve any classifier (see "2.2 results"). The whole notebook was run with Restart & Run All (nbconvert) on Jakub's machine on 12 December: execution counts 1 to 53, no errors, about 36 minutes (2.1 about 23, 2.2 about 12). That run changed a few 2.1 outputs in the third decimal and the RF threshold (0.48 -> 0.50); the 2.1 text still quotes the old values, see "Open items". Still open: the final test (`m2-20`, Petar) and the Conclusions.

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
- 10 December, evening: Petar wrote the shortlist justification, the 2.1 comparison, the thresholds and the check over time (earlier than planned), pushed.
- 11 December: Jakub runs clustering as pre-processing on `BEST_MODELS`. Done on 12 December, together with a full Restart & Run All.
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
- `class_weight` check (cell `m2-21-cmp-cw-code`, best combination per setting from `cv_results_`): RF None 0.830 / balanced 0.831, HGB None 0.832 / balanced 0.831, LogReg 0.785 / 0.785 ROC-AUC; precision and recall move a lot (HGB precision 0.746 -> 0.558, recall 0.482 -> 0.690). Conclusion in the notebook: the weights change the threshold, not the ranking.
- Permutation importance of HGB (tuned), cell `m2-21-imp-code`: on the validation fold of each of the 5 shared folds, original features shuffled before the preprocessor (one-hot dummies of one feature shuffled together; `get_feature_names_out()` used only to count model columns per feature), drop in ROC-AUC, `n_repeats=5`, about 50 s. Top: `lead_time` 0.115, `total_of_special_requests` 0.083, `market_segment` 0.073, `previous_cancellations` 0.036, `adr` 0.034, `customer_type` 0.034; `deposit_type` only 0.013; nine features at 0.002 or less, `days_in_waiting_list` 0.000. Figure `m2_21b_hgb_importances.png`. Impurity importance was not used (HGB has none in scikit-learn; it is computed on training data and favours features with many values).
- Decision thresholds (cell `m2-21-thr-code`, out-of-fold `predict_proba` on train with `cv`, thresholds 0.05 to 0.95 step 0.01, highest F1 of the cancelled class): HGB 0.29 (F1 0.586 -> 0.622, precision 0.746 -> 0.583, recall 0.482 -> 0.666); RF 0.48 (F1 0.624 -> 0.625, precision 0.583, recall 0.673). Stored in `THRESHOLDS`, used unchanged on the test set. Figure `m2_21b_threshold.png`. Run time about 20 s.
- Known issue (seen three times on 10 December, the third time in the RF search cell during a separate run): a Random Forest search or CV with `n_jobs=-1` sometimes hangs for 10 to 20+ minutes with only one joblib worker left busy (always in `Tree.predict`); other models are not affected so far. The 2.1b RF search cell still uses `n_jobs=-1` and usually runs in about 3 minutes; if it hangs, restart the kernel and run again. Workaround that worked every time: for RF set `n_jobs=-1` on the model and `n_jobs=None` on the search (folds one after another, trees in parallel threads); RF + KMeans searches over 4 values of k then take about 1 minute. 2.1b also silences the joblib "worker stopped" UserWarning.
- Clustering as pre-processing, a quick check outside the notebook (10 December, k in 2/4/8/16, ROC-AUC): replace variant HGB 0.783, RF 0.777, Decision Tree 0.742 (all best at k=16, the edge of the grid); FeatureUnion variant HGB 0.829, RF 0.828, Decision Tree 0.801, LogReg 0.787 (all best at k=2 or tied). Only for orientation (a check that the code works, not the expected answer): the numbers and the conclusion in the report must come from section 2.2 of the notebook. Each `clustering_search` row is the best k on the same folds, so it is slightly optimistic, like the tuned rows in 2.1; differences within the CV noise (std about 0.003 to 0.005) must not be presented as an improvement. Column counts in 2.2 text are printed from the data (`get_feature_names_out()` of the preprocessor, shape of the FeatureUnion output), not typed in. Jakub got helper functions `make_replace_pipeline`, `make_union_pipeline` and `clustering_search` (stores the best row of each search in `RESULTS` from `cv_results_`, same folds, no extra CV run).
- Run time of the whole notebook after 2.1a + 2.1b (10 December, 10-core laptop): about 8.5 minutes (2.1a about 3 min, 2.1b about 6 min; slowest cell the RF search, about 3 min). Shared variables `param_cols` and `score_cols` are defined in the RF cells and reused by HGB.

### Open items for 2.1 (checked against the M2 text on 10 December)
Only the final test is still open in 2.1.
- Done (10 December, evening): shortlist justification in `m2-08` (nine models, one per lecture family, plus Dummy as lower bound and LogReg as baseline; table with family, score used for ROC-AUC, lecture file and part). Comparison section `m2-19`: ranking (`m2-21-cmp-rank`), `class_weight` check (`m2-21-cmp-cw-code`, `m2-21-cmp-cw-md`), permutation importance (`m2-21-imp-md`, `m2-21-imp-code`, `m2-21-imp-result`), finalists (`m2-21-cmp-final`): HGB and RF, LogReg (M1 baseline) as reference, MLP not taken (more than 3 std below); if one model has to be named before the test it is HGB, because of the fit time (about half of RF); its PR-AUC lead (0.699 vs 0.692) is within the CV noise. The test set is only used to report, not to choose between them.
- Done: threshold (`m2-21-thr-md`, `m2-21-thr-code`, `m2-21-thr-result`), see "2.1b results". Check over time (`m2-21-time-md`): option 2 decided by Petar; no year column is added and M1 is not changed.
- Done (10 December): 2.1b stores unfitted `clone(search.best_estimator_)` in `BEST_MODELS`, the same as 2.1a.
- Still open: the final evaluation (`m2-20`, its to-do note is still there), and the Conclusions. No to-do note or TODO comment may remain before submission.
- Open (found 12 December): the Restart & Run All on Jakub's machine (Python 3.14, scikit-learn 1.10.0, numpy 2.5.5, pandas 2.3.3, 12 cores) did not reproduce every 2.1 output exactly. Unchanged: all tuned ROC-AUC values (HGB 0.832, RF 0.831, MLP 0.819, DT 0.804, kNN 0.800, LogReg 0.785), the M1 baseline check, HGB threshold 0.29. Changed: default RF ROC-AUC 0.818 -> 0.817, RF tuned F1 0.624 -> 0.625 and precision 0.600 -> 0.601, `class_weight` table RF None row (0.830 / 0.475 / 0.582 -> 0.831 / 0.477 / 0.584), default DT PR-AUC 0.389 -> 0.388 and F1 0.515 -> 0.513, kNN default F1 0.548 -> 0.547, the order of tied rows in the DT and RF search tables, all fit times (about 2 to 3.5 times slower, e.g. RBF SVM 143 s instead of 41.9 s, RF tuned 17.7 s vs HGB 6.6 s instead of 7.7 s vs 4.1 s), and the RF threshold: 0.50 instead of 0.48 (its F1 curve is flat: 0.625 at both). The 2.1 text (Karlo's and Petar's cells, and `THRESHOLDS` in this file) still quotes the old values. Before submission the team must either update that text to the new outputs, or run the final Restart & Run All on Petar's machine (where the 2.1 text was written) and then check the 2.2 numbers in the 2.2 text, which may move in the third decimal.
- Slide numbers cited in the new cells (capIV 22-23, 27-29, 30-31, 39; capV_03 21) were taken from the checked lists in this file and `citaj.md`, not re-checked against the PDFs in this session (no PDF reader installed).

### Final test evaluation (Petar, 12 December)
- Only after all choices are made. Fit "HistGradientBoosting (tuned)" and "Random Forest (tuned)" from `BEST_MODELS` (and the LogReg baseline for reference) on the whole `X_train`, evaluate once on `X_test` with the same metrics, plus confusion matrix and ROC/PR curves. Threshold-dependent metrics (F1, precision, recall, GM, confusion matrix) at the thresholds in `THRESHOLDS` (HGB 0.29, RF 0.48), with 0.5 shown next to them; LogReg baseline at 0.5.
- If a decision threshold other than 0.5 is used, choose it on the training data (`cross_val_predict` with `cv`), never on the test set.
- Comparing test and CV: ROC-AUC does not depend on the share of cancellations, so it is the metric to compare. If it is lower on the test set, the reason is a change in booking behaviour over time (2017 bookings differ from 2015-2016), not the higher share of cancellations by itself. PR-AUC, F1, precision and recall do depend on that share (32.5% in test vs 25.9% in train; the PR-AUC of a random model equals the share, 0.325 instead of 0.259, and precision tends to rise with more positives), so they are not directly comparable between CV and test. Comment on the differences instead of tuning against the test set.

### Rules for 2.2 (Jakub)
- Data prepared for clustering: the same preprocessor (scaled, one-hot). Fitting KMeans on a fitted-on-train transform for the analysis part is fine; anything that is cross-validated goes through a `Pipeline`.
- Clustering analysis (annex 2): KMeans for several k (inertia elbow, silhouette, Davies-Bouldin, Calinski-Harabasz); Agglomerative and DBSCAN on a stratified sample (for example 5,000 rows) because they do not scale to 52k rows; compare with the same metrics. Describe the clusters: cancellation rate and the main features per cluster.
- Clustering as pre-processing (annex 1): `Pipeline([("prep", preprocessor), ("kmeans", KMeans(random_state=RANDOM_STATE, n_init=10)), ("scale", StandardScaler()), ("model", ...)])`, `k` tuned with `GridSearchCV(cv=cv, scoring=SCORING, refit=PRIMARY_METRIC)`, compared with the same model without clustering using the same `cv`. The `StandardScaler` after KMeans is needed: without it Logistic Regression does not converge on the distance features (seen in a smoke test: ROC-AUC 0.747 vs 0.785 without clustering). A second variant: add the cluster distances to the original features instead of replacing them (`FeatureUnion` of the preprocessor and preprocessor + KMeans). Recommended for RF and HGB, because replacing the 43 features with k distances throws most of the information away, so a "no" would only show that loss, not whether clustering helps. Agreed with Jakub (10 December): the FeatureUnion variant is obligatory for RF and HGB, with their already tuned parameters from `BEST_MODELS`, tuning only k.
- DBSCAN and AgglomerativeClustering have no `predict`, so they are only used in the analysis, not as pre-processing.
- Every `BEST_MODELS` entry is a full pipeline (prep + model). For clustering as pre-processing take only the model, `clone(BEST_MODELS[name].named_steps["model"])`, and build the KMeans pipeline above around it. `evaluate()` accepts a full pipeline, so the results land in the same `RESULTS` table. RF and HGB searches are slow: start with the fast models (kNN, Decision Tree, MLP) and keep the k grid small.
- First with Logistic Regression, then from 11 December with the models in `BEST_MODELS`. Result: a table with and without clustering per model, and a clear answer to the M2 question "does clustering improve the classifiers?". A "no" is a valid answer if the numbers show it.

### 2.2 results (Jakub, 12 December)
Cells: `m2-21` (intro), `m2-22` + `m2-22-code` + `m2-22-result` (2.2.1), `m2-23` ... `m2-23-profile-result` (2.2.2), `m2-24` ... `m2-24-result` (2.2.3). Figures: `m2_22_kmeans_metrics.png`, `m2_22_dbscan_kdistance.png`, `m2_22_cluster_cancel_rate.png`, `m2_22_kmeans_preprocessing.png`. Helpers defined in `m2-24-helpers-code`: `make_replace_pipeline`, `make_union_pipeline`, `clustering_search` (stores the best k row from `cv_results_` in `RESULTS` under "<model> + KMeans replace/union"), `CLUSTER_SEARCHES`, `BEST_K`. Sources cited: annex 1 (Geron ch. 9, pp. 251-252), annex 2 (Xu and Tian 2015: pp. 166-167 internal vs external indicators, p. 168 KMeans, p. 169 Table 3 and hierarchy and KMeans weak points, p. 173 DBSCAN); Calinski-Harabasz from scikit-learn.
- 2.2.1: 43 columns from the shared preprocessor fitted on train (analysis only): 13 scaled (std 1.00), 30 0/1 (mean std 0.26); extreme values up to 77.4 std (`adults`).
- 2.2.2 KMeans on all rows, k 2-16: silhouette 0.098-0.135 (weak structure), no clear elbow; k=2 best silhouette/CH but worst DB; k=4 chosen for the description (silhouette 0.123, DB 1.789). From k=8 a cluster of the 12 bookings with 20-55 adults. Sample of 5,000 (stratified): Agglomerative (ward) silhouette 0.164-0.193 for k 2-4 but 76% in one cluster; DBSCAN (min_samples 10, eps from k-distance quantiles 1.95-3.44) best metrics (silhouette 0.301) only because 95.6% is one cluster; at eps 1.95 32.6% noise. Only KMeans has `predict`/`transform`, so only KMeans is used as pre-processing.
- Cluster profiles (k=4): 0 = 404 waiting-list bookings, 38.4% cancelled; 1 = 26,892 long lead time / high price / Online TA, 30.2%; 2 = 1,252 repeated business guests, 7.5%; 3 = 23,882 short lead time, 21.9% (overall 25.9%).
- 2.2.3 (ROC-AUC without -> replace (best k) -> union (best k)): LogReg 0.785 -> 0.759 (32) -> 0.787 (2); kNN 0.800 -> 0.766 (32) -> 0.800 (2); DT 0.804 -> 0.742 (16) -> 0.801 (2); MLP 0.819 -> 0.797 (32) -> 0.816 (8); RF 0.831 -> 0.781 (32) -> 0.828 (2); HGB 0.832 -> 0.788 (32) -> 0.829 (2). Replace is 0.022-0.063 worse (5-17 fold std; curves flatten between k 16 and 32); union changes -0.003 to +0.002 (within noise), PR-AUC -0.004 to +0.003. Answer: clustering does not improve the classifiers; final models stay without clustering.
- Run time: 2.2.1-2.2.2 about 30 s; 2.2.3 about 12 min on Jakub's machine (fast models 269 s, RF + HGB 437 s; RF with `n_jobs=None` on the search, no hang).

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
