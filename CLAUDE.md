# CLAUDE.md

## Project
Group project for the Machine Learning course (1st year MEI/MEB, Coimbra Engineering Academy, 2026/27).
- M1: prepare a dataset for binary classification (description, visualisation, cleaning, transformation, encoding, pipelines).
- M2: supervised learning (shortlist of classifiers, cross-validation, fine-tuning, metrics chosen from the data) and unsupervised learning (test whether clustering as a preprocessing step improves the classifiers, evaluated with unsupervised metrics).
- The assignment texts in `docs/` are the source of truth. When a change relates to a requirement, name the point (for example "M1 point 3", "M2 2.2").
- Lecture slides are in `docs/` too: `capIV_Validation_1_59.pdf` (validation and metrics), `capV_Supervised_01_Regression_01.pdf` (75 slides), `capV_Supervised_02_Classification_02.pdf` (99), `capV_Supervised_03_Classification.pdf` (90). Cite slide numbers from these files, checked against the PDF, never from memory. Useful capIV slides: cross-validation 8-9, FN vs FP 27-29, accuracy and imbalance 30-31 and 58, sensitivity/specificity/GM 32-34, precision and recall 36-38, F1 39, ROC-AUC 44-48. PR-AUC is not in the lecture (source: scikit-learn).
- Status (10 December 2026): M1 is finished and reviewed. M2: step 0 (shared setup) is done and pushed (commit 13dcf89). 2.1a (Karlo) is done: five models with default and tuned runs, and `BEST_MODELS` holds the tuned Decision Tree and the tuned kNN (results under "2.1a results" below). 2.1b (Petar) models are done: Random Forest, HistGradientBoosting and MLP, default and tuned, all three in `BEST_MODELS` (results under "2.1b results" below). 2.1a and 2.1b are merged into one notebook and pushed (commit a3ffb23); a full run was checked. Next: 2.2 (Jakub) on `BEST_MODELS`; Petar: the 2.1 comparison of all models with feature importances, then the final test evaluation on 12 December. See "M2 plan" below.

## M2 requirements (`docs/Practical_Project_M2_26_27.docx`)
- 2.1 Supervised: justified shortlist of classifiers for a binary problem; data prepared for the classifiers; cross-validation when comparing candidates; fine-tuning; metrics chosen from the data; justified comparison.
- 2.2 Unsupervised: test whether clustering as a pre-processing step improves the 2.1 classifiers (`annex1_M2.pdf`: KMeans inside a `Pipeline` before the classifier, k chosen with `GridSearchCV`); several clustering algorithms (`annex2_M2.pdf`, scikit-learn clustering page); data prepared for clustering; evaluation with unsupervised metrics (silhouette, Davies-Bouldin, Calinski-Harabasz, inertia).
- Deliverables: Jupyter notebook, report (max. 10 pages, concise and objective), 10-minute ppt with equal participation of all members. Zip (`*.ipynb`, `*.csv`, `*.doc`, `*.ppt`) on nonio by 13 December 2026, 23:59, named `FirstLast_number_FirstLast_number`. Presentation on 14 or 15 December 2026. Groups stay as in M1. M2 is 25% of the grade.

## Dataset
Hotel Booking Demand (Antonio, Almeida and Nunes 2019, Data in Brief 22), `data/raw/hotel_bookings.csv`.
Target: `is_canceled` (1 = cancelled). Moment of prediction: before arrival.

Decisions already made in M1 (do not change without the team agreeing):
- Removed as leakage: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `country`, `required_car_parking_spaces`. `days_in_waiting_list` is kept (known before arrival; team decision, December 2026).
- Time split: arrivals 2015-2016 = train, 2017 = test. The test set is only used for the final evaluation in M2.
- Exact duplicate rows removed from train and test; invalid rows (0 guests, adr > 1000) removed from train only.
- All fitted preprocessing lives in the scikit-learn `ColumnTransformer` from Part 3 and must be fitted on training data only (inside the CV `Pipeline` in M2).

Facts M2 builds on (outputs of the M1 notebook):
- Input for M2: `data/interim/train_clean.csv` (52,430 rows) and `test_clean.csv` (30,628 rows), 23 features + `is_canceled`. The preprocessor (`data/processed/preprocessor.joblib`, or the definition in M1 cells 53 and 56) produces 43 columns.
- Row counts to use everywhere (M1 notebook outputs after the review fix, commit 31a6045; report, slides and M2 must agree): 119,390 rows in the raw data; 83,162 after removing exact duplicates; train 52,534 after removing duplicates (25.9% cancelled, M1 cell 37), then 52,430 after removing invalid rows (M1 cell 43) = final train; test 30,628. Older plans and drafts written before the review use 83,157 / 52,531 / 52,427: these are outdated (keeping `days_in_waiting_list` made a few rows no longer duplicates). The 25.9% is the same at 52,534 and 52,430 rows after rounding.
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
| 2.1b | Petar Car | Random Forest, HistGradientBoosting, MLP; then the comparison of all 2.1 models and the one final evaluation on the test set. |
| 2.2 | Jakub Cerny | Clustering analysis and clustering as pre-processing. |
| Conclusions, report, slides | everyone | Each member writes and presents their own part. |

The parts run in parallel. The only dependency: 2.2 needs the best 2.1 models. Until 11 December Jakub uses Logistic Regression; on 11 December Karlo and Petar put their best tuned pipelines into `BEST_MODELS` (see step 0).

### Timeline
- 9 December: step 0 done and checked against the M1 baseline, pushed.
- 10 December: everyone works on their own section.
- 11 December: 2.1a and 2.1b finished, `BEST_MODELS` filled, Jakub runs clustering as pre-processing on them.
- 12 December: Petar runs the final test evaluation; Restart & Run All of the whole notebook; report and slides written.
- 13 December: final check and submission by 23:59 (zip `*.ipynb`, `*.csv`, `*.doc`, `*.ppt`, named `FirstLast_number_FirstLast_number`).
- 14 or 15 December: presentation, 10 minutes, equal time for every member.

### Step 0, shared setup (Petar), what it contains
Done on 9 December; every point below is in the notebook (sections 0.1 to 0.6). Running step 0 takes a few seconds.
1. Imports, `RANDOM_STATE = 42`, relative paths (`../data/interim`, `../report/figures`), the `MONTHS` list (as in M1 cell 1).
2. Load `train_clean.csv` and `test_clean.csv`; `TARGET = "is_canceled"`; `X_train`, `y_train`, `X_test`, `y_test`. Assert the shapes: 52,430 and 30,628 rows, 23 features.
3. The preprocessor: copy the column lists (M1 cell 53) and the `ColumnTransformer` (M1 cell 56) unchanged, so the code is readable in the M2 notebook. Check that it produces 43 columns. Do not use `*_prepared.csv` for anything that is cross-validated.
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
- 2.1b silences the joblib "worker stopped" UserWarning. Once (10 December) a full run hung for 20+ minutes with only one joblib worker left busy; it was stopped and a rerun went through normally. If a run takes much longer than below, restart the kernel and run again.
- Run time of the whole notebook after 2.1a + 2.1b (10 December, 10-core laptop): about 8.5 minutes (2.1a about 3 min, 2.1b about 6 min; slowest cell the RF search, about 3 min). Shared variables `param_cols` and `score_cols` are defined in the RF cells and reused by HGB.

### Open items for 2.1 (checked against the M2 text on 10 December)
- The 2.1 comparison (Petar, 11 December): `results_table()` of all models with a justified ranking, feature importances of the best tree ensemble (first 2.1b figure, `report/figures/m2_21b_<model>_importances.png`), the point that tuned RF and HGB are tied and that `class_weight` is a threshold question, and which 1 to 3 models go to the final test. This is the only M2 2.1 requirement ("comparison ... duly justified") not yet covered.
- A short shortlist justification under the shared header "# 2.1 Supervised learning" (cell `m2-08`, now empty): why these eight models as a whole (every model family from the lecture: linear, instance-based, probabilistic, tree, kernel, bagging, boosting, neural network; all give a probability for the binary output; LogReg is the baseline). The M2 text asks for a "properly justified" selection "bearing in mind that this is a binary classification problem". Petar writes it with the comparison unless Karlo wants to.
- Done (10 December): 2.1b now stores unfitted `clone(search.best_estimator_)` in `BEST_MODELS`, the same as 2.1a.
- The comparison section (`m2-19`) now starts with `results_table(with_std=True)` (cell `m2-21-cmp-table`) and a note (`m2-21-cmp-note`): tuned rows were scored on the folds they were tuned on, so they are slightly optimistic; RF 0.831 and HGB 0.832 (std 0.003 each) are within the CV noise. The rest of the comparison is still Petar's.
- `m2-08` (shortlist justification under "# 2.1") is written by Petar himself; do not fill it.
- Final evaluation (`m2-20`) has two placeholders for Petar: a threshold skeleton (`m2-21-thr-md`, `m2-21-thr-code`: `cross_val_predict(..., method="predict_proba")` on train with `cv`, then the F1-maximising threshold; the selection loop is left as TODO and the cell does nothing while `threshold_model_name = None`), and a check over time (`m2-21-time-md`) with two options waiting for Petar's decision. Note for option 1: `data/interim/train_raw.csv` has 78,703 rows and `train_clean.csv` 52,430, so the year cannot be joined by row position. Do not implement either part without Petar.
- The to-do notes and TODO comments in the comparison and final test sections must be gone before submission.

### Final test evaluation (Petar, 12 December)
- Only after all choices are made. Fit the 1 to 3 best pipelines from `BEST_MODELS` (and the LogReg baseline for reference) on the whole `X_train`, evaluate once on `X_test` with the same metrics, plus confusion matrix and ROC/PR curves.
- If a decision threshold other than 0.5 is used, choose it on the training data (`cross_val_predict` with `cv`), never on the test set.
- Expect a lower score on the test set than in CV, because 2017 has more cancellations (32.5% vs 25.9%) and later bookings. Comment on it instead of tuning against the test set.

### Rules for 2.2 (Jakub)
- Data prepared for clustering: the same preprocessor (scaled, one-hot). Fitting KMeans on a fitted-on-train transform for the analysis part is fine; anything that is cross-validated goes through a `Pipeline`.
- Clustering analysis (annex 2): KMeans for several k (inertia elbow, silhouette, Davies-Bouldin, Calinski-Harabasz); Agglomerative and DBSCAN on a stratified sample (for example 5,000 rows) because they do not scale to 52k rows; compare with the same metrics. Describe the clusters: cancellation rate and the main features per cluster.
- Clustering as pre-processing (annex 1): `Pipeline([("prep", preprocessor), ("kmeans", KMeans(random_state=RANDOM_STATE, n_init=10)), ("scale", StandardScaler()), ("model", ...)])`, `k` tuned with `GridSearchCV(cv=cv, scoring=SCORING, refit=PRIMARY_METRIC)`, compared with the same model without clustering using the same `cv`. The `StandardScaler` after KMeans is needed: without it Logistic Regression does not converge on the distance features (seen in a smoke test: ROC-AUC 0.747 vs 0.785 without clustering). A second variant worth trying: add the cluster distances to the original features instead of replacing them (`FeatureUnion` of the preprocessor and preprocessor + KMeans).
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
