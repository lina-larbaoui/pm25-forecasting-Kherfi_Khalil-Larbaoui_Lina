# Forecasting daily PM2.5 in the Mediterranean Basin

KHERFI Khalil and LARBAOUI Lina · Master 1 Data Science · G25 Stacking

We compare Random Forest, XGBoost and a Ridge stack for next-day pollution at future dates and at sites excluded from training. This package covers the requested December 24 training, validation, test and evaluation stage. See VERIFICATION_FR.md for actual execution and schedule differences. Statistical comparisons, explainability and ablation are deferred.

## Entry points

For inspection without training, open the numbered notebooks in fresh kernels. 01 covers descriptive statistics and station coverage, 02 covers ACF, PACF, ADF and drift, and 03 compares the saved scores and checks future predictions. The complete workflow is in 00. Its saved outputs document the original run.

Run these commands individually from the root after installation.

- `python scripts/run_evaluation.py` checks saved test predictions against test_metrics.csv without writing files.
- `python scripts/run_eda.py` regenerates the descriptive and temporal tables and plots from raw data.
- `python scripts/run_training.py` runs the expensive full experiment, including nested search, final fitting, evaluation and consolidation. Like Run All, it overwrites outputs. Work in a separate copy.

Add `--check` to run_eda.py or run_training.py to check required paths and official hashes without running experiments. Scripts use `G25_MODE` (default `official`). For a local run in PowerShell set `$env:G25_MODE = "local"` before launching a script. Notebooks use their own MODE setting.

## Reproduce

Use 64-bit Python 3.13.17 and open this folder in VS Code with the Python and Jupyter extensions. On Windows PowerShell run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Select that interpreter in notebooks/00_full_workflow.ipynb. Use **Restart Kernel and Run All** from the project root or notebooks/. Keep the kernel alive until the verification message. A full run can take a long time on a laptop. Start in a fresh copy to avoid mixing partial outputs. Repeated runs overwrite results and never use old scores for training. Modules run in order at import, so always restart before rerunning. A command-line equivalent in the activated environment is

~~~powershell
python -c "import nbformat as nb; from nbclient import NotebookClient; f='notebooks/00_full_workflow.ipynb'; n=nb.read(f,4); NotebookClient(n,kernel_name='python3',timeout=None).execute(); nb.write(n,f)" 
~~~

- Both modes require `data/raw/pm25.csv` and `data/raw/gee_features_daily.csv`.
- The default `official` mode reads `shared_cleaned_dataset.csv`, `folds_temporal.json`, `folds_spatial.json` and `folds_standard.json` directly from `folds/`. No nested ZIP is required. All four SHA-256 hashes must match. Alignment checks cover row order, metadata, missingness and values with absolute tolerance 1e-12. Missing files or failed checks stop execution without switching to local folds.
- Set MODE to 'local' for two CSV inputs only. Outputs go under local/. Local temporal splits use ordered dates and one omitted date. Spatial folds greedily balance station sizes with descending ID for ties. Local shuffled KFold uses seed 42. The official shuffled seed is unknown. Random CV is diagnostic only.
- Set SMOKE to True to exercise the last fold per scheme with eight trees and isolated smoke_mode directories. Nominal parameters still describe the full grid. Ignore smoke scores and intervals. Use False for submission.

## Project layout

- `src/config.py` resolves paths from its own location and sets SEED = 42. Preprocessing cleans the inputs, splits generates or verifies folds, and preparation finishes the audits. EDA precedes features, models and checks. Training and validation use the shared metrics in test_evaluation. Evaluation and consolidation finish the workflow.
- The five December tables are published directly under results/ as required by the template. The detailed original tables remain under results/B25-G25/; scripts refresh the template copies after successful execution. Consolidated tables include Group_ID.
- `reports/technical_report.pdf` and `presentation/slides.pdf` are reserved for later delivery. TREE.txt lists the archive contents. VERIFICATION_FR.md records scope and tests.
- Saved provenance hashes identify the original scientific run. A new run records the reorganized source hash.

## Data and decisions

[Air Quality – Mediterranean Basin (2016–2026)](https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin-20162026/) and professor-supplied splits. Licence and publication latency were not confirmed. Keep this package within the course until redistribution rights are checked.

Use exact same-day latitude and longitude matches. There is no approximate reassignment of unmatched records. Reject missing PM2.5 and values outside the open interval (0,500) µg/m³. Preserve other high readings because they may reflect real episodes. The separate section 5.3.3 comparison caps only training responses above Q3 + 1.5 IQR and scores unchanged temporal validation observations. No cap in the main analysis. The course population uses at least 100 valid records over the entire period. This retrospective rule can introduce coverage bias. Names can repeat. IDs define stations.

The development EDA shows a right tail. RMSE gives severe misses extra weight. MAPE is omitted because some observations approach zero. Gaps limit stationarity tests to eligible continuous runs. Positive one-day dependence supports a persistence feature. A station can occur repeatedly, so observations are dependent.

At issue time we assume access to observations through the previous calendar day, including PM at a new monitored site and the embargo day. This is rolling forecasting with daily updates, unsuitable for sites without measurements or delayed satellite feeds. No future target is used. Spatial validation measures transfer across sites, not future time. Shuffled training can include later dates. Its PM lag is masked whenever the source row lies outside the current training set. No IDs or coordinates enter the 25 predictors. See feature_catalog.csv for formulas and reasons. Seven flags track missing gas and PM lags. Fit medians only on training rows. Entirely absent fields use zero and a flag. Trees need no scaling and Ridge receives two predictions in the same units.

## Search and evaluation

Seed 42 for models, inner shuffling, sampling and bootstrap. One outer fold at a time, two estimator threads. Hardware used for planning was an HP EliteBook 840 G6 with i5-8365U and 16 GB RAM. See experiments.csv for detected hardware and software.

The baseline forest uses 100 trees, depth 12, square-root feature sampling, split 2 and leaf 2 to limit variance and cost. G25 has no separate RF grid. XGBoost starts at 100 trees, depth 6, rate 0.3 and subsample 0.8. Ridge alpha is always 1. Both base learners produce five inner out-of-fold prediction blocks before refitting on the full training partition. Early temporal rows without honest predictions are excluded from Ridge.

Within each outer training set use its last inner validation block for search. Cap the search training sample at 2,000 rows (include whole recent days for time, otherwise uniform sampling). Each candidate stack has five further internal splits. This limits cost and can change rankings relative to full-data tuning. The three central paired steps vary RF leaf size 2, 3, 4 and XGBoost subsample 0.75, 0.80, 0.85 at rate 0.05. Half steps refine the supplied 0.7–1 range. Steps 0 and 4 extend to 1 and 5 leaves and 0.70 and 0.90 subsampling for sensitivity only. Reuse adjacent scores. A worst neighbouring RMSE increase below 5% is labelled stable. Joint changes measure sensitivity of the pair. Each standalone model and stack selects its own lowest central RMSE. Shared search time is counted once per scheme and fold, never summed over models. Baseline and tuned strategies compete on mean temporal RMSE with spatial RMSE and training time breaking ties. Repeat temporal search on development only and write frozen.json before test scoring. Historical runs already inspected this test, so independent replication on a new period remains desirable.

Percentile intervals use 5,000 resamples of fold scores and 2,000 station-cluster resamples per spatial fold. Five folds are dependent and intervals are descriptive. CV is SD divided by mean for positive error metrics. Negative random-minus-structured differences suggest optimism. The baseline learning curve takes complete-day prefixes of temporal fold 4 training, keeping its subsequent validation block fixed. 100% means all eligible training rows in that fold. The plateau is the earliest prefix from which no larger prefix reduces RMSE by 5% or more.

## Files

- src/ contains preparation, EDA, feature engineering, preprocessing, training, validation, evaluation and consolidation.
- data/processed/ holds reconstructed tables, the three active JSON splits and provenance.
- results/B25-G25/ contains EDA, audits, OOF predictions, fold scores, tuning, robustness and future errors. Filter results.csv by Configuration. Each complete strategy has 45 rows.
- results/consolidated/ adds a group identifier to key tables. figures/ holds PNGs. models/ contains standalone pipelines and a stack tuple (RF, XGBoost, Ridge). Pass the two pipeline predictions to Ridge in that order.
- TREE.txt lists submission files. Timing and machine metadata vary between runs. Use the same software versions to compare saved fold predictions with another group.

## Execution record

The official experiment ran from raw CSVs. The last verification initially read XGBoost predictions as doubles. Restore float32 when reading this column to recover native XGBoost values exactly, including residuals. The corrected fresh-kernel run reused only the verified CV stage of this experiment. G25_CV_CHECKPOINT is an optional recovery setting for a trusted complete CV checkpoint. Leave it unset for normal reproduction. No checkpoint is needed or included. Input hashes, versions, seeds, code IDs and stage provenance are recorded. The final fitting protocol was unchanged.

For a source-only Git checkout, restore the raw CSVs and, for official mode, the four extracted course files to the paths above. The submission ZIP includes those inputs for course use. Keep raw and processed data, the reference CSV, large predictions, serialized models and ZIP archives off GitHub. Only directory markers are tracked under data/. Keep the official JSON files byte-for-byte unchanged.
