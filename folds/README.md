# Cross-validation splits

The supplied notebook generated `cv_fold_indices.csv` and `final_test_indices.csv`.
The JSON files are a **lossless reformatted copy** of the original CSV split indices; no new folds were invented.

- `folds_temporal.json`: 5 TimeSeriesSplit folds (one calendar-day gap)
- `folds_spatial.json`: 5 GroupKFold folds grouped by station `id`
- `folds_standard.json`: 5 shuffled KFold folds (`random_state=42`) — **diagnostic only**
- `folds_spatiotemporal.json`: 5 additional optional combined spatial/temporal folds
- `final_test_indices.csv`: held-out test rows; never included in training or validation

All row positions refer to `df_forecasting`, i.e. the 28,583 rows from the observed selected-station timeline after feature engineering, sorted by `id` and `date`. Do not apply them to `combined_gee_pm25.csv` directly.

To rebuild JSON exports from the original CSV:

```bash
python scripts/export_folds.py
```
