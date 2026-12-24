from .models import *

def check_matrix(frame, train, valid, scheme, fold):
    pre = make_pipeline("Random Forest",BASELINE_PARAMS["Random Forest"]).named_steps["preprocessing"]
    fit_data = frame.iloc[train]
    pre.fit(fit_data)
    medians = fit_data.median()
    learned = pre.named_transformers_["median"].statistics_
    np.testing.assert_allclose(learned,medians.fillna(0))
    names = list(pre.get_feature_names_out())
    expected = ["median__"+c for c in FEATURE_COLUMNS]
    expected += ["missingness__missingindicator_"+c for c in MISSING_INDICATOR_COLUMNS]
    assert names==expected
    report = pd.DataFrame({"feature":FEATURE_COLUMNS,"Scheme":scheme,"Fold":fold,
                           "median":learned,"empty_train":medians.isna().to_numpy()})
    for label,idx in [("train",train),("validation",valid)]:
        part = frame.iloc[idx]
        values = pre.transform(part)
        assert values.shape == (len(idx),len(names)) and np.isfinite(values).all()
        np.testing.assert_allclose(values[:,:len(part.columns)],part.fillna(medians.fillna(0)))
        np.testing.assert_array_equal(values[:,len(part.columns):],part[MISSING_INDICATOR_COLUMNS].isna())
        report[label+"_before"] = part.isna().sum().to_numpy()
        report[label+"_after"] = np.isnan(values[:,:len(part.columns)]).sum(axis=0)
    return report,len(names)

def check_sources(d, safe, train, valid, scheme):
    assert len(train) and len(valid)
    assert min(train.min(),valid.min())>=0 and max(train.max(),valid.max())<len(d)
    assert not np.intersect1d(train,valid).size
    assert d.iloc[np.r_[train,valid]]["set"].ne("test").all()
    keys = pd.MultiIndex.from_frame(d[["id","date"]])
    previous = pd.MultiIndex.from_arrays([d.id,d.date-pd.Timedelta(days=1)])
    pos = keys.get_indexer(previous)
    in_train = np.isin(pos,train)
    in_valid = np.isin(pos,valid)
    ok = in_train if scheme=="standard" else pos>=0
    expected = np.full(len(d),np.nan)
    expected[ok] = d.target.to_numpy()[pos[ok]]
    np.testing.assert_allclose(safe.pm25_lag_1d,expected,equal_nan=True)
    assert not in_valid[train].any() or scheme=="standard"
    if scheme=="temporal":
        assert (d.iloc[valid].date.min()-d.iloc[train].date.max()).days>=2
    if scheme=="spatial":
        assert set(d.iloc[train].id).isdisjoint(d.iloc[valid].id)
    gap = (pos>=0) & ~in_train & ~in_valid
    return dict(masked_train=int(in_valid[train].sum()),masked_validation=int(in_valid[valid].sum()) if scheme=="standard" else 0,
                prior_validation_used=int((in_valid & ok)[valid].sum()),gap_pm_used=int(gap[valid].sum()),
                prior_train_used=int(in_train[valid].sum()),test_rows=0)

if FOLD_MODE != protocol["mode"] or hashes(RAW_OUT) != run_hashes:
    raise ValueError("Split selection changed. Restart and run all cells.")
reports, checks, nested, inner_reports = [], [], [], []
for scheme,pairs in folds.items():
    for k,(train,valid) in enumerate(pairs):
        safe = split_features(X,dev.date,dev.id,train,scheme)
        sources = check_sources(dev,safe,train,valid,scheme)
        report,width = check_matrix(safe,train,valid,scheme,k)
        reports.append(report)
        checks.append(dict(Scheme=scheme,Fold=k,train=len(train),validation=len(valid),
                           before=X.shape[1],after=width,**sources))
        # Recreate the future OOF logic on outer training rows only.
        d = dev.iloc[train].reset_index(drop=True)
        subset = safe.iloc[train].reset_index(drop=True)
        seen = set()
        inner = list(inner_splits(d.date,d.id,scheme))
        assert len(inner)==5
        for j,(a,b) in enumerate(inner):
            assert not seen.intersection(b)
            seen.update(b)
            inner_x = split_features(subset,d.date,d.id,a,scheme)
            inner_sources = check_sources(d,inner_x,a,b,scheme)
            inner_report,inner_width = check_matrix(inner_x,a,b,scheme,j)
            inner_reports.append(inner_report.assign(Inner=j))
            empty = inner_report.loc[inner_report.empty_train,"feature"].tolist()
            nested.append(dict(Scheme=scheme,Fold=k,Inner=j,train=len(a),validation=len(b),
                               after=inner_width,empty_columns=" ".join(empty),**inner_sources))
        if scheme!="temporal":
            assert len(seen)==len(d)
        checks[-1]["OOF_rows"] = len(seen)

fold_checks = pd.DataFrame(checks)
inner_checks = pd.DataFrame(nested)
imputation = pd.concat(reports,ignore_index=True)
assert len(fold_checks)==15 and len(inner_checks)==75
assert fold_checks.test_rows.sum()==inner_checks.test_rows.sum()==0
inner_imputation = pd.concat(inner_reports,ignore_index=True)
for report in [fold_checks,inner_checks,imputation,inner_imputation]:
    report.insert(0,"Protocol",FOLD_MODE)
inner_imputation.to_csv(OUT/"inner_imputation.csv",index=False)
display(fold_checks.groupby("Scheme")[["masked_train","masked_validation","gap_pm_used","test_rows"]].sum())
fold_checks.to_csv(OUT/"preprocessing_folds.csv",index=False)
inner_checks.to_csv(OUT/"inner_leakage.csv",index=False)
imputation.to_csv(OUT/"imputation_by_fold.csv",index=False)
feature_missing = X.isna().sum().to_frame("missing")
feature_missing["pct"] = feature_missing.missing*100/len(X)
feature_missing.to_csv(OUT/"feature_missing.csv",index_label="feature")
display(fold_checks)
display(feature_missing.round(2))
display(imputation.groupby("Scheme")[["train_before","validation_before","train_after","validation_after","empty_train"]].sum())
display(inner_checks.groupby("Scheme")[["masked_train","masked_validation","gap_pm_used","test_rows"]].sum())
display(inner_checks.loc[inner_checks.empty_columns!="",["Scheme","Fold","Inner","empty_columns"]])
print("Preprocessing checks passed. No predictive estimator was fitted.")
