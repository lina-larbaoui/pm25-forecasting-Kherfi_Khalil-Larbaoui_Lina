from .evaluation import *

def consolidate():
    dest = CONSOLIDATED
    dest.mkdir(exist_ok=True)
    for name in ['Exploratory_Data','Exploratory_temporal','results','hyperparameters','experiments','summary','test_metrics']:
        data = table(name)
        assert len(data)
        data.insert(0,'Group_ID','B25-G25')
        data.to_csv(dest/(name+'.csv'),index=False)
    r,p = table('results'),table('cv_predictions')
    assert len(r)==(18 if QUICK else 90)
    for (kind,s,k),g in p.groupby(['Configuration','Scheme','Fold']):
        np.testing.assert_array_equal(g.row_id,folds[s][k][1])
        np.testing.assert_allclose(g.target,dev.target.iloc[g.row_id])
        part = r[(r.Configuration==kind)&(r.Scheme==s)&(r.Fold==k)]
        for n in NAMES:
            # CSV reads float64. Restore the native XGBoost prediction precision.
            prediction = g[n].astype(np.float32) if n==XGB else g[n]
            np.testing.assert_allclose(part.loc[part.Model==n,METRICS].values[0],list(scores(g.target,prediction).values()))
    from .config import export_template_results
    export_template_results(['Exploratory_Data','Exploratory_temporal','results','hyperparameters','experiments'])
    print('Verified',len(r),'evaluations and',len(r)*3,'primary scores',FOLD_MODE,'smoke' if QUICK else 'full')
