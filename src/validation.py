from .training import *
from time import perf_counter

from .test_evaluation import scores
MODELS.mkdir(exist_ok=True)

def search(t,s,k):
    start = perf_counter()
    d = dev.iloc[t]
    a,b = list(inner_splits(d.date,d.id,s))[-1]
    # Fixed resource budget. Keep complete recent training days for forecasting.
    if s=='temporal':
        cutoff = d.date.iloc[a].sort_values().iloc[-min(len(a),2000)]
        a = a[d.date.iloc[a].ge(cutoff).to_numpy()]
    else:
        a = np.sort(np.random.default_rng(42).choice(a,min(len(a),2000),replace=False))
    train,valid = t[a],t[b]
    safe = split_features(X,dev.date,dev.id,train,s)
    rows = []
    for i,params in GRID.items():
        tick = perf_counter()
        model = fit_rows(dev,safe,train,s,params,QUICK)
        pred = model.predict_all(safe.iloc[valid])
        for name in NAMES:
            rows.append(dict(Scheme=s,Fold=k,Model=name,step=i,
                       parameters=json.dumps(params if name==STACK else params[name]),
                       RMSE=scores(dev.target.iloc[valid],pred[name])['RMSE'],
                       train_n=len(train),validation_n=len(valid),seconds_shared=perf_counter()-tick))
    h = pd.DataFrame(rows)
    chosen = {}
    for name in NAMES:
        r = h[h.Model==name].set_index('step').RMSE
        top = r.loc[1:3].sort_values()
        chosen[name] = GRID[top.index[0]] if name==STACK else GRID[top.index[0]][name]
        for rank,i in enumerate(top.index,1):
            drop = max(r[i-1],r[i+1])/r[i]-1
            h.loc[(h.Model==name)&(h.step==i),['rank','worst_relative_loss','verdict']] = [rank,drop,'stable' if drop<.05 else 'sensitive']
        h.loc[h.Model==name,'selected'] = json.dumps(chosen[name])
    h['search_seconds_shared'] = perf_counter()-start
    h['ridge_alpha'] = 1.
    return chosen,h

def train_set(t,s,params,cap=False):
    safe = split_features(X,dev.date,dev.id,t,s)
    tick = perf_counter()
    stack = fit_rows(dev,safe,t,s,params[STACK],QUICK,cap=cap)
    times = {**stack.base_seconds, STACK:perf_counter()-tick}
    models = {RF:stack.rf,XGB:stack.xgb,STACK:stack}
    for n in (RF,XGB):
        if params[n]!=params[STACK][n]:
            tick = perf_counter()
            models[n] = make_pipeline(n,params[n],QUICK).fit(safe.iloc[t],dev.target.iloc[t])
            times[n] = perf_counter()-tick
    return models,times,safe

def evaluate(models,times,x,obs,s,k,kind,params,search_seconds):
    rows = []
    pred = obs[['row_id','date','id','target','latitude','longitude']].copy()
    pred = pred.assign(Scheme=s,Fold=k,Configuration=kind)
    for n,m in models.items():
        tick = perf_counter()
        yhat = m.predict(x)
        elapsed = perf_counter()-tick
        pred[n] = yhat
        payload = (m.rf,m.xgb,m.ridge) if n==STACK else m
        trees = leaves = 0
        if n!=XGB:
            forest = (m.rf if n==STACK else m)[-1].estimators_
            trees += len(forest)
            leaves += sum(tree.get_n_leaves() for tree in forest)
        if n!=RF:
            frame = (m.xgb if n==STACK else m)[-1].get_booster().trees_to_dataframe()
            trees += frame.Tree.nunique()
            leaves += frame.Feature.eq('Leaf').sum()
        rows.append(dict(Model=n,Scheme=s,Fold=k,Configuration=kind,**scores(obs.target,yhat),
                    train_s=times[n],inference_s=elapsed,n=len(x),trees=trees,leaves=leaves,
                    bytes=len(pickle.dumps(payload,5)),parameters=json.dumps(params[n]),
                    search_s_shared=search_seconds))
    return pd.DataFrame(rows),pred

def resume_cv(folder):
    """Optional recovery of a verified complete CV stage before final selection."""
    manifest = json.loads((folder/'manifest.json').read_bytes())
    if QUICK or FOLD_MODE!='official' or manifest['code']!=CODE_ID:
        raise ValueError('Checkpoint source or mode mismatch')
    if manifest['inputs']!=run_hashes or manifest['raw']!=protocol['raw_files']:
        raise ValueError('Checkpoint input mismatch')
    prior = pd.read_csv(folder/'previous_experiment.csv')
    current = table('experiments')
    keys = ['Python','NumPy','Pandas','SciPy','Sklearn','XGBoost','Statsmodels','Seed','Quick','Protocol','Threads_per_estimator']
    pd.testing.assert_frame_equal(prior[keys],current[keys])
    for name,digest in manifest['outputs'].items():
        if Path(name).name!=name or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Checkpoint integrity error')
        if name!='previous_experiment.csv':
            shutil.copyfile(folder/name,OUT/name)
    current['CV_origin_UTC'] = prior.UTC
    current['CV_origin_code'] = prior.Code_SHA256
    current.to_csv(OUT/'experiments.csv',index=False)
    r,p = table('results'),table('cv_predictions')
    assert len(r)==90 and len(table('hyperparameters'))==225
    p['date'] = pd.to_datetime(p.date)
    p[XGB] = p[XGB].astype(np.float32)
    print('Recovered complete official CV from verified checkpoint. Recomputing robustness and final fit.')
    return r,p

def validate():
    checkpoint = os.environ.get('G25_CV_CHECKPOINT')
    if checkpoint:
        return resume_cv(Path(checkpoint))
    results,preds,history,cap_rows = [],[],[],[]
    for s,pairs in folds.items():
        for k,(t,v) in enumerate(pairs):
            if QUICK and k!=4:
                continue
            print(s,k,flush=True)
            for kind in ['baseline','optimized']:
                params,seconds = BASE,0
                if kind=='optimized':
                    params,h = search(t,s,k)
                    history.append(h)
                    seconds = h.search_seconds_shared.iloc[0]
                models,times,safe = train_set(t,s,params)
                r,p = evaluate(models,times,safe.iloc[v],dev.iloc[v],s,k,kind,params,seconds)
                results.append(r)
                preds.append(p)
                models[STACK].oof.assign(row_id=t).to_csv(OUT/f'oof_{kind}_{s}_{k}.csv',index=False)
                if s=='temporal' and kind=='baseline':
                    capped,ct,_ = train_set(t,s,BASE,True)
                    cr,_ = evaluate(capped,ct,safe.iloc[v],dev.iloc[v],s,k,'IQR cap',BASE,0)
                    cap_rows.extend([r,cr])
                    pd.concat(cap_rows).to_csv(OUT/'outlier_check.csv',index=False)
            for tables,file in [(results,'results'),(preds,'cv_predictions'),(history,'hyperparameters')]:
                pd.concat(tables).to_csv(OUT/(file+'.csv'),index=False)
            print("Completed",s,k,flush=True)
    return pd.concat(results,ignore_index=True),pd.concat(preds,ignore_index=True)

