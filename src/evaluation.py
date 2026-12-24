from .validation import *

METRICS = ['MAE','RMSE','R2']

def plot(frame,name,ylabel='RMSE (µg/m³)',kind='line'):
    ax = frame.plot(kind=kind,marker='o',grid=True) if kind=='line' else frame.plot.bar(grid=True)
    ax.set_ylabel(ylabel)
    save_plot(ax.figure,name)

def groups(pred,key,file):
    rows = []
    for value,g in pred.groupby(key,observed=True):
        for n in NAMES:
            rows.append({key:value,'Model':n,'n':len(g),'bias':(g[n]-g.target).mean(),
                         **scores(g.target,g[n])})
    r = pd.DataFrame(rows)
    r.to_csv(OUT/(file+'.csv'),index=False)
    return r.pivot(index=key,columns='Model',values='RMSE')

def summarize(r,p):
    rng = np.random.default_rng(42)
    rows,spatial = [],[]
    for (kind,s,n),g in r.groupby(['Configuration','Scheme','Model']):
        assert len(g)==(1 if QUICK else 5)
        for metric in METRICS:
            values = g[metric].to_numpy()
            lo,hi = np.quantile(rng.choice(values,(5000,len(values))).mean(axis=1),[.025,.975])
            rows.append(dict(Configuration=kind,Scheme=s,Model=n,metric=metric,mean=values.mean(),
                SD=g[metric].std(),low=lo,high=hi,CV=g[metric].std()/values.mean() if metric!='R2' else np.nan))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/'summary.csv',index=False)
    means = summary.query("metric=='RMSE'").pivot(index=['Configuration','Model'],columns='Scheme',values='mean')
    gaps = means[['temporal','spatial']].rsub(means.standard,axis=0)
    gaps.to_csv(OUT/'optimism_gaps.csv')
    display(gaps)
    plot(means,'partition',kind='bar')
    for (kind,k),g in p[p.Scheme=='spatial'].groupby(['Configuration','Fold']):
        groups(g,'id',f'stations_{kind}_{k}')
        for n in NAMES:
            y = g.target.to_numpy()
            e = g[n].to_numpy()-y
            idx = pd.factorize(g.id)[0]
            stats = np.array([np.bincount(idx,weights=w) for w in [np.ones(len(g)),abs(e),e**2,y,y**2]])
            weight = rng.multinomial(stats.shape[1],np.full(stats.shape[1],1/stats.shape[1]),2000)
            size,ae,se,total,sq = stats@weight.T
            row = dict(Configuration=kind,Fold=k,Model=n,**scores(y,g[n]))
            for key,x in zip(METRICS,[ae/size,np.sqrt(se/size),1-se/(sq-total**2/size)]):
                row[key+'_low'],row[key+'_high'] = np.quantile(x,[.025,.975])
            spatial.append(row)
    sp = pd.DataFrame(spatial)
    sp.to_csv(OUT/'spatial_folds.csv',index=False)
    plot(sp.query("Configuration=='optimized'").pivot(index='Fold',columns='Model',values='RMSE'),'spatial_errors',kind='bar')
    return means

def sensitivity(r):
    t,v = folds['temporal'][-1]
    records = []
    for pct in [10,25,50,75,100]:
        tr = prefix(dev,t,pct)
        if pct==100:
            values = r.query("Configuration=='baseline' and Scheme=='temporal' and Fold==4").set_index('Model').RMSE.to_dict()
        else:
            models,_,safe = train_set(tr,'temporal',BASE)
            values = {n:scores(dev.target.iloc[v],m.predict(safe.iloc[v]))['RMSE'] for n,m in models.items()}
        records.append(dict(percent=pct,rows=len(tr),last_date=dev.date.iloc[tr].max(),**values))
    curve = pd.DataFrame(records).set_index('percent')
    curve.to_csv(OUT/'learning_curve.csv')
    errors = curve[list(NAMES)]
    plot(errors,'learning_curve')
    plateau = []
    for n,e in errors.items():
        candidates = [i for i in e.index[:-1] if 1-e.loc[e.index>i].min()/e[i]<.05]
        plateau.append(dict(Model=n,plateau_pct=min(candidates) if candidates else None))
    pd.DataFrame(plateau).to_csv(OUT/'plateau.csv',index=False)
    return curve

def freeze(r,means):
    cost = r[r.Scheme=='temporal'].groupby(['Configuration','Model']).train_s.mean()
    rank = means[['temporal','spatial']].assign(train_s=cost).sort_values(['temporal','spatial','train_s'])
    rank.to_csv(OUT/'selection.csv')
    tuned,h = search(np.arange(len(dev)),'temporal','development')
    pd.concat([table('hyperparameters'),h]).to_csv(OUT/'hyperparameters.csv',index=False)
    params = {n:(BASE if rank.xs(n,level='Model').index[0]=='baseline' else tuned)[n] for n in NAMES}
    lock = dict(winner=list(rank.index[0]),parameters=params,code=CODE_ID)
    (OUT/'frozen.json').write_text(json.dumps(lock,indent=2))
    display(rank)
    return params

def final_test(params):
    models,times,_ = train_set(np.arange(len(dev)),'temporal',params)
    test = df[df['set']=='test']
    assert len(test)==9221 and test.date.min()>dev.date.max()
    x = build_features(df).loc[test.index]
    for n,m in models.items():
        f = MODELS/(n+'.joblib')
        joblib.dump(m if n!=STACK else (m.rf,m.xgb,m.ridge),f,compress=3)
    metrics,p = evaluate(models,times,x,test,'future',0,'frozen',params,table('hyperparameters').search_seconds_shared.iloc[-1])
    metrics.to_csv(OUT/'test_metrics.csv',index=False)
    p['month'] = p.date.dt.strftime('%Y-%m')
    p['season'] = (p.date.dt.month%12//3).map(dict(enumerate(['winter','spring','summer','autumn'])))
    p['level'] = pd.cut(p.target,[0,10,25,50,np.inf])
    for n in NAMES:
        p['residual_'+n] = p.target-p[n]
    p.to_csv(OUT/'test_predictions.csv',index=False)
    saved = table('test_predictions')
    assert saved.row_id.tolist()==test.row_id.tolist()
    np.testing.assert_allclose(saved.target,test.target)
    fig,axes = plt.subplots(3,3,figsize=(14,11))
    for j,n in enumerate(NAMES):
        e = saved.target-saved[n]
        check = [abs(e).mean(),np.sqrt((e**2).mean()),1-(e**2).sum()/((saved.target-saved.target.mean())**2).sum()]
        np.testing.assert_allclose(check,table('test_metrics').set_index('Model').loc[n,METRICS].astype(float))
        saved.loc[abs(e).nlargest(20).index].to_csv(OUT/f'largest_{n}.csv',index=False)
        a,b,c = axes[j]
        a.scatter(saved.target,saved[n],s=3,alpha=.25)
        a.plot([0,saved.target.max()],[0,saved.target.max()],'k--')
        a.set(xlabel='Observed',ylabel=n)
        b.scatter(saved[n],e,s=3,alpha=.25)
        b.axhline(0,color='black')
        b.set(xlabel='Prediction',ylabel='Observed minus predicted')
        site = saved.assign(sq=e**2).groupby('id')[['longitude','latitude','sq']].mean()
        fig.colorbar(c.scatter(site.longitude,site.latitude,c=np.sqrt(site.sq)),ax=c,label='Station RMSE')
        c.set(xlabel='Longitude',ylabel='Latitude')
    save_plot(fig,'future_errors')
    for key in ['month','season','level','id']:
        wide = groups(p,key,'test_'+key)
        if key=='month':
            plot(wide,'monthly_rmse')
    display(table('test_level'))
    return metrics
