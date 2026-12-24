from .preparation import *
ATMOSPHERIC = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "AOD", "NO2", "CO", "O3"]
GASES = ["NO2", "CO", "O3"]
MEASURES = ["target"] + ATMOSPHERIC
assert dev.date.max() < pd.Timestamp("2025-01-01") and len(dev) == 31172
eda = dev.sort_values(["id", "date"]).copy()
assert not eda.duplicated(["id","date"]).any()
eda["month"] = eda.date.dt.strftime("%Y-%m")
eda["year"] = eda.date.dt.year
eda["weekday"] = eda.date.dt.day_of_week
eda["season"] = (eda.date.dt.month % 12 // 3).map({0:"Winter",1:"Spring",2:"Summer",3:"Autumn"})
num = eda[MEASURES]
labels = dict(zip(MEASURES, ["PM2.5 (µg/m³)", "Temperature (°C)", "Pressure (mb)", "Wind U", "Wind V", "AOD", "NO₂", "CO", "O₃"]))
blue, orange = "#176782", "#bf5126"

def save_plot(fig, name, width=950):
    path = FIG / (name + ".png")
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(filename=str(path), width=width))

def grid(rows, cols, title, height=3):
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows*height), layout="constrained")
    fig.suptitle(title, fontsize=15, color="#153e50")
    return fig, axes.flatten()

stats = num.describe().T.rename(columns={"25%":"Q1","50%":"median","75%":"Q3"})
stats["IQR"] = stats.Q3 - stats.Q1
stats["skewness"] = num.skew()
stats["kurtosis"] = num.kurt()
stats["missing"] = num.isna().sum()
stats["missing_pct"] = 100*num.isna().mean()
display(stats.round(7))
print("Station IDs and sensor names", eda.id.nunique(), eda.sensor_name.nunique())
display(eda[["latitude","longitude"]].agg(["min","max"]))
fig, ax = grid(1,2,"Daily PM2.5 in development",3.6)
for a, values, title in zip(ax,[num.target, num.target[num.target <= 50]],["Full range","Detail up to 50 µg/m³"]):
    a.hist(values, bins=70, color=blue)
    a.set(title=title, xlabel=labels["target"], ylabel="Observations")
ax[0].set_yscale("log")
ax[0].set_ylabel("Observations (log scale)")
save_plot(fig,"pm25_distribution")
for kind in ["histograms","boxplots"]:
    fig, axes = grid(3,3,"Development · " + kind)
    for a,c in zip(axes, MEASURES):
        if kind == "histograms":
            a.hist(num[c].dropna(),bins=45,color=blue)
            a.set_ylabel("Observations")
        else:
            a.boxplot(num[c].dropna(),flierprops={"markersize":2,"alpha":0.25},medianprops={"color":orange})
            a.set_xticks([])
            a.set_ylabel(labels[c])
            continue
        a.set_xlabel(labels[c])
    save_plot(fig,kind)

site = eda.groupby("id").target.agg(["size","mean","median","min","max"])
site.to_csv(OUT/"station_summary.csv")
display(site.sort_values("size").iloc[[0,1,-2,-1]])
fig, axes = grid(2,1,"Development stations · ordered by station ID")
for a,c,title in zip(axes,["size","median"],["Observations","Median PM2.5 (µg/m³)"]):
    a.bar(range(len(site)),site[c],color=blue)
    a.set_xticks(range(len(site)),site.index,rotation=90,fontsize=7)
    a.set(xlabel="Station ID",ylabel=title)
save_plot(fig,"stations")
season_site = eda.pivot_table(index="season",columns="id",values="target",aggfunc="median")
fig, a = plt.subplots(figsize=(12,3.4),layout="constrained")
a.set_facecolor("#cccccc")
im = a.imshow(season_site,aspect="auto",cmap="viridis")
a.set_yticks(range(len(season_site)),season_site.index)
a.set_xticks(range(len(site)),site.index,rotation=90,fontsize=7)
a.set(title="Median PM2.5 by station and season (grey = no observations)",xlabel="Station ID")
fig.colorbar(im,ax=a,label=labels["target"])
save_plot(fig,"station_season")
fig, axes = grid(3,1,"Missing measurements (%)",3.3)
axes[0].bar([labels[c] for c in MEASURES],stats.missing_pct,color=blue)
axes[0].tick_params(axis="x",labelsize=8)
axes[0].set_ylabel("Missing (%)")
for a,key in zip(axes[1:],["id","month"]):
    rates = num[GASES].isna().groupby(eda[key]).mean().T*100
    rates.T.to_csv(OUT/f"missing_{key}.csv")
    print(key, rates.idxmax(axis=1).to_dict(),rates.max(axis=1).round(2).to_dict())
    im = a.imshow(rates,aspect="auto",cmap="YlGnBu",vmin=0,vmax=100)
    a.set_yticks(range(3),GASES)
    step = 1 if key=="id" else 3
    a.set_xticks(range(0,rates.shape[1],step),rates.columns[::step],rotation=90,fontsize=7)
    a.set_xlabel("Station ID" if key=="id" else "Observed month")
    fig.colorbar(im,ax=a,label="%")
save_plot(fig,"missingness")

iqr = (num < stats.Q1 - 1.5*stats.IQR) | (num > stats.Q3 + 1.5*stats.IQR)
z = ((num-num.mean())/num.std()).abs() > 3
stats["iqr_flags"] = iqr.sum()
stats["z_flags"] = z.sum()
stats["both"] = (iqr & z).sum()
display(stats[["iqr_flags","z_flags","both"]])
for limit in [25,50]:
    stats.loc["target",f"above_{limit}_pct"] = 100*(num.target>limit).mean()
    print(limit,(num.target>limit).sum(),100*(num.target>limit).mean())
# Cleaning counts refer to the full source. Summary statistics use development only.
stats["scope"] = "development"
for name,value in {"joined":len(raw),"rejected":len(raw)-len(clean),"missing_target":raw.pm25.isna().sum(),
                   "nonpositive":(raw.pm25<=0).sum(),"at_least_500":(raw.pm25>=500).sum(),
                   "after_target_filter":len(clean),"station_rows_removed":len(clean)-len(df),
                   "shared":len(df),"development":len(dev),"test":len(df)-len(dev)}.items():
    stats.loc["target","source_"+name] = value
stats.to_csv(OUT/"Exploratory_Data.csv",index_label="variable")
peaks = eda.assign(iqr_flag=iqr.target,z_flag=z.target)
peaks = peaks.loc[iqr.target | z.target].sort_values("target",ascending=False)
peaks.to_csv(OUT/"outliers.csv",index=False)
display(peaks[["date","id","season",*MEASURES]].head(8))
print(eda.loc[eda.target>50,"id"].value_counts().head())

fig, axes = grid(1,2,"Pairwise correlations · development",6)
for a,method in zip(axes,["pearson","spearman"]):
    corr = num.corr(method=method)
    corr.to_csv(OUT/f"{method}.csv")
    short = ["PM2.5","Temp","Pressure","U","V","AOD","NO₂","CO","O₃"]
    a.imshow(corr,vmin=-1,vmax=1,cmap="RdBu_r")
    a.set_xticks(range(9),short,rotation=55)
    a.set_yticks(range(9),short)
    a.set_title(method.title())
    for i in range(9):
        for j in range(9):
            v = corr.iloc[i,j]
            a.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(v)>.6 else "black")
    pairs = corr.loc[ATMOSPHERIC,ATMOSPHERIC]
    print(method,"predictor pairs above 0.90",int((np.triu(pairs.abs(),1)>.9).sum()))
    print(corr.target.round(3).to_dict())
save_plot(fig,"correlations")
fig,axes = grid(4,2,"Daily associations · colour shows log observation counts",3.3)
for a,c in zip(axes,ATMOSPHERIC):
    points = a.hexbin(num[c],num.target,yscale="log",gridsize=38,mincnt=1,bins="log",cmap="viridis")
    a.set(yscale="log",xlabel=labels[c],ylabel="PM2.5 (µg/m³, log)")
    fig.colorbar(points,ax=a,label="Count")
save_plot(fig,"predictors")
weather_data = eda.assign(speed=np.hypot(eda.wind_u,eda.wind_v))
records = []
for key in ["temperature_celsius","pressure_mb","speed","season","id"]:
    groups = weather_data[key] if key in ["season","id"] else pd.qcut(weather_data[key],4,labels=["Q1","Q2","Q3","Q4"])
    for level,g in weather_data.groupby(groups,observed=True):
        records.append([key,level,len(g),g.target.corr(g.AOD),g.target.corr(g.AOD,method="spearman")])
links = pd.DataFrame(records,columns=["by","group","n","Pearson","Spearman"])
links.to_csv(OUT/"aod_context.csv",index=False)
display(links.head(16).round(3))
fig,axes = grid(2,2,"PM2.5 and AOD · Q1 is the lowest quarter, Q4 the highest",3.6)
for a,key in zip(axes,["temperature_celsius","pressure_mb","speed","season"]):
    part = links[links["by"]==key].set_index("group")
    part[["Pearson","Spearman"]].plot.bar(ax=a,color=[blue,orange],rot=0)
    a.axhline(0,color="black",lw=.6)
    a.set(xlabel=key.replace("_"," "),ylabel="Correlation",ylim=(-.08,.36))
save_plot(fig,"aod_weather")

rows, gaps, runs = [], [], {}
for station,g in eda.groupby("id"):
    y = g.set_index("date").target
    days = y.index.to_series().diff().dt.days
    for date,length in days[days>1].items():
        gaps.append([station,date-pd.Timedelta(days=int(length)),date,int(length)-1])
    blocks = days.ne(1).cumsum()
    longest = y[blocks == blocks.value_counts().idxmax()]
    runs[station] = longest
    span = (y.index.max()-y.index.min()).days+1
    rows.append([station,len(y),y.index.min(),y.index.max(),span-len(y),int((days>1).sum()),
                 int(days.max()-1) if len(y)>1 else 0,len(longest)])
calendar = pd.DataFrame(rows,columns=["id","days","start","end","missing_days","breaks","max_missing","longest_run"]).set_index("id")
interruptions = pd.DataFrame(gaps,columns=["id","last_seen","next_seen","missing_days"])
interruptions.to_csv(OUT/"interruptions.csv",index=False)
assert interruptions.missing_days.sum()==calendar.missing_days.sum()
display(calendar.sum(numeric_only=True))
display(interruptions.nlargest(5,"missing_days"))
fig,axes = grid(2,1,"Calendar coverage within each station's active period")
for a,c,title in zip(axes,["missing_days","longest_run"],["Missing days","Longest continuous run (days)"]):
    a.bar(range(len(calendar)),calendar[c],color=blue)
    a.set_xticks(range(len(calendar)),calendar.index,rotation=90,fontsize=7)
    a.set(xlabel="Station ID",ylabel=title)
save_plot(fig,"calendar")

dependence = []
for station,y in runs.items():
    if len(y)<30 or y.nunique()<3:
        continue
    values = y.to_numpy()
    adf = adfuller(values,autolag="AIC",result_object=False)
    calendar.loc[station,"ADF_p"] = adf.pvalue if hasattr(adf,"pvalue") else adf[1]
    calendar.loc[station,"LjungBox7_p"] = acorr_ljungbox(values,lags=[7]).lb_pvalue.iloc[0]
    ac = acf(values,nlags=7,fft=False)
    pc = pacf(values,nlags=7,method="ywm")
    for k in range(1,8):
        dependence.append([station,y.index.min(),y.index.max(),k,ac[k],pc[k]])
dep = pd.DataFrame(dependence,columns=["id","start","end","lag","ACF","PACF"])
dep.to_csv(OUT/"dependence.csv",index=False)
calendar.to_csv(OUT/"station_calendar.csv")
print(calendar[["ADF_p","LjungBox7_p"]].count(),(calendar[["ADF_p","LjungBox7_p"]]<.05).sum())
station = calendar.longest_run.idxmax()
display(calendar.loc[station])
display(dep.groupby("lag")[["ACF","PACF"]].median().round(3))
fig,axes = grid(1,2,f"Daily dependence · station {station} has the longest run",4)
for a,c in zip(axes,["ACF","PACF"]):
    part = dep[dep.id==station]
    a.bar(part.lag,part[c],color=blue,label=f"Station {station}")
    a.plot(range(1,8),dep.groupby("lag")[c].median(),"o-",color=orange,label="Median across eligible stations")
    a.axhline(0,color="black",lw=.6)
    a.set(xlabel="Lag (days)",ylabel=c)
    a.legend()
save_plot(fig,"acf_pacf")

def drift(frame,key):
    group = frame.groupby(key)
    result = group.target.agg(["size","median","mean"])
    result["stations"] = group.id.nunique()
    result["IQR"] = group.target.quantile(.75)-group.target.quantile(.25)
    for cutoff in [25,50]:
        result[f"above_{cutoff}_pct"] = group.target.apply(lambda x: 100*(x>cutoff).mean())
    return result

yearly = drift(eda,"year")
monthly = drift(eda,"month")
display(yearly.round(3))
yearly.to_csv(OUT/"yearly.csv")
monthly.to_csv(OUT/"monthly.csv")
by_month = drift(eda,["id","month"]).reset_index()
temporal_summary = by_month.merge(calendar.reset_index(),on="id",validate="many_to_one")
# Run diagnostics are station-level values repeated for each observed month.
lag1 = dep[dep.lag==1].set_index("id")[["ACF","PACF"]].add_suffix("_day1")
temporal_summary = temporal_summary.join(lag1,on="id")
assert temporal_summary["size"].sum()==len(eda)
temporal_summary.to_csv(OUT/"Exploratory_temporal.csv",index=False)
fig,axes = grid(3,2,"Changes in PM2.5 and station coverage",3)
for j,tab in enumerate([yearly,monthly]):
    plot = tab.copy()
    plot.index = pd.to_datetime(plot.index.astype(str))
    plot = plot.asfreq("YS" if j==0 else "MS")
    for i,cols in enumerate([["median","IQR"],["above_25_pct","above_50_pct"],["stations"]]):
        a = axes[2*i+j]
        for c,color in zip(cols,[blue,orange]):
            a.plot(plot.index,plot[c],label=c,color=color,marker="." if j==0 else None)
        a.set(ylabel=["PM2.5 (µg/m³)","Observations (%)","Active stations"][i],xlabel=["Year","Month"][j])
        a.legend(fontsize=8)
save_plot(fig,"drift")

eda["calendar_month"] = eda.date.dt.month
for key in ["weekday","calendar_month","season"]:
    med = eda.groupby(key)[MEASURES].median()
    if key=="season":
        med = med.loc[["Winter","Spring","Summer","Autumn"]]
    if key=="weekday":
        med.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    med.to_csv(OUT/f"patterns_{key}.csv",index_label=key)
    print(key,med.target.round(3).to_dict())
    fig,axes = grid(3,3,"Daily medians by "+key.replace("_"," "),2.9)
    for a,c in zip(axes,MEASURES):
        a.plot(med.index,med[c],marker="o",color=blue)
        a.set_ylabel(labels[c])
        a.tick_params(axis="x",labelsize=8)
    save_plot(fig,"patterns_"+key)

# Positive lag means an earlier observation at the same station.
# Require all intervening dates. Negative lags are descriptive only.
block = eda.groupby("id").date.diff().dt.days.ne(1).cumsum()
lag_rows = []
for lag in range(-7,8):
    shifted = num.groupby(block).shift(lag)
    for c in MEASURES:
        lag_rows.append([c,lag,shifted[c].count(),num.target.corr(shifted[c])])
lead = pd.DataFrame(lag_rows,columns=["variable","lag_days","pairs","r"])
lead.to_csv(OUT/"lead_lag.csv",index=False)
matrix = lead.pivot(index="lag_days",columns="variable",values="r")
display(matrix.loc[[-3,-1,0,1,3,7]].round(3))
fig,axes = grid(3,3,"Pearson correlation with today's PM2.5 · positive lag = past",3.2)
for a,c in zip(axes,MEASURES):
    a.plot(matrix.index,matrix[c],color=blue,marker=".")
    a.axvline(0,color=orange,ls="--")
    a.axhline(0,color="grey",lw=.6)
    a.set(title=labels[c],xlabel="Lag (days)",ylabel="Pearson r")
save_plot(fig,"lead_lag")
print("EDA complete",OUT.resolve())
