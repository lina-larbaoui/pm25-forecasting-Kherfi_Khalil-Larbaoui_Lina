from .splits import *

official_cols = [col for col in df.columns if col not in ["row_id", "set", "fold"]]
local = clean.rename(columns={"pm25": "target"})[official_cols]
selected = local.id.isin(df.id)
extra = local.loc[~selected].copy()
pd.testing.assert_frame_equal(ordered(local.loc[selected]), ordered(df[official_cols]),
                              check_exact=False, rtol=0, atol=1e-12)
assert len(df) == len(clean) - len(extra)
excluded = stations.loc[~stations.index.isin(df.id)].sort_values("days")
excluded.to_csv(RAW_OUT / "stations_outside_shared_dataset.csv")
extra.to_csv(RAW_OUT / "valid_rows_outside_shared_dataset.csv", index=False)
display(excluded)
print("Stations présentes uniquement dans la table locale", len(excluded))
print("Lignes valides supplémentaires", len(extra))
print("Plage de jours observés pour les stations absentes", excluded.days.min(), "à", excluded.days.max())
print("Minimum pour les stations retenues", df.groupby("id").size().min())
print("Observations reconstruites vérifiées", len(df))
print("Développement", len(dev), "• Test", len(df) - len(dev))

balance = pd.DataFrame({
    "step": ["Jointure brute", "Cible valide", "Fichier commun"],
    "rows": [len(raw), len(clean), len(df)],
    "stations": [raw.id.nunique(), clean.id.nunique(), df.id.nunique()]
})
balance.to_csv(RAW_OUT / "row_balance.csv", index=False)
display(balance)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
for ax, metric, label in zip(axes, ["rows", "stations"], ["Observations", "Stations"]):
    bars = ax.barh(balance.step, balance[metric], color=["#526685", "#147970", "#2451a6"])
    ax.bar_label(bars, padding=4)
    ax.set_xlim(0, balance[metric].max() * 1.23)
    ax.invert_yaxis()
    ax.set_title(label)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(FIG / "cleaning.png", dpi=135)
plt.close(fig)
display(Image(filename=str(FIG / "cleaning.png"), width=950))
print("Nettoyage et rapprochement terminés")

variables = pd.DataFrame({
    "Type": df.dtypes.astype(str),
    "Missing": df.isna().sum(),
    "Missing_pct": 100 * df.isna().mean(),
    "Distinct": df.nunique()
})
display(variables.round(2))
variables.to_csv(OUT / "variables.csv")
display(dev[["latitude","longitude"]].agg(["min","max"]))
print("Stations de développement", dev.id.nunique())
print("Stations avec plusieurs coordonnées",
      (df.groupby("id")[["latitude","longitude"]].nunique() > 1).any(axis=1).sum())
