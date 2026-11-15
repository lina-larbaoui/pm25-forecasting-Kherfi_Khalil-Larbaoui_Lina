"""Reproduce the exact Exploratory_Data.csv layout of notebook cell 20."""
import pandas as pd

def create_eda_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> pd.DataFrame:
    records = []
    numeric_data = df_clean.select_dtypes(include="number").drop(columns=["id"],errors="ignore")
    stats = numeric_data.describe().T
    stats["skewness"] = numeric_data.skew()
    stats["kurtosis"] = numeric_data.kurt()
    for variable, values in stats.iterrows():
        for metric, value in values.items():
            records.append({"Section":"Descriptive Statistics","Dataset":"Cleaned", "Variable":variable,"Metric":metric,"Value":value})
    for dataset_name, dataset in [("Original",df_raw),("Cleaned",df_clean)]:
        for column in dataset.columns:
            records.append({"Section":"Missing Values","Dataset":dataset_name,"Variable":column,"Metric":"Missing Count","Value":dataset[column].isna().sum()})
            records.append({"Section":"Missing Values","Dataset":dataset_name,"Variable":column,"Metric":"Missing Percentage","Value":dataset[column].isna().mean()*100})
    cleaning_counts={
        "Original Rows": len(df_raw),
        "Missing PM2.5": df_raw["pm25"].isna().sum(),
        "PM2.5 <= 0": (df_raw["pm25"] <= 0).sum(),
        "PM2.5 >= 500": (df_raw["pm25"] >= 500).sum(),
        "Removed Rows": len(df_raw)-len(df_clean),
        "Remaining Rows": len(df_clean),
    }
    for metric,value in cleaning_counts.items():
        records.append({"Section":"Cleaning","Dataset":"Original to Cleaned","Variable":"pm25","Metric":metric,"Value":value})
    for column in ["id","sensor_name"]:
        for category,count in df_clean[column].value_counts().items():
            records.append({"Section":"Category Counts","Dataset":"Cleaned","Variable":f"{column}: {category}","Metric":"Count","Value":count})
    return pd.DataFrame(records)
