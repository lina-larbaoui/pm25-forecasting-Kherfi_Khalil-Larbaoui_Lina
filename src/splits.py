"""Export and verify existing cross-validation indices without regenerating them.

Index values are zero-based row positions in the `df_forecasting` DataFrame
created by notebook cells 43-45, NOT original CSV row numbers.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from .config import FOLDS_DIR

SCHEMES = {
    "Temporal": "folds_temporal.json",
    "Spatial": "folds_spatial.json",
    "Random_Diagnostic": "folds_standard.json",
    "SpatioTemporal_Optional": "folds_spatiotemporal.json",
}


def export_folds(source_csv: Path = None, output_dir: Path = None):
    """Read notebook-generated CSV and export the exact five folds per scheme."""
    source_csv = Path(source_csv) if source_csv else FOLDS_DIR / "cv_fold_indices.csv"
    output_dir = Path(output_dir) if output_dir else FOLDS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    folds = defaultdict(lambda: defaultdict(lambda: {"train_indices": [], "validation_indices": []}))
    with source_csv.open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            scheme, fold_number = row["Scheme"], int(row["Fold"])
            if scheme not in SCHEMES or not 1 <= fold_number <= 5:
                raise ValueError(f"Unexpected fold assignment: {row}")
            field = "train_indices" if row["Role"] == "Train" else "validation_indices" if row["Role"] == "Validation" else None
            if field is None:
                raise ValueError(f"Unexpected role: {row['Role']}")
            folds[scheme][fold_number][field].append(int(row["Row_Index"]))
    paths = []
    for scheme, name in SCHEMES.items():
        if set(folds[scheme]) != set(range(1, 6)):
            raise ValueError(f"Scheme {scheme}: expected five folds")
        entries = []
        for k in range(1, 6):
            train, valid = folds[scheme][k]["train_indices"], folds[scheme][k]["validation_indices"]
            if not train or not valid or set(train).intersection(valid):
                raise ValueError(f"Invalid train/validation split in {scheme} fold {k}")
            entries.append({"fold": k, "train_indices": train, "validation_indices": valid})
        contents = {"scheme": scheme, "source": "cv_fold_indices.csv", "index_basis": "zero-based df_forecasting rows", "folds": entries}
        outfile = output_dir / name
        with outfile.open("w",encoding="utf-8") as fp: json.dump(contents, fp,ensure_ascii=False,separators=(",", ":"))
        paths.append(outfile)
    return paths
