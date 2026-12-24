import os
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/raw'
FOLD_MODE = os.environ.get('G25_MODE','official')
QUICK = os.environ.get('G25_SMOKE','0')=='1'
if FOLD_MODE not in ('official','local'):
    raise ValueError('G25_MODE must be official or local')
SEED = 42
WORKERS, THREADS = 1, 2
OFFICIAL_DIR = ROOT/'folds'
RUN = ROOT/('smoke_'+FOLD_MODE if QUICK else 'local' if FOLD_MODE=='local' else '.')
OUT = RUN/'results/B25-G25'
RAW_OUT = RUN / 'data/processed'
FIG = RUN / 'figures'
MODELS = RUN / 'models'
CONSOLIDATED = RUN / 'results/consolidated'
CODE_ID = hashlib.sha256(b''.join(f.read_bytes() for f in sorted((ROOT/'src').glob('*.py')))).hexdigest()

def table(name):
    import pandas as pd
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")

REFERENCE = {
  "folds_spatial.json": "3fe6ee86452174d731c1aa900f20aefdab7dfda25d9f3cbdb2c55c2db9dd0806",
  "folds_standard.json": "4a996dc14aeeded705ed8d034be977fd92f930db6abec4c3663a5265614df45f",
  "folds_temporal.json": "648b1b71a9dcf29694c1a93fc01ca30e4fdb68f203f83f9be3e1b16e64401a78",
  "shared_cleaned_dataset.csv": "fc5cd5cf1235de7bcdcef2ec06ea5513c47761f4b6b22ad2ae9a0c8cca445c58"
}

def check_inputs():
    for name in ("pm25.csv", "gee_features_daily.csv"):
        if not (DATA / name).is_file():
            raise FileNotFoundError(DATA / name)
    if FOLD_MODE == "official":
        for name in REFERENCE:
            read_official(name)
    print("Inputs verified:", FOLD_MODE, ROOT)


def read_official(name):
    path = OFFICIAL_DIR / name
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != REFERENCE[name]:
        raise ValueError(f"Official file SHA-256 mismatch: {path}")
    return content


def export_template_results(names):
    """Publish the course-template tables while retaining detailed group results."""
    import shutil
    for name in names:
        source = OUT / (name + ".csv")
        if source.is_file():
            shutil.copyfile(source, RUN / "results" / source.name)
