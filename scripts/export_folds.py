"""Regenerate fold JSON from the original notebook's fold CSV."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.splits import export_folds

if __name__ == "__main__":
    for path in export_folds(): print("Created:",path)
