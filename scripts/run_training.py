from pathlib import Path
import argparse
import os
import sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Check input paths without running the workflow")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    if args.check:
        from src.config import check_inputs
        check_inputs()
        sys.exit(0)
    from src import consolidation as run
    results, predictions = run.validate()
    means = run.summarize(results, predictions)
    run.sensitivity(results)
    params = run.freeze(results, means)
    run.final_test(params)
    run.consolidate()
