"""Offline smoke test using a generated CSV; no internet or UCI account required."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(17)
    n = 300
    df = pd.DataFrame({
        "age": rng.integers(18, 75, n),
        "balance": rng.normal(900, 500, n),
        "job": rng.choice(["admin.", "blue-collar", "technician"], n),
        "marital": rng.choice(["single", "married"], n),
        "duration": rng.integers(10, 700, n),
    })
    df["y"] = ["yes" if i % 4 == 0 else "no" for i in range(n)]
    df.loc[4, "balance"] = np.nan
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    project = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        csv_path = temp / "synthetic.csv"
        out_path = temp / "outputs"
        df.to_csv(csv_path, index=False)
        subprocess.run(
            [sys.executable, str(project / "src" / "milestone2.py"),
             "--csv", str(csv_path), "--output", str(out_path)],
            check=True,
        )
        required = [
            "missing_values.csv", "target_distribution.csv",
            "descriptive_statistics.csv", "outlier_summary_iqr.csv",
            "baseline_validation_results.csv", "preprocessor.joblib",
            "majority_class_baseline.joblib",
            "balanced_logistic_regression.joblib", "run_metadata.json",
        ]
        missing = [name for name in required if not (out_path / name).is_file()]
        if missing:
            raise AssertionError(f"Missing output files: {missing}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
