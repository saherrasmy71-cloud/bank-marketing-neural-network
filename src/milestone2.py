"""AIE231 Bank Marketing project: Milestone 2 pipeline.

Run from the project root:
    python src/milestone2.py
Or use a local CSV:
    python src/milestone2.py --csv data/bank-full.csv

The default mode downloads the official UCI dataset (ID 222).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42
POSITIVE_LABEL = "yes"


def load_dataset(csv_path: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load UCI Bank Marketing data or a local CSV containing target column y."""
    if csv_path:
        raw = pd.read_csv(csv_path, sep=None, engine="python")
        if "y" not in raw.columns:
            raise ValueError("The input CSV must contain a target column named 'y'.")
        X = raw.drop(columns=["y"])
        y = raw["y"]
    else:
        try:
            from ucimlrepo import fetch_ucirepo
        except ImportError as exc:
            raise ImportError(
                "ucimlrepo is not installed. Run: pip install -r requirements.txt"
            ) from exc
        dataset = fetch_ucirepo(id=222)
        X = dataset.data.features.copy()
        target = dataset.data.targets.copy()
        y = target.iloc[:, 0] if isinstance(target, pd.DataFrame) else target

    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype("string").str.strip().str.lower()
    if len(X) != len(y):
        raise ValueError(f"Feature/target row mismatch: {len(X)} vs {len(y)}")
    if y.isna().any():
        raise ValueError("Target column 'y' contains missing values.")
    observed = set(y.unique())
    if observed != {"yes", "no"}:
        raise ValueError(f"Expected binary target labels 'yes' and 'no'; found {sorted(observed)}")
    return X, y.astype(str)


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing pipelines; fit is deliberately done on train only."""
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.select_dtypes(exclude="number").columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def save_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Save descriptive tables and basic EDA plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df.isna().sum().rename("missing_count").to_csv(output_dir / "missing_values.csv")
    df["y"].value_counts().rename_axis("class").to_csv(output_dir / "target_distribution.csv")
    df.describe(include="all").T.to_csv(output_dir / "descriptive_statistics.csv")
    numeric = df.select_dtypes(include="number")
    outlier_rows = []
    for column in numeric.columns:
        q1, q3 = numeric[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((numeric[column] < lower) | (numeric[column] > upper)).sum())
        outlier_rows.append({
            "feature": column, "lower_iqr_bound": lower,
            "upper_iqr_bound": upper, "outlier_count": count
        })
    pd.DataFrame(outlier_rows).to_csv(output_dir / "outlier_summary_iqr.csv", index=False)

    plt.figure(figsize=(6, 4))
    df["y"].value_counts().reindex(["no", "yes"]).plot(kind="bar")
    plt.title("Target Class Distribution")
    plt.xlabel("Subscription")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(output_dir / "target_distribution.png", dpi=150)
    plt.close()

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        df[numeric_cols].hist(figsize=(14, 10), bins=25)
        plt.suptitle("Numerical Feature Distributions")
        plt.tight_layout()
        plt.savefig(output_dir / "numerical_distributions.png", dpi=150)
        plt.close()
    if len(numeric_cols) > 1:
        corr = df[numeric_cols].corr()
        plt.figure(figsize=(10, 8))
        plt.imshow(corr, aspect="auto")
        plt.colorbar(label="Correlation")
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.index)), corr.index)
        plt.title("Numerical Feature Correlation")
        plt.tight_layout()
        plt.savefig(output_dir / "correlation_matrix.png", dpi=150)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="AIE231 Bank Marketing Milestone 2")
    parser.add_argument("--csv", default=None, help="Optional local CSV path; must contain column y")
    parser.add_argument("--output", default="outputs", help="Output directory (default: outputs)")
    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Bank Marketing dataset...")
    X_original, y_original = load_dataset(args.csv)
    original_rows = len(X_original)
    full_df = X_original.copy()
    full_df["y"] = y_original
    duplicate_count = int(full_df.duplicated().sum())
    missing_feature_cells = int(X_original.isna().sum().sum())
    print(f"Original shape: {full_df.shape}")
    print(f"Exact duplicate rows: {duplicate_count}")
    print(f"Missing feature cells: {missing_feature_cells}")
    print("Target distribution (%):")
    print((y_original.value_counts(normalize=True) * 100).round(2))

    cleaned = full_df.drop_duplicates(keep="first").reset_index(drop=True)
    X = cleaned.drop(columns=["y"])
    y = cleaned["y"].astype(str)
    print(f"Rows removed as exact duplicates: {original_rows - len(cleaned)}")
    save_eda(cleaned, output_dir)
    if "duration" in X.columns:
        X = X.drop(columns=["duration"])
        print("Excluded duration from model inputs (known only after the call).")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )
    print(f"Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    preprocessor.transform(X_test)  # transform only; never fit on test data

    models = {
        "Majority Class Baseline": DummyClassifier(strategy="most_frequent"),
        "Balanced Logistic Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    results, fitted_models = [], {}
    for model_name, model in models.items():
        print(f"\nTraining: {model_name}")
        model.fit(X_train_p, y_train)
        fitted_models[model_name] = model
        pred = model.predict(X_val_p)
        metrics = {
            "model": model_name,
            "accuracy": accuracy_score(y_val, pred),
            "precision_yes": precision_score(y_val, pred, pos_label=POSITIVE_LABEL, zero_division=0),
            "recall_yes": recall_score(y_val, pred, pos_label=POSITIVE_LABEL, zero_division=0),
            "f1_yes": f1_score(y_val, pred, pos_label=POSITIVE_LABEL, zero_division=0),
            "precision_no": precision_score(y_val, pred, pos_label="no", zero_division=0),
            "recall_no": recall_score(y_val, pred, pos_label="no", zero_division=0),
            "f1_no": f1_score(y_val, pred, pos_label="no", zero_division=0),
        }
        results.append(metrics)
        print(pd.Series(metrics).to_string())
        print(classification_report(y_val, pred, labels=["no", "yes"], zero_division=0))
        print("Confusion matrix (rows=true [no, yes], columns=predicted [no, yes]):")
        print(confusion_matrix(y_val, pred, labels=["no", "yes"]))

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "baseline_validation_results.csv", index=False)
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    for name, model in fitted_models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, output_dir / f"{safe_name}.joblib")

    metadata = {
        "random_state": RANDOM_STATE,
        "original_rows": int(original_rows),
        "rows_after_exact_duplicate_removal": int(len(cleaned)),
        "exact_duplicates_removed": int(duplicate_count),
        "missing_feature_cells_before_imputation": int(missing_feature_cells),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "numeric_features": X_train.select_dtypes(include="number").columns.tolist(),
        "categorical_features": X_train.select_dtypes(exclude="number").columns.tolist(),
        "excluded_duration": "duration" in X_original.columns,
        "imbalance_strategy": "class_weight='balanced' for logistic regression",
        "test_set_used_for_model_selection": False,
        "test_transformed_without_fitting": True,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nBaseline comparison (validation only):")
    print(results_df.to_string(index=False))
    print(f"\nDone. Outputs saved in: {output_dir.resolve()}")
    print("The test set was reserved and was not used for model selection or metric reporting.")


if __name__ == "__main__":
    main()
