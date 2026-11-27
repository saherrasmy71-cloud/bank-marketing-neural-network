# Bank Marketing Subscription Prediction — AIE231

**Current scope:** Milestone 2 only (EDA, cleaning, leakage-safe preprocessing, and two baselines). This is a working starting point, not the complete final course project.

## Problem
Predict whether a bank customer subscribes to a term deposit (`y = yes/no`) from customer and campaign information. Dataset: UCI Bank Marketing (45,211 records; 16 input features plus target in the commonly used bank-full file).

- Dataset: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Citation: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository.

## Modelling decision
The `duration` feature is excluded because call duration is only known after the call and is unavailable for a pre-call prediction.

## Pipeline
1. Load UCI data or a local CSV containing `y`.
2. EDA: dimensions, data types, missing values, duplicates, target balance, descriptive statistics, distributions, correlations, and IQR outlier flags.
3. Remove exact duplicate rows, keeping the first.
4. Stratified 70/15/15 train/validation/test split.
5. Fit imputers, scaler, and one-hot encoder on training data only.
6. Train majority-class DummyClassifier and class-weighted Logistic Regression baselines.
7. Report validation accuracy, per-class precision/recall/F1, and confusion matrices. Reserve test data for final evaluation.

## Setup
Python 3.10–3.12 recommended.
```bash
pip install -r requirements.txt
python src/milestone2.py
```
For a local CSV:
```bash
python src/milestone2.py --csv data/bank-full.csv
```

## Validation status
The pipeline was smoke-tested end-to-end using deterministic synthetic data. This is not a real UCI dataset run. A real-data run still requires internet access or a local copy of the CSV.

## Remaining work
Add at least three Keras MLP models, regularization/early stopping, optimizer comparison, a tf.GradientTape step, systematic tuning, at least four ablations, three-seed final runs, held-out test evaluation, 20-error inspection, inference demo, report, and presentation.
