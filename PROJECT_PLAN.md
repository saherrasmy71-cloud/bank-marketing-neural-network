# AIE231 Project Plan — Bank Marketing Subscription Prediction

## Project overview
Predict whether a bank customer subscribes to a term deposit (target: `y`, yes/no) using customer and campaign information from the UCI Bank Marketing dataset.

- Task: supervised binary classification.
- Planned final neural model: MLP using TensorFlow/Keras.
- Primary metric emphasis: recall for the positive `yes` class; also report precision, F1, accuracy, and confusion matrix.
- Important leakage prevention: exclude `duration`, which is only known after the call.

## Five-person team allocation

| Member | Work package |
|---|---|
| Saher Rasmy — 22101262 | Tech Lead + EDA and Baselines |
| Member 2 — name/ID to be added | Data Engineer |
| Member 3 — name/ID to be added | Model Architect |
| Member 4 — name/ID to be added | Experimentation Engineer |
| Member 5 — name/ID to be added | Evaluation and Deployment Engineer |

Replace the four placeholders with the real teammates' names and IDs before submission.

## Milestone 2: Baselines ready

The `src/milestone2.py` script implements:

1. Dataset loading from UCI or a local CSV with a `y` column.
2. EDA summaries: class balance, missing values, exact duplicates, descriptive statistics, numerical distributions, correlations, and IQR outlier flags.
3. Exact duplicate removal (keep first), with counts recorded.
4. Exclusion of `duration` from model inputs.
5. Stratified 70/15/15 train/validation/test split.
6. Train-only fitting of imputers, scaler, and one-hot encoder.
7. Two baselines: majority-class prediction and class-weighted logistic regression.
8. Validation metrics including accuracy and per-class precision, recall, and F1.

**Important:** No real-dataset results are included. Run the script on UCI data to generate actual outputs. The test set is reserved for final evaluation and must not be used for tuning or model selection.

## Remaining final-project work

- At least three neural-network models and architecture diagrams/manual parameter counts.
- Dropout and early stopping.
- Compare SGD, SGD with momentum, and Adam.
- Implement a manual training step with `tf.GradientTape`.
- Hyperparameter tuning across learning rates, batch sizes, optimizers, and architecture.
- At least four ablation studies.
- Final configuration evaluated with three random seeds.
- Final held-out test metrics and inspection of at least 20 failures.
- Inference demo, latency/model-size measurements, report, and presentation.
