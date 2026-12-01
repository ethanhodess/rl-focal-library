import ast
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.model_selection import StratifiedKFold


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT = "question_level_predictions.csv"
OUTPUT = Path("greedy_ensemble_results")

N_SPLITS = 5
RANDOM_STATE = 42
MAX_SELECTIONS = 20

OUTPUT.mkdir(exist_ok=True)


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(INPUT)

required_columns = {"label", "dataset"}
missing = required_columns - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

LL_SUFFIX = "_log_likelihoods"
ll_cols = [c for c in df.columns if c.endswith(LL_SUFFIX)]
models = [c.removesuffix(LL_SUFFIX) for c in ll_cols]

# Exclude the four specialist models.
SPECIALISTS = {
    "adaptllm_finance",
    "biomistral_7b",
    "qwen25_math_7b",
    "saul_7b"
}

def normalize_model_name(name):
    return name.lower().replace(" ", "_").replace("-", "_")

models = [
    model for model in models
    if normalize_model_name(model) not in SPECIALISTS
]

if not models:
    raise ValueError("No generalist models remaining.")

print(f"Generalist models included: {len(models)}")
print("Excluded specialists:", SPECIALISTS)


if not models:
    raise ValueError(
        "No log-likelihood columns found. "
        "Expected columns ending in '_log_likelihoods'."
    )


def parse_log_likelihoods(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return np.asarray(value, dtype=float)


# Shape: (questions, models, answer choices)
log_likelihoods = np.stack(
    [
        np.stack(
            df[f"{model}{LL_SUFFIX}"].apply(parse_log_likelihoods).to_list()
        )
        for model in models
    ],
    axis=1
)

if log_likelihoods.ndim != 3:
    raise ValueError("Unexpected log-likelihood array dimensions.")
if not np.isfinite(log_likelihoods).all():
    raise ValueError("Log-likelihoods contain NaN or infinite values.")


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# Convert each model's answer-choice log-likelihoods to probabilities.
probabilities = softmax(log_likelihoods, axis=2)

labels = (
    df["label"].astype(str).str.strip().str.upper().to_numpy()
)
answer_choices = np.array([
    chr(ord("A") + i) for i in range(log_likelihoods.shape[2])
])
if not np.isin(labels, answer_choices).all():
    raise ValueError("Unexpected answer labels.")

# Dataset identifies the MMLU subject.
subjects = df["dataset"].astype(str).to_numpy()
unique_subjects = sorted(pd.unique(subjects))

print(f"Questions: {len(df)}")
print(f"Models: {len(models)}")
print(f"Subjects: {len(unique_subjects)}")
print("Probability array shape:", probabilities.shape)


# --------------------------------------------------
# Prediction and evaluation helpers
# --------------------------------------------------

def accuracy(y_true, y_pred):
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def predict_ensemble(model_probabilities, weights):
    """Combine model probabilities using selection counts as weights."""
    if not weights:
        raise ValueError("Cannot predict with an empty ensemble.")

    ensemble_scores = np.zeros(
        (len(model_probabilities), len(answer_choices))
    )
    for model, count in weights.items():
        model_idx = models.index(model)
        ensemble_scores += count * model_probabilities[:, model_idx, :]

    return answer_choices[np.argmax(ensemble_scores, axis=1)]


def predict_single_model(model_probabilities, model):
    model_idx = models.index(model)
    return answer_choices[
        np.argmax(model_probabilities[:, model_idx, :], axis=1)
    ]


# --------------------------------------------------
# Greedy forward selection WITH replacement
# --------------------------------------------------

def greedy_selection(train_probabilities, y_train):
    """Select an ensemble from the five strongest individual models on this subject's training data."""
    model_accuracy = {}
    for i, model in enumerate(models):
        individual_pred = answer_choices[
            np.argmax(train_probabilities[:, i, :], axis=1)
        ]
        model_accuracy[model] = accuracy(y_train, individual_pred)

    # Rank models using only this subject's training questions.
    top_models = sorted(
        models, key=lambda model: model_accuracy[model], reverse=True
    )[:min(5, len(models))]

    weights = Counter()
    current_score = 0.0
    history = []

    while sum(weights.values()) < MAX_SELECTIONS:
        best_model = None
        best_score = -np.inf if not weights else current_score

        for candidate in top_models:
            candidate_weights = weights.copy()
            candidate_weights[candidate] += 1
            candidate_pred = predict_ensemble(
                train_probabilities, candidate_weights
            )
            candidate_score = accuracy(y_train, candidate_pred)

            # Add a model only when it strictly improves training accuracy.
            if candidate_score > best_score:
                best_score = candidate_score
                best_model = candidate

        if best_model is None:
            break

        weights[best_model] += 1
        current_score = best_score
        history.append({
            "step": sum(weights.values()),
            "added_model": best_model,
            "model_count": weights[best_model],
            "ensemble_train_accuracy": current_score
        })

    if not weights:
        raise RuntimeError(
            "Greedy selection failed to select a model. "
            "Check the training data for this fold/subject."
        )

    return weights, model_accuracy, history, top_models


def serialize_weights(weights):
    return ";".join(
        f"{model}:{count}" for model, count in weights.items()
    )


# --------------------------------------------------
# Cross-validation: select a separate ensemble per subject
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

oof = pd.DataFrame({
    "label": labels,
    "dataset": subjects,
    "fold": -1,
    "greedy_prediction": "",
    "best_single_prediction": ""
})

fold_results = []
subject_fold_results = []
selection_results = []
history_results = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(probabilities, labels), start=1
):
    print(f"\nFold {fold}/{N_SPLITS}")

    train_prob = probabilities[train_idx]
    test_prob = probabilities[test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]
    train_subjects = subjects[train_idx]
    test_subjects = subjects[test_idx]

    subject_pred = np.empty(len(test_idx), dtype=object)
    best_single_pred = np.empty(len(test_idx), dtype=object)
    fold_subject_rows = []

    for subject in sorted(pd.unique(test_subjects)):
        train_mask = train_subjects == subject
        test_mask = test_subjects == subject

        if not train_mask.any():
            raise ValueError(
                f"Subject '{subject}' has test questions but no training "
                f"questions in fold {fold}."
            )

        subject_train_prob = train_prob[train_mask]
        subject_test_prob = test_prob[test_mask]
        subject_y_train = y_train[train_mask]
        subject_y_test = y_test[test_mask]

        weights, model_accuracy, history, top_models = greedy_selection(
            subject_train_prob, subject_y_train
        )

        subject_test_pred = predict_ensemble(subject_test_prob, weights)
        best_single = max(models, key=lambda model: model_accuracy[model])
        best_single_test_pred = predict_single_model(
            subject_test_prob, best_single
        )

        subject_pred[test_mask] = subject_test_pred
        best_single_pred[test_mask] = best_single_test_pred

        fold_subject_rows.append({
            "fold": fold,
            "subject": subject,
            "n_train_questions": len(subject_y_train),
            "n_test_questions": len(subject_y_test),
            "n_selections": sum(weights.values()),
            "n_unique_models": len(weights),
            "top_5_candidate_models": ";".join(top_models),
            "selected_models": serialize_weights(weights),
            "greedy_train_accuracy": history[-1]["ensemble_train_accuracy"],
            "greedy_test_accuracy": accuracy(subject_y_test, subject_test_pred),
            "best_single_model": best_single,
            "best_single_train_accuracy": model_accuracy[best_single],
            "best_single_test_accuracy": accuracy(
                subject_y_test, best_single_test_pred
            )
        })

        for model, count in weights.items():
            selection_results.append({
                "fold": fold,
                "subject": subject,
                "model": model,
            "was_in_top_5": model in top_models,
                "selection_count": count,
                "ensemble_weight": count / sum(weights.values())
            })

        for entry in history:
            history_results.append({
                "fold": fold,
                "subject": subject,
                **entry
            })

    # Save predictions at their original row positions.
    oof.loc[test_idx, "fold"] = fold
    oof.loc[test_idx, "greedy_prediction"] = subject_pred
    oof.loc[test_idx, "best_single_prediction"] = best_single_pred

    fold_results.append({
        "fold": fold,
        "greedy_test_accuracy": accuracy(y_test, subject_pred),
        "best_single_test_accuracy": accuracy(y_test, best_single_pred)
    })
    subject_fold_results.extend(fold_subject_rows)

    print("Subject-specific top-5 ensemble test accuracy:", accuracy(y_test, subject_pred))
    print("Subject-specific best-single test accuracy:", accuracy(y_test, best_single_pred))


# --------------------------------------------------
# Save OOF predictions
# --------------------------------------------------

oof["greedy_correct"] = oof["label"] == oof["greedy_prediction"]
oof["best_single_correct"] = (
    oof["label"] == oof["best_single_prediction"]
)
oof.to_csv(OUTPUT / "oof_predictions.csv", index=False)


# --------------------------------------------------
# Save fold-level results and selection logs
# --------------------------------------------------

pd.DataFrame(fold_results).to_csv(
    OUTPUT / "fold_results.csv", index=False
)
pd.DataFrame(subject_fold_results).to_csv(
    OUTPUT / "subject_fold_results.csv", index=False
)
pd.DataFrame(selection_results).to_csv(
    OUTPUT / "subject_selected_models.csv", index=False
)
pd.DataFrame(history_results).to_csv(
    OUTPUT / "subject_selection_history.csv", index=False
)


# --------------------------------------------------
# Overall and subject-level OOF performance
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "method": "Subject-specific top-5 greedy ensembles",
        "accuracy": oof["greedy_correct"].mean()
    },
    {
        "method": "Subject-specific best individual models (all models eligible)",
        "accuracy": oof["best_single_correct"].mean()
    }
])
summary.to_csv(OUTPUT / "overall_results.csv", index=False)

subject_results = (
    oof.groupby("dataset")
    .agg(
        questions=("label", "size"),
        greedy_accuracy=("greedy_correct", "mean"),
        best_single_accuracy=("best_single_correct", "mean")
    )
    .reset_index()
    .rename(columns={"dataset": "subject"})
)
subject_results.to_csv(OUTPUT / "subject_results.csv", index=False)

# Keep the dataset_results filename for compatibility with prior analysis.
subject_results.rename(columns={"subject": "dataset"}).to_csv(
    OUTPUT / "dataset_results.csv", index=False
)


# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n========== OVERALL OOF RESULTS (TOP-5 CANDIDATES PER SUBJECT) ==========")
print(summary.to_string(index=False))
