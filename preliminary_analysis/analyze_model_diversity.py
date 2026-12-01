
import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path
import argparse


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument(
    "--input",
    default="question_level_predictions.csv"
)
parser.add_argument(
    "--output",
    default="diversity_analysis"
)
args = parser.parse_args()

df = pd.read_csv(args.input)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

prediction_cols = [
    c for c in df.columns if c.endswith("_prediction")
]

models = [c.removesuffix("_prediction") for c in prediction_cols]

if not models:
    raise ValueError("No model prediction columns found.")

# Convert correctness columns to actual booleans
def to_bool(series):
    return series.astype(str).str.strip().str.lower().map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })

correct = pd.DataFrame(index=df.index)

for model in models:
    col = f"{model}_correct"
    if col not in df.columns:
        raise ValueError(f"Missing correctness column: {col}")

    correct[model] = to_bool(df[col])

    if correct[model].isna().any():
        raise ValueError(f"Invalid correctness values in {col}")

# Normalize predictions for comparison
predictions = pd.DataFrame(index=df.index)

for model in models:
    predictions[model] = (
        df[f"{model}_prediction"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

print(f"Questions: {len(df)}")
print(f"Models: {len(models)}")
print(f"Datasets: {df['dataset'].nunique()}")


# --------------------------------------------------
# 2. Individual model performance
# --------------------------------------------------

individual = pd.DataFrame({
    "model": models,
    "accuracy": [correct[m].mean() for m in models],
    "correct": [correct[m].sum() for m in models],
    "incorrect": [(~correct[m]).sum() for m in models]
})

individual = individual.sort_values(
    "accuracy", ascending=False
)

individual.to_csv(out / "individual_performance.csv", index=False)

print("\nIndividual performance:")
print(individual.to_string(index=False))


# --------------------------------------------------
# 3. Pairwise diversity and complementarity
# --------------------------------------------------

pairwise = []

for a, b in combinations(models, 2):

    ca = correct[a]
    cb = correct[b]

    pa = predictions[a]
    pb = predictions[b]

    both_correct = (ca & cb).sum()
    both_wrong = (~ca & ~cb).sum()

    a_only = (ca & ~cb).sum()
    b_only = (~ca & cb).sum()

    disagreement = (pa != pb).mean()

    # Error overlap / Jaccard similarity
    error_intersection = both_wrong
    error_union = ((~ca) | (~cb)).sum()

    error_jaccard = (
        error_intersection / error_union
        if error_union else np.nan
    )

    # Correlation between binary correctness vectors
    error_correlation = ca.astype(int).corr(
        cb.astype(int)
    )

    pairwise.append({
        "model_a": a,
        "model_b": b,

        "accuracy_a": ca.mean(),
        "accuracy_b": cb.mean(),

        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "a_only_correct": a_only,
        "b_only_correct": b_only,

        "disagreement_rate": disagreement,

        "error_correlation": error_correlation,
        "error_jaccard": error_jaccard,

        # How often B rescues A's mistakes
        "b_rescues_a_count": b_only,
        "b_rescues_a_rate": (
            b_only / (~ca).sum()
            if (~ca).sum() else np.nan
        ),

        # How often A rescues B's mistakes
        "a_rescues_b_count": a_only,
        "a_rescues_b_rate": (
            a_only / (~cb).sum()
            if (~cb).sum() else np.nan
        ),

        # Pairwise oracle: at least one is correct
        "pair_oracle_accuracy": (ca | cb).mean(),

        "both_correct_rate": (ca & cb).mean(),
        "both_wrong_rate": (~ca & ~cb).mean()
    })


pairwise_df = pd.DataFrame(pairwise)

pairwise_df.to_csv(
    out / "pairwise_complementarity.csv",
    index=False
)


# --------------------------------------------------
# 4. Pairwise rankings
# --------------------------------------------------

print("\nMost diverse pairs:")
print(
    pairwise_df.sort_values(
        "disagreement_rate", ascending=False
    )[
        ["model_a", "model_b", "disagreement_rate"]
    ].head(15).to_string(index=False)
)

print("\nMost complementary pairs (highest pairwise oracle):")
print(
    pairwise_df.sort_values(
        "pair_oracle_accuracy", ascending=False
    )[
        ["model_a", "model_b",
         "pair_oracle_accuracy",
         "b_rescues_a_rate",
         "a_rescues_b_rate"]
    ].head(15).to_string(index=False)
)

print("\nLowest error correlations:")
print(
    pairwise_df.sort_values(
        "error_correlation"
    )[
        ["model_a", "model_b",
         "error_correlation", "error_jaccard"]
    ].head(15).to_string(index=False)
)


# --------------------------------------------------
# 5. Subject / dataset-level accuracy
# --------------------------------------------------

subject_results = []

for dataset, group in df.groupby("dataset"):

    for model in models:

        values = correct.loc[group.index, model]

        subject_results.append({
            "dataset": dataset,
            "model": model,
            "accuracy": values.mean(),
            "correct": values.sum(),
            "total": len(group)
        })


subject_df = pd.DataFrame(subject_results)

subject_df.to_csv(
    out / "subject_performance.csv",
    index=False
)


# --------------------------------------------------
# 6. Pairwise complementarity by subject
# --------------------------------------------------

subject_pairs = []

for dataset, group in df.groupby("dataset"):

    for a, b in combinations(models, 2):

        ca = correct.loc[group.index, a]
        cb = correct.loc[group.index, b]

        a_only = (ca & ~cb).sum()
        b_only = (~ca & cb).sum()

        subject_pairs.append({
            "dataset": dataset,
            "model_a": a,
            "model_b": b,
            "total_questions": len(group),
            "disagreement_rate": (
                predictions.loc[group.index, a]
                != predictions.loc[group.index, b]
            ).mean(),
            "a_only_correct": a_only,
            "b_only_correct": b_only,
            "pair_oracle_accuracy": (ca | cb).mean(),
            "b_rescues_a_rate": (
                b_only / (~ca).sum()
                if (~ca).sum() else np.nan
            ),
            "a_rescues_b_rate": (
                a_only / (~cb).sum()
                if (~cb).sum() else np.nan
            )
        })


subject_pairs_df = pd.DataFrame(subject_pairs)

subject_pairs_df.to_csv(
    out / "pairwise_by_subject.csv",
    index=False
)


# --------------------------------------------------
# 7. Prediction disagreement matrix
# --------------------------------------------------

disagreement_matrix = pd.DataFrame(
    index=models,
    columns=models,
    dtype=float
)

for a in models:
    for b in models:
        disagreement_matrix.loc[a, b] = (
            predictions[a] != predictions[b]
        ).mean()

disagreement_matrix.to_csv(
    out / "disagreement_matrix.csv"
)


# --------------------------------------------------
# 8. Correctness correlation matrix
# --------------------------------------------------

correlation_matrix = correct.astype(int).corr()

correlation_matrix.to_csv(
    out / "correctness_correlation_matrix.csv"
)


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\nAnalysis complete!")
print(f"Results saved in: {out.resolve()}")

print("\nGenerated files:")
for file in sorted(out.glob("*.csv")):
    print(f" - {file.name}")
