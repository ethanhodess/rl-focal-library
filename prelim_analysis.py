
import os
import glob
import pandas as pd
import numpy as np
import ast
from itertools import combinations

# ============================================================
# CONFIGURATION
# ============================================================

ORIGINAL_DIR = "data/marl-focal-base-model-outputs/mmlu_hf"
SPECIALIST_DIR = "data/specialist-outputs/specialist_outputs_v1"
OUTPUT_DIR = "preliminary_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DISCOVER MODEL FOLDERS
# ============================================================

model_folders = {}

for directory, model_type in [
    (ORIGINAL_DIR, "original"),
    (SPECIALIST_DIR, "specialist")
]:
    for folder in sorted(os.listdir(directory)):
        if folder.startswith(".") or folder == "__pycache__":
            continue

        path = os.path.join(directory, folder)

        if os.path.isdir(path):
            model_folders[folder] = {
                "path": path,
                "type": model_type
            }

print(f"Found {len(model_folders)} models:")
for name, info in model_folders.items():
    csv_count = len(glob.glob(os.path.join(info["path"], "*.csv")))
    print(f"  {name}: {csv_count} CSVs ({info['type']})")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_label(label, is_specialist):
    label = str(label).strip().upper()

    if is_specialist:
        mapping = {"0": "A", "1": "B", "2": "C", "3": "D"}
        label = mapping.get(label, label)

    return label


def parse_prediction(prediction):
    if isinstance(prediction, str):
        prediction = ast.literal_eval(prediction)

    values = np.asarray(prediction, dtype=float)

    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid prediction: {prediction}")

    return values



def load_model_file(filepath, model_name, is_specialist):
    df = pd.read_csv(filepath)
    df = df.drop_duplicates()

    required = {"idx", "question", "prediction", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns in {filepath}")

    if df["idx"].duplicated().any():
        raise ValueError(f"Duplicate idx in {filepath}")

    df["label"] = df["label"].apply(
        lambda x: normalize_label(x, is_specialist)
    )

    valid_labels = {"A", "B", "C", "D"}
    if not df["label"].isin(valid_labels).all():
        raise ValueError(f"Invalid labels in {filepath}")

    # Preserve original log-likelihood vectors.
    scores = df["prediction"].apply(parse_prediction)

    df[model_name + "_log_likelihoods"] = scores.apply(
        lambda x: x.tolist()
    )

    # Extract individual model prediction.
    df[model_name + "_prediction"] = scores.apply(
        lambda x: "ABCD"[np.argmax(x)]
    )

    df[model_name + "_correct"] = (
        df[model_name + "_prediction"] == df["label"]
    )

    return df[[
        "idx",
        "question",
        "label",
        model_name + "_log_likelihoods",
        model_name + "_prediction",
        model_name + "_correct"
    ]]


# ============================================================
# LOAD AND MATCH ALL 57 FILES
# ============================================================

all_results = []

for filename in sorted(
    os.listdir(next(iter(model_folders.values()))["path"])
):
    if not filename.endswith(".csv"):
        continue

    merged = None

    for model_name, info in model_folders.items():

        filepath = os.path.join(info["path"], filename)

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"{filename} missing for model {model_name}"
            )

        df = load_model_file(
            filepath,
            model_name,
            info["type"] == "specialist"
        )

        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on="idx",
                how="inner",
                suffixes=("", "_other"),
                validate="one_to_one"
            )

            if not (merged["question"] == merged["question_other"]).all():
                raise ValueError(f"Question mismatch: {filename}, {model_name}")

            if not (merged["label"] == merged["label_other"]).all():
                raise ValueError(f"Label mismatch: {filename}, {model_name}")

            merged.drop(
                columns=["question_other", "label_other"],
                inplace=True
            )

    merged["dataset"] = filename.replace(".csv", "")
    all_results.append(merged)

results = pd.concat(all_results, ignore_index=True)

model_names = list(model_folders.keys())

print(f"\nLoaded {len(model_names)} models")
print(f"Loaded {len(all_results)} datasets")
print(f"Total questions: {len(results)}")

# Save combined question-level results
results.to_csv(
    f"{OUTPUT_DIR}/question_level_predictions.csv",
    index=False
)
