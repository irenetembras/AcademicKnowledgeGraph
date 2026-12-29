
import json
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "cross_validation"
FOLDS_DIR = RESULTS_DIR / "fold_results"
FIGURES_DIR = ROOT / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["D0", "D1", "D2", "D3"]

MODELS = [
    "Dummy",
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]

CLASSES = ["Dropout", "Enrolled", "Graduate"]

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "recall_Dropout",
    "recall_Enrolled",
    "recall_Graduate",
]


# ==================================================
# 1. LOAD AND VALIDATE RESULTS
# ==================================================

print("=" * 70)
print("M9 - EXPERIMENTAL RESULTS ANALYSIS")
print("=" * 70)

with open(
    RESULTS_DIR / "nested_cv_splits.json",
    encoding="utf-8",
) as file:
    split_data = json.load(file)

student_ids = np.asarray(split_data["student_ids"])

splits = {
    int(split["split_id"]): split
    for split in split_data["splits"]
}

target = pd.read_csv(
    ROOT / "data" / "processed" / "target.csv"
).set_index("student_id")

target_lookup = target.iloc[:, 0].to_dict()

files = sorted(FOLDS_DIR.glob("*.json"))

expected_runs = set(
    product(DATASETS, MODELS, range(1, 16))
)

assert len(files) == 300, (
    f"Expected 300 results, found {len(files)}."
)

rows = []
observed_runs = set()
fingerprints = set()

for path in files:

    with open(path, encoding="utf-8") as file:
        result = json.load(file)

    dataset = result["dataset"]
    model = result["model"]
    split_id = int(result["split_id"])

    key = (dataset, model, split_id)

    assert key in expected_runs, (
        f"Unexpected configuration: {key}"
    )

    assert key not in observed_runs, (
        f"Duplicate configuration: {key}"
    )

    observed_runs.add(key)

    fingerprints.add(
        result["experiment_fingerprint"]
    )

    split = splits[split_id]

    assert result["repetition"] == split["repetition"]
    assert result["fold"] == split["fold"]

    predictions = result["predictions"]

    prediction_ids = [
        p["student_id"] for p in predictions
    ]

    expected_ids = student_ids[
        split["test_indices"]
    ]

    assert len(prediction_ids) == len(expected_ids)

    assert len(set(prediction_ids)) == len(prediction_ids)

    assert set(prediction_ids) == set(expected_ids), (
        f"Incorrect test students: {key}"
    )

    y_true = [p["y_true"] for p in predictions]
    y_pred = [p["y_pred"] for p in predictions]

    expected_targets = [
        target_lookup[sid]
        for sid in prediction_ids
    ]

    assert y_true == expected_targets, (
        f"Incorrect target labels: {key}"
    )

    assert set(y_pred).issubset(CLASSES)

    # Independently recompute the evaluation metrics.

    recalls = recall_score(
        y_true,
        y_pred,
        labels=CLASSES,
        average=None,
        zero_division=0,
    )

    computed_metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),

        "recall_Dropout": recalls[0],
        "recall_Enrolled": recalls[1],
        "recall_Graduate": recalls[2],
    }

    for metric, value in computed_metrics.items():

        assert np.isclose(
            value,
            result["metrics"][metric],
            rtol=0,
            atol=1e-4,
        ), f"Metric mismatch: {key}, {metric}"

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=result["class_labels"],
    )

    np.testing.assert_array_equal(
        cm,
        result["confusion_matrix"],
    )

    rows.append({
        "dataset": dataset,
        "model": model,
        "split_id": split_id,
        "repetition": result["repetition"],
        "fold": result["fold"],
        "training_seconds": result["training_seconds"],
        "prediction_seconds": result["prediction_seconds"],
        "transformed_predictors": result[
            "transformed_predictors"
        ],
        "best_parameters": json.dumps(
            result["best_parameters"],
            sort_keys=True,
        ),
        **computed_metrics,
    })


assert observed_runs == expected_runs
assert len(fingerprints) == 1

df = pd.DataFrame(rows)

df = df.sort_values(
    ["dataset", "model", "split_id"]
)

df.to_csv(
    RESULTS_DIR / "all_fold_results.csv",
    index=False,
)

print("\n[PASS] All 300 evaluations validated.")
print("[PASS] No duplicated configurations.")
print("[PASS] All test partitions match.")
print("[PASS] All target labels match.")
print("[PASS] All metrics verified.")
print("[PASS] All confusion matrices verified.")
print("[PASS] Consistent experiment fingerprint.")


# ==================================================
# 2. AGGREGATED PERFORMANCE
# ==================================================

summary_rows = []

for dataset, model in product(DATASETS, MODELS):

    group = df[
        (df["dataset"] == dataset)
        & (df["model"] == model)
    ]

    assert len(group) == 15

    row = {
        "dataset": dataset,
        "model": model,
        "n_folds": len(group),
    }

    for metric in METRICS:

        row[f"{metric}_mean"] = group[metric].mean()

        row[f"{metric}_std"] = group[metric].std(
            ddof=1
        )

    row["training_seconds_mean"] = (
        group["training_seconds"].mean()
    )

    row["training_seconds_std"] = (
        group["training_seconds"].std(ddof=1)
    )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    RESULTS_DIR / "performance_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("PERFORMANCE: MEAN +/- STANDARD DEVIATION")
print("=" * 70)

display = summary[["dataset", "model"]].copy()

for metric in [
    "macro_f1",
    "balanced_accuracy",
    "accuracy",
]:

    display[metric] = [
        f"{mean:.4f} +/- {std:.4f}"
        for mean, std in zip(
            summary[f"{metric}_mean"],
            summary[f"{metric}_std"],
        )
    ]

print(display.to_string(index=False))


# ==================================================
# 3. PAIRED DATASET COMPARISONS
# ==================================================

COMPARISONS = [
    ("D1", "D0"),
    ("D2", "D1"),
    ("D2", "D0"),
    ("D3", "D0"),
    ("D3", "D2"),
]

paired_rows = []
paired_fold_rows = []

for model in MODELS:

    model_results = df[df["model"] == model]

    pivot = model_results.pivot(
        index="split_id",
        columns="dataset",
        values="macro_f1",
    )

    for new_dataset, reference_dataset in COMPARISONS:

        differences = (
            pivot[new_dataset]
            - pivot[reference_dataset]
        )

        comparison = (
            f"{new_dataset}-{reference_dataset}"
        )

        positive = differences > 1e-10
        negative = differences < -1e-10

        ties = np.isclose(
            differences,
            0,
            atol=1e-10,
            rtol=0,
        )

        paired_rows.append({
            "model": model,
            "comparison": comparison,
            "mean_difference": differences.mean(),
            "std_difference": differences.std(ddof=1),
            "positive_folds": int(positive.sum()),
            "negative_folds": int(negative.sum()),
            "equal_folds": int(ties.sum()),
        })

        for split_id, difference in differences.items():

            paired_fold_rows.append({
                "model": model,
                "comparison": comparison,
                "split_id": split_id,
                "macro_f1_difference": difference,
            })

paired = pd.DataFrame(paired_rows)

paired.to_csv(
    RESULTS_DIR / "paired_comparisons.csv",
    index=False,
)

pd.DataFrame(paired_fold_rows).to_csv(
    RESULTS_DIR / "paired_fold_differences.csv",
    index=False,
)

print("\n" + "=" * 70)
print("PAIRED MACRO F1 DIFFERENCES")
print("=" * 70)

print(
    paired.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 4. CLASS-SPECIFIC PERFORMANCE
# ==================================================

class_columns = ["dataset", "model"]

for label in CLASSES:

    class_columns.extend([
        f"recall_{label}_mean",
        f"recall_{label}_std",
    ])

class_summary = summary[class_columns]

class_summary.to_csv(
    RESULTS_DIR / "class_recall_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("MEAN RECALL BY CLASS")
print("=" * 70)

print(
    class_summary[[
        "dataset",
        "model",
        "recall_Dropout_mean",
        "recall_Enrolled_mean",
        "recall_Graduate_mean",
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 5. HYPERPARAMETER SELECTION FREQUENCY
# ==================================================

parameter_frequency = (
    df.groupby(
        ["dataset", "model", "best_parameters"]
    )
    .size()
    .reset_index(name="frequency")
    .sort_values(
        ["dataset", "model", "frequency"],
        ascending=[True, True, False],
    )
)

parameter_frequency.to_csv(
    RESULTS_DIR / "hyperparameter_frequency.csv",
    index=False,
)


# ==================================================
# 6. FIGURE: MODEL PERFORMANCE
# ==================================================

x = np.arange(len(MODELS))
width = 0.19

fig, ax = plt.subplots(figsize=(11, 5.5))

for i, dataset in enumerate(DATASETS):

    group = (
        summary[summary["dataset"] == dataset]
        .set_index("model")
        .loc[MODELS]
    )

    ax.bar(
        x + (i - 1.5) * width,
        group["macro_f1_mean"],
        width=width,
        yerr=group["macro_f1_std"],
        capsize=3,
        label=dataset,
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "Dummy",
    "Logistic\nRegression",
    "Decision\nTree",
    "Random\nForest",
    "SVM",
])

ax.set_ylabel("Macro F1-score")

ax.set_title(
    "Predictive performance across datasets"
)

ax.set_ylim(0, 1)

ax.legend(title="Dataset", ncol=4)

ax.grid(
    axis="y",
    alpha=0.25,
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "macro_f1_comparison.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ==================================================
# 7. FIGURE: CONTRIBUTION OF SEMANTIC FEATURES
# ==================================================

selected_comparisons = [
    "D1-D0",
    "D2-D1",
    "D2-D0",
    "D3-D0",
]

selected_models = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]

x = np.arange(len(selected_models))
width = 0.19

fig, ax = plt.subplots(figsize=(11, 5.5))

for i, comparison in enumerate(selected_comparisons):

    group = (
        paired[paired["comparison"] == comparison]
        .set_index("model")
        .loc[selected_models]
    )

    ax.bar(
        x + (i - 1.5) * width,
        group["mean_difference"],
        width=width,
        yerr=group["std_difference"],
        capsize=3,
        label=comparison,
    )

ax.axhline(
    0,
    color="black",
    linewidth=1,
)

ax.set_xticks(x)

ax.set_xticklabels([
    "Logistic\nRegression",
    "Decision\nTree",
    "Random\nForest",
    "SVM",
])

ax.set_ylabel("Paired difference in Macro F1")

ax.set_title(
    "Contribution of semantic feature representations"
)

ax.legend(ncol=4)

ax.grid(
    axis="y",
    alpha=0.25,
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "semantic_feature_contribution.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# ==================================================
# 8. BEST CONFIGURATIONS AND COMPUTATIONAL COST
# ==================================================

ranking = summary.sort_values(
    "macro_f1_mean",
    ascending=False,
)

ranking.to_csv(
    RESULTS_DIR / "configuration_ranking.csv",
    index=False,
)

print("\n" + "=" * 70)
print("BEST CONFIGURATIONS")
print("=" * 70)

print(
    ranking[[
        "dataset",
        "model",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "accuracy_mean",
    ]].head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)

print("\nBEST CONFIGURATION FOR EACH DATASET")

for dataset in DATASETS:

    best = (
        ranking[ranking["dataset"] == dataset]
        .iloc[0]
    )

    print(
        f"{dataset}: {best['model']} | "
        f"Macro F1 = "
        f"{best['macro_f1_mean']:.4f} +/- "
        f"{best['macro_f1_std']:.4f}"
    )

total_training = df["training_seconds"].sum()

total_prediction = df["prediction_seconds"].sum()

print("\nCOMPUTATIONAL COST")

print(
    f"Total recorded training time: "
    f"{total_training / 60:.2f} minutes"
)

print(
    f"Total recorded prediction time: "
    f"{total_prediction:.2f} seconds"
)

print("\n" + "=" * 70)
print("M9 ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Results: {RESULTS_DIR}")
print(f"Figures: {FIGURES_DIR}")
