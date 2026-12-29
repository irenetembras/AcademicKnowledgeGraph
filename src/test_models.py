
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from preprocessing import (
    load_dataset,
    build_pipeline,
)

from models import (
    get_model,
    MODEL_NAMES,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT_DIR / "results" / "cross_validation"
)

DATASETS = ["D0", "D1", "D2", "D3"]

CLASS_LABELS = [
    "Dropout",
    "Enrolled",
    "Graduate",
]

EXPECTED_CONFIGURATIONS = {
    "Dummy": 1,
    "LogisticRegression": 6,
    "DecisionTree": 12,
    "RandomForest": 8,
    "SVM": 12,
}


# --------------------------------------------------
# 2. Load an internal validation split
# --------------------------------------------------

with open(
    RESULTS_DIR / "nested_cv_splits.json",
    encoding="utf-8",
) as file:

    cv_metadata = json.load(file)

outer_split = cv_metadata["splits"][0]

outer_train_idx = np.array(
    outer_split["train_indices"]
)

outer_test_idx = np.array(
    outer_split["test_indices"]
)

inner_split = outer_split["inner_splits"][0]

train_idx = outer_train_idx[
    inner_split["train_indices"]
]

val_idx = outer_train_idx[
    inner_split["validation_indices"]
]

assert not set(train_idx) & set(val_idx)
assert not set(train_idx) & set(outer_test_idx)
assert not set(val_idx) & set(outer_test_idx)


# --------------------------------------------------
# 3. Display experiment configuration
# --------------------------------------------------

print("=" * 70)
print("MODEL AND HYPERPARAMETER VALIDATION")
print("=" * 70)

print(f"Training students: {len(train_idx)}")
print(f"Validation students: {len(val_idx)}")

print("\nHYPERPARAMETER CONFIGURATIONS")

total_candidates = 0

for model_name in MODEL_NAMES:

    estimator, param_grid = get_model(
        model_name
    )

    candidates = len(ParameterGrid(param_grid))

    assert candidates == (
        EXPECTED_CONFIGURATIONS[model_name]
    )

    total_candidates += candidates

    print(
        f"{model_name}: "
        f"{candidates} configurations"
    )

assert total_candidates == 39


# --------------------------------------------------
# 4. Validate model training and prediction
# --------------------------------------------------

results = []

for dataset_name in DATASETS:

    X, y, student_ids = load_dataset(
        dataset_name
    )

    assert student_ids.tolist() == (
        cv_metadata["student_ids"]
    )

    assert y.tolist() == (
        cv_metadata["target_labels"]
    )

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    print(f"\nDATASET: {dataset_name}")

    for model_name in MODEL_NAMES:

        estimator, param_grid = get_model(
            model_name
        )

        pipeline = build_pipeline(
            dataset_name,
            model_name,
            estimator,
        )

        # Validate all parameter names and combinations.

        for params in ParameterGrid(param_grid):

            pipeline.set_params(**params)

        # Train one predefined configuration.
        # This is a smoke test, not model selection.

        test_params = list(
            ParameterGrid(param_grid)
        )[0]

        pipeline.set_params(**test_params)

        start = perf_counter()

        pipeline.fit(
            X_train,
            y_train,
        )

        fit_seconds = perf_counter() - start

        start = perf_counter()

        predictions = pipeline.predict(X_val)

        prediction_seconds = (
            perf_counter() - start
        )

        assert len(predictions) == len(y_val)

        assert set(predictions).issubset(
            set(CLASS_LABELS)
        )

        assert set(
            pipeline.named_steps[
                "classifier"
            ].classes_
        ) == set(CLASS_LABELS)

        metrics = {
            "accuracy": float(
                accuracy_score(
                    y_val, predictions
                )
            ),

            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_val, predictions
                )
            ),

            "macro_f1": float(
                f1_score(
                    y_val,
                    predictions,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),

            "macro_precision": float(
                precision_score(
                    y_val,
                    predictions,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),

            "macro_recall": float(
                recall_score(
                    y_val,
                    predictions,
                    labels=CLASS_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
        }

        assert all(
            0 <= value <= 1
            for value in metrics.values()
        )

        result = {
            "dataset": dataset_name,
            "model": model_name,
            "tested_parameters": test_params,
            "hyperparameter_candidates":
                len(ParameterGrid(param_grid)),
            "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds,
            "metrics": metrics,
            "passed": True,
        }

        results.append(result)

        print(
            f"[PASS] {model_name:<20} | "
            f"Macro F1={metrics['macro_f1']:.4f} | "
            f"Fit={fit_seconds:.3f}s",
            flush=True,
        )


# --------------------------------------------------
# 5. Save model validation results
# --------------------------------------------------

summary = {
    "datasets": DATASETS,
    "models": MODEL_NAMES,
    "training_students": len(train_idx),
    "validation_students": len(val_idx),
    "hyperparameter_configurations":
        EXPECTED_CONFIGURATIONS,
    "total_candidates": total_candidates,
    "configurations_validated": len(results),
    "passed_configurations": len(results),
    "results": results,
}

output_path = (
    RESULTS_DIR / "model_validation.json"
)

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("MODEL VALIDATION - FINAL RESULTS")
print("=" * 70)

print(f"Models: {len(MODEL_NAMES)}")
print(f"Datasets: {len(DATASETS)}")
print(f"Hyperparameter candidates: {total_candidates}")

print(
    f"Model configurations passed: "
    f"{len(results)}/20"
)

print("Parameter validation: PASSED")
print("Training validation: PASSED")
print("Prediction validation: PASSED")
print("Metric calculation: PASSED")

print(f"\nResults saved to: {output_path}")

assert len(results) == 20

print("\nModel validation completed successfully.")
