
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import argparse
import json

import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    make_scorer,
)

from preprocessing import (
    load_dataset,
    load_metadata,
    build_pipeline,
)

from models import get_model, MODEL_NAMES


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "cross_validation"
FOLDS_DIR = RESULTS_DIR / "fold_results"

FOLDS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["D0", "D1", "D2", "D3"]

CLASS_LABELS = [
    "Dropout",
    "Enrolled",
    "Graduate",
]

SCORER = make_scorer(
    f1_score,
    labels=CLASS_LABELS,
    average="macro",
    zero_division=0,
)


# --------------------------------------------------
# 2. Load experimental splits
# --------------------------------------------------

with open(
    RESULTS_DIR / "nested_cv_splits.json",
    encoding="utf-8",
) as file:

    cv_metadata = json.load(file)

SPLITS = cv_metadata["splits"]

assert len(SPLITS) == 15


# --------------------------------------------------
# 3. Experiment fingerprint
# --------------------------------------------------

def experiment_fingerprint():

    metadata = load_metadata()

    paths = [
        Path(__file__).resolve(),
        ROOT_DIR / "src" / "models.py",
        ROOT_DIR / "src" / "preprocessing.py",
        DATA_DIR / "target.csv",
        DATA_DIR / "semantic_feature_metadata.json",
        RESULTS_DIR / "nested_cv_splits.json",
    ]

    for info in metadata["datasets"].values():

        paths.append(
            DATA_DIR / info["file"]
        )

    digest = sha256()

    for path in paths:

        digest.update(path.name.encode())
        digest.update(path.read_bytes())

    digest.update(sklearn.__version__.encode())
    digest.update(pd.__version__.encode())
    digest.update(np.__version__.encode())

    return digest.hexdigest()


FINGERPRINT = experiment_fingerprint()


# --------------------------------------------------
# 4. Evaluation metrics
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
    }

    class_recalls = recall_score(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        average=None,
        zero_division=0,
    )

    for label, value in zip(
        CLASS_LABELS, class_recalls
    ):

        metrics[f"recall_{label}"] = float(value)

    return metrics


# --------------------------------------------------
# 5. Atomic result saving
# --------------------------------------------------

def save_result(result, output_path):

    temporary_path = output_path.with_suffix(
        ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(output_path)


# --------------------------------------------------
# 6. Execute one outer fold
# --------------------------------------------------

def run_outer_fold(
    dataset_name,
    model_name,
    X,
    y,
    student_ids,
    split,
):

    train_idx = np.asarray(
        split["train_indices"],
        dtype=int,
    )

    test_idx = np.asarray(
        split["test_indices"],
        dtype=int,
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    assert not set(train_idx) & set(test_idx)

    # Inner indices are relative to X_train.

    inner_cv = [
        (
            np.asarray(
                item["train_indices"],
                dtype=int,
            ),
            np.asarray(
                item["validation_indices"],
                dtype=int,
            ),
        )
        for item in split["inner_splits"]
    ]

    for inner_train, inner_val in inner_cv:

        assert not set(inner_train) & set(inner_val)

        assert not (
            set(train_idx[inner_train])
            & set(test_idx)
        )

        assert not (
            set(train_idx[inner_val])
            & set(test_idx)
        )

    estimator, param_grid = get_model(
        model_name
    )

    pipeline = build_pipeline(
        dataset_name,
        model_name,
        estimator,
    )

    start = perf_counter()

    inner_candidates = []

    # Dummy does not require hyperparameter selection.

    if model_name == "Dummy":

        pipeline.fit(X_train, y_train)

        best_pipeline = pipeline
        best_params = {}
        best_inner_score = None

    else:

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=SCORER,
            cv=inner_cv,
            refit=True,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )

        search.fit(X_train, y_train)

        best_pipeline = search.best_estimator_

        best_params = search.best_params_

        best_inner_score = float(
            search.best_score_
        )

        for index, params in enumerate(
            search.cv_results_["params"]
        ):

            inner_candidates.append({
                "parameters": params,
                "mean_macro_f1": float(
                    search.cv_results_[
                        "mean_test_score"
                    ][index]
                ),
                "std_macro_f1": float(
                    search.cv_results_[
                        "std_test_score"
                    ][index]
                ),
            })

    training_seconds = perf_counter() - start

    # Outer test data are used only after model selection.

    start = perf_counter()

    predictions = best_pipeline.predict(X_test)

    prediction_seconds = perf_counter() - start

    metrics = calculate_metrics(
        y_test,
        predictions,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS,
    )

    assert matrix.sum() == len(test_idx)

    feature_names = (
        best_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    result = {
        "experiment_fingerprint": FINGERPRINT,
        "dataset": dataset_name,
        "model": model_name,

        "split_id": split["split_id"],
        "repetition": split["repetition"],
        "fold": split["fold"],

        "training_students": len(train_idx),
        "test_students": len(test_idx),

        "original_predictors": X.shape[1],
        "transformed_predictors": len(feature_names),

        "best_parameters": best_params,
        "best_inner_macro_f1": best_inner_score,
        "inner_candidates": inner_candidates,

        "training_seconds": training_seconds,
        "prediction_seconds": prediction_seconds,

        "metrics": metrics,

        "class_labels": CLASS_LABELS,
        "confusion_matrix": matrix.tolist(),

        "predictions": [
            {
                "student_id": str(student_id),
                "y_true": str(actual),
                "y_pred": str(predicted),
            }
            for student_id, actual, predicted in zip(
                student_ids.iloc[test_idx],
                y_test,
                predictions,
            )
        ],
    }

    return result


# --------------------------------------------------
# 7. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
    )

    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
    )

    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.max_runs is not None:

        if args.max_runs <= 0:

            parser.error(
                "--max-runs must be positive"
            )

    selected_datasets = (
        [args.dataset]
        if args.dataset
        else DATASETS
    )

    selected_models = (
        [args.model]
        if args.model
        else MODEL_NAMES
    )

    new_runs = 0
    skipped_runs = 0

    experiment_start = perf_counter()

    print("=" * 70)
    print("REPEATED NESTED CROSS-VALIDATION")
    print("=" * 70)

    print(f"Datasets: {selected_datasets}")
    print(f"Models: {selected_models}")
    print(f"Outer splits: {len(SPLITS)}")
    print(f"Scikit-learn: {sklearn.__version__}")
    print("Primary metric: Macro F1-score")
    print(f"Results directory: {FOLDS_DIR}")

    for dataset_name in selected_datasets:

        X, y, student_ids = load_dataset(
            dataset_name
        )

        assert student_ids.tolist() == (
            cv_metadata["student_ids"]
        )

        assert y.tolist() == (
            cv_metadata["target_labels"]
        )

        for model_name in selected_models:

            for split in SPLITS:

                split_id = split["split_id"]

                output_path = FOLDS_DIR / (
                    f"{dataset_name}_"
                    f"{model_name}_"
                    f"split_{split_id:02d}.json"
                )

                # Resume previously completed experiments.

                if output_path.exists():

                    with open(
                        output_path,
                        encoding="utf-8",
                    ) as file:

                        existing = json.load(file)

                    if existing[
                        "experiment_fingerprint"
                    ] != FINGERPRINT:

                        raise RuntimeError(
                            "Experiment configuration "
                            "has changed. Existing result: "
                            f"{output_path}"
                        )

                    assert existing["dataset"] == dataset_name
                    assert existing["model"] == model_name
                    assert existing["split_id"] == split_id

                    skipped_runs += 1

                    print(
                        f"[SKIP] {dataset_name} | "
                        f"{model_name} | "
                        f"Split {split_id:02d}",
                        flush=True,
                    )

                    continue

                print(
                    f"\n[RUN] {dataset_name} | "
                    f"{model_name} | "
                    f"Split {split_id:02d}",
                    flush=True,
                )

                result = run_outer_fold(
                    dataset_name,
                    model_name,
                    X,
                    y,
                    student_ids,
                    split,
                )

                save_result(
                    result,
                    output_path,
                )

                new_runs += 1

                print(
                    f"[DONE] Macro F1="
                    f"{result['metrics']['macro_f1']:.4f} | "
                    f"Balanced accuracy="
                    f"{result['metrics']['balanced_accuracy']:.4f}",
                    flush=True,
                )

                print(
                    f"Training time: "
                    f"{result['training_seconds']:.2f}s",
                    flush=True,
                )

                print(
                    f"Best parameters: "
                    f"{result['best_parameters']}",
                    flush=True,
                )

                print(
                    f"Saved: {output_path.name}",
                    flush=True,
                )

                if (
                    args.max_runs is not None
                    and new_runs >= args.max_runs
                ):

                    print("\nRequested run limit reached.")
                    print(f"New experiments: {new_runs}")
                    print(f"Skipped experiments: {skipped_runs}")
                    print("Results preserved successfully.")

                    return

    elapsed = perf_counter() - experiment_start

    print("\n" + "=" * 70)
    print("NESTED CROSS-VALIDATION - FINAL RESULTS")
    print("=" * 70)

    print(f"New experiments completed: {new_runs}")
    print(f"Existing experiments skipped: {skipped_runs}")

    print(
        f"Total session time: "
        f"{elapsed / 60:.2f} minutes"
    )

    print("\nSelected experiments completed successfully.")


# --------------------------------------------------
# 8. Entry point
# --------------------------------------------------

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nExecution interrupted.")
        print("Previously saved fold results are preserved.")
        print("Run the same command to resume.")
