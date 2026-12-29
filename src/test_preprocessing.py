
from pathlib import Path
import json

import numpy as np

from scipy import sparse
from sklearn.preprocessing import StandardScaler

from preprocessing import (
    load_dataset,
    get_feature_groups,
    build_preprocessor,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT_DIR / "results" / "cross_validation"
)

DATASETS = ["D0", "D1", "D2", "D3"]

MODELS = [
    "Dummy",
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]


# --------------------------------------------------
# 2. Load first outer and inner splits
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

inner_split = outer_split["inner_splits"][0]

inner_train_idx = np.array(
    inner_split["train_indices"]
)

inner_val_idx = np.array(
    inner_split["validation_indices"]
)

train_idx = outer_train_idx[inner_train_idx]
val_idx = outer_train_idx[inner_val_idx]

assert not set(train_idx) & set(val_idx)


# --------------------------------------------------
# 3. Validation helpers
# --------------------------------------------------

def to_dense(matrix):

    if sparse.issparse(matrix):
        return matrix.toarray()

    return np.asarray(matrix)


results = []

print("=" * 70)
print("PREPROCESSING PIPELINE VALIDATION")
print("=" * 70)

print(f"Training students: {len(train_idx)}")
print(f"Validation students: {len(val_idx)}")


# --------------------------------------------------
# 4. Validate all preprocessing configurations
# --------------------------------------------------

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

    groups = get_feature_groups(dataset_name)

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    print(f"\nDATASET: {dataset_name}")

    for model_name in MODELS:

        preprocessor = build_preprocessor(
            dataset_name,
            model_name,
        )

        # Fit exclusively on inner training data.

        transformed_train = (
            preprocessor.fit_transform(X_train)
        )

        transformed_val = (
            preprocessor.transform(X_val)
        )

        train_dense = to_dense(
            transformed_train
        )

        val_dense = to_dense(
            transformed_val
        )

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        # Validate dimensions and finite values.

        assert train_dense.shape[0] == len(train_idx)
        assert val_dense.shape[0] == len(val_idx)

        assert (
            train_dense.shape[1]
            == val_dense.shape[1]
            == len(feature_names)
        )

        assert np.isfinite(train_dense).all()
        assert np.isfinite(val_dense).all()

        assert len(feature_names) == len(
            set(feature_names)
        )

        # Validate scaling configuration.

        numerical_pipeline = (
            preprocessor.named_transformers_[
                "numerical"
            ]
        )

        scaler = numerical_pipeline.named_steps.get(
            "scaler"
        )

        expected_scaling = model_name in {
            "LogisticRegression",
            "SVM",
        }

        assert (
            isinstance(scaler, StandardScaler)
            == expected_scaling
        )

        # Validate approval-ratio imputation.

        if "kg_approval_ratio" in groups["numerical"]:

            ratio_position = groups[
                "numerical"
            ].index("kg_approval_ratio")

            imputer = numerical_pipeline.named_steps[
                "imputer"
            ]

            expected_median = X_train[
                "kg_approval_ratio"
            ].median()

            actual_median = imputer.statistics_[
                ratio_position
            ]

            assert np.isclose(
                actual_median,
                expected_median,
            )

        # Validate preservation of binary profiles.

        for column in groups["binary"]:

            feature_name = f"binary__{column}"

            position = list(
                feature_names
            ).index(feature_name)

            assert np.array_equal(
                train_dense[:, position],
                X_train[column].to_numpy(),
            )

            assert np.array_equal(
                val_dense[:, position],
                X_val[column].to_numpy(),
            )

        # Validate previously unseen categories.

        unseen = X_val.iloc[[0]].copy()

        first_categorical = groups[
            "categorical"
        ][0]

        unseen[first_categorical] = (
            "__UNSEEN_TEST_CATEGORY__"
        )

        transformed_unseen = to_dense(
            preprocessor.transform(unseen)
        )

        assert np.isfinite(
            transformed_unseen
        ).all()

        assert transformed_unseen.shape[1] == (
            len(feature_names)
        )

        result = {
            "dataset": dataset_name,
            "model": model_name,
            "original_predictors": X.shape[1],
            "transformed_predictors":
                len(feature_names),
            "scaled_numerical_features":
                expected_scaling,
            "passed": True,
        }

        results.append(result)

        print(
            f"[PASS] {model_name}: "
            f"{X.shape[1]} -> "
            f"{len(feature_names)} features"
        )


# --------------------------------------------------
# 5. Save validation results
# --------------------------------------------------

summary = {
    "training_students": len(train_idx),
    "validation_students": len(val_idx),
    "configurations_validated": len(results),
    "passed_configurations": len(results),
    "results": results,
}

output_path = (
    RESULTS_DIR / "preprocessing_validation.json"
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
print("PREPROCESSING - FINAL RESULTS")
print("=" * 70)

print(
    f"Configurations passed: "
    f"{len(results)}/20"
)

print("Training-only imputation: PASSED")
print("Model-specific scaling: PASSED")
print("Binary feature preservation: PASSED")
print("Unseen category handling: PASSED")
print("Finite transformed values: PASSED")

print(f"\nResults saved to: {output_path}")

assert len(results) == 20

print("\nPreprocessing validation completed successfully.")
