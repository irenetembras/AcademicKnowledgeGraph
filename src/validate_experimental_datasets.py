
from pathlib import Path
import json

import pandas as pd
from pandas.testing import assert_frame_equal


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "student_id"
TARGET_COLUMN = "Target"

EXPECTED_PREDICTORS = {
    "D0": 30,
    "D1": 31,
    "D2": 49,
    "D3": 19,
}

EXPECTED_TARGET_COUNTS = {
    "Graduate": 2209,
    "Dropout": 1421,
    "Enrolled": 794,
}

SEMANTIC_CATEGORICAL = [
    "kg_isced_field",
    "kg_isced_broad",
    "kg_isced_narrow",
]


# --------------------------------------------------
# 2. Load metadata and target
# --------------------------------------------------

with open(
    DATA_DIR / "semantic_feature_metadata.json",
    encoding="utf-8",
) as file:

    metadata = json.load(file)

target = pd.read_csv(
    DATA_DIR / "target.csv",
    dtype={ID_COLUMN: str},
)

assert len(target) == 4424
assert target[ID_COLUMN].is_unique
assert not target.isna().any().any()

assert set(target.columns) == {
    ID_COLUMN,
    TARGET_COLUMN,
}

assert (
    target[TARGET_COLUMN].value_counts().to_dict()
    == EXPECTED_TARGET_COUNTS
)

print("=" * 70)
print("FINAL EXPERIMENTAL DATASET VALIDATION")
print("=" * 70)

print("\nTARGET DISTRIBUTION")

for label, count in EXPECTED_TARGET_COUNTS.items():

    percentage = 100 * count / len(target)

    print(
        f"{label}: {count} ({percentage:.2f}%)"
    )


# --------------------------------------------------
# 3. Load experimental datasets
# --------------------------------------------------

datasets = {}
results = {}

for name, info in metadata["datasets"].items():

    categorical = info["categorical_features"]
    numerical = info["numerical_features"]

    dtypes = {
        ID_COLUMN: str,
    }

    for column in SEMANTIC_CATEGORICAL:

        if column in categorical:
            dtypes[column] = str

    dataset = pd.read_csv(
        DATA_DIR / info["file"],
        dtype=dtypes,
    )

    datasets[name] = dataset

    # Dataset dimensions and identifiers

    assert len(dataset) == 4424
    assert dataset[ID_COLUMN].is_unique

    assert dataset[ID_COLUMN].equals(
        target[ID_COLUMN]
    )

    assert dataset.columns.is_unique

    predictors = dataset.shape[1] - 1

    assert predictors == EXPECTED_PREDICTORS[name]

    # Validate feature metadata

    assert len(categorical) == len(set(categorical))
    assert len(numerical) == len(set(numerical))

    assert not set(categorical) & set(numerical)

    assert set(categorical + numerical) == (
        set(dataset.columns) - {ID_COLUMN}
    )

    assert all(
        pd.api.types.is_numeric_dtype(dataset[column])
        for column in numerical
    )

    # Exclude target and second-semester information

    assert TARGET_COLUMN not in dataset.columns

    assert not any(
        "2nd sem" in column.lower()
        for column in dataset.columns
    )

    # Validate missing values

    missing = {
        column: int(count)
        for column, count in dataset.isna().sum().items()
        if count > 0
    }

    expected_missing = (
        {"kg_approval_ratio": 180}
        if name in ["D2", "D3"]
        else {}
    )

    assert missing == expected_missing

    # Validate semantic categorical codes

    for column in SEMANTIC_CATEGORICAL:

        if column not in dataset.columns:
            continue

        assert dataset[column].str.isdigit().all()

    if "kg_isced_broad" in dataset:

        assert dataset[
            "kg_isced_broad"
        ].str.len().eq(2).all()

    if "kg_isced_narrow" in dataset:

        assert dataset[
            "kg_isced_narrow"
        ].str.len().eq(3).all()

    if "kg_isced_field" in dataset:

        assert dataset[
            "kg_isced_field"
        ].str.len().isin([3, 4]).all()

    # Store evaluation statistics

    results[name] = {
        "students": len(dataset),
        "predictors": predictors,
        "categorical_features": len(categorical),
        "numerical_features": len(numerical),
        "missing_values": missing,
        "target_alignment": True,
        "metadata_validation": True,
        "feature_exclusion_validation": True,
    }

    print(f"\n[PASS] {name}")
    print(f"  Students: {len(dataset)}")
    print(f"  Predictors: {predictors}")
    print(f"  Categorical: {len(categorical)}")
    print(f"  Numerical: {len(numerical)}")
    print(f"  Missing values: {sum(missing.values())}")


# --------------------------------------------------
# 4. Validate dataset relationships
# --------------------------------------------------

D0 = datasets["D0"]
D1 = datasets["D1"]
D2 = datasets["D2"]
D3 = datasets["D3"]

assert_frame_equal(
    D0,
    D1[D0.columns],
)

assert_frame_equal(
    D0,
    D2[D0.columns],
)

assert_frame_equal(
    D1,
    D2[D1.columns],
)

assert_frame_equal(
    D3,
    D2[D3.columns],
)

print("\n[PASS] Original feature preservation")
print("[PASS] Experimental dataset relationships")


# --------------------------------------------------
# 5. Validate undefined approval ratios
# --------------------------------------------------

no_enrollment = (
    D0["Curricular units 1st sem (enrolled)"] == 0
)

assert int(no_enrollment.sum()) == 180

assert D2["kg_approval_ratio"].isna().equals(
    no_enrollment
)

assert D3["kg_approval_ratio"].isna().equals(
    no_enrollment
)

defined_ratios = D2["kg_approval_ratio"].dropna()

assert defined_ratios.between(0, 1).all()

print("[PASS] Undefined approval ratio policy")


# --------------------------------------------------
# 6. Validate binary semantic features
# --------------------------------------------------

binary_features = [
    column for column in D3.columns
    if column.startswith("kg_")
    and column not in SEMANTIC_CATEGORICAL
    and column != "kg_approval_ratio"
]

assert len(binary_features) == 15

for column in binary_features:

    assert D3[column].isin([0, 1]).all()

print("[PASS] Binary semantic feature encoding")


# --------------------------------------------------
# 7. Save validation results
# --------------------------------------------------

summary = {
    "students": len(target),
    "datasets_validated": len(datasets),
    "target_distribution": EXPECTED_TARGET_COUNTS,
    "original_feature_preservation": True,
    "dataset_relationships_validated": True,
    "undefined_ratio_policy_validated": True,
    "binary_feature_encoding_validated": True,
    "validation_passed": True,
    "datasets": results,
}

output_path = (
    RESULTS_DIR / "experimental_dataset_validation.json"
)

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 8. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("EXPERIMENTAL DATASET VALIDATION - FINAL RESULTS")
print("=" * 70)

print(f"Datasets validated: {len(datasets)}/4")
print(f"Students per dataset: {len(target)}")
print("Target alignment: PASSED")
print("Feature exclusion validation: PASSED")
print("Metadata validation: PASSED")
print("Dataset integrity: PASSED")

print(f"\nResults saved to: {output_path}")

print("\nAll experimental datasets are ready for machine learning.")
