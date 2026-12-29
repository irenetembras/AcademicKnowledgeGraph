
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "cross_validation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

OUTER_FOLDS = 5
OUTER_REPEATS = 3
INNER_FOLDS = 3

ID_COLUMN = "student_id"
TARGET_COLUMN = "Target"


# --------------------------------------------------
# 2. Load target and identifiers
# --------------------------------------------------

target = pd.read_csv(
    DATA_DIR / "target.csv",
    dtype={ID_COLUMN: str},
)

assert len(target) == 4424
assert target[ID_COLUMN].is_unique
assert not target.isna().any().any()

student_ids = target[ID_COLUMN].tolist()

y = target[TARGET_COLUMN].to_numpy()

X_placeholder = np.zeros((len(y), 1))

classes = set(y)

assert classes == {
    "Graduate",
    "Dropout",
    "Enrolled",
}

print("=" * 70)
print("NESTED CROSS-VALIDATION SPLIT GENERATION")
print("=" * 70)

print(f"Students: {len(y)}")
print(f"Outer folds: {OUTER_FOLDS}")
print(f"Outer repetitions: {OUTER_REPEATS}")
print(f"Inner folds: {INNER_FOLDS}")
print(f"Random seed: {RANDOM_SEED}")


# --------------------------------------------------
# 3. Generate outer splits
# --------------------------------------------------

outer_cv = RepeatedStratifiedKFold(
    n_splits=OUTER_FOLDS,
    n_repeats=OUTER_REPEATS,
    random_state=RANDOM_SEED,
)

splits = []

coverage = np.zeros(
    (OUTER_REPEATS, len(y)),
    dtype=int,
)


def class_distribution(labels):

    return {
        str(label): int(count)
        for label, count in zip(
            *np.unique(labels, return_counts=True)
        )
    }


# --------------------------------------------------
# 4. Generate nested inner splits
# --------------------------------------------------

for split_id, (train_idx, test_idx) in enumerate(
    outer_cv.split(X_placeholder, y),
    start=1,
):

    repetition = (
        (split_id - 1) // OUTER_FOLDS
    ) + 1

    fold = (
        (split_id - 1) % OUTER_FOLDS
    ) + 1

    # Validate outer split integrity.

    assert not set(train_idx) & set(test_idx)

    assert set(train_idx) | set(test_idx) == (
        set(range(len(y)))
    )

    assert set(y[train_idx]) == classes
    assert set(y[test_idx]) == classes

    coverage[repetition - 1, test_idx] += 1

    y_train = y[train_idx]

    inner_cv = StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED + split_id,
    )

    inner_splits = []

    inner_coverage = np.zeros(
        len(train_idx),
        dtype=int,
    )

    for inner_fold, (
        inner_train_idx,
        inner_val_idx,
    ) in enumerate(
        inner_cv.split(
            X_placeholder[train_idx],
            y_train,
        ),
        start=1,
    ):

        # Inner indices are relative to the outer
        # training dataset, not the complete dataset.

        assert not (
            set(inner_train_idx)
            & set(inner_val_idx)
        )

        assert (
            set(inner_train_idx)
            | set(inner_val_idx)
        ) == set(range(len(train_idx)))

        assert set(y_train[inner_train_idx]) == classes
        assert set(y_train[inner_val_idx]) == classes

        # Explicitly verify that the outer test set
        # is excluded from all inner partitions.

        absolute_inner_train = train_idx[
            inner_train_idx
        ]

        absolute_inner_val = train_idx[
            inner_val_idx
        ]

        assert not (
            set(absolute_inner_train)
            & set(test_idx)
        )

        assert not (
            set(absolute_inner_val)
            & set(test_idx)
        )

        inner_coverage[inner_val_idx] += 1

        inner_splits.append({
            "fold": inner_fold,
            "train_indices":
                inner_train_idx.tolist(),
            "validation_indices":
                inner_val_idx.tolist(),
        })

    assert np.all(inner_coverage == 1)

    splits.append({
        "split_id": split_id,
        "repetition": repetition,
        "fold": fold,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_class_distribution":
            class_distribution(y[train_idx]),
        "test_class_distribution":
            class_distribution(y[test_idx]),
        "inner_splits": inner_splits,
    })

    print(
        f"[PASS] Split {split_id:02d} | "
        f"Repetition {repetition} | "
        f"Fold {fold} | "
        f"Train={len(train_idx)} | "
        f"Test={len(test_idx)}"
    )


# --------------------------------------------------
# 5. Validate complete cross-validation coverage
# --------------------------------------------------

assert len(splits) == OUTER_FOLDS * OUTER_REPEATS

assert np.all(coverage == 1)

assert np.all(
    coverage.sum(axis=0) == OUTER_REPEATS
)

total_inner_splits = sum(
    len(split["inner_splits"])
    for split in splits
)

assert total_inner_splits == 45


# --------------------------------------------------
# 6. Save reusable experimental splits
# --------------------------------------------------

results = {
    "random_seed": RANDOM_SEED,
    "students": len(y),

    "outer_folds": OUTER_FOLDS,
    "outer_repetitions": OUTER_REPEATS,
    "inner_folds": INNER_FOLDS,

    "outer_splits": len(splits),
    "total_inner_splits": total_inner_splits,

    "outer_index_policy":
        "Indices relative to the complete dataset",

    "inner_index_policy":
        "Indices relative to the outer training dataset",

    "student_ids": student_ids,
    "target_labels": y.tolist(),

    "splits": splits,
}

output_path = RESULTS_DIR / "nested_cv_splits.json"

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(results, file, indent=4)


# --------------------------------------------------
# 7. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("CROSS-VALIDATION - FINAL RESULTS")
print("=" * 70)

print(f"Outer splits: {len(splits)}")
print(f"Inner splits: {total_inner_splits}")

print(
    f"Test appearances per student: "
    f"{OUTER_REPEATS}"
)

print("Outer train/test overlap: NONE")
print("Inner validation/test leakage: NONE")
print("Class stratification: PASSED")
print("Cross-validation coverage: PASSED")

print(f"\nSplits saved to: {output_path}")

print("\nCross-validation split generation completed.")
