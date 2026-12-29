
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, f1_score
from sklearn.tree import export_text

from models import get_model
from preprocessing import load_dataset, build_pipeline


ROOT = Path(__file__).resolve().parents[1]

CV_DIR = ROOT / "results" / "cross_validation"
FOLDS_DIR = CV_DIR / "fold_results"

OUTPUT_DIR = ROOT / "results" / "interpretability"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Dropout", "Enrolled", "Graduate"]

SCORER = make_scorer(
    f1_score,
    labels=CLASSES,
    average="macro",
    zero_division=0,
)

CONFIGURATIONS = [
    ("D2", "LogisticRegression"),
    ("D2", "DecisionTree"),
    ("D2", "RandomForest"),
    ("D2", "SVM"),
    ("D0", "DecisionTree"),
    ("D3", "DecisionTree"),
]

with open(
    CV_DIR / "nested_cv_splits.json",
    encoding="utf-8",
) as file:
    split_data = json.load(file)

importance_rows = []
coefficient_rows = []
tree_rows = []

print("=" * 70)
print("M10 - MODEL INTERPRETABILITY")
print("=" * 70)


# ==================================================
# 1. REFIT MODELS ON ORIGINAL OUTER TRAINING SETS
# ==================================================

for dataset, model_name in CONFIGURATIONS:

    X, y, student_ids = load_dataset(dataset)

    y = np.asarray(y)
    student_ids = np.asarray(student_ids)

    assert np.array_equal(
        student_ids,
        np.asarray(split_data["student_ids"]),
    )

    for split in split_data["splits"]:

        split_id = int(split["split_id"])

        print(
            f"\n[RUN] {dataset} | "
            f"{model_name} | Split {split_id}"
        )

        path = FOLDS_DIR / (
            f"{dataset}_{model_name}_"
            f"split_{split_id:02d}.json"
        )

        with open(path, encoding="utf-8") as file:
            saved = json.load(file)

        train_idx = np.asarray(
            split["train_indices"]
        )

        test_idx = np.asarray(
            split["test_indices"]
        )

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        estimator, _ = get_model(model_name)

        pipeline = build_pipeline(
            dataset,
            model_name,
            estimator,
        )

        pipeline.set_params(
            **saved["best_parameters"]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        saved_predictions = {
            row["student_id"]: row["y_pred"]
            for row in saved["predictions"]
        }

        expected_predictions = [
            saved_predictions[sid]
            for sid in student_ids[test_idx]
        ]

        np.testing.assert_array_equal(
            predictions,
            expected_predictions,
        )

        classifier = pipeline.named_steps[
            "classifier"
        ]

        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()


        # ==========================================
        # 2. PERMUTATION IMPORTANCE ON OUTER TEST
        # ==========================================

        if dataset == "D2":

            importance = permutation_importance(
                pipeline,
                X_test,
                y_test,
                scoring=SCORER,
                n_repeats=3,
                random_state=42 + split_id,
                n_jobs=1,
            )

            for feature, mean, std in zip(
                X.columns,
                importance.importances_mean,
                importance.importances_std,
            ):

                importance_rows.append({
                    "dataset": dataset,
                    "model": model_name,
                    "split_id": split_id,
                    "feature": feature,
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                })


        # ==========================================
        # 3. LOGISTIC REGRESSION COEFFICIENTS
        # ==========================================

        if model_name == "LogisticRegression":

            for label, coefficients in zip(
                classifier.classes_,
                classifier.coef_,
            ):

                for feature, coefficient in zip(
                    feature_names,
                    coefficients,
                ):

                    coefficient_rows.append({
                        "dataset": dataset,
                        "split_id": split_id,
                        "class": label,
                        "feature": feature,
                        "coefficient": float(
                            coefficient
                        ),
                        "absolute_coefficient": float(
                            abs(coefficient)
                        ),
                    })


        # ==========================================
        # 4. DECISION TREE COMPLEXITY
        # ==========================================

        if model_name == "DecisionTree":

            tree_rows.append({
                "dataset": dataset,
                "split_id": split_id,
                "depth": classifier.get_depth(),
                "leaves": classifier.get_n_leaves(),
                "nodes": classifier.tree_.node_count,
                "macro_f1": SCORER(
                    pipeline,
                    X_test,
                    y_test,
                ),
            })

            # Fixed first split, not selected by performance.
            if split_id == 1:

                rules = export_text(
                    classifier,
                    feature_names=list(feature_names),
                    max_depth=3,
                    decimals=3,
                    show_weights=True,
                )

                path = OUTPUT_DIR / (
                    f"{dataset}_tree_rules_split_01.txt"
                )

                path.write_text(
                    rules,
                    encoding="utf-8",
                )

        print("[PASS] Original predictions reproduced.")
        print("[DONE] Interpretability evaluated.")


# ==================================================
# 5. AGGREGATE PERMUTATION IMPORTANCE
# ==================================================

importance_df = pd.DataFrame(importance_rows)

importance_df.to_csv(
    OUTPUT_DIR / "permutation_importance_folds.csv",
    index=False,
)

importance_summary = (
    importance_df.groupby(
        ["dataset", "model", "feature"]
    )
    .agg(
        mean_importance=("importance_mean", "mean"),
        std_importance=("importance_mean", "std"),
        n_folds=("split_id", "nunique"),
        positive_folds=(
            "importance_mean",
            lambda x: int((x > 0).sum()),
        ),
    )
    .reset_index()
    .sort_values(
        ["model", "mean_importance"],
        ascending=[True, False],
    )
)

importance_summary.to_csv(
    OUTPUT_DIR / "permutation_importance_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("TOP 10 FEATURES - PERMUTATION IMPORTANCE")
print("=" * 70)

for model_name in [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]:

    print(f"\n{model_name}")

    selected = importance_summary[
        importance_summary["model"] == model_name
    ]

    print(
        selected[[
            "feature",
            "mean_importance",
            "std_importance",
            "positive_folds",
        ]].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


# ==================================================
# 6. AGGREGATE LOGISTIC REGRESSION COEFFICIENTS
# ==================================================

coefficients_df = pd.DataFrame(coefficient_rows)

coefficients_df.to_csv(
    OUTPUT_DIR / "logistic_coefficients_folds.csv",
    index=False,
)

coefficient_summary = (
    coefficients_df.groupby(
        ["dataset", "class", "feature"]
    )
    .agg(
        mean_coefficient=("coefficient", "mean"),
        std_coefficient=("coefficient", "std"),
        mean_absolute_coefficient=(
            "absolute_coefficient", "mean"
        ),
        n_folds=("split_id", "nunique"),
    )
    .reset_index()
)

coefficient_summary.to_csv(
    OUTPUT_DIR / "logistic_coefficients_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION - COEFFICIENTS BY CLASS")
print("=" * 70)

for label in CLASSES:

    print(f"\nClass: {label}")

    selected = coefficient_summary[
        (coefficient_summary["class"] == label)
        & (coefficient_summary["n_folds"] == 15)
    ].sort_values(
        "mean_absolute_coefficient",
        ascending=False,
    )

    print(
        selected[[
            "feature",
            "mean_coefficient",
            "std_coefficient",
        ]].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


# ==================================================
# 7. AGGREGATE DECISION TREE COMPLEXITY
# ==================================================

tree_df = pd.DataFrame(tree_rows)

tree_df.to_csv(
    OUTPUT_DIR / "decision_tree_complexity_folds.csv",
    index=False,
)

tree_summary = (
    tree_df.groupby("dataset")
    .agg(
        mean_depth=("depth", "mean"),
        std_depth=("depth", "std"),
        mean_leaves=("leaves", "mean"),
        std_leaves=("leaves", "std"),
        mean_nodes=("nodes", "mean"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
    )
    .reset_index()
)

tree_summary.to_csv(
    OUTPUT_DIR / "decision_tree_complexity_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("DECISION TREE COMPLEXITY")
print("=" * 70)

print(
    tree_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
)


# ==================================================
# 8. FINAL VALIDATION
# ==================================================

assert len(tree_rows) == 45

assert len(importance_rows) == 4 * 15 * 49

assert (
    importance_summary["n_folds"] == 15
).all()

print("\n" + "=" * 70)
print("M10 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Results: {OUTPUT_DIR}")
