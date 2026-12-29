
from pathlib import Path
from fractions import Fraction
from decimal import Decimal
import json

import pandas as pd
from pandas.testing import assert_frame_equal


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
EXTERNAL_DIR = ROOT_DIR / "data" / "external"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "student_id"


# --------------------------------------------------
# 2. Load original data and background knowledge
# --------------------------------------------------

D0 = pd.read_csv(
    DATA_DIR / "D0_features.csv",
    dtype={ID_COLUMN: str},
)

programmes = pd.read_csv(
    EXTERNAL_DIR / "programme_isced_mapping.csv",
    dtype=str,
    keep_default_na=False,
)

fields = pd.read_csv(
    EXTERNAL_DIR / "isced_fields.csv",
    dtype=str,
    keep_default_na=False,
)

programme_mapping = dict(
    zip(
        programmes["course_code"],
        programmes["isced_code"],
    )
)

field_parents = dict(
    zip(
        fields["isced_code"],
        fields["parent_code"],
    )
)

assert len(D0) == 4424
assert D0[ID_COLUMN].is_unique

print("=" * 70)
print("CONVENTIONAL FEATURE ENGINEERING CONTROL")
print("=" * 70)


# --------------------------------------------------
# 3. Educational field hierarchy
# --------------------------------------------------

def get_field_hierarchy(code):

    hierarchy = {code}
    parent = field_parents[code]

    while parent:

        assert parent not in hierarchy

        hierarchy.add(parent)

        parent = field_parents[parent]

    broad = [
        value for value in hierarchy
        if len(value) == 2
    ]

    narrow = [
        value for value in hierarchy
        if len(value) == 3
    ]

    assert len(broad) == 1
    assert len(narrow) == 1

    return broad[0], narrow[0]


# --------------------------------------------------
# 4. Conventional feature engineering
# --------------------------------------------------

rows = []

for student in D0.to_dict("records"):

    student_id = student[ID_COLUMN]

    enrolled = int(
        student["Curricular units 1st sem (enrolled)"]
    )

    approved = int(
        student["Curricular units 1st sem (approved)"]
    )

    evaluations = int(
        student["Curricular units 1st sem (evaluations)"]
    )

    grade = Decimal(
        str(student["Curricular units 1st sem (grade)"])
    )

    debt = bool(int(student["Debtor"]))

    tuition_up_to_date = bool(
        int(student["Tuition fees up to date"])
    )

    scholarship = bool(
        int(student["Scholarship holder"])
    )

    # External educational background knowledge

    course_code = str(int(student["Course"]))

    field = programme_mapping[course_code]

    broad, narrow = get_field_hierarchy(field)

    # Arithmetic features

    ratio = (
        Fraction(approved, enrolled)
        if enrolled > 0
        else None
    )

    # Academic record profiles

    no_enrollment = enrolled == 0

    no_evaluation = (
        enrolled > 0 and evaluations == 0
    )

    zero_approval = (
        enrolled > 0 and approved == 0
    )

    low_approval = (
        ratio is not None
        and ratio < Fraction(1, 2)
    )

    moderate_approval = (
        ratio is not None
        and Fraction(1, 2) <= ratio < Fraction(4, 5)
    )

    high_approval = (
        ratio is not None
        and ratio >= Fraction(4, 5)
    )

    full_approval = (
        ratio is not None and ratio == 1
    )

    low_positive_grade = (
        approved > 0 and 0 < grade < 12
    )

    # Student profiles

    academic_difficulty = (
        low_approval
        or no_evaluation
        or low_positive_grade
    )

    high_performance = (
        high_approval and grade >= 14
    )

    financial_obligation = (
        debt or not tuition_up_to_date
    )

    no_recorded_obligation = (
        not debt and tuition_up_to_date
    )

    # Store conventional features

    row = {
        ID_COLUMN: student_id,

        "kg_isced_field": field,
        "kg_isced_broad": broad,
        "kg_isced_narrow": narrow,

        "kg_approval_ratio": (
            float(ratio)
            if ratio is not None
            else float("nan")
        ),

        "kg_NoEnrolledUnitsRecord":
            int(no_enrollment),

        "kg_NoEvaluationRecord":
            int(no_evaluation),

        "kg_ZeroApprovalRecord":
            int(zero_approval),

        "kg_LowApprovalRecord":
            int(low_approval),

        "kg_ModerateApprovalRecord":
            int(moderate_approval),

        "kg_HighApprovalRecord":
            int(high_approval),

        "kg_FullApprovalRecord":
            int(full_approval),

        "kg_LowPositiveGradeRecord":
            int(low_positive_grade),

        "kg_AcademicDifficultyStudent":
            int(academic_difficulty),

        "kg_HighPerformanceStudent":
            int(high_performance),

        "kg_FinancialObligationStudent":
            int(financial_obligation),

        "kg_NoRecordedFinancialObligationStudent":
            int(no_recorded_obligation),

        "kg_ScholarshipStudent":
            int(scholarship),

        "kg_CombinedSupportProfile":
            int(academic_difficulty and financial_obligation),

        "kg_ScholarshipSupportProfile":
            int(academic_difficulty and scholarship),
    }

    rows.append(row)


conventional_features = pd.DataFrame(rows)


# --------------------------------------------------
# 5. Construct the conventional control dataset
# --------------------------------------------------

D2_python = D0.merge(
    conventional_features,
    on=ID_COLUMN,
    how="left",
    validate="one_to_one",
    sort=False,
)

assert D2_python.shape == (4424, 50)
assert D2_python[ID_COLUMN].is_unique
assert "Target" not in D2_python.columns

print(
    f"Control dataset: {len(D2_python)} students, "
    f"{D2_python.shape[1] - 1} predictors"
)


# --------------------------------------------------
# 6. Load ontology-based features for comparison
# --------------------------------------------------

semantic_dtypes = {
    ID_COLUMN: str,
    "kg_isced_field": str,
    "kg_isced_broad": str,
    "kg_isced_narrow": str,
}

D2 = pd.read_csv(
    DATA_DIR / "D2_features.csv",
    dtype=semantic_dtypes,
)

D3 = pd.read_csv(
    DATA_DIR / "D3_features.csv",
    dtype=semantic_dtypes,
)

assert set(D2.columns) == set(D2_python.columns)

D2_python = D2_python[D2.columns]


# --------------------------------------------------
# 7. Validate feature-level equivalence
# --------------------------------------------------

assert_frame_equal(
    D2,
    D2_python,
    check_dtype=False,
    check_exact=False,
    rtol=1e-8,
    atol=1e-10,
)

assert_frame_equal(
    D3,
    conventional_features[D3.columns],
    check_dtype=False,
    check_exact=False,
    rtol=1e-8,
    atol=1e-10,
)

print("\nFEATURE EQUIVALENCE VALIDATION")

for column in conventional_features.columns:

    if column == ID_COLUMN:
        continue

    print(f"[PASS] {column}")

assert D2_python["kg_approval_ratio"].isna().sum() == 180


# --------------------------------------------------
# 8. Save control dataset
# --------------------------------------------------

output_path = DATA_DIR / "D2_python_features.csv"

D2_python.to_csv(
    output_path,
    index=False,
)

semantic_predictors = (
    conventional_features.shape[1] - 1
)

summary = {
    "students": len(D2_python),
    "original_predictors": D0.shape[1] - 1,
    "semantic_predictors": semantic_predictors,
    "total_predictors": D2_python.shape[1] - 1,
    "semantic_feature_cells_compared":
        len(D2_python) * semantic_predictors,
    "undefined_ratios": 180,
    "numerical_relative_tolerance": 1e-8,
    "numerical_absolute_tolerance": 1e-10,
    "equivalence_validated": True,
    "control_dataset": output_path.name,
}

results_path = (
    RESULTS_DIR / "feature_engineering_control.json"
)

with open(results_path, "w", encoding="utf-8") as file:

    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 9. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE ENGINEERING CONTROL - FINAL RESULTS")
print("=" * 70)

print(f"Students: {summary['students']}")
print(f"Semantic predictors: {semantic_predictors}")

print(
    "Semantic feature cells compared: "
    f"{summary['semantic_feature_cells_compared']}"
)

print("Feature equivalence: PASSED")

print(f"\nControl dataset saved to: {output_path}")
print(f"Evaluation results saved to: {results_path}")

print("\nFeature engineering control completed successfully.")
