
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from math import isclose
import csv
import json

from rdflib import Graph, Namespace
from rdflib.namespace import RDF


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ASKO = Namespace("https://example.org/asko#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")


# --------------------------------------------------
# 2. Load independent reference data
# --------------------------------------------------

def read_csv(path):

    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


students = read_csv(
    ROOT_DIR / "data" / "processed" / "D0_features.csv"
)

programmes = read_csv(
    ROOT_DIR / "data" / "external"
    / "programme_isced_mapping.csv"
)

fields = read_csv(
    ROOT_DIR / "data" / "external" / "isced_fields.csv"
)

programme_mapping = {
    row["course_code"]: row["isced_code"]
    for row in programmes
}

field_parents = {
    row["isced_code"]: row["parent_code"]
    for row in fields
}


# --------------------------------------------------
# 3. Load materialized knowledge graph
# --------------------------------------------------

graph = Graph()

graph.parse(
    ROOT_DIR / "ontology"
    / "academic_student_inferred.owl",
    format="xml",
)

assert len(students) == 4424

print("=" * 70)
print("INDEPENDENT INFERENCE VALIDATION")
print("=" * 70)

print(f"Students: {len(students)}")
print(f"Graph triples: {len(graph)}")


# --------------------------------------------------
# 4. Define expected semantic profiles
# --------------------------------------------------

record_profiles = [
    "NoEnrolledUnitsRecord",
    "NoEvaluationRecord",
    "ZeroApprovalRecord",
    "LowApprovalRecord",
    "ModerateApprovalRecord",
    "HighApprovalRecord",
    "FullApprovalRecord",
    "LowPositiveGradeRecord",
]

student_profiles = [
    "Student",
    "AcademicDifficultyStudent",
    "HighPerformanceStudent",
    "FinancialObligationStudent",
    "NoRecordedFinancialObligationStudent",
    "ScholarshipStudent",
    "CombinedSupportProfile",
    "ScholarshipSupportProfile",
]

expected_memberships = {
    name: set()
    for name in record_profiles + student_profiles
}

expected_ratios = {}

expected_relations = defaultdict(set)


def get_ancestors(code):

    ancestors = set()
    parent = field_parents[code]

    while parent:

        assert parent not in ancestors, "Hierarchy cycle"

        ancestors.add(parent)
        parent = field_parents[parent]

    return ancestors


# --------------------------------------------------
# 5. Generate independent reference results
# --------------------------------------------------

for row in students:

    student_id = row["student_id"]

    student = ASKO[student_id]

    record = ASKO[
        student_id.replace("student_", "record_", 1)
    ]

    enrolled = int(
        row["Curricular units 1st sem (enrolled)"]
    )

    approved = int(
        row["Curricular units 1st sem (approved)"]
    )

    evaluations = int(
        row["Curricular units 1st sem (evaluations)"]
    )

    grade = Decimal(
        row["Curricular units 1st sem (grade)"]
    )

    debt = row["Debtor"] == "1"
    tuition_up_to_date = row["Tuition fees up to date"] == "1"
    scholarship = row["Scholarship holder"] == "1"

    # Use exact rational arithmetic for ratio thresholds.

    ratio = (
        Fraction(approved, enrolled)
        if enrolled > 0
        else None
    )

    expected_ratios[record] = ratio

    # Academic record conditions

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

    record_conditions = {
        "NoEnrolledUnitsRecord": no_enrollment,
        "NoEvaluationRecord": no_evaluation,
        "ZeroApprovalRecord": zero_approval,
        "LowApprovalRecord": low_approval,
        "ModerateApprovalRecord": moderate_approval,
        "HighApprovalRecord": high_approval,
        "FullApprovalRecord": full_approval,
        "LowPositiveGradeRecord": low_positive_grade,
    }

    for name, condition in record_conditions.items():

        if condition:
            expected_memberships[name].add(record)

    # Student profile conditions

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

    student_conditions = {
        "Student": True,

        "AcademicDifficultyStudent":
            academic_difficulty,

        "HighPerformanceStudent":
            high_performance,

        "FinancialObligationStudent":
            financial_obligation,

        "NoRecordedFinancialObligationStudent":
            no_recorded_obligation,

        "ScholarshipStudent":
            scholarship,

        "CombinedSupportProfile":
            academic_difficulty and financial_obligation,

        "ScholarshipSupportProfile":
            academic_difficulty and scholarship,
    }

    for name, condition in student_conditions.items():

        if condition:
            expected_memberships[name].add(student)

    # Educational field relationships

    field_code = programme_mapping[row["Course"]]

    field = ASKO[f"isced_{field_code}"]

    expected_relations[
        ASKO.studiesEducationalField
    ].add((student, field))

    for ancestor_code in get_ancestors(field_code):

        ancestor = ASKO[f"isced_{ancestor_code}"]

        expected_relations[
            ASKO.hasAncestorField
        ].add((student, ancestor))

    # Inverse academic record relationship

    expected_relations[
        ASKO.isAcademicRecordOf
    ].add((record, student))


# Expected transitive SKOS relationships

for code in field_parents:

    field = ASKO[f"isced_{code}"]

    for ancestor_code in get_ancestors(code):

        ancestor = ASKO[f"isced_{ancestor_code}"]

        expected_relations[
            SKOS.broaderTransitive
        ].add((field, ancestor))


# --------------------------------------------------
# 6. Evaluation helper
# --------------------------------------------------

results = []


def compare_sets(name, expected, actual):

    missing = expected - actual
    unexpected = actual - expected

    true_positives = len(expected & actual)
    false_positives = len(unexpected)
    false_negatives = len(missing)

    precision = (
        true_positives / len(actual)
        if actual else None
    )

    recall = (
        true_positives / len(expected)
        if expected else None
    )

    passed = not missing and not unexpected

    result = {
        "name": name,
        "expected": len(expected),
        "actual": len(actual),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "passed": passed,
        "missing_examples": sorted(map(str, missing))[:5],
        "unexpected_examples": sorted(map(str, unexpected))[:5],
    }

    results.append(result)

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}: "
        f"expected={len(expected)}, "
        f"actual={len(actual)}, "
        f"FP={false_positives}, "
        f"FN={false_negatives}"
    )


# --------------------------------------------------
# 7. Validate class memberships
# --------------------------------------------------

print("\n1. CLASS MEMBERSHIP VALIDATION")

for name, expected in expected_memberships.items():

    actual = set(
        graph.subjects(RDF.type, ASKO[name])
    )

    compare_sets(name, expected, actual)


# --------------------------------------------------
# 8. Validate arithmetic inference
# --------------------------------------------------

print("\n2. APPROVAL RATIO VALIDATION")

ratio_errors = []

correct_defined = 0
correct_undefined = 0

for record, expected in expected_ratios.items():

    values = list(
        graph.objects(record, ASKO.hasApprovalRatio)
    )

    if expected is None:

        correct = not values

        if correct:
            correct_undefined += 1

    else:

        correct = (
            len(values) == 1
            and isclose(
                float(values[0]),
                float(expected),
                rel_tol=1e-8,
                abs_tol=1e-10,
            )
        )

        if correct:
            correct_defined += 1

    if not correct:

        ratio_errors.append({
            "record": str(record),
            "expected": str(expected),
            "actual": [str(value) for value in values],
        })


# Detect ratios attached to unexpected entities.

unexpected_ratio_subjects = set(
    graph.subjects(ASKO.hasApprovalRatio, None)
) - set(expected_ratios)

for subject in unexpected_ratio_subjects:

    ratio_errors.append({
        "record": str(subject),
        "error": "Unexpected ratio subject",
    })

ratio_passed = not ratio_errors

results.append({
    "name": "ApprovalRatioValues",
    "correct_defined": correct_defined,
    "correct_undefined": correct_undefined,
    "errors": len(ratio_errors),
    "error_examples": ratio_errors[:10],
    "passed": ratio_passed,
})

print(f"Correct defined ratios: {correct_defined}")
print(f"Correct undefined ratios: {correct_undefined}")
print(f"Ratio errors: {len(ratio_errors)}")


# --------------------------------------------------
# 9. Validate inferred object relationships
# --------------------------------------------------

print("\n3. OBJECT PROPERTY VALIDATION")

for prop, expected in expected_relations.items():

    actual = set(
        graph.subject_objects(prop)
    )

    compare_sets(
        str(prop).rsplit("#", 1)[-1],
        expected,
        actual,
    )


# --------------------------------------------------
# 10. Aggregate evaluation results
# --------------------------------------------------

classification_results = [
    result for result in results
    if "true_positives" in result
]

tp = sum(
    result["true_positives"]
    for result in classification_results
)

fp = sum(
    result["false_positives"]
    for result in classification_results
)

fn = sum(
    result["false_negatives"]
    for result in classification_results
)

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

passed = sum(result["passed"] for result in results)

summary = {
    "students": len(students),
    "validation_checks": len(results),
    "passed_checks": passed,
    "failed_checks": len(results) - passed,
    "true_positives": tp,
    "false_positives": fp,
    "false_negatives": fn,
    "micro_precision": precision,
    "micro_recall": recall,
    "micro_f1": f1,
    "results": results,
}

output_path = (
    RESULTS_DIR / "independent_validation.json"
)

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("INDEPENDENT VALIDATION - FINAL RESULTS")
print("=" * 70)

print(f"Checks passed: {passed}/{len(results)}")
print(f"True positives: {tp}")
print(f"False positives: {fp}")
print(f"False negatives: {fn}")

print(f"\nMicro precision: {precision:.4f}")
print(f"Micro recall: {recall:.4f}")
print(f"Micro F1-score: {f1:.4f}")

print(f"\nResults saved to: {output_path}")

assert passed == len(results), (
    "Independent inference validation failed."
)

print("\nIndependent inference validation completed successfully.")
