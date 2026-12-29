
from pathlib import Path
import json

import pandas as pd

from rdflib import Graph, Namespace
from rdflib.namespace import RDF


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
ONTOLOGY_DIR = ROOT_DIR / "ontology"

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
SKOS = Namespace(
    "http://www.w3.org/2004/02/skos/core#"
)

ID_COLUMN = "student_id"


# --------------------------------------------------
# 2. Load baseline dataset and metadata
# --------------------------------------------------

D0 = pd.read_csv(
    DATA_DIR / "D0_features.csv",
    dtype={ID_COLUMN: str},
)

with open(
    DATA_DIR / "feature_metadata.json",
    encoding="utf-8",
) as file:

    baseline_metadata = json.load(file)

baseline_categorical = baseline_metadata[
    "categorical_features"
]

baseline_numerical = baseline_metadata[
    "numerical_features"
]

assert len(D0) == 4424
assert D0.shape[1] == 31
assert D0[ID_COLUMN].is_unique
assert "Target" not in D0.columns

assert set(baseline_categorical + baseline_numerical) == (
    set(D0.columns) - {ID_COLUMN}
)


# --------------------------------------------------
# 3. Load asserted and enriched graphs
# --------------------------------------------------

asserted = Graph()

asserted.parse(
    ONTOLOGY_DIR / "academic_student_asserted.owl",
    format="xml",
)

inferred = Graph()

inferred.parse(
    ONTOLOGY_DIR / "academic_student_inferred.owl",
    format="xml",
)

print("=" * 70)
print("SEMANTIC FEATURE EXTRACTION")
print("=" * 70)

print(f"Baseline students: {len(D0)}")
print(f"Asserted triples: {len(asserted)}")
print(f"Inferred triples: {len(inferred)}")


# --------------------------------------------------
# 4. Define semantic feature vocabulary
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
    "AcademicDifficultyStudent",
    "HighPerformanceStudent",
    "FinancialObligationStudent",
    "NoRecordedFinancialObligationStudent",
    "ScholarshipStudent",
    "CombinedSupportProfile",
    "ScholarshipSupportProfile",
]

explicit_features = [
    "kg_isced_field",
]

inferred_categorical = [
    "kg_isced_broad",
    "kg_isced_narrow",
]

inferred_numerical = [
    "kg_approval_ratio",
] + [
    f"kg_{name}"
    for name in record_profiles + student_profiles
]


# --------------------------------------------------
# 5. Graph extraction helpers
# --------------------------------------------------

def unique_value(graph, subject, predicate):

    values = list(
        graph.objects(subject, predicate)
    )

    assert len(values) == 1, (
        f"Expected exactly one value: "
        f"{subject}, {predicate}, {values}"
    )

    return values[0]


def get_field_code(graph, field):

    return str(
        unique_value(
            graph,
            field,
            SKOS.notation,
        )
    )


def materialized_membership(
    graph,
    individual,
    profile,
):

    # 1 indicates a materialized membership.
    # 0 indicates that membership was not materialized.
    # It does not represent logical negation under OWA.

    return int(
        (individual, RDF.type, ASKO[profile])
        in graph
    )


# --------------------------------------------------
# 6. Extract semantic features
# --------------------------------------------------

semantic_rows = []

for student_id in D0[ID_COLUMN]:

    student = ASKO[student_id]

    record = unique_value(
        asserted,
        student,
        ASKO.hasAcademicRecord,
    )

    programme = unique_value(
        asserted,
        student,
        ASKO.enrolledIn,
    )

    # D1: Explicit background knowledge.
    # Retrieve the educational field through the
    # asserted programme-to-ISCED relationship.

    explicit_field = unique_value(
        asserted,
        programme,
        ELM.ISCEDFCode,
    )

    explicit_code = get_field_code(
        asserted,
        explicit_field,
    )

    # D2: Retrieve materialized semantic relationships.

    inferred_field = unique_value(
        inferred,
        student,
        ASKO.studiesEducationalField,
    )

    assert inferred_field == explicit_field

    ancestors = set(
        inferred.objects(
            student,
            ASKO.hasAncestorField,
        )
    )

    educational_fields = {
        inferred_field,
        *ancestors,
    }

    field_codes = {
        get_field_code(inferred, field)
        for field in educational_fields
    }

    broad_codes = {
        code for code in field_codes
        if len(code) == 2
    }

    narrow_codes = {
        code for code in field_codes
        if len(code) == 3
    }

    assert len(broad_codes) == 1
    assert len(narrow_codes) == 1

    # Retrieve the SWRL-inferred approval ratio.

    ratio_values = list(
        inferred.objects(
            record,
            ASKO.hasApprovalRatio,
        )
    )

    assert len(ratio_values) <= 1

    ratio = (
        float(ratio_values[0])
        if ratio_values
        else float("nan")
    )

    row = {
        ID_COLUMN: student_id,

        "kg_isced_field": explicit_code,

        "kg_isced_broad": next(iter(broad_codes)),

        "kg_isced_narrow": next(iter(narrow_codes)),

        "kg_approval_ratio": ratio,
    }

    # Retrieve OWL-inferred academic record profiles.

    for profile in record_profiles:

        row[f"kg_{profile}"] = (
            materialized_membership(
                inferred,
                record,
                profile,
            )
        )

    # Retrieve OWL-inferred student profiles.

    for profile in student_profiles:

        row[f"kg_{profile}"] = (
            materialized_membership(
                inferred,
                student,
                profile,
            )
        )

    semantic_rows.append(row)


semantic = pd.DataFrame(semantic_rows)

assert semantic[ID_COLUMN].is_unique
assert len(semantic) == len(D0)


# --------------------------------------------------
# 7. Construct experimental datasets
# --------------------------------------------------

D1 = D0.merge(
    semantic[[ID_COLUMN] + explicit_features],
    on=ID_COLUMN,
    how="left",
    validate="one_to_one",
    sort=False,
)

D2 = D0.merge(
    semantic,
    on=ID_COLUMN,
    how="left",
    validate="one_to_one",
    sort=False,
)

D3 = semantic.copy()

datasets = {
    "D0": D0,
    "D1": D1,
    "D2": D2,
    "D3": D3,
}


# --------------------------------------------------
# 8. Dataset validation
# --------------------------------------------------

expected_predictors = {
    "D0": 30,
    "D1": 31,
    "D2": 49,
    "D3": 19,
}

print("\nDATASET VALIDATION")

for name, dataset in datasets.items():

    assert len(dataset) == 4424

    assert dataset[ID_COLUMN].equals(
        D0[ID_COLUMN]
    )

    assert dataset.columns.is_unique
    assert dataset[ID_COLUMN].is_unique
    assert "Target" not in dataset.columns

    predictors = dataset.shape[1] - 1

    assert predictors == expected_predictors[name]

    print(
        f"[PASS] {name}: "
        f"{len(dataset)} students, "
        f"{predictors} predictors"
    )

assert semantic["kg_approval_ratio"].notna().sum() == 4244
assert semantic["kg_approval_ratio"].isna().sum() == 180

assert semantic.drop(
    columns=["kg_approval_ratio"]
).isna().sum().sum() == 0

assert semantic[
    "kg_ApprovalRatio"
].isna().sum() == 180 if "kg_ApprovalRatio" in semantic else True

# Validate selected semantic profile totals.

expected_counts = {
    "kg_NoEnrolledUnitsRecord": 180,
    "kg_AcademicDifficultyStudent": 1751,
    "kg_HighPerformanceStudent": 589,
    "kg_FinancialObligationStudent": 785,
    "kg_CombinedSupportProfile": 475,
    "kg_ScholarshipSupportProfile": 263,
}

for column, expected in expected_counts.items():

    actual = int(semantic[column].sum())

    assert actual == expected

    print(f"[PASS] {column}: {actual}")


# --------------------------------------------------
# 9. Save experimental datasets
# --------------------------------------------------

for name in ["D1", "D2", "D3"]:

    path = DATA_DIR / f"{name}_features.csv"

    datasets[name].to_csv(
        path,
        index=False,
    )

    print(f"Saved: {path.name}")


# --------------------------------------------------
# 10. Save feature metadata
# --------------------------------------------------

metadata = {
    "identifier": ID_COLUMN,

    "missing_ratio_policy": (
        "Preserve undefined ratios as missing values. "
        "Imputation must be fitted within each "
        "training fold during machine learning."
    ),

    "semantic_membership_policy": (
        "1 denotes a materialized membership; "
        "0 denotes absence of materialized membership, "
        "not logical negation under OWA."
    ),

    "datasets": {
        "D0": {
            "file": "D0_features.csv",
            "categorical_features":
                baseline_categorical,
            "numerical_features":
                baseline_numerical,
        },

        "D1": {
            "file": "D1_features.csv",
            "categorical_features":
                baseline_categorical
                + explicit_features,
            "numerical_features":
                baseline_numerical,
        },

        "D2": {
            "file": "D2_features.csv",
            "categorical_features":
                baseline_categorical
                + explicit_features
                + inferred_categorical,
            "numerical_features":
                baseline_numerical
                + inferred_numerical,
        },

        "D3": {
            "file": "D3_features.csv",
            "categorical_features":
                explicit_features
                + inferred_categorical,
            "numerical_features":
                inferred_numerical,
        },
    },
}

for name, info in metadata["datasets"].items():

    info["number_of_students"] = len(
        datasets[name]
    )

    info["number_of_predictors"] = (
        datasets[name].shape[1] - 1
    )


metadata_path = (
    DATA_DIR / "semantic_feature_metadata.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8",
) as file:

    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("SEMANTIC FEATURE EXTRACTION - FINAL RESULTS")
print("=" * 70)

for name, dataset in datasets.items():

    print(
        f"{name}: "
        f"{len(dataset)} students, "
        f"{dataset.shape[1] - 1} predictors"
    )

print("\nDefined approval ratios: 4244")
print("Undefined approval ratios: 180")

print("\nMetadata saved to:", metadata_path)

print("\nSemantic feature extraction completed successfully.")
