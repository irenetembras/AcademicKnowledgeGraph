
from pathlib import Path
from math import isclose

from owlready2 import World, Imp, sync_reasoner_pellet


ROOT_DIR = Path(__file__).resolve().parents[1]
SCHEMA_PATH = (
    ROOT_DIR / "ontology" / "academic_student_schema.owl"
)

# Create an isolated ontology world
world = World()

with open(SCHEMA_PATH, "rb") as file:
    onto = world.get_ontology(
        "https://example.org/asko"
    ).load(fileobj=file)

asko = onto.get_namespace(
    "https://example.org/asko#"
)


# --------------------------------------------------
# 1. Define the SWRL rule
# --------------------------------------------------

with onto:

    rule = Imp("approval_ratio_rule", namespace=asko)

    rule.set_as_rule(
        """
        FirstSemesterRecord(?r),
        hasApprovedUnits(?r, ?a),
        hasEnrolledUnits(?r, ?e),
        greaterThan(?e, 0),
        divide(?ratio, ?a, ?e)
        ->
        hasApprovalRatio(?r, ?ratio)
        """,
        namespaces=[asko],
    )


# --------------------------------------------------
# 2. Define controlled test cases
# --------------------------------------------------

test_cases = [
    ("low_approval", 6, 2, 2 / 6),
    ("moderate_approval", 6, 3, 0.5),
    ("high_approval", 5, 4, 0.8),
    ("full_approval", 6, 6, 1.0),
    ("zero_approval", 6, 0, 0.0),
    ("no_enrollment", 0, 0, None),
    ("unknown_approved", 6, None, None),
    ("unknown_enrolled", None, 2, None),
]

records = {}

with onto:

    for name, enrolled, approved, expected in test_cases:

        record = asko.FirstSemesterRecord(
            name,
            namespace=asko,
        )

        if enrolled is not None:
            record.hasEnrolledUnits = enrolled

        if approved is not None:
            record.hasApprovedUnits = approved

        records[name] = record


# --------------------------------------------------
# 3. Inspect the ontology before reasoning
# --------------------------------------------------

print("=" * 65)
print("SWRL REASONING TEST")
print("=" * 65)

print("\nRule:")
print(rule)

print("\nBefore reasoning:")

for name, record in records.items():

    print(f"{name}: {record.hasApprovalRatio}")

    assert record.hasApprovalRatio is None


# --------------------------------------------------
# 4. Execute the reasoner
# --------------------------------------------------

print("\nRunning Pellet...\n")

with onto:

    sync_reasoner_pellet(
        [onto],
        infer_property_values=True,
        infer_data_property_values=True,
        debug=1,
    )


# --------------------------------------------------
# 5. Validate inferred data property values
# --------------------------------------------------

print("\n" + "=" * 65)
print("INFERENCE RESULTS")
print("=" * 65)

passed = 0

for name, enrolled, approved, expected in test_cases:

    record = records[name]
    inferred = record.hasApprovalRatio

    if expected is None:

        success = inferred is None

    else:

        success = (
            inferred is not None
            and isclose(
                float(inferred),
                expected,
                rel_tol=1e-8,
                abs_tol=1e-10,
            )
        )

    status = "PASS" if success else "FAIL"

    print(
        f"{name}: "
        f"expected={expected}, "
        f"inferred={inferred} "
        f"[{status}]"
    )

    passed += int(success)


print(f"\nTests passed: {passed}/{len(test_cases)}")

assert passed == len(test_cases), (
    "One or more SWRL inference tests failed."
)

print("\nSWRL reasoning test completed successfully.")

world.close()
