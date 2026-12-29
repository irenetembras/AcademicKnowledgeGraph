
from pathlib import Path
from io import BytesIO
from decimal import Decimal
from math import isclose
from time import perf_counter

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, OWL, XSD

from owlready2 import World, sync_reasoner_pellet


ROOT_DIR = Path(__file__).resolve().parents[1]

SCHEMA_PATH = (
    ROOT_DIR
    / "ontology"
    / "academic_student_reasoning_schema.owl"
)

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
AIISO = Namespace("http://purl.org/vocab/aiiso/schema#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")


# --------------------------------------------------
# 1. Load reasoning schema
# --------------------------------------------------

graph = Graph()
graph.parse(SCHEMA_PATH, format="xml")


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def create_individual(entity, entity_class):

    graph.add((entity, RDF.type, OWL.NamedIndividual))
    graph.add((entity, RDF.type, entity_class))


def add_value(entity, property_uri, value, datatype):

    if value is not None:

        graph.add((
            entity,
            property_uri,
            Literal(value, datatype=datatype),
        ))


# --------------------------------------------------
# 3. Create educational background knowledge
# --------------------------------------------------

programme = ASKO.test_programme

detailed_field = ASKO.test_field_0913
narrow_field = ASKO.test_field_091
broad_field = ASKO.test_field_09

create_individual(programme, AIISO.Programme)

graph.add((
    programme,
    RDF.type,
    ELM.LearningAchievementSpecification,
))

for field in [
    detailed_field,
    narrow_field,
    broad_field,
]:
    create_individual(field, SKOS.Concept)

graph.add((
    programme,
    ELM.ISCEDFCode,
    detailed_field,
))

graph.add((
    detailed_field,
    SKOS.broader,
    narrow_field,
))

graph.add((
    narrow_field,
    SKOS.broader,
    broad_field,
))


# --------------------------------------------------
# 4. Controlled student test cases
# --------------------------------------------------

# name, enrolled, approved, evaluations, grade,
# debt, tuition_up_to_date, scholarship

cases = [
    (
        "low", 6, 2, 6, 11,
        True, True, True
    ),
    (
        "moderate", 6, 3, 6, 13,
        False, True, False
    ),
    (
        "high", 5, 4, 5, 15,
        False, True, False
    ),
    (
        "full", 6, 6, 6, 16,
        False, True, False
    ),
    (
        "zero", 6, 0, 0, 0,
        None, True, None
    ),
    (
        "no_enrollment", 0, 0, 0, 0,
        False, True, False
    ),
    (
        "unknown", 6, None, None, None,
        None, None, None
    ),
]


# --------------------------------------------------
# 5. Populate synthetic ABox
# --------------------------------------------------

for (
    name,
    enrolled,
    approved,
    evaluations,
    grade,
    debt,
    tuition,
    scholarship,
) in cases:

    student = ASKO[f"test_student_{name}"]
    record = ASKO[f"test_record_{name}"]

    create_individual(student, ELM.Person)
    create_individual(record, ASKO.FirstSemesterRecord)

    graph.add((
        student,
        ASKO.enrolledIn,
        programme,
    ))

    graph.add((
        student,
        ASKO.hasAcademicRecord,
        record,
    ))

    add_value(
        record,
        ASKO.hasEnrolledUnits,
        enrolled,
        XSD.integer,
    )

    add_value(
        record,
        ASKO.hasApprovedUnits,
        approved,
        XSD.integer,
    )

    add_value(
        record,
        ASKO.hasEvaluations,
        evaluations,
        XSD.integer,
    )

    add_value(
        record,
        ASKO.hasAverageGrade,
        Decimal(str(grade)) if grade is not None else None,
        XSD.decimal,
    )

    add_value(
        student,
        ASKO.hasOutstandingDebt,
        debt,
        XSD.boolean,
    )

    add_value(
        student,
        ASKO.hasTuitionFeesUpToDate,
        tuition,
        XSD.boolean,
    )

    add_value(
        student,
        ASKO.hasScholarship,
        scholarship,
        XSD.boolean,
    )


# --------------------------------------------------
# 6. Verify that inferred facts are not asserted
# --------------------------------------------------

for prop in [
    ASKO.hasApprovalRatio,
    ASKO.studiesEducationalField,
    ASKO.hasAncestorField,
    ASKO.isAcademicRecordOf,
    SKOS.broaderTransitive,
]:

    assert not any(
        graph.triples((None, prop, None))
    )


# --------------------------------------------------
# 6.1. Stage 1: SWRL arithmetic reasoning
# --------------------------------------------------

from owlready2 import Imp, destroy_entity

base_schema_path = (
    ROOT_DIR
    / "ontology"
    / "academic_student_schema.owl"
)

ratio_graph = Graph()

ratio_graph.parse(
    base_schema_path,
    format="xml",
)

# Copy the synthetic ABox without the extended OWL axioms.

for subject, predicate, obj in graph:

    if str(subject).startswith(str(ASKO) + "test_"):

        ratio_graph.add((subject, predicate, obj))


ratio_world = World()

ratio_onto = ratio_world.get_ontology(
    "https://example.org/asko"
).load(
    fileobj=BytesIO(
        ratio_graph.serialize(
            format="xml",
            encoding="utf-8",
        )
    )
)

ratio_asko = ratio_onto.get_namespace(str(ASKO))

with ratio_onto:

    ratio_rule = Imp(
        "approval_ratio_rule",
        namespace=ratio_asko,
    )

    ratio_rule.set_as_rule(
        """
        FirstSemesterRecord(?r),
        hasApprovedUnits(?r, ?a),
        hasEnrolledUnits(?r, ?e),
        greaterThan(?e, 0),
        divide(?ratio, ?a, ?e)
        ->
        hasApprovalRatio(?r, ?ratio)
        """,
        namespaces=[ratio_asko],
    )


print("\nSTAGE 1 - SWRL ARITHMETIC REASONING")

stage1_start = perf_counter()

with ratio_onto:

    sync_reasoner_pellet(
        [ratio_onto],
        infer_property_values=True,
        infer_data_property_values=True,
        debug=1,
    )

stage1_elapsed = perf_counter() - stage1_start

# Retrieve the inferred RDF literals.

inferred_graph = ratio_world.as_rdflib_graph()

transferred_ratios = 0

for name, enrolled, approved, *_ in cases:

    record_uri = ASKO[f"test_record_{name}"]

    values = list(
        inferred_graph.objects(
            record_uri,
            ASKO.hasApprovalRatio,
        )
    )

    print(f"{name}: {values}")

    if enrolled is not None and enrolled > 0 and approved is not None:

        assert len(values) == 1

        assert isclose(
            float(values[0]),
            approved / enrolled,
            rel_tol=1e-8,
            abs_tol=1e-10,
        )

        # Transfer the actual inferred fact.
        graph.add((
            record_uri,
            ASKO.hasApprovalRatio,
            values[0],
        ))

        transferred_ratios += 1

    else:

        assert not values


assert transferred_ratios == 5

print(f"\nTransferred inferred ratios: {transferred_ratios}")
print(f"Stage 1 reasoning time: {stage1_elapsed:.3f} seconds")

ratio_world.close()

print("\nStage 1 completed successfully.")

# --------------------------------------------------
# 7. Load ontology into Owlready2
# --------------------------------------------------

world = World()

serialized = graph.serialize(
    format="xml",
    encoding="utf-8",
)

onto = world.get_ontology(
    "https://example.org/asko"
).load(
    fileobj=BytesIO(serialized)
)

asko = onto.get_namespace(str(ASKO))

# Stage 2 uses the materialized SWRL results.
# Remove the rule only from this execution world.

for rule in list(onto.rules()):
    destroy_entity(rule)

assert len(list(onto.rules())) == 0

print("\nSTAGE 2 - OWL CLASSIFICATION")


# --------------------------------------------------
# 8. Execute integrated reasoning
# --------------------------------------------------

print("=" * 65)
print("INTEGRATED OWL AND SWRL REASONING TEST")
print("=" * 65)

print(f"Synthetic students: {len(cases)}")
print(f"Triples before reasoning: {len(graph)}")

start = perf_counter()

with onto:

    sync_reasoner_pellet(
        [onto],
        infer_property_values=True,
        infer_data_property_values=True,
        debug=1,
    )

elapsed = perf_counter() - start

print(f"\nReasoning time: {elapsed:.3f} seconds")


# --------------------------------------------------
# 9. Test helpers
# --------------------------------------------------

results = []


def check(description, condition):

    success = bool(condition)

    results.append(success)

    status = "PASS" if success else "FAIL"

    print(f"[{status}] {description}")


def student_of(name):
    return asko[f"test_student_{name}"]


def record_of(name):
    return asko[f"test_record_{name}"]


def belongs_to(entity, class_name):

    return asko[class_name] in entity.INDIRECT_is_a


# --------------------------------------------------
# 10. Consistency and class satisfiability
# --------------------------------------------------

print("\n1. CONSISTENCY")

unsatisfiable = [
    cls for cls in world.inconsistent_classes()
    if cls.iri.startswith(str(ASKO))
]

check(
    "No unsatisfiable project classes",
    not unsatisfiable,
)

if unsatisfiable:
    print("Unsatisfiable classes:", unsatisfiable)


# --------------------------------------------------
# 11. Student classification
# --------------------------------------------------

print("\n2. STUDENT CLASSIFICATION")

for name, *_ in cases:

    check(
        f"{name}: inferred Student membership",
        belongs_to(student_of(name), "Student"),
    )


# --------------------------------------------------
# 12. Arithmetic SWRL inference
# --------------------------------------------------

print("\n3. APPROVAL RATIOS")

expected_ratios = {
    "low": 2 / 6,
    "moderate": 0.5,
    "high": 0.8,
    "full": 1.0,
    "zero": 0.0,
    "no_enrollment": None,
    "unknown": None,
}

for name, expected in expected_ratios.items():

    actual = record_of(name).hasApprovalRatio

    if expected is None:

        success = actual is None

    else:

        success = (
            actual is not None
            and isclose(
                float(actual),
                expected,
                rel_tol=1e-8,
                abs_tol=1e-10,
            )
        )

    check(
        f"{name}: expected={expected}, inferred={actual}",
        success,
    )


# --------------------------------------------------
# 13. Academic record profiles
# --------------------------------------------------

print("\n4. ACADEMIC RECORD PROFILES")

expected_record_profiles = {
    "low": [
        "LowApprovalRecord",
        "LowPositiveGradeRecord",
    ],
    "moderate": [
        "ModerateApprovalRecord",
    ],
    "high": [
        "HighApprovalRecord",
    ],
    "full": [
        "HighApprovalRecord",
        "FullApprovalRecord",
    ],
    "zero": [
        "NoEvaluationRecord",
        "ZeroApprovalRecord",
        "LowApprovalRecord",
    ],
    "no_enrollment": [
        "NoEnrolledUnitsRecord",
    ],
}

for name, profiles in expected_record_profiles.items():

    for profile in profiles:

        check(
            f"{name}: {profile}",
            belongs_to(record_of(name), profile),
        )


# --------------------------------------------------
# 14. Student profiles
# --------------------------------------------------

print("\n5. STUDENT PROFILES")

expected_student_profiles = {
    "low": [
        "AcademicDifficultyStudent",
        "FinancialObligationStudent",
        "ScholarshipStudent",
        "CombinedSupportProfile",
        "ScholarshipSupportProfile",
    ],
    "moderate": [
        "NoRecordedFinancialObligationStudent",
    ],
    "high": [
        "HighPerformanceStudent",
        "NoRecordedFinancialObligationStudent",
    ],
    "full": [
        "HighPerformanceStudent",
    ],
    "zero": [
        "AcademicDifficultyStudent",
    ],
}

for name, profiles in expected_student_profiles.items():

    for profile in profiles:

        check(
            f"{name}: {profile}",
            belongs_to(student_of(name), profile),
        )


# --------------------------------------------------
# 15. Property chains and transitivity
# --------------------------------------------------

print("\n6. EDUCATIONAL FIELD REASONING")

for name, *_ in cases:

    student = student_of(name)

    direct_fields = set(
        student.studiesEducationalField
    )

    ancestor_fields = set(
        student.hasAncestorField
    )

    check(
        f"{name}: direct educational field",
        asko.test_field_0913 in direct_fields,
    )

    check(
        f"{name}: narrow ancestor field",
        asko.test_field_091 in ancestor_fields,
    )

    check(
        f"{name}: broad ancestor field",
        asko.test_field_09 in ancestor_fields,
    )


# --------------------------------------------------
# 16. Inverse property
# --------------------------------------------------

print("\n7. INVERSE RELATIONSHIPS")

for name, *_ in cases:

    student = student_of(name)
    record = record_of(name)

    check(
        f"{name}: inverse academic record relationship",
        student in asko.isAcademicRecordOf[record],
    )


# --------------------------------------------------
# 17. Open World Assumption
# --------------------------------------------------

print("\n8. OPEN WORLD ASSUMPTION")

unknown_student = student_of("unknown")
unknown_record = record_of("unknown")

for profile in [
    "LowApprovalRecord",
    "ModerateApprovalRecord",
    "HighApprovalRecord",
    "ZeroApprovalRecord",
    "NoEvaluationRecord",
]:

    check(
        f"unknown: {profile} not entailed",
        not belongs_to(unknown_record, profile),
    )

for profile in [
    "AcademicDifficultyStudent",
    "HighPerformanceStudent",
    "FinancialObligationStudent",
    "NoRecordedFinancialObligationStudent",
    "CombinedSupportProfile",
]:

    check(
        f"unknown: {profile} not entailed",
        not belongs_to(unknown_student, profile),
    )

check(
    "No enrollment: LowApprovalRecord not entailed",
    not belongs_to(
        record_of("no_enrollment"),
        "LowApprovalRecord",
    ),
)

check(
    "Unknown debt: absence of obligations not entailed",
    not belongs_to(
        student_of("zero"),
        "NoRecordedFinancialObligationStudent",
    ),
)


# --------------------------------------------------
# 18. Final summary
# --------------------------------------------------

passed = sum(results)
total = len(results)

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(f"Tests passed: {passed}/{total}")
print(f"Tests failed: {total - passed}")
print(f"Reasoning time: {elapsed:.3f} seconds")

world.close()

assert passed == total, (
    "One or more integrated reasoning tests failed."
)

print("\nIntegrated reasoning validation completed successfully.")
