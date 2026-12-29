
from pathlib import Path
from io import BytesIO
from time import perf_counter
from math import isclose
import json

from rdflib import Graph, Namespace
from rdflib.namespace import RDF, OWL

from owlready2 import (
    World,
    Imp,
    sync_reasoner_pellet,
    destroy_entity,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
AIISO = Namespace("http://purl.org/vocab/aiiso/schema#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

ONTOLOGY_IRI = "https://example.org/asko"

BASE_SCHEMA = ONTOLOGY_DIR / "academic_student_schema.owl"

REASONING_SCHEMA = (
    ONTOLOGY_DIR / "academic_student_reasoning_schema.owl"
)

ASSERTED_GRAPH = (
    ONTOLOGY_DIR / "academic_student_asserted.owl"
)

OUTPUT_PATH = (
    ONTOLOGY_DIR / "academic_student_inferred.owl"
)


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def load_world(graph):

    world = World()

    onto = world.get_ontology(
        ONTOLOGY_IRI
    ).load(
        fileobj=BytesIO(
            graph.serialize(
                format="xml",
                encoding="utf-8",
            )
        )
    )

    return world, onto


def run_pellet(onto):

    start = perf_counter()

    with onto:

        sync_reasoner_pellet(
            [onto],
            infer_property_values=True,
            infer_data_property_values=True,
            debug=1,
        )

    return perf_counter() - start


# --------------------------------------------------
# 3. Load the asserted knowledge graph
# --------------------------------------------------

graph = Graph()
graph.parse(ASSERTED_GRAPH, format="xml")

original_triples = len(graph)

students = sorted(
    set(graph.subjects(RDF.type, ELM.Person)),
    key=str,
)

records = sorted(
    set(graph.subjects(
        RDF.type, ASKO.FirstSemesterRecord
    )),
    key=str,
)

fields = sorted(
    set(graph.subjects(RDF.type, SKOS.Concept)),
    key=str,
)

assert len(students) == 4424
assert len(records) == 4424

print("=" * 65)
print("ACADEMIC STUDENT KNOWLEDGE GRAPH REASONING")
print("=" * 65)

print(f"Students: {len(students)}")
print(f"Academic records: {len(records)}")
print(f"Original triples: {original_triples}")


# --------------------------------------------------
# 4. Stage 1: SWRL arithmetic reasoning
# --------------------------------------------------

print("\nSTAGE 1 - SWRL ARITHMETIC REASONING", flush=True)

ratio_graph = Graph()
ratio_graph.parse(BASE_SCHEMA, format="xml")

# Include only the facts required by the arithmetic rule.

required_properties = [
    RDF.type,
    ASKO.hasApprovedUnits,
    ASKO.hasEnrolledUnits,
]

for record in records:

    for prop in required_properties:

        for value in graph.objects(record, prop):

            ratio_graph.add((record, prop, value))


ratio_world, ratio_onto = load_world(ratio_graph)

ratio_asko = ratio_onto.get_namespace(str(ASKO))

with ratio_onto:

    rule = Imp(
        "approval_ratio_rule",
        namespace=ratio_asko,
    )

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
        namespaces=[ratio_asko],
    )

stage1_time = run_pellet(ratio_onto)

ratio_results = ratio_world.as_rdflib_graph()

inferred_ratios = 0
undefined_ratios = 0

for record in records:

    enrolled = int(
        graph.value(record, ASKO.hasEnrolledUnits)
    )

    approved = int(
        graph.value(record, ASKO.hasApprovedUnits)
    )

    values = list(
        ratio_results.objects(
            record,
            ASKO.hasApprovalRatio,
        )
    )

    if enrolled > 0:

        assert len(values) == 1, (
            f"Missing or duplicate ratio: {record}"
        )

        # Validate the inferred value.
        # Python does not generate the semantic feature.

        assert isclose(
            float(values[0]),
            approved / enrolled,
            rel_tol=1e-8,
            abs_tol=1e-10,
        )

        graph.add((
            record,
            ASKO.hasApprovalRatio,
            values[0],
        ))

        inferred_ratios += 1

    else:

        assert not values

        undefined_ratios += 1


ratio_world.close()

assert inferred_ratios == 4244
assert undefined_ratios == 180

print(f"\nInferred approval ratios: {inferred_ratios}")
print(f"Undefined approval ratios: {undefined_ratios}")
print(f"Stage 1 reasoning time: {stage1_time:.3f} seconds")

print("Stage 1 completed successfully.", flush=True)


# --------------------------------------------------
# 5. Stage 2: OWL classification
# --------------------------------------------------

print("\nSTAGE 2 - OWL CLASSIFICATION", flush=True)

graph.parse(REASONING_SCHEMA, format="xml")

pre_classification_triples = len(graph)

world, onto = load_world(graph)

asko = onto.get_namespace(str(ASKO))
skos = onto.get_namespace(str(SKOS))

# The arithmetic results have already been inferred.
# Remove SWRL from this execution world only.

rules = list(onto.rules())

assert len(rules) == 1

for rule in rules:
    destroy_entity(rule)

assert len(list(onto.rules())) == 0

stage2_time = run_pellet(onto)


# --------------------------------------------------
# 6. Check class satisfiability
# --------------------------------------------------

unsatisfiable = [
    cls.iri
    for cls in world.inconsistent_classes()
    if cls.iri.startswith(str(ASKO))
]

assert not unsatisfiable, unsatisfiable

print("\nNo unsatisfiable project classes.")


# --------------------------------------------------
# 7. Materialize inferred class memberships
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

profile_counts = {}


def materialize_profiles(entities, profiles):

    classes = {
        name: asko[name]
        for name in profiles
    }

    for name in profiles:
        profile_counts[name] = 0

    for uri in entities:

        individual = world[str(uri)]

        memberships = set(individual.INDIRECT_is_a)

        for name, cls in classes.items():

            if cls in memberships:

                graph.add((
                    uri,
                    RDF.type,
                    ASKO[name],
                ))

                profile_counts[name] += 1


materialize_profiles(records, record_profiles)
materialize_profiles(students, student_profiles)


# --------------------------------------------------
# 8. Materialize inferred educational relationships
# --------------------------------------------------

from rdflib import URIRef

direct_field_count = 0
ancestor_field_count = 0
inverse_record_count = 0
transitive_relation_count = 0


for student_uri in students:

    student = world[str(student_uri)]

    direct_fields = set(student.studiesEducationalField)
    ancestor_fields = set(student.hasAncestorField)

    programme_uri = graph.value(
        student_uri,
        ASKO.enrolledIn,
    )

    expected_field = graph.value(
        programme_uri,
        ELM.ISCEDFCode,
    )

    actual_fields = {
        URIRef(field.iri)
        for field in direct_fields
    }

    assert actual_fields == {expected_field}

    # Validate the ancestor closure independently.

    expected_ancestors = set(
        graph.transitive_objects(
            expected_field,
            SKOS.broader,
        )
    ) - {expected_field}

    actual_ancestors = {
        URIRef(field.iri)
        for field in ancestor_fields
    }

    assert actual_ancestors == expected_ancestors

    for field_uri in actual_fields:

        graph.add((
            student_uri,
            ASKO.studiesEducationalField,
            field_uri,
        ))

        direct_field_count += 1

    for field_uri in actual_ancestors:

        graph.add((
            student_uri,
            ASKO.hasAncestorField,
            field_uri,
        ))

        ancestor_field_count += 1


# --------------------------------------------------
# 9. Materialize inverse academic relationships
# --------------------------------------------------

for record_uri in records:

    record = world[str(record_uri)]

    inferred_students = {
        URIRef(student.iri)
        for student in asko.isAcademicRecordOf[record]
    }

    expected_students = set(
        graph.subjects(
            ASKO.hasAcademicRecord,
            record_uri,
        )
    )

    assert inferred_students == expected_students
    assert len(inferred_students) == 1

    for student_uri in inferred_students:

        graph.add((
            record_uri,
            ASKO.isAcademicRecordOf,
            student_uri,
        ))

        inverse_record_count += 1


# --------------------------------------------------
# 10. Materialize SKOS transitive relationships
# --------------------------------------------------

for field_uri in fields:

    field = world[str(field_uri)]

    inferred_ancestors = {
        URIRef(ancestor.iri)
        for ancestor in skos.broaderTransitive[field]
    }

    expected_ancestors = set(
        graph.transitive_objects(
            field_uri,
            SKOS.broader,
        )
    ) - {field_uri}

    assert inferred_ancestors == expected_ancestors

    for ancestor_uri in inferred_ancestors:

        graph.add((
            field_uri,
            SKOS.broaderTransitive,
            ancestor_uri,
        ))

        transitive_relation_count += 1


world.close()


# --------------------------------------------------
# 11. Validate inference counts
# --------------------------------------------------

expected_counts = {
    "Student": 4424,
    "NoEnrolledUnitsRecord": 180,
    "NoEvaluationRecord": 169,
    "ZeroApprovalRecord": 538,
    "FullApprovalRecord": 1728,
    "ScholarshipStudent": 1099,
    "FinancialObligationStudent": 785,
    "NoRecordedFinancialObligationStudent": 3639,
}

for name, expected in expected_counts.items():

    actual = profile_counts[name]

    assert actual == expected, (
        f"{name}: expected={expected}, actual={actual}"
    )

assert direct_field_count == len(students)
assert inverse_record_count == len(records)

assert (
    profile_counts["LowApprovalRecord"]
    + profile_counts["ModerateApprovalRecord"]
    + profile_counts["HighApprovalRecord"]
) == inferred_ratios


# --------------------------------------------------
# 12. Save the enriched knowledge graph
# --------------------------------------------------

graph.serialize(
    destination=str(OUTPUT_PATH),
    format="xml",
)

validation_graph = Graph()
validation_graph.parse(OUTPUT_PATH, format="xml")

assert len(validation_graph) == len(graph)


# --------------------------------------------------
# 13. Save reasoning statistics
# --------------------------------------------------

statistics = {
    "students": len(students),
    "academic_records": len(records),
    "original_triples": original_triples,
    "pre_classification_triples": pre_classification_triples,
    "final_triples": len(graph),
    "inferred_approval_ratios": inferred_ratios,
    "undefined_approval_ratios": undefined_ratios,
    "direct_educational_fields": direct_field_count,
    "ancestor_educational_fields": ancestor_field_count,
    "inverse_academic_relationships": inverse_record_count,
    "transitive_skos_relationships": transitive_relation_count,
    "materialized_profile_memberships": sum(
        profile_counts.values()
    ),
    "stage1_reasoning_seconds": stage1_time,
    "stage2_reasoning_seconds": stage2_time,
    "total_reasoning_seconds": stage1_time + stage2_time,
    "profile_counts": profile_counts,
    "unsatisfiable_project_classes": unsatisfiable,
}

statistics_path = RESULTS_DIR / "reasoning_statistics.json"

with open(statistics_path, "w", encoding="utf-8") as file:

    json.dump(
        statistics,
        file,
        indent=4,
    )


# --------------------------------------------------
# 14. Display results
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL REASONING RESULTS")
print("=" * 65)

print(f"Original graph triples: {original_triples}")
print(f"Final graph triples: {len(graph)}")

print(f"\nInferred approval ratios: {inferred_ratios}")
print(f"Undefined approval ratios: {undefined_ratios}")
print(f"Direct educational fields: {direct_field_count}")
print(f"Ancestor educational fields: {ancestor_field_count}")
print(f"Inverse academic relationships: {inverse_record_count}")
print(f"Transitive SKOS relationships: {transitive_relation_count}")

print("\nInferred class memberships:")

for name, count in profile_counts.items():
    print(f" - {name}: {count}")

print(f"\nStage 1 reasoning time: {stage1_time:.3f} seconds")
print(f"Stage 2 reasoning time: {stage2_time:.3f} seconds")

print(
    f"Total reasoning time: "
    f"{stage1_time + stage2_time:.3f} seconds"
)

print(f"\nEnriched knowledge graph: {OUTPUT_PATH}")
print(f"Reasoning statistics: {statistics_path}")

print("\nFull knowledge graph reasoning completed successfully.")
