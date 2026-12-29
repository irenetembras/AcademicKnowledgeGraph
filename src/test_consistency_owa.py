
from pathlib import Path
from io import BytesIO
from time import perf_counter
import json

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, OWL, XSD

from owlready2 import (
    World,
    sync_reasoner_pellet,
    destroy_entity,
    OwlReadyInconsistentOntologyError,
)


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ASKO = Namespace("https://example.org/asko#")

ONTOLOGY_IRI = "https://example.org/asko"


# --------------------------------------------------
# 2. Load ontology schemas
# --------------------------------------------------

base_schema = Graph()

base_schema.parse(
    ONTOLOGY_DIR / "academic_student_schema.owl",
    format="xml",
)

reasoning_schema = Graph()

reasoning_schema.parse(
    ONTOLOGY_DIR / "academic_student_reasoning_schema.owl",
    format="xml",
)

# Identify original triples not present in the extended schema.

missing_schema_triples = set(base_schema) - set(reasoning_schema)

print("=" * 70)
print("SCHEMA DIFFERENCE DIAGNOSTICS")
print("=" * 70)

print(
    f"Original schema triples absent from reasoning schema: "
    f"{len(missing_schema_triples)}"
)

for triple in sorted(missing_schema_triples, key=str):

    print(" | ".join(term.n3() for term in triple))


# Use the same combined schema as the full reasoning pipeline.

schema = base_schema + reasoning_schema

results = []


# --------------------------------------------------
# 3. Isolated reasoning helper
# --------------------------------------------------

def evaluate_case(
    name,
    assertions,
    expected_consistent=True,
    expected_profiles=None,
    non_entailed_profiles=None,
):

    graph = Graph()

    for triple in schema:
        graph.add(triple)

    for triple in assertions:
        graph.add(triple)

    world = World()

    start = perf_counter()

    actual_consistent = True

    profile_checks = {}

    try:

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

        asko = onto.get_namespace(str(ASKO))

        # Reproduce the OWL classification stage.
        # Arithmetic SWRL was evaluated separately.

        for rule in list(onto.rules()):
            destroy_entity(rule)

        with onto:

            sync_reasoner_pellet(
                [onto],
                debug=0,
            )

        if expected_profiles or non_entailed_profiles:

            individual = asko.test_student

            memberships = set(individual.INDIRECT_is_a)

            for profile in expected_profiles or []:

                profile_checks[f"entailed_{profile}"] = (
                    asko[profile] in memberships
                )

            for profile in non_entailed_profiles or []:

                profile_checks[f"not_entailed_{profile}"] = (
                    asko[profile] not in memberships
                )

    except OwlReadyInconsistentOntologyError:

        actual_consistent = False

    finally:

        elapsed = perf_counter() - start

        world.close()

    passed = (
        actual_consistent == expected_consistent
        and all(profile_checks.values())
    )

    result = {
        "test": name,
        "expected_consistent": expected_consistent,
        "actual_consistent": actual_consistent,
        "profile_checks": profile_checks,
        "reasoning_seconds": elapsed,
        "passed": passed,
    }

    results.append(result)

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}: "
        f"expected_consistent={expected_consistent}, "
        f"actual_consistent={actual_consistent}, "
        f"time={elapsed:.3f}s",
        flush=True,
    )

    for check, value in profile_checks.items():
        print(f"  {check}: {value}")


# --------------------------------------------------
# 4. Open World Assumption tests
# --------------------------------------------------

print("\n" + "=" * 70)
print("1. OPEN WORLD ASSUMPTION TESTS")
print("=" * 70)

student = ASKO.test_student

common_assertions = [
    (student, RDF.type, OWL.NamedIndividual),
    (student, RDF.type, ASKO.Student),

    (
        student,
        ASKO.hasTuitionFeesUpToDate,
        Literal(True, datatype=XSD.boolean),
    ),
]


# Case 1: Missing debt information.

evaluate_case(
    name="Unknown debt status",
    assertions=common_assertions,
    expected_consistent=True,
    non_entailed_profiles=[
        "FinancialObligationStudent",
        "NoRecordedFinancialObligationStudent",
    ],
)


# Case 2: Explicitly positive debt information.

evaluate_case(
    name="Explicit debt",
    assertions=common_assertions + [
        (
            student,
            ASKO.hasOutstandingDebt,
            Literal(True, datatype=XSD.boolean),
        ),
    ],
    expected_consistent=True,
    expected_profiles=[
        "FinancialObligationStudent",
    ],
    non_entailed_profiles=[
        "NoRecordedFinancialObligationStudent",
    ],
)


# Case 3: Explicitly negative debt information.

evaluate_case(
    name="Explicit absence of debt",
    assertions=common_assertions + [
        (
            student,
            ASKO.hasOutstandingDebt,
            Literal(False, datatype=XSD.boolean),
        ),
    ],
    expected_consistent=True,
    expected_profiles=[
        "NoRecordedFinancialObligationStudent",
    ],
    non_entailed_profiles=[
        "FinancialObligationStudent",
    ],
)


# --------------------------------------------------
# 5. Disjointness tests
# --------------------------------------------------

print("\n" + "=" * 70)
print("2. DISJOINTNESS TESTS")
print("=" * 70)

disjoint_pairs = sorted(
    {
        (left, right)
        for left, right in schema.subject_objects(
            OWL.disjointWith
        )
        if (
            str(left).startswith(str(ASKO))
            and str(right).startswith(str(ASKO))
        )
    },
    key=str,
)

assert len(disjoint_pairs) == 7

for index, (left, right) in enumerate(
    disjoint_pairs,
    start=1,
):

    individual = ASKO[f"contradictory_individual_{index}"]

    left_name = str(left).rsplit("#", 1)[-1]
    right_name = str(right).rsplit("#", 1)[-1]

    evaluate_case(
        name=f"Disjointness: {left_name} AND {right_name}",
        assertions=[
            (individual, RDF.type, OWL.NamedIndividual),
            (individual, RDF.type, left),
            (individual, RDF.type, right),
        ],
        expected_consistent=False,
    )


# --------------------------------------------------
# 6. Functional property contradiction
# --------------------------------------------------

print("\n" + "=" * 70)
print("3. FUNCTIONAL PROPERTY TEST")
print("=" * 70)

evaluate_case(
    name="Contradictory debt values",
    assertions=common_assertions + [
        (
            student,
            ASKO.hasOutstandingDebt,
            Literal(True, datatype=XSD.boolean),
        ),
        (
            student,
            ASKO.hasOutstandingDebt,
            Literal(False, datatype=XSD.boolean),
        ),
    ],
    expected_consistent=False,
)


# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

passed = sum(result["passed"] for result in results)

summary = {
    "total_tests": len(results),
    "passed_tests": passed,
    "failed_tests": len(results) - passed,

    "original_schema_triples_absent_from_reasoning_schema": [
        [term.n3() for term in triple]
        for triple in sorted(missing_schema_triples, key=str)
    ],

    "total_execution_seconds": sum(
        result["reasoning_seconds"]
        for result in results
    ),

    "results": results,
}

output_path = RESULTS_DIR / "consistency_owa_results.json"

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(summary, file, indent=4)


# --------------------------------------------------
# 8. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("CONSISTENCY AND OWA - FINAL RESULTS")
print("=" * 70)

print(f"Tests passed: {passed}/{len(results)}")
print(f"Tests failed: {len(results) - passed}")

print(
    f"Total execution time: "
    f"{summary['total_execution_seconds']:.3f} seconds"
)

print(f"\nResults saved to: {output_path}")

assert passed == len(results), (
    "One or more consistency or OWA tests failed."
)

print("\nConsistency and OWA evaluation completed successfully.")
