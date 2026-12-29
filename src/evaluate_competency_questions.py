
from pathlib import Path
from time import perf_counter
import json

from rdflib import Graph


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"
QUERIES_DIR = ROOT_DIR / "queries"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
QUERIES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load asserted and enriched graphs
# --------------------------------------------------

asserted_graph = Graph()

asserted_graph.parse(
    ONTOLOGY_DIR / "academic_student_asserted.owl",
    format="xml",
)

inferred_graph = Graph()

inferred_graph.parse(
    ONTOLOGY_DIR / "academic_student_inferred.owl",
    format="xml",
)

print("=" * 70)
print("KNOWLEDGE BASE EVALUATION - COMPETENCY QUESTIONS")
print("=" * 70)

print(f"Asserted graph triples: {len(asserted_graph)}")
print(f"Inferred graph triples: {len(inferred_graph)}")


# --------------------------------------------------
# 3. SPARQL prefixes
# --------------------------------------------------

PREFIXES = """
PREFIX asko: <https://example.org/asko#>
PREFIX elm: <http://data.europa.eu/snb/model/elm/>
PREFIX aiiso: <http://purl.org/vocab/aiiso/schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
"""


# --------------------------------------------------
# 4. Define competency questions
# --------------------------------------------------

questions = [
    (
        "CQ1",
        "How many individuals are classified as students?",
        """
        SELECT (COUNT(DISTINCT ?student) AS ?count)
        WHERE {
            ?student a asko:Student .
        }
        """,
        0,
        4424,
    ),
    (
        "CQ2",
        "How many academic records have an inferred approval ratio?",
        """
        SELECT (COUNT(DISTINCT ?record) AS ?count)
        WHERE {
            ?record a asko:FirstSemesterRecord ;
                    asko:hasApprovalRatio ?ratio .
        }
        """,
        0,
        4244,
    ),
    (
        "CQ3",
        "How many records without enrolled units have no materialized approval ratio?",
        """
        SELECT (COUNT(DISTINCT ?record) AS ?count)
        WHERE {
            ?record a asko:FirstSemesterRecord ;
                    asko:hasEnrolledUnits 0 .

            FILTER NOT EXISTS {
                ?record asko:hasApprovalRatio ?ratio .
            }
        }
        """,
        180,
        180,
    ),
    (
        "CQ4",
        "How many students have academic difficulties?",
        """
        SELECT (COUNT(DISTINCT ?student) AS ?count)
        WHERE {
            ?student a asko:AcademicDifficultyStudent .
        }
        """,
        0,
        1751,
    ),
    (
        "CQ5",
        "How many students have recorded financial obligations?",
        """
        SELECT (COUNT(DISTINCT ?student) AS ?count)
        WHERE {
            ?student a asko:FinancialObligationStudent .
        }
        """,
        0,
        785,
    ),
    (
        "CQ6",
        "How many students belong to the combined support profile?",
        """
        SELECT (COUNT(DISTINCT ?student) AS ?count)
        WHERE {
            ?student a asko:CombinedSupportProfile .
        }
        """,
        0,
        475,
    ),
    (
        "CQ7",
        "How many students belong to the scholarship support profile?",
        """
        SELECT (COUNT(DISTINCT ?student) AS ?count)
        WHERE {
            ?student a asko:ScholarshipSupportProfile .
        }
        """,
        0,
        263,
    ),
    (
        "CQ8",
        "How many direct educational field relationships are available?",
        """
        SELECT (COUNT(*) AS ?count)
        WHERE {
            ?student asko:studiesEducationalField ?field .
        }
        """,
        0,
        4424,
    ),
    (
        "CQ9",
        "How many ancestor educational field relationships are available?",
        """
        SELECT (COUNT(*) AS ?count)
        WHERE {
            ?student asko:hasAncestorField ?field .
        }
        """,
        0,
        8248,
    ),
    (
        "CQ10",
        "How many inverse academic relationships are available?",
        """
        SELECT (COUNT(*) AS ?count)
        WHERE {
            ?record asko:isAcademicRecordOf ?student .
        }
        """,
        0,
        4424,
    ),
    (
        "CQ11",
        "How many transitive ISCED-F relationships are available?",
        """
        SELECT (COUNT(*) AS ?count)
        WHERE {
            ?field skos:broaderTransitive ?ancestor .
        }
        """,
        0,
        31,
    ),
]


# --------------------------------------------------
# 5. Query execution helper
# --------------------------------------------------

def execute_count(graph, query):

    start = perf_counter()

    result = list(graph.query(query))

    elapsed = perf_counter() - start

    assert len(result) == 1

    return int(result[0][0]), elapsed


# --------------------------------------------------
# 6. Evaluate competency questions
# --------------------------------------------------

results = []

for (
    question_id,
    description,
    query,
    expected_asserted,
    expected_inferred,
) in questions:

    full_query = PREFIXES + query

    # Preserve the executable SPARQL query.
    query_path = QUERIES_DIR / f"{question_id}.rq"

    query_path.write_text(
        full_query,
        encoding="utf-8",
    )

    asserted_count, asserted_time = execute_count(
        asserted_graph,
        full_query,
    )

    inferred_count, inferred_time = execute_count(
        inferred_graph,
        full_query,
    )

    passed = (
        asserted_count == expected_asserted
        and inferred_count == expected_inferred
    )

    result = {
        "question_id": question_id,
        "question": description,
        "asserted_result": asserted_count,
        "inferred_result": inferred_count,
        "expected_asserted": expected_asserted,
        "expected_inferred": expected_inferred,
        "asserted_query_seconds": asserted_time,
        "inferred_query_seconds": inferred_time,
        "passed": passed,
    }

    results.append(result)

    status = "PASS" if passed else "FAIL"

    print(f"\n[{status}] {question_id}: {description}")
    print(f"  Asserted result: {asserted_count}")
    print(f"  Inferred result: {inferred_count}")
    print(f"  Expected inferred result: {expected_inferred}")
    print(f"  Inferred query time: {inferred_time:.4f} s")


# --------------------------------------------------
# 7. Save evaluation results
# --------------------------------------------------

passed = sum(result["passed"] for result in results)

summary = {
    "total_questions": len(questions),
    "passed_questions": passed,
    "failed_questions": len(questions) - passed,
    "success_rate": passed / len(questions),
    "results": results,
}

output_path = (
    RESULTS_DIR / "competency_questions_results.json"
)

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# --------------------------------------------------
# 8. Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("COMPETENCY QUESTIONS - FINAL RESULTS")
print("=" * 70)

print(f"Questions evaluated: {len(questions)}")
print(f"Questions passed: {passed}")
print(f"Questions failed: {len(questions) - passed}")
print(f"Success rate: {passed / len(questions):.2%}")

print(f"\nSPARQL queries saved to: {QUERIES_DIR}")
print(f"Evaluation results saved to: {output_path}")

assert passed == len(questions), (
    "One or more competency questions failed."
)

print("\nCompetency question evaluation completed successfully.")
