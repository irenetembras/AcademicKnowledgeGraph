
from pathlib import Path
from io import BytesIO
from time import perf_counter, sleep
from math import isclose
import random
import json
import sys
import subprocess
import tempfile

import psutil

from rdflib import Graph, Namespace
from rdflib.namespace import RDF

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

ONTOLOGY_IRI = "https://example.org/asko"

SAMPLE_SIZES = [100, 250, 500, 1000]
RANDOM_SEED = 42
TIMEOUT_SECONDS = 120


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
            debug=0,
        )

    return perf_counter() - start


# --------------------------------------------------
# 3. Create a reproducible knowledge graph subset
# --------------------------------------------------

def create_subset(sample_size):

    original = Graph()

    original.parse(
        ONTOLOGY_DIR / "academic_student_asserted.owl",
        format="xml",
    )

    students = sorted(
        set(original.subjects(RDF.type, ELM.Person)),
        key=str,
    )

    # Nested random samples with a fixed seed.

    random.Random(RANDOM_SEED).shuffle(students)

    selected_students = set(
        students[:sample_size]
    )

    selected_records = {
        original.value(student, ASKO.hasAcademicRecord)
        for student in selected_students
    }

    all_records = set(
        original.subjects(
            RDF.type,
            ASKO.FirstSemesterRecord,
        )
    )

    excluded = (
        (set(students) - selected_students)
        | (all_records - selected_records)
    )

    subset = Graph()

    # Retain shared educational background knowledge
    # and remove only non-selected student records.

    for subject, predicate, obj in original:

        if subject not in excluded and obj not in excluded:

            subset.add((subject, predicate, obj))

    assert len(selected_students) == sample_size
    assert len(selected_records) == sample_size

    return subset, selected_students, selected_records


# --------------------------------------------------
# 4. Benchmark worker
# --------------------------------------------------

def benchmark(sample_size, output_path):

    graph, students, records = create_subset(
        sample_size
    )

    asserted_triples = len(graph)

    print(
        f"\nStudents: {sample_size}",
        flush=True,
    )

    print(
        f"Asserted triples: {asserted_triples}",
        flush=True,
    )

    # Stage 1: SWRL arithmetic reasoning

    print("Running SWRL reasoning...", flush=True)

    ratio_graph = Graph()

    ratio_graph.parse(
        ONTOLOGY_DIR / "academic_student_schema.owl",
        format="xml",
    )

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

            assert len(values) == 1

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

    ratio_world.close()

    print(
        f"SWRL reasoning: {stage1_time:.3f}s",
        flush=True,
    )

    # Stage 2: OWL classification

    print("Running OWL classification...", flush=True)

    graph.parse(
        ONTOLOGY_DIR
        / "academic_student_reasoning_schema.owl",
        format="xml",
    )

    world, onto = load_world(graph)

    asko = onto.get_namespace(str(ASKO))

    for rule in list(onto.rules()):
        destroy_entity(rule)

    stage2_time = run_pellet(onto)

    unsatisfiable = [
        cls.iri
        for cls in world.inconsistent_classes()
        if cls.iri.startswith(str(ASKO))
    ]

    assert not unsatisfiable

    # Verify student classification.

    for student_uri in students:

        student = world[str(student_uri)]

        assert asko.Student in student.INDIRECT_is_a

        assert len(
            student.studiesEducationalField
        ) == 1

    world.close()

    result = {
        "students": sample_size,
        "academic_records": len(records),
        "asserted_triples": asserted_triples,
        "inferred_ratios": inferred_ratios,
        "stage1_seconds": stage1_time,
        "stage2_seconds": stage2_time,
        "total_reasoning_seconds":
            stage1_time + stage2_time,
        "status": "completed",
    }

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(result, file, indent=4)

    print(
        f"OWL classification: {stage2_time:.3f}s",
        flush=True,
    )


# --------------------------------------------------
# 5. Process monitoring
# --------------------------------------------------

def process_tree_memory(pid):

    try:

        root = psutil.Process(pid)

        processes = [
            root,
            *root.children(recursive=True),
        ]

    except psutil.NoSuchProcess:

        return 0

    total = 0

    for process in processes:

        try:
            total += process.memory_info().rss

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
        ):
            pass

    return total / 1024**2


def stop_process_tree(pid):

    try:

        root = psutil.Process(pid)

        children = root.children(recursive=True)

        for child in reversed(children):

            try:
                child.kill()

            except psutil.NoSuchProcess:
                pass

        root.kill()

    except psutil.NoSuchProcess:

        pass


# --------------------------------------------------
# 6. Run a monitored benchmark
# --------------------------------------------------

def monitored_benchmark(sample_size):

    with tempfile.TemporaryDirectory() as directory:

        output_path = Path(directory) / "result.json"

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(sample_size),
            str(output_path),
        ]

        start = perf_counter()

        process = subprocess.Popen(command)

        peak_memory = 0
        timed_out = False

        while process.poll() is None:

            peak_memory = max(
                peak_memory,
                process_tree_memory(process.pid),
            )

            if perf_counter() - start >= TIMEOUT_SECONDS:

                timed_out = True

                stop_process_tree(process.pid)

                process.wait()

                break

            sleep(0.5)

        elapsed = perf_counter() - start

        if timed_out:

            result = {
                "students": sample_size,
                "status": "timeout",
                "timeout_seconds": TIMEOUT_SECONDS,
                "total_reasoning_seconds": None,
            }

        elif process.returncode == 0 and output_path.exists():

            with open(output_path, encoding="utf-8") as file:

                result = json.load(file)

        else:

            result = {
                "students": sample_size,
                "status": "failed",
                "return_code": process.returncode,
                "total_reasoning_seconds": None,
            }

        result["peak_sampled_rss_mb"] = peak_memory

        result["wall_clock_seconds"] = elapsed

        print(
            f"Status: {result['status']}",
            flush=True,
        )

        print(
            f"Peak sampled memory: {peak_memory:.2f} MB",
            flush=True,
        )

        print(
            f"Wall-clock time: {elapsed:.3f}s",
            flush=True,
        )

        return result


# --------------------------------------------------
# 7. Main scalability experiment
# --------------------------------------------------

def main():

    print("=" * 70)
    print("KNOWLEDGE BASE SCALABILITY EVALUATION")
    print("=" * 70)

    results = []

    for sample_size in SAMPLE_SIZES:

        print("\n" + "-" * 70)
        print(f"BENCHMARK: {sample_size} STUDENTS")
        print("-" * 70)

        result = monitored_benchmark(sample_size)

        results.append(result)

    # Reuse the previously completed full-scale experiment.

    with open(
        RESULTS_DIR / "reasoning_statistics.json",
        encoding="utf-8",
    ) as file:

        full = json.load(file)

    results.append({
        "students": full["students"],
        "academic_records": full["academic_records"],
        "asserted_triples": full["original_triples"],
        "inferred_ratios": full["inferred_approval_ratios"],
        "stage1_seconds": full["stage1_reasoning_seconds"],
        "stage2_seconds": full["stage2_reasoning_seconds"],
        "total_reasoning_seconds":
            full["total_reasoning_seconds"],
        "peak_sampled_rss_mb": None,
        "status": "completed",
        "source": "previous_full_graph_execution",
    })

    summary = {
        "random_seed": RANDOM_SEED,
        "timeout_seconds": TIMEOUT_SECONDS,
        "results": results,
    }

    output_path = (
        RESULTS_DIR / "scalability_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("SCALABILITY - FINAL RESULTS")
    print("=" * 70)

    for result in results:

        seconds = result["total_reasoning_seconds"]

        time_label = (
            f"{seconds:.3f}s"
            if seconds is not None
            else result["status"].upper()
        )

        print(
            f"Students: {result['students']:>5} | "
            f"Time: {time_label}"
        )

    print(f"\nResults saved to: {output_path}")

    print("\nScalability evaluation completed.")


# --------------------------------------------------
# 8. Entry point
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "--worker":

        benchmark(
            int(sys.argv[2]),
            Path(sys.argv[3]),
        )

    else:

        main()
