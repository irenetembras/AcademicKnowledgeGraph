
from pathlib import Path
from decimal import Decimal
import csv

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, RDFS, OWL, XSD


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

ONTOLOGY_DIR = ROOT_DIR / "ontology"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
EXTERNAL_DIR = ROOT_DIR / "data" / "external"

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
AIISO = Namespace("http://purl.org/vocab/aiiso/schema#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")


# --------------------------------------------------
# 2. Load the ontology schema
# --------------------------------------------------

graph = Graph()

graph.parse(
    ONTOLOGY_DIR / "academic_student_schema.owl",
    format="xml",
)

schema_triples = len(graph)

graph.bind("asko", ASKO)
graph.bind("elm", ELM)
graph.bind("aiiso", AIISO)
graph.bind("skos", SKOS)


# --------------------------------------------------
# 3. Load data
# --------------------------------------------------

def read_csv(path):

    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


students = read_csv(
    PROCESSED_DIR / "D0_features.csv"
)

programmes = read_csv(
    EXTERNAL_DIR / "programme_isced_mapping.csv"
)

fields = read_csv(
    EXTERNAL_DIR / "isced_fields.csv"
)

# Prevent target and second-semester data leakage.

assert "Target" not in students[0]

assert not any(
    "2nd sem" in column
    for column in students[0]
)


# --------------------------------------------------
# 4. Helper functions
# --------------------------------------------------

def create_individual(entity, entity_class):

    graph.add((entity, RDF.type, OWL.NamedIndividual))
    graph.add((entity, RDF.type, entity_class))


def add_integer(entity, property_name, value):

    graph.add((
        entity,
        ASKO[property_name],
        Literal(int(value), datatype=XSD.integer),
    ))


def add_decimal(entity, property_name, value):

    graph.add((
        entity,
        ASKO[property_name],
        Literal(Decimal(value), datatype=XSD.decimal),
    ))


def add_boolean(entity, property_name, value):

    assert value in {"0", "1"}

    graph.add((
        entity,
        ASKO[property_name],
        Literal(value == "1", datatype=XSD.boolean),
    ))


# --------------------------------------------------
# 5. Create the ISCED-F concept scheme
# --------------------------------------------------

scheme = ASKO["ISCED_F_2013"]

create_individual(scheme, SKOS.ConceptScheme)

graph.add((
    scheme,
    SKOS.prefLabel,
    Literal("ISCED-F 2013", lang="en"),
))


# --------------------------------------------------
# 6. Create educational field individuals
# --------------------------------------------------

field_entities = {}

for row in fields:

    code = row["isced_code"]

    entity = ASKO[f"isced_{code}"]

    field_entities[code] = entity

    create_individual(entity, SKOS.Concept)

    graph.add((
        entity,
        SKOS.notation,
        Literal(code, datatype=XSD.string),
    ))

    graph.add((
        entity,
        SKOS.prefLabel,
        Literal(row["field_name"], lang="en"),
    ))

    graph.add((entity, SKOS.inScheme, scheme))


# --------------------------------------------------
# 7. Create direct ISCED-F hierarchical relations
# --------------------------------------------------

for row in fields:

    entity = field_entities[row["isced_code"]]
    parent_code = row["parent_code"]

    if parent_code:

        graph.add((
            entity,
            SKOS.broader,
            field_entities[parent_code],
        ))

    else:

        graph.add((
            scheme,
            SKOS.hasTopConcept,
            entity,
        ))


# --------------------------------------------------
# 8. Create academic programme individuals
# --------------------------------------------------

programme_entities = {}

for row in programmes:

    code = row["course_code"]

    entity = ASKO[f"programme_{code}"]

    programme_entities[code] = entity

    create_individual(entity, AIISO.Programme)

    # A programme is also represented as a learning
    # achievement specification for ISCED-F classification.

    graph.add((
        entity,
        RDF.type,
        ELM.LearningAchievementSpecification,
    ))

    graph.add((
        entity,
        AIISO.code,
        Literal(code, datatype=XSD.string),
    ))

    graph.add((
        entity,
        AIISO.name,
        Literal(
            row["programme_name"],
            datatype=XSD.string,
        ),
    ))

    graph.add((
        entity,
        ELM.ISCEDFCode,
        field_entities[row["isced_code"]],
    ))


# --------------------------------------------------
# 9. Create students and academic records
# --------------------------------------------------

student_entities = set()
record_entities = set()

for row in students:

    student_id = row["student_id"]

    student = ASKO[student_id]

    record_id = student_id.replace(
        "student_", "record_", 1
    )

    record = ASKO[record_id]

    student_entities.add(student)
    record_entities.add(record)

    # Assert Person rather than the inferred Student class.
    create_individual(student, ELM.Person)

    create_individual(
        record,
        ASKO.FirstSemesterRecord,
    )

    # Student-programme relationship
    graph.add((
        student,
        ASKO.enrolledIn,
        programme_entities[row["Course"]],
    ))

    # Student-record relationship
    graph.add((
        student,
        ASKO.hasAcademicRecord,
        record,
    ))

    # Personal and admission information
    add_integer(
        student,
        "hasAgeAtEnrollment",
        row["Age at enrollment"],
    )

    add_decimal(
        student,
        "hasAdmissionGrade",
        row["Admission grade"],
    )

    add_decimal(
        student,
        "hasPreviousQualificationGrade",
        row["Previous qualification (grade)"],
    )

    # Financial information
    add_boolean(
        student,
        "hasOutstandingDebt",
        row["Debtor"],
    )

    add_boolean(
        student,
        "hasTuitionFeesUpToDate",
        row["Tuition fees up to date"],
    )

    add_boolean(
        student,
        "hasScholarship",
        row["Scholarship holder"],
    )

    # First-semester academic information
    academic_properties = {
        "hasEnrolledUnits":
            "Curricular units 1st sem (enrolled)",

        "hasApprovedUnits":
            "Curricular units 1st sem (approved)",

        "hasCreditedUnits":
            "Curricular units 1st sem (credited)",

        "hasEvaluations":
            "Curricular units 1st sem (evaluations)",

        "hasUnitsWithoutEvaluations":
            "Curricular units 1st sem (without evaluations)",
    }

    for property_name, column_name in academic_properties.items():

        add_integer(
            record,
            property_name,
            row[column_name],
        )

    # Preserve the original recorded average grade.
    # Zero grades will be interpreted separately
    # during semantic reasoning.

    add_decimal(
        record,
        "hasAverageGrade",
        row["Curricular units 1st sem (grade)"],
    )


# --------------------------------------------------
# 10. Structural validation
# --------------------------------------------------

assert len(student_entities) == len(students)
assert len(record_entities) == len(students)

assert len(programme_entities) == 17
assert len(field_entities) == 30

assert len(set(graph.subjects(
    RDF.type, ELM.Person
))) == 4424

assert len(set(graph.subjects(
    RDF.type, ASKO.FirstSemesterRecord
))) == 4424

for student in student_entities:

    assert len(list(
        graph.objects(student, ASKO.enrolledIn)
    )) == 1

    assert len(list(
        graph.objects(student, ASKO.hasAcademicRecord)
    )) == 1


# Verify that intended inferred facts have not been asserted.

inferred_properties = [
    ASKO.hasApprovalRatio,
    ASKO.studiesEducationalField,
    ASKO.hasAncestorField,
    ASKO.isAcademicRecordOf,
    SKOS.broaderTransitive,
]

for property_uri in inferred_properties:

    assert not any(
        graph.triples((None, property_uri, None))
    ), f"Unexpected asserted inference: {property_uri}"


# --------------------------------------------------
# 11. Save the asserted knowledge graph
# --------------------------------------------------

output_path = (
    ONTOLOGY_DIR / "academic_student_asserted.owl"
)

graph.serialize(
    destination=str(output_path),
    format="xml",
)

# Validate the generated RDF/XML file.

validation_graph = Graph()

validation_graph.parse(
    output_path,
    format="xml",
)

assert len(validation_graph) == len(graph)


# --------------------------------------------------
# 12. Display statistics
# --------------------------------------------------

individuals = set(
    graph.subjects(RDF.type, OWL.NamedIndividual)
)

print("=" * 65)
print("ACADEMIC STUDENT KNOWLEDGE GRAPH - ABOX")
print("=" * 65)

print(f"Students: {len(student_entities)}")
print(f"Academic records: {len(record_entities)}")
print(f"Academic programmes: {len(programme_entities)}")
print(f"ISCED-F concepts: {len(field_entities)}")
print("Concept schemes: 1")

print(f"\nTotal individuals: {len(individuals)}")

print(f"TBox triples: {schema_triples}")
print(f"ABox triples: {len(graph) - schema_triples}")
print(f"Total graph triples: {len(graph)}")

print("\nDirect ISCED-F relationships:")

print(len(list(
    graph.triples((None, SKOS.broader, None))
)))

print("\nAsserted approval ratios: 0")
print("Asserted inferred educational fields: 0")
print("Asserted inverse academic relations: 0")

print(
    f"\nFile size: "
    f"{output_path.stat().st_size / 1024**2:.2f} MB"
)

print(f"Knowledge graph saved to: {output_path}")

print("\nKnowledge graph population completed successfully.")
