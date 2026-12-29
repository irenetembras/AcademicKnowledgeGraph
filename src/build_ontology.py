
from pathlib import Path

from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, RDFS, OWL, XSD


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"
EXTERNAL_DIR = ONTOLOGY_DIR / "external"

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
AIISO = Namespace("http://purl.org/vocab/aiiso/schema#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

ONTOLOGY_IRI = URIRef("https://example.org/asko")


# --------------------------------------------------
# 2. Load external ontologies
# --------------------------------------------------

external = Graph()

external.parse(EXTERNAL_DIR / "aiiso.rdf", format="xml")
external.parse(EXTERNAL_DIR / "skos.rdf", format="xml")
external.parse(EXTERNAL_DIR / "ELM.ttl", format="turtle")
external.parse(EXTERNAL_DIR / "ELM-external.ttl", format="turtle")

print(f"External source triples: {len(external)}")


# --------------------------------------------------
# 3. Initialize the working ontology
# --------------------------------------------------

graph = Graph()

graph.bind("asko", ASKO)
graph.bind("elm", ELM)
graph.bind("aiiso", AIISO)
graph.bind("skos", SKOS)
graph.bind("owl", OWL)
graph.bind("rdfs", RDFS)
graph.bind("xsd", XSD)


# --------------------------------------------------
# 4. Select external classes and properties
# --------------------------------------------------

external_classes = [
    ELM.Person,
    ELM.Agent,
    ELM.Specification,
    ELM.LearningAchievementSpecification,
    AIISO.Programme,
    AIISO.KnowledgeGrouping,
    SKOS.Concept,
    SKOS.ConceptScheme,
]

external_object_properties = [
    ELM.ISCEDFCode,
    SKOS.semanticRelation,
    SKOS.broader,
    SKOS.broaderTransitive,
    SKOS.inScheme,
    SKOS.hasTopConcept,
    SKOS.topConceptOf,
]

external_data_properties = [
    AIISO.code,
    AIISO.name,
    SKOS.notation,
]

external_annotation_properties = [
    SKOS.prefLabel,
]

selected_terms = set(
    external_classes
    + external_object_properties
    + external_data_properties
    + external_annotation_properties
)

# Verify that every selected term exists in the source files.

for term in selected_terms:
    assert any(external.triples((term, None, None))), (
        f"External term not found: {term}"
    )

# Add OWL-compatible declarations.

for entity in external_classes:
    graph.add((entity, RDF.type, OWL.Class))

for entity in external_object_properties:
    graph.add((entity, RDF.type, OWL.ObjectProperty))

for entity in external_data_properties:
    graph.add((entity, RDF.type, OWL.DatatypeProperty))

for entity in external_annotation_properties:
    graph.add((entity, RDF.type, OWL.AnnotationProperty))


# --------------------------------------------------
# 5. Preserve selected external axioms
# --------------------------------------------------

logical_predicates = {
    RDFS.subClassOf,
    RDFS.subPropertyOf,
    RDFS.domain,
    RDFS.range,
    OWL.inverseOf,
    OWL.equivalentClass,
    OWL.equivalentProperty,
    OWL.disjointWith,
}

for entity in selected_terms:

    for predicate, value in external.predicate_objects(entity):

        # Preserve named axioms within the selected vocabulary.

        if predicate in logical_predicates:

            if isinstance(value, URIRef) and (
                value in selected_terms
                or str(value).startswith(str(XSD))
            ):
                graph.add((entity, predicate, value))

        # Preserve descriptive annotations.

        elif predicate in {RDFS.label, RDFS.comment}:

            if isinstance(value, Literal):
                graph.add((entity, predicate, value))

        # Preserve relevant property characteristics.

        elif predicate == RDF.type and value == OWL.TransitiveProperty:
            graph.add((entity, predicate, value))


# Preserve the essential SKOS hierarchical semantics.

graph.add((
    SKOS.broader,
    RDFS.subPropertyOf,
    SKOS.broaderTransitive,
))

graph.add((
    SKOS.broaderTransitive,
    RDF.type,
    OWL.TransitiveProperty,
))

# AIISO declares these terms as generic RDF properties.
# Their string ranges justify their use as OWL datatype
# properties in this project's working vocabulary.

graph.add((AIISO.code, RDFS.range, XSD.string))
graph.add((AIISO.name, RDFS.range, XSD.string))

external_subset_size = len(graph)

graph.serialize(
    destination=str(ONTOLOGY_DIR / "reused_vocabulary.ttl"),
    format="turtle",
)


# --------------------------------------------------
# 6. Define the project ontology
# --------------------------------------------------

graph.add((ONTOLOGY_IRI, RDF.type, OWL.Ontology))

graph.add((
    ONTOLOGY_IRI,
    RDFS.label,
    Literal("Academic Student Knowledge Ontology", lang="en"),
))


# --------------------------------------------------
# 7. Helper functions
# --------------------------------------------------

def create_class(name, parent, description):

    entity = ASKO[name]

    graph.add((entity, RDF.type, OWL.Class))
    graph.add((entity, RDFS.subClassOf, parent))
    graph.add((entity, RDFS.label, Literal(name)))
    graph.add((entity, RDFS.comment, Literal(description, lang="en")))

    return entity


def create_object_property(name, domain, range_class):

    entity = ASKO[name]

    graph.add((entity, RDF.type, OWL.ObjectProperty))
    graph.add((entity, RDFS.domain, domain))
    graph.add((entity, RDFS.range, range_class))
    graph.add((entity, RDFS.label, Literal(name)))

    return entity


def create_data_property(name, domain, datatype, functional=True):

    entity = ASKO[name]

    graph.add((entity, RDF.type, OWL.DatatypeProperty))
    graph.add((entity, RDFS.domain, domain))
    graph.add((entity, RDFS.range, datatype))
    graph.add((entity, RDFS.label, Literal(name)))

    if functional:
        graph.add((entity, RDF.type, OWL.FunctionalProperty))

    return entity


# --------------------------------------------------
# 8. Define project-specific classes
# --------------------------------------------------

create_class(
    "Student",
    ELM.Person,
    "A person enrolled in an academic programme.",
)

create_class(
    "SemesterRecord",
    OWL.Thing,
    "An aggregate record of academic performance during a semester.",
)

create_class(
    "FirstSemesterRecord",
    ASKO.SemesterRecord,
    "An academic record corresponding to the first semester.",
)


# --------------------------------------------------
# 9. Define object properties
# --------------------------------------------------

create_object_property(
    "enrolledIn",
    ELM.Person,
    AIISO.Programme,
)

create_object_property(
    "hasAcademicRecord",
    ASKO.Student,
    ASKO.SemesterRecord,
)

create_object_property(
    "isAcademicRecordOf",
    ASKO.SemesterRecord,
    ASKO.Student,
)

create_object_property(
    "studiesEducationalField",
    ASKO.Student,
    SKOS.Concept,
)

create_object_property(
    "hasAncestorField",
    ASKO.Student,
    SKOS.Concept,
)


# --------------------------------------------------
# 10. Define academic data properties
# --------------------------------------------------

academic_integer_properties = [
    "hasEnrolledUnits",
    "hasApprovedUnits",
    "hasCreditedUnits",
    "hasEvaluations",
    "hasUnitsWithoutEvaluations",
]

for name in academic_integer_properties:

    create_data_property(
        name,
        ASKO.SemesterRecord,
        XSD.integer,
    )

create_data_property(
    "hasAverageGrade",
    ASKO.SemesterRecord,
    XSD.decimal,
)

create_data_property(
    "hasApprovalRatio",
    ASKO.SemesterRecord,
    XSD.decimal,
)


# --------------------------------------------------
# 11. Define student data properties
# --------------------------------------------------

create_data_property(
    "hasAgeAtEnrollment",
    ASKO.Student,
    XSD.integer,
)

create_data_property(
    "hasAdmissionGrade",
    ASKO.Student,
    XSD.decimal,
)

create_data_property(
    "hasPreviousQualificationGrade",
    ASKO.Student,
    XSD.decimal,
)

financial_properties = [
    "hasOutstandingDebt",
    "hasTuitionFeesUpToDate",
    "hasScholarship",
]

for name in financial_properties:

    create_data_property(
        name,
        ASKO.Student,
        XSD.boolean,
    )


# --------------------------------------------------
# 12. Validate the ontology structure
# --------------------------------------------------

assert (ASKO.Student, RDFS.subClassOf, ELM.Person) in graph

assert (
    ASKO.FirstSemesterRecord,
    RDFS.subClassOf,
    ASKO.SemesterRecord,
) in graph

assert (
    ELM.ISCEDFCode,
    RDF.type,
    OWL.ObjectProperty,
) in graph

assert (
    SKOS.broaderTransitive,
    RDF.type,
    OWL.TransitiveProperty,
) in graph

assert len(list(graph.triples((None, OWL.imports, None)))) == 0


# --------------------------------------------------
# 13. Save the ontology
# --------------------------------------------------

output_path = ONTOLOGY_DIR / "academic_student_schema.owl"

graph.serialize(
    destination=str(output_path),
    format="xml",
)

# Verify that the generated file can be parsed.

validation_graph = Graph()
validation_graph.parse(output_path, format="xml")

assert len(validation_graph) == len(graph)


# --------------------------------------------------
# 14. Display ontology statistics
# --------------------------------------------------

def project_entities(entity_type):

    return {
        entity
        for entity in graph.subjects(RDF.type, entity_type)
        if str(entity).startswith(str(ASKO))
    }


print("\n" + "=" * 65)
print("ACADEMIC STUDENT ONTOLOGY - TBOX")
print("=" * 65)

print(f"Selected external terms: {len(selected_terms)}")
print(f"External vocabulary triples: {external_subset_size}")
print(f"Total ontology triples: {len(graph)}")

print(f"Project classes: {len(project_entities(OWL.Class))}")

print(
    f"Project object properties: "
    f"{len(project_entities(OWL.ObjectProperty))}"
)

print(
    f"Project datatype properties: "
    f"{len(project_entities(OWL.DatatypeProperty))}"
)

print("\nGenerated files:")
print(" - ontology/reused_vocabulary.ttl")
print(" - ontology/academic_student_schema.owl")

print("\nOntology schema construction completed successfully.")
