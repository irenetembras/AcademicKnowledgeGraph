
from pathlib import Path
from io import BytesIO

from rdflib import Graph, Namespace, BNode, Literal
from rdflib.collection import Collection
from rdflib.namespace import RDF, RDFS, OWL, XSD

from owlready2 import World, Imp


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"

ASKO = Namespace("https://example.org/asko#")
ELM = Namespace("http://data.europa.eu/snb/model/elm/")
AIISO = Namespace("http://purl.org/vocab/aiiso/schema#")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

graph = Graph()

graph.parse(
    ONTOLOGY_DIR / "academic_student_schema.owl",
    format="xml",
)

initial_triples = len(graph)

graph.bind("asko", ASKO)
graph.bind("elm", ELM)
graph.bind("aiiso", AIISO)
graph.bind("skos", SKOS)


# --------------------------------------------------
# 2. OWL expression helpers
# --------------------------------------------------

def rdf_list(items):

    node = BNode()
    Collection(graph, node, list(items))

    return node


def intersection(*expressions):

    node = BNode()

    graph.add((node, RDF.type, OWL.Class))

    graph.add((
        node,
        OWL.intersectionOf,
        rdf_list(expressions),
    ))

    return node


def union(*expressions):

    node = BNode()

    graph.add((node, RDF.type, OWL.Class))

    graph.add((
        node,
        OWL.unionOf,
        rdf_list(expressions),
    ))

    return node


def some(property_uri, filler):

    node = BNode()

    graph.add((node, RDF.type, OWL.Restriction))
    graph.add((node, OWL.onProperty, property_uri))
    graph.add((node, OWL.someValuesFrom, filler))

    return node


def has_value(property_uri, value, datatype):

    node = BNode()

    graph.add((node, RDF.type, OWL.Restriction))
    graph.add((node, OWL.onProperty, property_uri))

    graph.add((
        node,
        OWL.hasValue,
        Literal(value, datatype=datatype),
    ))

    return node


def datatype_restriction(datatype, **facets):

    node = BNode()

    graph.add((node, RDF.type, RDFS.Datatype))
    graph.add((node, OWL.onDatatype, datatype))

    restrictions = []

    for facet, value in facets.items():

        restriction = BNode()

        graph.add((
            restriction,
            XSD[facet],
            Literal(value, datatype=datatype),
        ))

        restrictions.append(restriction)

    graph.add((
        node,
        OWL.withRestrictions,
        rdf_list(restrictions),
    ))

    return node


def numeric_condition(property_uri, datatype, **facets):

    return some(
        property_uri,
        datatype_restriction(datatype, **facets),
    )


defined_classes = []


def define_class(name, parent, expression):

    entity = ASKO[name]

    graph.add((entity, RDF.type, OWL.Class))
    graph.add((entity, RDFS.subClassOf, parent))
    graph.add((entity, OWL.equivalentClass, expression))
    graph.add((entity, RDFS.label, Literal(name)))

    defined_classes.append(entity)

    return entity


# --------------------------------------------------
# 3. Student definition
# --------------------------------------------------

define_class(
    "Student",
    ELM.Person,
    intersection(
        ELM.Person,
        some(
            ASKO.enrolledIn,
            AIISO.Programme,
        ),
    ),
)


# --------------------------------------------------
# 4. Inverse properties
# --------------------------------------------------

graph.add((
    ASKO.hasAcademicRecord,
    OWL.inverseOf,
    ASKO.isAcademicRecordOf,
))


# --------------------------------------------------
# 5. Property chains
# --------------------------------------------------

graph.add((
    ASKO.studiesEducationalField,
    OWL.propertyChainAxiom,
    rdf_list([
        ASKO.enrolledIn,
        ELM.ISCEDFCode,
    ]),
))

graph.add((
    ASKO.hasAncestorField,
    OWL.propertyChainAxiom,
    rdf_list([
        ASKO.studiesEducationalField,
        SKOS.broaderTransitive,
    ]),
))


# --------------------------------------------------
# 6. Academic record profiles
# --------------------------------------------------

define_class(
    "NoEnrolledUnitsRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        has_value(
            ASKO.hasEnrolledUnits,
            0,
            XSD.integer,
        ),
    ),
)


define_class(
    "NoEvaluationRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasEnrolledUnits,
            XSD.integer,
            minExclusive=0,
        ),
        has_value(
            ASKO.hasEvaluations,
            0,
            XSD.integer,
        ),
    ),
)


define_class(
    "ZeroApprovalRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasEnrolledUnits,
            XSD.integer,
            minExclusive=0,
        ),
        has_value(
            ASKO.hasApprovedUnits,
            0,
            XSD.integer,
        ),
    ),
)


define_class(
    "LowApprovalRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasApprovalRatio,
            XSD.decimal,
            minInclusive="0",
            maxExclusive="0.5",
        ),
    ),
)


define_class(
    "ModerateApprovalRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasApprovalRatio,
            XSD.decimal,
            minInclusive="0.5",
            maxExclusive="0.8",
        ),
    ),
)


define_class(
    "HighApprovalRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasApprovalRatio,
            XSD.decimal,
            minInclusive="0.8",
            maxInclusive="1",
        ),
    ),
)


define_class(
    "FullApprovalRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        has_value(
            ASKO.hasApprovalRatio,
            "1.0",
            XSD.decimal,
        ),
    ),
)


define_class(
    "LowPositiveGradeRecord",
    ASKO.FirstSemesterRecord,
    intersection(
        ASKO.FirstSemesterRecord,
        numeric_condition(
            ASKO.hasApprovedUnits,
            XSD.integer,
            minExclusive=0,
        ),
        numeric_condition(
            ASKO.hasAverageGrade,
            XSD.decimal,
            minExclusive="0",
            maxExclusive="12",
        ),
    ),
)


# --------------------------------------------------
# 7. Academic student profiles
# --------------------------------------------------

define_class(
    "AcademicDifficultyStudent",
    ASKO.Student,
    intersection(
        ASKO.Student,
        some(
            ASKO.hasAcademicRecord,
            union(
                ASKO.LowApprovalRecord,
                ASKO.NoEvaluationRecord,
                ASKO.LowPositiveGradeRecord,
            ),
        ),
    ),
)


define_class(
    "HighPerformanceStudent",
    ASKO.Student,
    intersection(
        ASKO.Student,
        some(
            ASKO.hasAcademicRecord,
            intersection(
                ASKO.HighApprovalRecord,
                numeric_condition(
                    ASKO.hasAverageGrade,
                    XSD.decimal,
                    minInclusive="14",
                ),
            ),
        ),
    ),
)


# --------------------------------------------------
# 8. Financial student profiles
# --------------------------------------------------

define_class(
    "FinancialObligationStudent",
    ASKO.Student,
    intersection(
        ASKO.Student,
        union(
            has_value(
                ASKO.hasOutstandingDebt,
                True,
                XSD.boolean,
            ),
            has_value(
                ASKO.hasTuitionFeesUpToDate,
                False,
                XSD.boolean,
            ),
        ),
    ),
)


define_class(
    "NoRecordedFinancialObligationStudent",
    ASKO.Student,
    intersection(
        ASKO.Student,
        has_value(
            ASKO.hasOutstandingDebt,
            False,
            XSD.boolean,
        ),
        has_value(
            ASKO.hasTuitionFeesUpToDate,
            True,
            XSD.boolean,
        ),
    ),
)


define_class(
    "ScholarshipStudent",
    ASKO.Student,
    intersection(
        ASKO.Student,
        has_value(
            ASKO.hasScholarship,
            True,
            XSD.boolean,
        ),
    ),
)


# --------------------------------------------------
# 9. Combined student profiles
# --------------------------------------------------

define_class(
    "CombinedSupportProfile",
    ASKO.Student,
    intersection(
        ASKO.AcademicDifficultyStudent,
        ASKO.FinancialObligationStudent,
    ),
)


define_class(
    "ScholarshipSupportProfile",
    ASKO.Student,
    intersection(
        ASKO.AcademicDifficultyStudent,
        ASKO.ScholarshipStudent,
    ),
)


# --------------------------------------------------
# 10. Disjointness axioms
# --------------------------------------------------

disjoint_pairs = [
    (
        ASKO.LowApprovalRecord,
        ASKO.ModerateApprovalRecord,
    ),
    (
        ASKO.LowApprovalRecord,
        ASKO.HighApprovalRecord,
    ),
    (
        ASKO.ModerateApprovalRecord,
        ASKO.HighApprovalRecord,
    ),
    (
        ASKO.NoEnrolledUnitsRecord,
        ASKO.ZeroApprovalRecord,
    ),
    (
        ASKO.NoEnrolledUnitsRecord,
        ASKO.NoEvaluationRecord,
    ),
    (
        ASKO.FinancialObligationStudent,
        ASKO.NoRecordedFinancialObligationStudent,
    ),
    (
        ASKO.Student,
        ASKO.SemesterRecord,
    ),
]

for first, second in disjoint_pairs:

    graph.add((
        first,
        OWL.disjointWith,
        second,
    ))


# --------------------------------------------------
# 11. Load the OWL schema into Owlready2
# --------------------------------------------------

world = World()

serialized = graph.serialize(
    format="xml",
    encoding="utf-8",
)

with BytesIO(serialized) as file:

    onto = world.get_ontology(
        "https://example.org/asko"
    ).load(fileobj=file)

asko = onto.get_namespace(
    "https://example.org/asko#"
)


# --------------------------------------------------
# 12. Add the validated SWRL rule
# --------------------------------------------------

with onto:

    rule = Imp(
        "approval_ratio_rule",
        namespace=asko,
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
        namespaces=[asko],
    )


# --------------------------------------------------
# 13. Save and validate the reasoning schema
# --------------------------------------------------

output_path = (
    ONTOLOGY_DIR / "academic_student_reasoning_schema.owl"
)

onto.save(
    file=str(output_path),
    format="rdfxml",
)

world.close()

validation_graph = Graph()

validation_graph.parse(
    output_path,
    format="xml",
)

SWRL = Namespace(
    "http://www.w3.org/2003/11/swrl#"
)

assert len(list(
    validation_graph.triples(
        (None, OWL.equivalentClass, None)
    )
)) == len(defined_classes)

assert len(list(
    validation_graph.triples(
        (None, OWL.propertyChainAxiom, None)
    )
)) == 2

assert len(list(
    validation_graph.subjects(
        RDF.type, SWRL.Imp
    )
)) == 1

# Load the original schema to identify inherited disjointness axioms.
original_schema = Graph()

original_schema.parse(
    Path(__file__).resolve().parents[1]
    / "ontology"
    / "academic_student_schema.owl",
    format="xml",
)

# Collect original and final disjointness axioms.
original_disjoint = set(
    original_schema.triples(
        (None, OWL.disjointWith, None)
    )
)

final_disjoint = set(
    validation_graph.triples(
        (None, OWL.disjointWith, None)
    )
)

# Identify newly introduced disjointness axioms.
new_disjoint = final_disjoint - original_disjoint

print(f"Inherited disjointness axioms: {len(original_disjoint)}")
print(f"New disjointness axioms: {len(new_disjoint)}")
print(f"Total disjointness axioms: {len(final_disjoint)}")
print(f"Expected new axioms: {len(disjoint_pairs)}")

assert original_disjoint.issubset(final_disjoint)
assert len(new_disjoint) == len(disjoint_pairs)

# --------------------------------------------------
# 14. Display results
# --------------------------------------------------

print("=" * 65)
print("ACADEMIC STUDENT REASONING SCHEMA")
print("=" * 65)

print(f"Initial schema triples: {initial_triples}")
print(f"Reasoning schema triples: {len(validation_graph)}")

print(f"\nEquivalent class definitions: {len(defined_classes)}")
print(f"New profile classes: {len(defined_classes) - 1}")
print(f"Disjointness axioms: {len(disjoint_pairs)}")
print("Project inverse property axioms: 1")
print("Property chains: 2")
print("SWRL rules: 1")

print("\nDefined classes:")

for entity in defined_classes:

    print(f" - {str(entity).split('#')[-1]}")

print("\nGenerated file:")
print(output_path)

print("\nReasoning schema construction completed successfully.")
