
from pathlib import Path
import json

from rdflib import Graph, Namespace, URIRef, BNode
from rdflib.namespace import RDF, RDFS, OWL
from rdflib.collection import Collection


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology"
RESULTS_DIR = ROOT_DIR / "results" / "ontology_statistics"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ASKO = Namespace("https://example.org/asko#")
SWRL = Namespace("http://www.w3.org/2003/11/swrl#")


# --------------------------------------------------
# 2. Load ontology versions
# --------------------------------------------------

def load_graph(filename):

    graph = Graph()

    graph.parse(
        ONTOLOGY_DIR / filename,
        format="xml",
    )

    return graph


base_schema = load_graph(
    "academic_student_schema.owl"
)

reasoning_schema = load_graph(
    "academic_student_reasoning_schema.owl"
)

asserted_graph = load_graph(
    "academic_student_asserted.owl"
)

inferred_graph = load_graph(
    "academic_student_inferred.owl"
)


# --------------------------------------------------
# 3. Structural statistics
# --------------------------------------------------

def named_entities(graph, entity_type):

    return {
        entity
        for entity in graph.subjects(RDF.type, entity_type)
        if isinstance(entity, URIRef)
    }


def count_predicate(graph, predicate):

    return sum(
        1 for _ in graph.triples(
            (None, predicate, None)
        )
    )


def vocabulary_statistics(graph, entity_type):

    entities = named_entities(graph, entity_type)

    project = {
        entity for entity in entities
        if str(entity).startswith(str(ASKO))
    }

    external = entities - project

    return {
        "total": len(entities),
        "project": len(project),
        "external": len(external),
    }


def structural_statistics(graph):

    return {
        "triples": len(graph),

        "named_classes":
            vocabulary_statistics(graph, OWL.Class),

        "object_properties":
            vocabulary_statistics(
                graph, OWL.ObjectProperty
            ),

        "datatype_properties":
            vocabulary_statistics(
                graph, OWL.DatatypeProperty
            ),

        "annotation_properties":
            vocabulary_statistics(
                graph, OWL.AnnotationProperty
            ),

        "named_individuals":
            len(named_entities(graph, OWL.NamedIndividual)),

        "anonymous_restrictions":
            len(set(
                graph.subjects(RDF.type, OWL.Restriction)
            )),
    }


versions = {
    "base_schema": base_schema,
    "reasoning_schema": reasoning_schema,
    "asserted_graph": asserted_graph,
    "inferred_graph": inferred_graph,
}

structure = {
    name: structural_statistics(graph)
    for name, graph in versions.items()
}


# --------------------------------------------------
# 4. Logical complexity
# --------------------------------------------------

g = reasoning_schema

complexity = {
    "subclass_axioms":
        count_predicate(g, RDFS.subClassOf),

    "equivalent_class_axioms":
        count_predicate(g, OWL.equivalentClass),

    "disjointness_axioms":
        count_predicate(g, OWL.disjointWith),

    "intersection_expressions":
        count_predicate(g, OWL.intersectionOf),

    "union_expressions":
        count_predicate(g, OWL.unionOf),

    "existential_restrictions":
        count_predicate(g, OWL.someValuesFrom),

    "universal_restrictions":
        count_predicate(g, OWL.allValuesFrom),

    "value_restrictions":
        count_predicate(g, OWL.hasValue),

    "datatype_restrictions":
        count_predicate(g, OWL.onDatatype),

    "inverse_property_axioms":
        count_predicate(g, OWL.inverseOf),

    "property_chain_axioms":
        count_predicate(g, OWL.propertyChainAxiom),

    "transitive_properties":
        len(named_entities(g, OWL.TransitiveProperty)),

    "functional_properties":
        len(named_entities(g, OWL.FunctionalProperty)),

    "swrl_rules":
        len(set(g.subjects(RDF.type, SWRL.Imp))),
}


# --------------------------------------------------
# 5. Property chain complexity
# --------------------------------------------------

property_chains = []

for prop, chain in g.subject_objects(
    OWL.propertyChainAxiom
):

    members = list(Collection(g, chain))

    property_chains.append({
        "inferred_property": str(prop),
        "chain": [str(member) for member in members],
        "length": len(members),
    })


# --------------------------------------------------
# 6. SWRL rule complexity
# --------------------------------------------------

rules = []

for rule in g.subjects(RDF.type, SWRL.Imp):

    body = list(
        Collection(g, g.value(rule, SWRL.body))
    )

    head = list(
        Collection(g, g.value(rule, SWRL.head))
    )

    builtin_atoms = sum(
        (atom, RDF.type, SWRL.BuiltinAtom) in g
        for atom in body
    )

    rules.append({
        "rule": str(rule),
        "body_atoms": len(body),
        "head_atoms": len(head),
        "builtin_atoms": builtin_atoms,
    })


# --------------------------------------------------
# 7. Knowledge enrichment
# --------------------------------------------------

with open(
    RESULTS_DIR / "reasoning_statistics.json",
    encoding="utf-8"
) as file:

    reasoning_results = json.load(file)


schema_growth = (
    len(reasoning_schema) - len(base_schema)
)

graph_growth = (
    len(inferred_graph) - len(asserted_graph)
)

class_memberships = reasoning_results[
    "materialized_profile_memberships"
]

data_assertions = reasoning_results[
    "inferred_approval_ratios"
]

object_assertions = sum(
    reasoning_results[key]
    for key in [
        "direct_educational_fields",
        "ancestor_educational_fields",
        "inverse_academic_relationships",
        "transitive_skos_relationships",
    ]
)

materialized_facts = (
    class_memberships
    + data_assertions
    + object_assertions
)

enrichment = {
    "original_triples": len(asserted_graph),
    "final_triples": len(inferred_graph),

    "additional_triples": graph_growth,

    "relative_growth_percent":
        100 * graph_growth / len(asserted_graph),

    "schema_growth": schema_growth,

    "materialized_class_memberships":
        class_memberships,

    "materialized_data_assertions":
        data_assertions,

    "materialized_object_assertions":
        object_assertions,

    "total_selected_materialized_facts":
        materialized_facts,

    "remaining_triple_difference":
        graph_growth - schema_growth - materialized_facts,
}


# --------------------------------------------------
# 8. Inspect graph differences
# --------------------------------------------------

def ground_triples(graph):

    return {
        triple for triple in graph
        if not any(
            isinstance(term, BNode)
            for term in triple
        )
    }


base_ground = ground_triples(base_schema)
schema_ground = ground_triples(reasoning_schema)

asserted_ground = ground_triples(asserted_graph)
inferred_ground = ground_triples(inferred_graph)

new_schema_ground = schema_ground - base_ground

new_graph_ground = inferred_ground - asserted_ground

profile_classes = {
    ASKO[name]
    for name in reasoning_results["profile_counts"]
}

inferred_predicates = {
    ASKO.hasApprovalRatio,
    ASKO.studiesEducationalField,
    ASKO.hasAncestorField,
    ASKO.isAcademicRecordOf,
    URIRef(
        "http://www.w3.org/2004/02/skos/core#broaderTransitive"
    ),
}

selected_facts = {
    (subject, predicate, obj)
    for subject, predicate, obj in new_graph_ground
    if (
        predicate in inferred_predicates
        or (
            predicate == RDF.type
            and obj in profile_classes
            and (
                str(subject).startswith(str(ASKO) + "student_")
                or str(subject).startswith(str(ASKO) + "record_")
            )
        )
    )
}

other_ground = (
    new_graph_ground
    - new_schema_ground
    - selected_facts
)

difference_analysis = {
    "new_ground_triples": len(new_graph_ground),
    "new_ground_schema_triples": len(new_schema_ground),
    "new_ground_selected_facts": len(selected_facts),
    "other_new_ground_triples": len(other_ground),

    "base_schema_blank_node_triples":
        len(base_schema) - len(base_ground),

    "reasoning_schema_blank_node_triples":
        len(reasoning_schema) - len(schema_ground),

    "asserted_graph_blank_node_triples":
        len(asserted_graph) - len(asserted_ground),

    "inferred_graph_blank_node_triples":
        len(inferred_graph) - len(inferred_ground),

    "other_ground_examples": [
        [str(term) for term in triple]
        for triple in sorted(other_ground, key=str)[:20]
    ],
}


# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

results = {
    "structure": structure,
    "logical_complexity": complexity,
    "property_chains": property_chains,
    "swrl_rules": rules,
    "knowledge_enrichment": enrichment,
    "difference_analysis": difference_analysis,
}

output_path = (
    RESULTS_DIR / "structural_evaluation.json"
)

with open(output_path, "w", encoding="utf-8") as file:

    json.dump(results, file, indent=4)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("=" * 70)
print("ONTOLOGY STRUCTURE AND COMPLEXITY EVALUATION")
print("=" * 70)

for name, stats in structure.items():

    print(f"\n{name.upper()}")

    for key, value in stats.items():
        print(f" - {key}: {value}")


print("\n2. LOGICAL COMPLEXITY")

for key, value in complexity.items():
    print(f" - {key}: {value}")


print("\n3. PROPERTY CHAINS")

for chain in property_chains:

    print(f"Property: {chain['inferred_property']}")
    print(f"Length: {chain['length']}")
    print("Chain:", " -> ".join(chain["chain"]))


print("\n4. SWRL RULES")

for rule in rules:

    print(f"Body atoms: {rule['body_atoms']}")
    print(f"Head atoms: {rule['head_atoms']}")
    print(f"Built-in atoms: {rule['builtin_atoms']}")


print("\n5. KNOWLEDGE ENRICHMENT")

for key, value in enrichment.items():

    if isinstance(value, float):
        print(f" - {key}: {value:.4f}")
    else:
        print(f" - {key}: {value}")


print("\n6. GRAPH DIFFERENCE ANALYSIS")

for key, value in difference_analysis.items():
    print(f" - {key}: {value}")


print(f"\nResults saved to: {output_path}")

print("\nStructural evaluation completed successfully.")
