
from pathlib import Path
import re

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL


ROOT_DIR = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT_DIR / "ontology" / "external"
OUTPUT_DIR = ROOT_DIR / "results" / "ontology_statistics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ONTOLOGIES = {
    "AIISO": ("aiiso.rdf", "xml"),
    "SKOS": ("skos.rdf", "xml"),
    "ELM": ("ELM.ttl", "turtle"),
    "ELM External": ("ELM-external.ttl", "turtle"),
}

KEYWORDS = [
    "student",
    "learner",
    "person",
    "programme",
    "course",
    "institution",
    "education",
    "learning",
    "qualification",
    "assessment",
    "achievement",
    "grade",
    "credit",
    "enrol",
    "semester",
    "field",
    "subject",
    "scholarship",
    "financial",
    "broader",
    "concept",
    "notation",
]


def local_name(uri):
    return re.split(r"[/#]", str(uri))[-1]


def named_entities(graph, entity_type):
    return {
        entity
        for entity in graph.subjects(RDF.type, entity_type)
        if isinstance(entity, URIRef)
    }


def describe_entity(graph, entity):
    name = local_name(entity)

    domains = [
        local_name(value)
        for value in graph.objects(entity, RDFS.domain)
        if isinstance(value, URIRef)
    ]

    ranges = [
        local_name(value)
        for value in graph.objects(entity, RDFS.range)
        if isinstance(value, URIRef)
    ]

    description = f"{name} | {entity}"

    if domains:
        description += f" | Domain: {', '.join(domains)}"

    if ranges:
        description += f" | Range: {', '.join(ranges)}"

    return description


report = []

for ontology_name, (filename, file_format) in ONTOLOGIES.items():

    graph = Graph()
    graph.parse(ONTOLOGY_DIR / filename, format=file_format)

    classes = (
        named_entities(graph, OWL.Class)
        | named_entities(graph, RDFS.Class)
    )

    object_properties = named_entities(
        graph, OWL.ObjectProperty
    )

    data_properties = named_entities(
        graph, OWL.DatatypeProperty
    )

    rdf_properties = named_entities(
        graph, RDF.Property
    )

    other_properties = (
        rdf_properties - object_properties - data_properties
    )

    lines = [
        "\n" + "=" * 70,
        ontology_name.upper(),
        "=" * 70,
        f"File: {filename}",
        f"Triples: {len(graph)}",
        f"Named classes: {len(classes)}",
        f"Object properties: {len(object_properties)}",
        f"Datatype properties: {len(data_properties)}",
        f"Other RDF properties: {len(other_properties)}",
    ]

    imports = sorted({
        str(value)
        for value in graph.objects(None, OWL.imports)
    })

    lines.append("\nOntology imports:")

    if imports:
        lines.extend(imports)
    else:
        lines.append("None declared")

    groups = {
        "CLASSES": classes,
        "OBJECT PROPERTIES": object_properties,
        "DATATYPE PROPERTIES": data_properties,
        "OTHER RDF PROPERTIES": other_properties,
    }

    for group_name, entities in groups.items():

        lines.append(f"\n{group_name}")

        for entity in sorted(entities, key=local_name):
            lines.append(describe_entity(graph, entity))

    report.extend(lines)

    # Print a shorter summary in the terminal
    print("\n" + "=" * 70)
    print(ontology_name.upper())
    print("=" * 70)

    print(f"Triples: {len(graph)}")
    print(f"Named classes: {len(classes)}")
    print(f"Object properties: {len(object_properties)}")
    print(f"Datatype properties: {len(data_properties)}")
    print(f"Other RDF properties: {len(other_properties)}")
    print(f"Declared imports: {imports}")

    for group_name, entities in groups.items():

        print(f"\nRelevant {group_name.lower()}:")

        relevant = [
            entity for entity in entities
            if any(
                keyword in local_name(entity).lower()
                for keyword in KEYWORDS
            )
        ]

        if not relevant:
            print("None found")

        for entity in sorted(relevant, key=local_name):
            print(f" - {local_name(entity)}")


report_path = OUTPUT_DIR / "external_ontology_inventory.txt"

report_path.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"\nFull report saved to: {report_path}")
print("\nOntology inspection completed successfully.")
