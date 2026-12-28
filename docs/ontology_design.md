
# Academic Student Knowledge Ontology (ASKO)

## 1. Purpose

The ontology represents university students, academic programmes,
first-semester academic records and recorded financial conditions.

Its main purpose is to generate semantic features through automatic
reasoning and evaluate their usefulness for academic outcome prediction.

## 2. Ontology reuse

The following semantic resources are reused:

- European Learning Model (ELM)
- Academic Institution Internal Structure Ontology (AIISO)
- Simple Knowledge Organization System (SKOS)
- ISCED-F 2013 educational field classification

Existing terms are reused whenever their semantics are compatible
with the dataset.

The project-specific namespace is:

https://example.org/asko#

The extension introduces only the concepts and properties required
for representing aggregated academic records and inferred profiles.

## 3. Reused terms

### ELM

- Person
- LearningAchievementSpecification
- ISCEDFCode

### AIISO

- Programme
- code
- name

### SKOS

- Concept
- ConceptScheme
- broader
- broaderTransitive
- inScheme
- notation
- prefLabel

Programme instances may additionally represent learning achievement
specifications. This modelling decision does not imply a global
equivalence between the corresponding external classes.

## 4. Background knowledge

The UCI dataset contains 17 academic programme identifiers.

A manually curated mapping connects every programme to an ISCED-F
educational field.

The mapping covers all 4,424 student records.

The selected ISCED-F subset contains:

- 9 broad fields
- 11 narrow fields
- 10 detailed fields

Mappings are based on programme titles and are not official
institutional classifications.

Leading zeros in ISCED-F identifiers must be preserved.

## 5. Project-specific representation

Main classes:

- Student
- SemesterRecord
- FirstSemesterRecord

Student is a specialization of elm:Person.

The ontology represents aggregate semester-level information rather
than individual examinations or curricular units.

## 6. Reasoning strategy

The system combines OWL axioms and SWRL rules.

Planned reasoning constructs:

- Class subsumption
- Equivalent classes
- Existential restrictions
- Datatype restrictions
- Class intersections and unions
- Inverse properties
- Transitive properties
- Property chains
- Selected disjointness axioms
- SWRL arithmetic rules

Inferred knowledge includes educational field membership, academic
profiles, recorded financial obligations and combined support profiles.

The approval ratio is inferred only when the number of enrolled
curricular units is greater than zero.

## 7. Operational thresholds

Initial approval ratio thresholds:

- Low: below 0.50
- Moderate: from 0.50 to below 0.80
- High: at least 0.80
- Full approval: equal to 1.00

Initial grade thresholds:

- Low positive average grade: below 12
- High average grade: at least 14

These thresholds are operational modelling choices rather than
validated institutional risk thresholds.

Their influence will be evaluated through sensitivity analysis.

## 8. Open and closed world assumptions

OWL reasoning follows the Open World Assumption.

Missing assertions are not interpreted as negative assertions.

SWRL rules are used without assuming global closed-world semantics.

Undefined approval ratios are not replaced with zero.

A zero grade associated with zero approved curricular units is
treated separately from a positive observed average grade.

Explicitly false values and unavailable information are distinguished.

Any local closed-world assumption used during feature extraction
must be explicitly documented.

## 9. Prevention of data leakage

The target variable is excluded from the reasoning knowledge base.

Second-semester information is excluded from the primary experiment.

Ontology axioms and external mappings do not depend on target labels.

Data-dependent transformations and model selection are performed
within the appropriate cross-validation training partitions.

The temporal availability of financial and macroeconomic variables
is acknowledged as a potential limitation.

## 10. Knowledge base evaluation

The ontology will be evaluated through:

- Consistency checking
- Competency questions
- Controlled inference tests
- Open-world and missing-information tests
- Structural statistics
- Axiom and rule complexity
- Reasoning execution time
- Scalability analysis

The external ontologies will be preserved unchanged.

A documented working subset of their relevant terms and axioms
will be used where necessary to ensure reasoner compatibility.

## 11. Sources

- UCI Student Dropout and Academic Success dataset:
  https://doi.org/10.24432/C5MC89

- Dataset description:
  https://doi.org/10.3390/data7110146

- European Learning Model:
  https://github.com/european-commission-empl/European-Learning-Model

- AIISO:
  https://vocab.org/aiiso/schema

- SKOS:
  https://www.w3.org/TR/skos-reference/

- UNESCO ISCED-F 2013 educational field classification.
