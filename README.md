
# Academic Knowledge Graph

## Ontology-Based Knowledge Graph Reasoning for Student Academic Success and Dropout Prediction

Knowledge Engineering — Università degli Studi di Bari Aldo Moro

- Student: Irene Tembras
- Professor: Nicola Fanizzi
- Academic year: 2026/2027

## Project overview

This project integrates ontology-based knowledge representation,
OWL and SWRL reasoning, and machine learning for student
academic outcome prediction.

The knowledge graph combines AIISO, ELM, SKOS and ISCED-F
educational background knowledge.

## Requirements

- Python 3.11
- uv
- Java JDK 25

Install Python dependencies:

```bash
uv sync
```

Verify the reasoning environment:

```bash
uv run python src/check_environment.py
```

## Repository structure

| Directory | Description |
|---|---|
| data/raw | Original UCI dataset |
| data/external | ISCED-F background knowledge |
| data/processed | Experimental datasets |
| ontology | OWL ontologies and knowledge graphs |
| ontology/external | Reused ontological vocabularies |
| queries | SPARQL competency questions |
| src | Implementation and validation scripts |
| results | Experimental results and figures |
| docs | Project documentation |

## Reproduce the knowledge graph

```bash
uv run python src/prepare_data.py
uv run python src/prepare_background_knowledge.py
uv run python src/build_ontology.py
uv run python src/populate_knowledge_graph.py
uv run python src/build_reasoning_schema.py
uv run python src/run_reasoning.py
```

Full reasoning required approximately 2 hours and 48 minutes
in the original experimental environment.

The materialized knowledge graph is included to avoid
repeating this computationally expensive step.

## Knowledge base evaluation

```bash
uv run python src/test_swrl_reasoning.py
uv run python src/test_integrated_reasoning.py
uv run python src/evaluate_competency_questions.py
uv run python src/validate_inferences.py
uv run python src/evaluate_ontology_structure.py
uv run python src/test_consistency_owa.py
uv run python src/evaluate_scalability.py
```

## Semantic feature extraction

```bash
uv run python src/extract_semantic_features.py
uv run python src/build_feature_engineering_control.py
uv run python src/validate_experimental_datasets.py
```

## Machine learning experiments

```bash
uv run python src/create_cv_splits.py
uv run python src/run_nested_cv.py
uv run python src/analyze_cv_results.py
uv run python src/analyze_interpretability.py
```

The experimental protocol consists of repeated nested
cross-validation with five outer folds, three repetitions
and three inner folds.

The original 300 outer-fold results are included.

To inspect the existing results without repeating training:

```bash
uv run python src/analyze_cv_results.py
```

## Main results

- 4,424 students represented.
- 122,830 RDF triples.
- 42,347 selected materialized facts.
- 126 knowledge base validation checks passed.
- 300 outer-fold machine learning evaluations.
- Best Macro F1-score: 0.6901 (Random Forest, D2).
- Reduction of 47.5% in mean decision tree leaf count
  using the enriched dataset.

## Dataset

Predict Students' Dropout and Academic Success.

UCI Machine Learning Repository.

https://doi.org/10.24432/C5MC89
