# KG Construction

This folder contains the data inspection and construction steps for the
PrimeKG drug-repurposing graph.

Run all commands from the repository root using the project environment:

```bash
source .venv/bin/activate
```

The raw PrimeKG file is expected at:

```text
data/raw/kg.csv
```

## Step 1: Inspect PrimeKG

Script:

```text
2-construction/01_inspect_primekg.py
```

Run:

```bash
python 2-construction/01_inspect_primekg.py
```

The script loads the raw PrimeKG CSV and reports:

- the number of rows and columns;
- node types on both sides of each edge;
- relation counts;
- combinations of source type, relation, and target type;
- drug–disease relations;
- example drug–disease rows.

Output:

```text
2-construction/reports/primekg_schema_summary.txt
```

The accompanying description is:

```text
2-construction/reports/primekg_data_description.md
```

Important interpretation: PrimeKG stores each semantic fact twice, once in
each direction. For example:

```text
drug A --indication--> disease B
disease B --indication--> drug A
```

These two rows represent one fact. The inspection report contains raw row
counts, while Step 2 creates unique canonical facts.

## Step 2: Build the Task-Specific KG

Script:

```text
2-construction/02_build_task_kg.py
```

Configuration:

```text
config.yaml
```

Run:

```bash
python 2-construction/02_build_task_kg.py
```

The script performs the following work:

1. Reads the large raw CSV in chunks so the complete file does not need to be
   held in memory at once.
2. Keeps only the relations selected in `config.yaml`, such as indications,
   contraindications, drug–protein relations, gene–disease associations,
   protein interactions, pathways, side effects, and phenotypes.
3. Gives every retained relation a consistent direction. For example, both
   raw directions of an indication become:

   ```text
   drug --indication--> disease
   ```

4. Gives same-type relations, such as protein–protein interactions, a
   deterministic endpoint order.
5. Removes reciprocal and exact duplicate rows, leaving one row per semantic
   fact.
6. Creates one node record per PrimeKG node index.
7. Assigns compact numeric IDs to nodes and relation types for later ML use.
8. Creates a typed edge table and a triple file.
9. Records drug–disease pairs that have conflicting or overlapping labels,
   such as both `indication` and `contraindication`.
10. Writes a summary report with graph and relation counts.

Current construction result:

```text
47,389 nodes
731,245 canonical edges
14 relation types
9,388 unique indication edges
247 drug–disease pairs with multiple labels
```

Generated files:

```text
data/processed/nodes.csv
data/processed/edges.csv
data/processed/triples.tsv
data/processed/entity_to_id.json
data/processed/relation_to_id.json
data/processed/drug_disease_label_conflicts.csv
data/outputs/construction_report.json
```

### Output formats

`nodes.csv` contains node metadata and the numeric ID used by the project.

`edges.csv` contains canonical typed facts with both PrimeKG IDs and project
numeric IDs.

`triples.tsv` contains:

```text
source_id    relation    target_id
```

This is the representation intended for knowledge graph embedding models.

The generated files under `data/processed/` and `data/outputs/` are ignored by
Git because they can be recreated from the raw dataset and `config.yaml`.

## Step 3: Create the Prediction Splits

Script:

```text
2-construction/03_create_splits.py
```

Run:

```bash
python 2-construction/03_create_splits.py
```

The script extracts the 9,388 canonical indication edges and divides them
into one fixed benchmark:

```text
7,510 training edges
939 validation edges
939 test edges
```

It uses random seed `40` from `config.yaml`.

Before random assignment, the script keeps two kinds of edges in training:

- indication pairs that also have another drug–disease label;
- enough edges to ensure every indication drug and disease appears in the
  training set.

The remaining edges are shuffled and used to fill the requested 80/10/10
split. This creates a transductive benchmark: validation and test edges are
unseen links, but their drugs and diseases are not completely unknown to the
models.

The script also creates `training_graph_edges.csv`. This graph contains all
context relations and only the training indications. Validation and test
indications are removed so the GNN cannot see the answers during message
passing.

Generated files:

```text
data/processed/indication_train.csv
data/processed/indication_valid.csv
data/processed/indication_test.csv
data/processed/training_graph_edges.csv
data/outputs/split_report.json
```

Negative examples are not generated here. The GNN applies all exclusion
settings from `config.yaml`. The current PyKEEN baselines use PyKEEN's
built-in sampler and read only the configured negative-to-positive ratio.

## Step 4: Validate the Artifacts

Script:

```text
2-construction/04_validate_artifacts.py
```

Run:

```bash
python 2-construction/04_validate_artifacts.py
```

The script checks that:

- node and entity IDs are unique;
- canonical facts are not duplicated;
- every edge endpoint exists in the node table;
- the triple and edge files contain the same number of facts;
- entity and relation mappings have the expected sizes;
- relation directions match `config.yaml`;
- the indication count matches the construction report.
- train, validation, and test sets do not overlap;
- together, the splits contain every indication;
- all validation and test entities occur in training;
- the GNN training graph contains only training indications.

## Learning Outcomes

These construction steps provide evidence mainly for:

- LO5: designing the KG architecture and prediction benchmark;
- LO7: applying a system to create a KG;
- LO4: representing the same KG as tables and triples;
- LO6: partially, through chunked processing, graph reduction, and a
  leakage-safe evaluation design.

Embeddings and GNN training are not performed in these scripts.
