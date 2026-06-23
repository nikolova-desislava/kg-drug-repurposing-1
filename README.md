# PrimeKG Drug Repurposing

This project builds a task-specific biomedical knowledge graph from
[PrimeKG](https://github.com/mims-harvard/PrimeKG) and predicts plausible
missing:

```text
drug --indication--> disease
```

links. It compares knowledge graph embeddings and a heterogeneous graph neural
network, applies explicit safety and explanation rules, and provides a
command-line disease-to-drug ranking service.

The outputs are research candidates for portfolio experimentation. They are
not clinical recommendations.

## Pipeline

The project follows five stages:

1. Inspect and canonicalize the reciprocal PrimeKG edge list.
2. Build a smaller typed graph for drug-repurposing experiments.
3. Train and compare TransE, ComplEx, and heterogeneous GraphSAGE models.
4. Remove known indications and contraindications, flag off-label uses, and
   find bounded biological support paths.
5. Serve filtered drug rankings for a supplied disease and generate portfolio
   evidence.

The prediction benchmark contains 9,388 unique indication edges split into
7,510 training, 939 validation, and 939 test edges. Validation and test
indications are excluded from GNN message passing.

## Current Results

All models rank 6,681 candidate drugs for each test disease using filtered
head prediction.

| Model | MRR | Hits@10 | Median rank |
|---|---:|---:|---:|
| TransE | 0.0446 | 0.0852 | 403 |
| GNN with MLP decoder | 0.0357 | 0.0682 | 349 |
| GNN with dot-product decoder | 0.0069 | 0.0106 | 584 |
| ComplEx | 0.0010 | 0.0000 | 3501 |

TransE is used by the final service because it has the best MRR and Hits@10.
The MLP decoder materially improves the GNN over the dot-product baseline.

The current logic run processed 482 diseases and 9,640 candidates. It removed
294 contraindications and wrote 1,945 bounded support paths.

## Project Structure

```text
.
├── config.yaml                 # Paths, schema, split, model, and logic settings
├── requirements.txt            # Python dependencies
├── data/
│   ├── raw/                    # PrimeKG kg.csv
│   ├── processed/              # Canonical graph and model-ready artifacts
│   └── outputs/                # Metrics, rankings, logic, and portfolio tables
├── models/
│   ├── kge/                    # TransE and ComplEx checkpoints
│   └── gnn/                    # GraphSAGE checkpoints
├── 2-construction/
│   ├── 01_inspect_primekg.py
│   ├── 02_build_task_kg.py
│   ├── 03_create_splits.py
│   ├── 04_validate_artifacts.py
│   └── README.md
├── 3-ML/
│   ├── 00_prepare_kge_data.py
│   ├── 01_train_transe.py
│   ├── 02_evaluate_transe.py
│   ├── 03_train_complex.py
│   ├── 04_evaluate_complex.py
│   ├── 05_build_heterodata.py
│   ├── 06_train_hetero_gnn.py
│   ├── 07_evaluate_hetero_gnn.py
│   ├── 08_run_gnn_mlp_ablation.py
│   ├── 09_compare_models.py
│   └── README.md
├── 4-logic/
│   ├── 01_apply_logic.py
│   └── README.md
├── 5-reflection/
│   ├── 01_ranking_service.py
│   └── README.md
└── reports/
    └── portfolio_evidence.md
```

The stage-specific README files contain more detail about individual scripts
and outputs.

## Requirements

The project was tested on:

```text
Python 3.12.3
PyTorch 2.12.1
PyTorch Geometric 2.8.0
PyKEEN 1.11.1
pandas 3.0.3
NumPy 2.4.6
scikit-learn 1.9.0
PyYAML 6.0.3
```

The complete pipeline was run on CPU with 8 logical cores and 8 GB RAM. The
downloaded `kg.csv` is approximately 937 MB. Allow at least 2 GB of free disk
space for the raw data, generated artifacts, environments, and models.

## Setup

Create and activate a virtual environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All commands below must be run from the repository root because paths are
resolved through `config.yaml`.

## Download PrimeKG

Download the published PrimeKG CSV from the
[official Harvard repository](https://github.com/mims-harvard/PrimeKG):

```bash
mkdir -p data/raw
wget -O data/raw/kg.csv \
  https://dataverse.harvard.edu/api/access/datafile/6180620
```

The expected file path is:

```text
data/raw/kg.csv
```

The file used for the reported results has:

```text
SHA-256: 0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69
```

Verify it with:

```bash
sha256sum data/raw/kg.csv
```

The validated input used by this project contains 8,100,498 directional rows
and the 12 columns checked by `config.yaml`. PrimeKG has newer construction
scripts, but this project uses the published Dataverse CSV so the reported
results remain reproducible.

## Reproduce the Pipeline

### 1. Construct and validate the KG

```bash
python 2-construction/01_inspect_primekg.py
python 2-construction/02_build_task_kg.py
python 2-construction/03_create_splits.py
python 2-construction/04_validate_artifacts.py
```

The final validation command should report:

```text
All 14 checks passed.
```

### 2. Train and evaluate the KGE models

```bash
python 3-ML/00_prepare_kge_data.py
python 3-ML/01_train_transe.py
python 3-ML/02_evaluate_transe.py
python 3-ML/03_train_complex.py
python 3-ML/04_evaluate_complex.py
```

### 3. Train and evaluate the heterogeneous GNN

```bash
python 3-ML/05_build_heterodata.py
python 3-ML/06_train_hetero_gnn.py
python 3-ML/07_evaluate_hetero_gnn.py
python 3-ML/08_run_gnn_mlp_ablation.py
python 3-ML/09_compare_models.py
```

The MLP ablation trains and evaluates a second GNN checkpoint. The model
comparison is written to `data/outputs/model_comparison.csv`.

### 4. Apply logic and generate explanations

```bash
python 4-logic/01_apply_logic.py
```

This step:

- excludes already-known indications before candidate generation;
- removes known contraindications;
- flags known off-label uses;
- records up to three direct paths of the form:

```text
drug --target/enzyme/transporter/carrier--> gene/protein
gene/protein --associated with--> disease
```

### 5. Review portfolio evidence

The small LO1-LO12 evidence table is stored in
`data/outputs/lo_evidence_table.csv`. Concise discussion notes and three
example results are stored in `reports/portfolio_evidence.md`.

## Use the Ranking Service

Rank drugs for a disease:

```bash
python 5-reflection/01_ranking_service.py \
  --disease "asthma" \
  --top-k 10
```

The default output is:

```text
data/outputs/final_rankings_for_disease.csv
```

Export JSON:

```bash
python 5-reflection/01_ranking_service.py \
  --disease "asthma" \
  --top-k 10 \
  --output data/outputs/asthma_rankings.json
```

If a normalized disease name matches multiple nodes, the service lists their
PrimeKG IDs. Select one explicitly:

```bash
python 5-reflection/01_ranking_service.py \
  --disease "open angle glaucoma" \
  --disease-id 36026 \
  --top-k 10
```

## Main Outputs

```text
data/processed/nodes.csv
data/processed/edges.csv
data/processed/triples.tsv
data/processed/indication_{train,valid,test}.csv
data/processed/heterodata.pt

data/outputs/construction_report.json
data/outputs/split_report.json
data/outputs/model_comparison.csv
data/outputs/final_filtered_rankings.csv
data/outputs/removed_by_logic_filter.csv
data/outputs/rule_explanations.csv
data/outputs/evolved_candidate_edges.csv
data/outputs/lo_evidence_table.csv
```

Small reports, metrics, and the LO evidence table are retained in Git so
results can be inspected without rerunning the pipeline. Large rankings,
processed graph files, raw data, and new model artifacts are excluded. The
existing TransE baseline checkpoint is tracked, while ComplEx and GNN
checkpoints must be regenerated with the commands above.

## Reproducibility Notes

- Random seed `40` is stored in `config.yaml`.
- Relation selection, canonical orientation, split ratios, hyperparameters,
  and output paths are also stored in `config.yaml`.
- Validation and test indications are excluded from the GNN
  message-passing graph.
- All models use the same indication split and drug-only filtered ranking
  protocol.
- Unknown drug-disease pairs are treated as unlabeled candidates, not proven
  negative clinical examples.
- The GNN negative sampler explicitly excludes indications,
  contraindications, and off-label uses. The current PyKEEN baselines use
  PyKEEN's built-in negative sampler and do not explicitly apply the latter
  two exclusions. This is a limitation of the present comparison.

## Limitations

- PrimeKG is incomplete and represents a particular published snapshot.
- Random unknown pairs used during training may include undiscovered positive
  relationships.
- Scores are relative ranking values, not calibrated probabilities.
- Direct protein paths provide supporting graph context, not proof of efficacy.
- Contraindication filtering does not model dose, interactions, patient
  history, or regulatory evidence.
- The service is intended for research and education only.

## Learning Outcomes

The implementation provides evidence for all twelve declared learning
outcomes. The portfolio intends to claim higher proficiency for knowledge
graph embeddings (LO1) and graph neural networks (LO3); the final assessment
depends on the submitted explanation and evidence. The generated mapping is
in:

```text
data/outputs/lo_evidence_table.csv
```

Portfolio-ready discussion material for LO4, LO6, LO9, LO10, and LO12 is in
`reports/portfolio_evidence.md`.

## Citation

If using PrimeKG, cite:

```text
Chandak, P., Huang, K. and Zitnik, M. Building a knowledge graph to
enable precision medicine. Scientific Data 10, 67 (2023).
https://doi.org/10.1038/s41597-023-01960-3
```
