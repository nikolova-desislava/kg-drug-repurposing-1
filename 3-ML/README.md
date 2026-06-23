# ML-Based Representations

Run commands from the repository root after completing the construction
scripts.

## Step 1: Prepare KGE Data

Run:

```bash
python 3-ML/00_prepare_kge_data.py
```

This script converts the existing edge files into the labeled
head–relation–tail format expected by PyKEEN.

It creates:

```text
data/processed/kge_train.tsv
data/processed/kge_valid.tsv
data/processed/kge_test.tsv
```

The training file contains all context relations but only training
indications. The validation and test files contain their respective held-out
indications. The script also checks that no triple occurs in more than one
split.

No embedding model is trained in this step.

## Step 2: Train TransE

Run:

```bash
python 3-ML/01_train_transe.py
```

The script loads the three prepared triple files, trains TransE with seed 40,
and evaluates it on the test indications using filtered ranking metrics.
Training allows up to 30 epochs and uses validation-based early stopping. In
the current run, the best validation checkpoint occurred at epoch 16.

The small training configuration is stored in `config.yaml`.

Outputs:

```text
models/kge/transe/
data/outputs/transe_metrics.json
```

The reported metrics are MRR and Hits@1, Hits@3, and Hits@10.

## Step 3: Evaluate TransE for Drug Ranking

Run:

```bash
python 3-ML/02_evaluate_transe.py
```

This evaluation matches the project service: for each test disease, it ranks
only drug entities and filters other known indications.

Outputs:

```text
data/outputs/transe_drug_ranking_metrics.json
data/outputs/transe_test_ranks.csv
```

## Step 4: Train and Evaluate ComplEx

Run:

```bash
python 3-ML/03_train_complex.py
python 3-ML/04_evaluate_complex.py
```

ComplEx uses the same triples, seed, embedding size, epochs, optimizer, and
drug-only evaluation as TransE.

Both PyKEEN baselines use PyKEEN's built-in negative sampler. Unlike the
custom GNN sampler, they do not explicitly exclude contraindication and
off-label pairs when corrupting indication triples. This should be treated as
a limitation when interpreting the comparison.

Outputs:

```text
models/kge/complex/
data/outputs/complex_metrics.json
data/outputs/complex_drug_ranking_metrics.json
data/outputs/complex_test_ranks.csv
```

## Step 5: Build HeteroData

Run:

```bash
python 3-ML/05_build_heterodata.py
```

This creates a `torch_geometric.data.HeteroData` object from the node table,
the training graph, and the three indication split files.

Each canonical relation receives an explicit reverse relation for GNN message
passing. Reverse validation and test indication edges are not added. The
script asserts that the forward and reverse indication message-passing edges
contain only the training split.

Outputs:

```text
data/processed/heterodata.pt
data/outputs/heterodata_summary.json
```

## Step 6: Train the Heterogeneous GNN

Run:

```bash
python 3-ML/06_train_hetero_gnn.py
```

The baseline uses trainable node embeddings, two GraphSAGE layers, and a
dot-product decoder. Negative samples exclude known indications,
contraindications, and off-label uses. Validation loss is used for early
stopping; test indications are not used during training.

Outputs:

```text
models/gnn/hetero_gnn.pt
data/outputs/gnn_training_metrics.json
```

## Step 7: Evaluate the GNN

Run:

```bash
python 3-ML/07_evaluate_hetero_gnn.py
```

This ranks all drugs for every test disease and filters other known
indications. It reports the same ranking metrics used for TransE and ComplEx.

Outputs:

```text
data/outputs/gnn_drug_ranking_metrics.json
data/outputs/gnn_test_ranks.csv
```

## Step 8: Run the MLP Decoder Ablation

Run:

```bash
python 3-ML/08_run_gnn_mlp_ablation.py
```

This repeats the same GNN experiment with an MLP decoder instead of a dot
product. All other settings remain unchanged.

## Step 9: Compare the Models

Run:

```bash
python 3-ML/09_compare_models.py
```

This writes all available ranking results to:

```text
data/outputs/model_comparison.csv
```

Current test results show that TransE has the best MRR and Hits@10. Replacing
the GNN dot-product decoder with an MLP improves GNN MRR from 0.0069 to
0.0357, but it remains below TransE's 0.0446. The MLP GNN has the best median
rank at 349.
