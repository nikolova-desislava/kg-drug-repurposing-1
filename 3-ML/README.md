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

The small training configuration is stored in `config.yaml`.

Outputs:

```text
models/kge/transe/
data/outputs/transe_metrics.json
```

The reported metrics are MRR and Hits@1, Hits@3, and Hits@10.
