"""Split indication edges into train, validation, and test sets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    ratios = config["splits"]
    seed = config["project"]["random_seed"]

    edges = pd.read_csv(paths["edges"])
    conflicts = pd.read_csv(paths["label_conflicts"])

    indications = edges[edges["display_relation"] == "indication"].copy()
    indications["edge_index"] = indications.index
    indications = indications.reset_index(drop=True)

    # Ambiguous indications stay in training.
    conflict_pairs = set(
        conflicts[
            conflicts["labels"]
            .str.split("|")
            .apply(lambda labels: "indication" in labels)
        ][["source_primekg_id", "target_primekg_id"]].itertuples(
            index=False, name=None
        )
    )

    order = np.random.default_rng(seed).permutation(len(indications))
    train_ids = {
        i
        for i, row in indications.iterrows()
        if (row["source_primekg_id"], row["target_primekg_id"])
        in conflict_pairs
    }

    # Keep at least one training indication for every drug and disease.
    train_drugs = set(indications.loc[list(train_ids), "source_primekg_id"])
    train_diseases = set(indications.loc[list(train_ids), "target_primekg_id"])
    for i in order:
        drug = indications.at[i, "source_primekg_id"]
        disease = indications.at[i, "target_primekg_id"]
        if drug not in train_drugs or disease not in train_diseases:
            train_ids.add(i)
            train_drugs.add(drug)
            train_diseases.add(disease)

    train_size = round(len(indications) * ratios["train_ratio"])
    valid_size = round(len(indications) * ratios["validation_ratio"])
    remaining = [i for i in order if i not in train_ids]

    needed = train_size - len(train_ids)
    train_ids.update(remaining[:needed])
    remaining = remaining[needed:]
    valid_ids = set(remaining[:valid_size])
    test_ids = set(remaining[valid_size:])

    output_columns = [column for column in indications if column != "edge_index"]
    train = indications.loc[sorted(train_ids), output_columns]
    valid = indications.loc[sorted(valid_ids), output_columns]
    test = indications.loc[sorted(test_ids), output_columns]

    held_out_rows = indications.loc[
        list(valid_ids | test_ids), "edge_index"
    ]
    training_graph = edges.drop(index=held_out_rows)

    train.to_csv(paths["indication_train"], index=False)
    valid.to_csv(paths["indication_valid"], index=False)
    test.to_csv(paths["indication_test"], index=False)
    training_graph.to_csv(paths["training_graph_edges"], index=False)

    report = {
        "random_seed": seed,
        "total_indications": len(indications),
        "train_indications": len(train),
        "validation_indications": len(valid),
        "test_indications": len(test),
        "ambiguous_indications_forced_to_train": len(conflict_pairs),
        "training_graph_edges": len(training_graph),
    }
    Path(paths["split_report"]).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("Indication split complete")
    print(f"  seed: {seed}")
    print(f"  train: {len(train):,}")
    print(f"  validation: {len(valid):,}")
    print(f"  test: {len(test):,}")
    print(f"  ambiguous indications kept in train: {len(conflict_pairs):,}")
    print(f"  training graph edges: {len(training_graph):,}")


if __name__ == "__main__":
    main()
