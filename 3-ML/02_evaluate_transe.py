"""Evaluate TransE by ranking only drugs for each test disease."""

import json
import os
from pathlib import Path

import pandas as pd
import torch
import yaml

os.environ.setdefault("PYSTOW_HOME", str(Path(".cache/pystow").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]

    model = torch.load(
        Path(paths["transe_model_dir"]) / "trained_model.pkl",
        weights_only=False,
        map_location="cpu",
    )
    model.eval()

    mapping_dir = Path(paths["transe_model_dir"]) / "training_triples"
    entities = pd.read_csv(mapping_dir / "entity_to_id.tsv.gz", sep="\t")
    relations = pd.read_csv(mapping_dir / "relation_to_id.tsv.gz", sep="\t")
    test = pd.read_csv(paths["indication_test"])
    all_edges = pd.read_csv(paths["edges"])

    entity_to_id = dict(zip(entities["label"], entities["id"]))
    relation_id = int(
        relations.loc[
            relations["label"] == "drug__indication__disease", "id"
        ].iloc[0]
    )

    drug_rows = entities[entities["label"].str.startswith("drug:")]
    drug_ids = torch.tensor(drug_rows["id"].to_numpy(), dtype=torch.long)
    drug_labels = drug_rows["label"].tolist()
    drug_position = {label: i for i, label in enumerate(drug_labels)}

    known = all_edges[all_edges["display_relation"] == "indication"]
    known_by_disease = (
        known.groupby("target_primekg_id")["source_primekg_id"]
        .apply(set)
        .to_dict()
    )

    results = []
    with torch.inference_mode():
        for row in test.itertuples():
            drug_label = f"drug:{row.source_primekg_id}"
            disease_label = f"disease:{row.target_primekg_id}"
            correct_position = drug_position[drug_label]

            rt_batch = torch.tensor(
                [[relation_id, entity_to_id[disease_label]]],
                dtype=torch.long,
            )
            scores = model.score_h(rt_batch, heads=drug_ids).squeeze(0)

            # Ignore other known indication drugs for this disease.
            for known_drug in known_by_disease[row.target_primekg_id]:
                label = f"drug:{known_drug}"
                if label != drug_label and label in drug_position:
                    scores[drug_position[label]] = float("-inf")

            correct_score = scores[correct_position]
            rank = int((scores > correct_score).sum().item()) + 1
            results.append(
                {
                    "drug_primekg_id": row.source_primekg_id,
                    "disease_primekg_id": row.target_primekg_id,
                    "rank": rank,
                }
            )

    ranks = pd.DataFrame(results)
    metrics = {
        "test_edges": len(ranks),
        "candidate_drugs": len(drug_ids),
        "mrr": float((1 / ranks["rank"]).mean()),
        "hits_at_1": float((ranks["rank"] <= 1).mean()),
        "hits_at_3": float((ranks["rank"] <= 3).mean()),
        "hits_at_10": float((ranks["rank"] <= 10).mean()),
        "median_rank": float(ranks["rank"].median()),
    }

    ranks.to_csv(paths["transe_test_ranks"], index=False)
    Path(paths["transe_drug_metrics"]).write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    print("Drug-only TransE evaluation")
    print(f"  MRR: {metrics['mrr']:.4f}")
    print(f"  Hits@1: {metrics['hits_at_1']:.4f}")
    print(f"  Hits@3: {metrics['hits_at_3']:.4f}")
    print(f"  Hits@10: {metrics['hits_at_10']:.4f}")
    print(f"  Median rank: {metrics['median_rank']:.0f}")


if __name__ == "__main__":
    main()
