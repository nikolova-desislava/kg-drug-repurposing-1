"""Evaluate the GNN by ranking drugs for each test disease."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import torch
import yaml


def load_training_module():
    path = Path(__file__).with_name("06_train_hetero_gnn.py")
    spec = importlib.util.spec_from_file_location("train_hetero_gnn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    training = load_training_module()

    data = torch.load(paths["heterodata"], weights_only=False)
    checkpoint = torch.load(
        paths["gnn_model"],
        weights_only=False,
        map_location="cpu",
    )
    model = training.HeteroGNN(data, checkpoint["hidden_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    target = data[training.TARGET_EDGE]
    all_indications = torch.cat(
        [
            target.train_edge_label_index,
            target.val_edge_label_index,
            target.test_edge_label_index,
        ],
        dim=1,
    )
    known_by_disease = {}
    for drug, disease in all_indications.t().tolist():
        known_by_disease.setdefault(disease, set()).add(drug)

    results = []
    with torch.no_grad():
        z_dict = model.encode(data.edge_index_dict)
        drug_embeddings = z_dict["drug"]
        disease_embeddings = z_dict["disease"]

        for drug, disease in target.test_edge_label_index.t().tolist():
            scores = drug_embeddings @ disease_embeddings[disease]

            for known_drug in known_by_disease[disease] - {drug}:
                scores[known_drug] = float("-inf")

            rank = int((scores > scores[drug]).sum().item()) + 1
            results.append(
                {
                    "drug_primekg_id": int(
                        data["drug"].primekg_id[drug]
                    ),
                    "disease_primekg_id": int(
                        data["disease"].primekg_id[disease]
                    ),
                    "rank": rank,
                }
            )

    ranks = pd.DataFrame(results)
    metrics = {
        "test_edges": len(ranks),
        "candidate_drugs": data["drug"].num_nodes,
        "mrr": float((1 / ranks["rank"]).mean()),
        "hits_at_1": float((ranks["rank"] <= 1).mean()),
        "hits_at_3": float((ranks["rank"] <= 3).mean()),
        "hits_at_10": float((ranks["rank"] <= 10).mean()),
        "median_rank": float(ranks["rank"].median()),
    }

    ranks.to_csv(paths["gnn_test_ranks"], index=False)
    Path(paths["gnn_metrics"]).write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    print("Drug-only GNN evaluation")
    print(f"  MRR: {metrics['mrr']:.4f}")
    print(f"  Hits@1: {metrics['hits_at_1']:.4f}")
    print(f"  Hits@3: {metrics['hits_at_3']:.4f}")
    print(f"  Hits@10: {metrics['hits_at_10']:.4f}")
    print(f"  Median rank: {metrics['median_rank']:.0f}")


if __name__ == "__main__":
    main()
