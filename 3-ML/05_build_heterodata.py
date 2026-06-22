"""Build the leakage-safe PyTorch Geometric graph used by the GNN."""

import json
import re
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch_geometric.data import HeteroData


def clean_name(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def edge_pairs(edge_index):
    return set(map(tuple, edge_index.t().tolist()))


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]

    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["training_graph_edges"])
    train = pd.read_csv(paths["indication_train"])
    valid = pd.read_csv(paths["indication_valid"])
    test = pd.read_csv(paths["indication_test"])

    data = HeteroData()
    local_id = {}

    for node_type, group in nodes.groupby("node_type", sort=True):
        group = group.sort_values("primekg_id").reset_index(drop=True)
        data[node_type].num_nodes = len(group)
        data[node_type].entity_id = torch.tensor(
            group["entity_id"].to_numpy(), dtype=torch.long
        )
        data[node_type].primekg_id = torch.tensor(
            group["primekg_id"].to_numpy(), dtype=torch.long
        )
        data[node_type].node_id = torch.arange(len(group), dtype=torch.long)
        local_id[node_type] = {
            primekg_id: i
            for i, primekg_id in enumerate(group["primekg_id"])
        }

    for (source_type, display_relation, target_type), group in edges.groupby(
        ["source_type", "display_relation", "target_type"], sort=True
    ):
        relation = clean_name(display_relation)
        src = [local_id[source_type][i] for i in group["source_primekg_id"]]
        dst = [local_id[target_type][i] for i in group["target_primekg_id"]]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        data[source_type, relation, target_type].edge_index = edge_index
        data[
            target_type, f"rev_{relation}", source_type
        ].edge_index = edge_index.flip(0)

    target_store = data["drug", "indication", "disease"]
    for name, frame in [("train", train), ("val", valid), ("test", test)]:
        src = [local_id["drug"][i] for i in frame["source_primekg_id"]]
        dst = [local_id["disease"][i] for i in frame["target_primekg_id"]]
        edge_label_index = torch.tensor([src, dst], dtype=torch.long)
        setattr(target_store, f"{name}_edge_label_index", edge_label_index)
        setattr(
            target_store,
            f"{name}_edge_label",
            torch.ones(edge_label_index.shape[1], dtype=torch.float),
        )

    train_pairs = edge_pairs(target_store.train_edge_label_index)
    val_pairs = edge_pairs(target_store.val_edge_label_index)
    test_pairs = edge_pairs(target_store.test_edge_label_index)
    message_pairs = edge_pairs(target_store.edge_index)
    reverse_message_pairs = edge_pairs(
        data["disease", "rev_indication", "drug"].edge_index
    )

    if message_pairs != train_pairs:
        raise ValueError("Message-passing indications do not match the training split")
    if message_pairs & (val_pairs | test_pairs):
        raise ValueError("Held-out indication found in forward message-passing edges")
    if reverse_message_pairs != {(disease, drug) for drug, disease in train_pairs}:
        raise ValueError("Reverse indication edges do not match the training split")

    Path(paths["heterodata"]).parent.mkdir(parents=True, exist_ok=True)
    Path(paths["heterodata_summary"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, paths["heterodata"])

    summary = {
        "node_types": {
            node_type: int(data[node_type].num_nodes)
            for node_type in data.node_types
        },
        "edge_types": {
            "__".join(edge_type): int(data[edge_type].edge_index.shape[1])
            for edge_type in data.edge_types
        },
        "train_indications": int(target_store.train_edge_label_index.shape[1]),
        "validation_indications": int(target_store.val_edge_label_index.shape[1]),
        "test_indications": int(target_store.test_edge_label_index.shape[1]),
        "held_out_indications_in_message_passing": 0,
    }
    Path(paths["heterodata_summary"]).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print("HeteroData built")
    print(f"  node types: {len(data.node_types)}")
    print(f"  edge types: {len(data.edge_types)}")
    print(f"  train indications: {summary['train_indications']:,}")
    print(f"  validation indications: {summary['validation_indications']:,}")
    print(f"  test indications: {summary['test_indications']:,}")


if __name__ == "__main__":
    main()
