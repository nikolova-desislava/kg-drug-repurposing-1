"""Run basic checks on the constructed graph and prediction splits."""

import json
from pathlib import Path

import pandas as pd
import yaml


def pairs(data):
    columns = ["source_primekg_id", "target_primekg_id"]
    return set(data[columns].itertuples(index=False, name=None))


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]

    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    triples = pd.read_csv(paths["triples"], sep="\t", header=None)
    train = pd.read_csv(paths["indication_train"])
    valid = pd.read_csv(paths["indication_valid"])
    test = pd.read_csv(paths["indication_test"])
    training_graph = pd.read_csv(paths["training_graph_edges"])

    entity_mapping = json.loads(Path(paths["entity_mapping"]).read_text())
    relation_mapping = json.loads(Path(paths["relation_mapping"]).read_text())

    facts = [
        "source_primekg_id",
        "source_type",
        "display_relation",
        "technical_relation",
        "target_primekg_id",
        "target_type",
    ]
    expected_schemas = {
        (item["source_type"], item["display_relation"], item["target_type"])
        for item in config["construction"]["included_relations"]
    }
    actual_schemas = set(
        edges[
            ["source_type", "display_relation", "target_type"]
        ].itertuples(index=False, name=None)
    )

    all_pairs = pairs(edges[edges["display_relation"] == "indication"])
    train_pairs, valid_pairs, test_pairs = map(pairs, [train, valid, test])

    checks = {
        "unique node IDs": nodes["primekg_id"].is_unique,
        "unique entity IDs": nodes["entity_id"].is_unique,
        "no duplicate facts": not edges.duplicated(facts).any(),
        "source IDs exist": edges["source_id"].isin(nodes["entity_id"]).all(),
        "target IDs exist": edges["target_id"].isin(nodes["entity_id"]).all(),
        "triples match edges": len(triples) == len(edges),
        "entity mapping size": len(entity_mapping) == len(nodes),
        "relation mapping size": len(relation_mapping)
        == edges["relation"].nunique(),
        "relation directions": actual_schemas == expected_schemas,
        "splits do not overlap": not (
            train_pairs & valid_pairs
            or train_pairs & test_pairs
            or valid_pairs & test_pairs
        ),
        "splits contain all indications": (
            train_pairs | valid_pairs | test_pairs
        )
        == all_pairs,
        "validation entities seen in training": (
            set(valid["source_primekg_id"]) <= set(train["source_primekg_id"])
            and set(valid["target_primekg_id"])
            <= set(train["target_primekg_id"])
        ),
        "test entities seen in training": (
            set(test["source_primekg_id"]) <= set(train["source_primekg_id"])
            and set(test["target_primekg_id"])
            <= set(train["target_primekg_id"])
        ),
        "training graph has only training indications": pairs(
            training_graph[
                training_graph["display_relation"] == "indication"
            ]
        )
        == train_pairs,
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Validation failed: {failed}")

    print(f"\nAll {len(checks)} checks passed.")


if __name__ == "__main__":
    main()
