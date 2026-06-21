"""Validate the files created by 02_build_task_kg.py."""

import json
from pathlib import Path

import pandas as pd
import yaml


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]

    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    triples = pd.read_csv(
        paths["triples"],
        sep="\t",
        header=None,
        names=["source_id", "relation", "target_id"],
    )

    entity_mapping = json.loads(Path(paths["entity_mapping"]).read_text())
    relation_mapping = json.loads(Path(paths["relation_mapping"]).read_text())
    construction_report = json.loads(
        Path(paths["construction_report"]).read_text()
    )

    fact_columns = [
        "source_primekg_id",
        "source_type",
        "display_relation",
        "technical_relation",
        "target_primekg_id",
        "target_type",
    ]

    checks = {}
    checks["unique PrimeKG node IDs"] = not nodes["primekg_id"].duplicated().any()
    checks["unique project entity IDs"] = not nodes["entity_id"].duplicated().any()
    checks["no duplicate semantic facts"] = not edges.duplicated(
        fact_columns
    ).any()
    checks["all source IDs exist"] = edges["source_id"].isin(
        nodes["entity_id"]
    ).all()
    checks["all target IDs exist"] = edges["target_id"].isin(
        nodes["entity_id"]
    ).all()
    checks["triples match edge count"] = len(triples) == len(edges)
    checks["entity mapping matches node count"] = (
        len(entity_mapping) == len(nodes)
    )
    checks["relation mapping matches relation count"] = (
        len(relation_mapping) == edges["relation"].nunique()
    )

    expected_schemas = {
        (
            relation["source_type"],
            relation["display_relation"],
            relation["target_type"],
        )
        for relation in config["construction"]["included_relations"]
    }
    actual_schemas = set(
        edges[
            ["source_type", "display_relation", "target_type"]
        ].itertuples(index=False, name=None)
    )
    checks["relation directions match config"] = (
        actual_schemas == expected_schemas
    )

    target = config["construction"]["target_relation"]
    indication_count = len(
        edges[
            (edges["source_type"] == target["source_type"])
            & (edges["display_relation"] == target["display_relation"])
            & (edges["target_type"] == target["target_type"])
        ]
    )
    checks["indication count matches construction report"] = (
        indication_count == construction_report["target_indication_edges"]
    )

    print("Task KG validation")
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Validation failed: {failed}")

    print()
    print(f"All {len(checks)} checks passed.")
    print(f"Nodes: {len(nodes):,}")
    print(f"Canonical edges: {len(edges):,}")
    print(f"Indication edges: {indication_count:,}")


if __name__ == "__main__":
    main()
