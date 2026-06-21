"""Build the reduced, canonical PrimeKG used by the project."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def clean_name(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    settings = config["construction"]

    # Build a small table describing which raw edge directions are accepted.
    selected = pd.DataFrame(settings["included_relations"])
    forward = selected.rename(
        columns={"source_type": "x_type", "target_type": "y_type"}
    ).assign(reverse=False)
    reverse = selected[selected["source_type"] != selected["target_type"]].rename(
        columns={"source_type": "y_type", "target_type": "x_type"}
    ).assign(reverse=True)
    lookup = pd.concat([forward, reverse], ignore_index=True)[
        ["x_type", "display_relation", "y_type", "reverse"]
    ]

    edge_parts = []
    node_parts = []
    raw_rows = 0
    retained_rows = 0

    print(
        f"Reading {paths['raw_kg']} in chunks of "
        f"{settings['chunk_size']:,} rows"
    )

    reader = pd.read_csv(
        paths["raw_kg"],
        usecols=settings["required_columns"],
        chunksize=settings["chunk_size"],
        low_memory=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        raw_rows += len(chunk)
        kept = chunk.merge(
            lookup,
            on=["x_type", "display_relation", "y_type"],
            how="inner",
        )
        retained_rows += len(kept)

        if not kept.empty:
            reverse_row = kept["reverse"]
            edges = pd.DataFrame(
                {
                    "source_primekg_id": np.where(
                        reverse_row, kept["y_index"], kept["x_index"]
                    ),
                    "source_type": np.where(
                        reverse_row, kept["y_type"], kept["x_type"]
                    ),
                    "display_relation": kept["display_relation"],
                    "technical_relation": kept["relation"],
                    "target_primekg_id": np.where(
                        reverse_row, kept["x_index"], kept["y_index"]
                    ),
                    "target_type": np.where(
                        reverse_row, kept["x_type"], kept["y_type"]
                    ),
                }
            )
            edge_parts.append(edges)

            for side in ["x", "y"]:
                nodes = kept[
                    [
                        f"{side}_index",
                        f"{side}_id",
                        f"{side}_type",
                        f"{side}_name",
                        f"{side}_source",
                    ]
                ].copy()
                nodes.columns = [
                    "primekg_id",
                    "source_id",
                    "node_type",
                    "name",
                    "source",
                ]
                node_parts.append(nodes)

        if chunk_number % 5 == 0:
            print(
                f"  chunks={chunk_number} raw_rows={raw_rows:,} "
                f"retained_rows={retained_rows:,}"
            )

    edges = pd.concat(edge_parts, ignore_index=True)
    nodes = pd.concat(node_parts, ignore_index=True)

    # Same-type relations need a stable endpoint order before deduplication.
    same_type = edges["source_type"] == edges["target_type"]
    source = edges["source_primekg_id"].copy()
    target = edges["target_primekg_id"].copy()
    edges.loc[same_type, "source_primekg_id"] = np.minimum(
        source[same_type], target[same_type]
    )
    edges.loc[same_type, "target_primekg_id"] = np.maximum(
        source[same_type], target[same_type]
    )

    fact_columns = [
        "source_primekg_id",
        "source_type",
        "display_relation",
        "technical_relation",
        "target_primekg_id",
        "target_type",
    ]
    edges = edges.drop_duplicates(fact_columns).sort_values(fact_columns)
    nodes = (
        nodes.drop_duplicates()
        .sort_values(["primekg_id", "source", "source_id", "name"])
        .drop_duplicates("primekg_id")
        .reset_index(drop=True)
    )

    nodes.insert(0, "entity_id", range(len(nodes)))
    nodes["entity_key"] = (
        nodes["node_type"] + ":" + nodes["primekg_id"].astype(str)
    )

    entity_ids = nodes.set_index("primekg_id")["entity_id"]
    edges["source_id"] = edges["source_primekg_id"].map(entity_ids)
    edges["target_id"] = edges["target_primekg_id"].map(entity_ids)
    edges["relation"] = edges.apply(
        lambda row: "__".join(
            [
                clean_name(row["source_type"]),
                clean_name(row["display_relation"]),
                clean_name(row["target_type"]),
            ]
        ),
        axis=1,
    )

    relation_names = sorted(edges["relation"].unique())
    relation_to_id = {name: i for i, name in enumerate(relation_names)}
    edges["relation_id"] = edges["relation"].map(relation_to_id)
    edges = edges[
        [
            "source_id",
            "source_primekg_id",
            "source_type",
            "relation_id",
            "relation",
            "display_relation",
            "technical_relation",
            "target_id",
            "target_primekg_id",
            "target_type",
        ]
    ].reset_index(drop=True)

    # Save drug-disease pairs with more than one label.
    drug_disease = edges[
        (edges["source_type"] == "drug")
        & (edges["target_type"] == "disease")
        & edges["display_relation"].isin(
            ["indication", "contraindication", "off-label use"]
        )
    ]
    conflicts = (
        drug_disease.groupby(["source_primekg_id", "target_primekg_id"])[
            "display_relation"
        ]
        .agg(lambda values: "|".join(sorted(set(values))))
        .reset_index(name="labels")
    )
    conflicts = conflicts[conflicts["labels"].str.contains(r"\|")].copy()
    names = nodes.set_index("primekg_id")["name"]
    conflicts.insert(1, "drug_name", conflicts["source_primekg_id"].map(names))
    conflicts.insert(
        3, "disease_name", conflicts["target_primekg_id"].map(names)
    )

    for key in [
        "nodes",
        "edges",
        "triples",
        "entity_mapping",
        "relation_mapping",
        "label_conflicts",
        "construction_report",
    ]:
        Path(paths[key]).parent.mkdir(parents=True, exist_ok=True)

    nodes.to_csv(paths["nodes"], index=False)
    edges.to_csv(paths["edges"], index=False)
    edges[["source_id", "relation", "target_id"]].to_csv(
        paths["triples"], sep="\t", index=False, header=False
    )
    conflicts.to_csv(paths["label_conflicts"], index=False)

    entity_to_id = dict(zip(nodes["entity_key"], nodes["entity_id"]))
    Path(paths["entity_mapping"]).write_text(
        json.dumps(entity_to_id, indent=2, sort_keys=True) + "\n"
    )
    Path(paths["relation_mapping"]).write_text(
        json.dumps(relation_to_id, indent=2, sort_keys=True) + "\n"
    )

    indications = edges[edges["display_relation"] == "indication"]
    report = {
        "raw_rows": raw_rows,
        "retained_directional_rows": retained_rows,
        "canonical_edges": len(edges),
        "nodes": len(nodes),
        "relations": len(relation_to_id),
        "target_indication_edges": len(indications),
        "drug_disease_label_conflicts": len(conflicts),
        "node_type_counts": nodes["node_type"].value_counts().to_dict(),
        "relation_counts": edges["relation"].value_counts().to_dict(),
    }
    Path(paths["construction_report"]).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("Task KG construction complete")
    print(f"  canonical edges: {len(edges):,}")
    print(f"  nodes: {len(nodes):,}")
    print(f"  relation types: {len(relation_to_id):,}")
    print(f"  indication edges: {len(indications):,}")
    print(f"  label conflicts: {len(conflicts):,}")


if __name__ == "__main__":
    main()
