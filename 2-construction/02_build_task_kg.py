"""Build the reduced PrimeKG graph used by this project.

Run from the repository root:

    python 2-construction/02_build_task_kg.py
"""

import json
import re
from pathlib import Path

import pandas as pd
import yaml


CONFIG_PATH = Path("config.yaml")


def relation_name(source_type, display_relation, target_type):
    """Create a readable relation name for triples and model inputs."""

    def clean(value):
        return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

    return "__".join(
        [clean(source_type), clean(display_relation), clean(target_type)]
    )


def process_chunk(chunk, included_relations):
    """Keep configured relations and put them in one consistent direction."""
    edge_parts = []
    node_parts = []

    for relation in included_relations:
        source_type = relation["source_type"]
        display_relation = relation["display_relation"]
        target_type = relation["target_type"]

        forward = chunk[
            (chunk["x_type"] == source_type)
            & (chunk["display_relation"] == display_relation)
            & (chunk["y_type"] == target_type)
        ].copy()

        # Same-type relations such as protein-protein interactions do not need
        # a second reverse selection because both endpoints have the same type.
        if source_type != target_type:
            reverse = chunk[
                (chunk["x_type"] == target_type)
                & (chunk["display_relation"] == display_relation)
                & (chunk["y_type"] == source_type)
            ].copy()
        else:
            reverse = pd.DataFrame()

        if not forward.empty:
            edge_parts.append(
                pd.DataFrame(
                    {
                        "source_primekg_id": forward["x_index"],
                        "source_type": source_type,
                        "display_relation": display_relation,
                        "technical_relation": forward["relation"],
                        "target_primekg_id": forward["y_index"],
                        "target_type": target_type,
                    }
                )
            )
            node_parts.extend(
                [
                    forward[
                        ["x_index", "x_id", "x_type", "x_name", "x_source"]
                    ].rename(
                        columns={
                            "x_index": "primekg_id",
                            "x_id": "source_id",
                            "x_type": "node_type",
                            "x_name": "name",
                            "x_source": "source",
                        }
                    ),
                    forward[
                        ["y_index", "y_id", "y_type", "y_name", "y_source"]
                    ].rename(
                        columns={
                            "y_index": "primekg_id",
                            "y_id": "source_id",
                            "y_type": "node_type",
                            "y_name": "name",
                            "y_source": "source",
                        }
                    ),
                ]
            )

        if not reverse.empty:
            edge_parts.append(
                pd.DataFrame(
                    {
                        "source_primekg_id": reverse["y_index"],
                        "source_type": source_type,
                        "display_relation": display_relation,
                        "technical_relation": reverse["relation"],
                        "target_primekg_id": reverse["x_index"],
                        "target_type": target_type,
                    }
                )
            )
            node_parts.extend(
                [
                    reverse[
                        ["y_index", "y_id", "y_type", "y_name", "y_source"]
                    ].rename(
                        columns={
                            "y_index": "primekg_id",
                            "y_id": "source_id",
                            "y_type": "node_type",
                            "y_name": "name",
                            "y_source": "source",
                        }
                    ),
                    reverse[
                        ["x_index", "x_id", "x_type", "x_name", "x_source"]
                    ].rename(
                        columns={
                            "x_index": "primekg_id",
                            "x_id": "source_id",
                            "x_type": "node_type",
                            "x_name": "name",
                            "x_source": "source",
                        }
                    ),
                ]
            )

    if not edge_parts:
        return pd.DataFrame(), pd.DataFrame()

    return (
        pd.concat(edge_parts, ignore_index=True),
        pd.concat(node_parts, ignore_index=True),
    )


def main():
    config = yaml.safe_load(CONFIG_PATH.read_text())
    paths = config["paths"]
    settings = config["construction"]

    raw_path = Path(paths["raw_kg"])
    required_columns = settings["required_columns"]

    all_edges = []
    all_nodes = []
    raw_rows = 0
    retained_rows = 0

    print(f"Reading {raw_path} in chunks of {settings['chunk_size']:,} rows")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            raw_path,
            usecols=required_columns,
            chunksize=settings["chunk_size"],
            low_memory=False,
        ),
        start=1,
    ):
        raw_rows += len(chunk)
        edges, nodes = process_chunk(chunk, settings["included_relations"])

        if not edges.empty:
            all_edges.append(edges)
            all_nodes.append(nodes)
            retained_rows += len(edges)

        if chunk_number % 5 == 0:
            print(
                f"  chunks={chunk_number} raw_rows={raw_rows:,} "
                f"retained_rows={retained_rows:,}"
            )

    edges = pd.concat(all_edges, ignore_index=True)
    nodes = pd.concat(all_nodes, ignore_index=True)

    # Give same-type edges a deterministic endpoint order. This makes the two
    # stored directions of a protein-protein or pathway relation identical.
    same_type = edges["source_type"] == edges["target_type"]
    swap = same_type & (
        edges["source_primekg_id"] > edges["target_primekg_id"]
    )
    old_source = edges.loc[swap, "source_primekg_id"].copy()
    edges.loc[swap, "source_primekg_id"] = edges.loc[
        swap, "target_primekg_id"
    ].to_numpy()
    edges.loc[swap, "target_primekg_id"] = old_source.to_numpy()

    fact_columns = [
        "source_primekg_id",
        "source_type",
        "display_relation",
        "technical_relation",
        "target_primekg_id",
        "target_type",
    ]
    edges = (
        edges.drop_duplicates(fact_columns)
        .sort_values(fact_columns)
        .reset_index(drop=True)
    )

    # PrimeKG node indices are stable identifiers. If repeated metadata exists,
    # keep the first copy after sorting.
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

    entity_id_lookup = nodes.set_index("primekg_id")["entity_id"]
    edges["source_id"] = edges["source_primekg_id"].map(entity_id_lookup)
    edges["target_id"] = edges["target_primekg_id"].map(entity_id_lookup)
    edges["relation"] = edges.apply(
        lambda row: relation_name(
            row["source_type"],
            row["display_relation"],
            row["target_type"],
        ),
        axis=1,
    )

    relation_names = sorted(edges["relation"].unique())
    relation_to_id = {
        name: relation_id for relation_id, name in enumerate(relation_names)
    }
    edges["relation_id"] = edges["relation"].map(relation_to_id)

    edge_columns = [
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
    edges = edges[edge_columns]

    # Preserve drug-disease pairs that have more than one label.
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
        .agg(lambda labels: "|".join(sorted(set(labels))))
        .reset_index(name="labels")
    )
    conflicts = conflicts[conflicts["labels"].str.contains(r"\|")].copy()

    names = nodes.set_index("primekg_id")["name"]
    conflicts.insert(
        1, "drug_name", conflicts["source_primekg_id"].map(names)
    )
    conflicts.insert(
        3, "disease_name", conflicts["target_primekg_id"].map(names)
    )

    output_paths = {
        name: Path(paths[name])
        for name in [
            "nodes",
            "edges",
            "triples",
            "entity_mapping",
            "relation_mapping",
            "label_conflicts",
            "construction_report",
        ]
    }
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    nodes.to_csv(output_paths["nodes"], index=False)
    edges.to_csv(output_paths["edges"], index=False)
    edges[["source_id", "relation", "target_id"]].to_csv(
        output_paths["triples"], sep="\t", index=False, header=False
    )
    conflicts.to_csv(output_paths["label_conflicts"], index=False)

    entity_to_id = dict(zip(nodes["entity_key"], nodes["entity_id"]))
    output_paths["entity_mapping"].write_text(
        json.dumps(entity_to_id, indent=2, sort_keys=True) + "\n"
    )
    output_paths["relation_mapping"].write_text(
        json.dumps(relation_to_id, indent=2, sort_keys=True) + "\n"
    )

    target = settings["target_relation"]
    target_edges = edges[
        (edges["source_type"] == target["source_type"])
        & (edges["display_relation"] == target["display_relation"])
        & (edges["target_type"] == target["target_type"])
    ]

    report = {
        "raw_rows": raw_rows,
        "retained_directional_rows": retained_rows,
        "canonical_edges": len(edges),
        "nodes": len(nodes),
        "relations": len(relation_to_id),
        "target_indication_edges": len(target_edges),
        "drug_disease_label_conflicts": len(conflicts),
        "node_type_counts": nodes["node_type"].value_counts().to_dict(),
        "relation_counts": edges["relation"].value_counts().to_dict(),
    }
    output_paths["construction_report"].write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("Task KG construction complete")
    print(f"  canonical edges: {len(edges):,}")
    print(f"  nodes: {len(nodes):,}")
    print(f"  relation types: {len(relation_to_id):,}")
    print(f"  indication edges: {len(target_edges):,}")
    print(f"  label conflicts: {len(conflicts):,}")


if __name__ == "__main__":
    main()
