"""Rank repurposing candidates for one disease."""

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
import torch
import yaml


os.environ.setdefault("PYSTOW_HOME", str(Path(".cache/pystow").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PROTEIN_RELATIONS = {"target", "enzyme", "transporter", "carrier"}


def normalize(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease", required=True)
    parser.add_argument("--disease-id", type=int)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output")
    return parser.parse_args()


def resolve_disease(nodes, query, disease_id):
    diseases = nodes[nodes["node_type"] == "disease"].copy()

    if disease_id is not None:
        match = diseases[diseases["primekg_id"] == disease_id]
        if match.empty:
            raise ValueError(f"Unknown disease ID: {disease_id}")
        return match.iloc[0]

    query_normalized = normalize(query)
    matches = diseases[
        diseases["name"].fillna("").map(normalize) == query_normalized
    ]
    if len(matches) == 1:
        return matches.iloc[0]
    if len(matches) > 1:
        choices = matches[["primekg_id", "name", "source"]].to_string(
            index=False
        )
        raise ValueError(
            "Disease name is ambiguous. Run again with --disease-id:\n"
            + choices
        )

    suggestions = diseases[
        diseases["name"]
        .fillna("")
        .str.contains(re.escape(query), case=False, regex=True)
    ][["primekg_id", "name", "source"]].head(10)
    message = f'No exact disease match for "{query}".'
    if not suggestions.empty:
        message += "\nPossible matches:\n" + suggestions.to_string(index=False)
    raise ValueError(message)


def pair_set(edges, relation):
    rows = edges[edges["display_relation"] == relation]
    return set(
        rows[["source_primekg_id", "target_primekg_id"]].itertuples(
            index=False,
            name=None,
        )
    )


def main():
    args = parse_args()
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    max_paths = config["logic"]["max_support_paths"]

    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    disease = resolve_disease(
        nodes,
        args.disease,
        args.disease_id,
    )
    disease_id = int(disease["primekg_id"])

    model = torch.load(
        Path(paths["transe_model_dir"]) / "trained_model.pkl",
        weights_only=False,
        map_location="cpu",
    )
    model.eval()

    mapping_dir = Path(paths["transe_model_dir"]) / "training_triples"
    entities = pd.read_csv(mapping_dir / "entity_to_id.tsv.gz", sep="\t")
    relations = pd.read_csv(mapping_dir / "relation_to_id.tsv.gz", sep="\t")
    entity_to_id = dict(zip(entities["label"], entities["id"]))
    disease_label = f"disease:{disease_id}"
    if disease_label not in entity_to_id:
        raise ValueError("This disease is not represented in the trained model")

    relation_id = int(
        relations.loc[
            relations["label"] == "drug__indication__disease",
            "id",
        ].iloc[0]
    )
    drug_rows = entities[entities["label"].str.startswith("drug:")]
    drug_model_ids = torch.tensor(
        drug_rows["id"].to_numpy(),
        dtype=torch.long,
    )
    drug_primekg_ids = [
        int(label.split(":")[1]) for label in drug_rows["label"]
    ]

    with torch.inference_mode():
        scores = model.score_h(
            torch.tensor(
                [[relation_id, entity_to_id[disease_label]]],
                dtype=torch.long,
            ),
            heads=drug_model_ids,
        ).squeeze(0)

    indications = pair_set(edges, "indication")
    contraindications = pair_set(edges, "contraindication")
    off_label = pair_set(edges, "off-label use")
    names = dict(zip(nodes["primekg_id"], nodes["name"]))

    disease_genes = set(
        edges.loc[
            (edges["display_relation"] == "associated with")
            & (edges["target_primekg_id"] == disease_id),
            "source_primekg_id",
        ]
    )
    drug_proteins = edges[
        edges["display_relation"].isin(PROTEIN_RELATIONS)
    ].groupby("source_primekg_id")

    results = []
    removed_contraindications = 0
    for position in torch.argsort(scores, descending=True).tolist():
        drug_id = drug_primekg_ids[position]
        pair = (drug_id, disease_id)
        if pair in indications:
            continue
        if pair in contraindications:
            removed_contraindications += 1
            continue

        support_paths = []
        if drug_id in drug_proteins.groups:
            rows = drug_proteins.get_group(drug_id)
            for row in rows.itertuples():
                gene_id = row.target_primekg_id
                if gene_id in disease_genes:
                    support_paths.append(
                        f"{row.display_relation}: {names[gene_id]}"
                    )

        results.append(
            {
                "rank": len(results) + 1,
                "drug_primekg_id": drug_id,
                "drug_name": names[drug_id],
                "model": "TransE",
                "model_score": float(scores[position]),
                "known_indication": False,
                "contraindication": False,
                "off_label_use": pair in off_label,
                "support_paths": "; ".join(
                    support_paths[:max_paths]
                ),
            }
        )
        if len(results) == args.top_k:
            break

    output = Path(args.output or paths["disease_ranking_output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(results)

    report = {
        "disease_primekg_id": disease_id,
        "disease_name": disease["name"],
        "model": "TransE",
        "contraindications_removed_before_top_k": removed_contraindications,
        "candidates": results,
        "warning": "Research candidates only; not clinical recommendations.",
    }
    if output.suffix.lower() == ".json":
        output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        result_frame.insert(0, "disease_name", disease["name"])
        result_frame.insert(0, "disease_primekg_id", disease_id)
        result_frame.to_csv(output, index=False)

    print(f"Disease: {disease['name']} (PrimeKG {disease_id})")
    print(f"Model: TransE")
    print(f"Contraindications removed: {removed_contraindications}")
    print(
        result_frame[
            [
                "rank",
                "drug_name",
                "model_score",
                "off_label_use",
                "support_paths",
            ]
        ].to_string(index=False)
    )
    print(f"Saved: {output}")
    print("Research candidates only; not clinical recommendations.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
