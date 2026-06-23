"""Generate TransE candidates, apply simple rules, and add support paths."""

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import yaml


os.environ.setdefault("PYSTOW_HOME", str(Path(".cache/pystow").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PROTEIN_RELATIONS = {"target", "enzyme", "transporter", "carrier"}


def pair_set(edges, relation):
    rows = edges[edges["display_relation"] == relation]
    return set(
        rows[["source_primekg_id", "target_primekg_id"]].itertuples(
            index=False,
            name=None,
        )
    )


def main():
    start = time.perf_counter()
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    settings = config["logic"]

    model = torch.load(
        Path(paths["transe_model_dir"]) / "trained_model.pkl",
        weights_only=False,
        map_location="cpu",
    )
    model.eval()

    mapping_dir = Path(paths["transe_model_dir"]) / "training_triples"
    entities = pd.read_csv(mapping_dir / "entity_to_id.tsv.gz", sep="\t")
    relations = pd.read_csv(mapping_dir / "relation_to_id.tsv.gz", sep="\t")
    nodes = pd.read_csv(paths["nodes"])
    edges = pd.read_csv(paths["edges"])
    test = pd.read_csv(paths["indication_test"])

    entity_to_id = dict(zip(entities["label"], entities["id"]))
    indication_relation_id = int(
        relations.loc[
            relations["label"] == "drug__indication__disease",
            "id",
        ].iloc[0]
    )
    names = dict(zip(nodes["primekg_id"], nodes["name"]))

    drug_rows = entities[entities["label"].str.startswith("drug:")]
    drug_model_ids = torch.tensor(
        drug_rows["id"].to_numpy(),
        dtype=torch.long,
    )
    drug_primekg_ids = [
        int(label.split(":")[1]) for label in drug_rows["label"]
    ]
    drug_position = {
        primekg_id: position
        for position, primekg_id in enumerate(drug_primekg_ids)
    }

    indications = pair_set(edges, "indication")
    contraindications = pair_set(edges, "contraindication")
    off_label = pair_set(edges, "off-label use")

    drug_proteins = edges[
        edges["display_relation"].isin(PROTEIN_RELATIONS)
    ][
        ["source_primekg_id", "display_relation", "target_primekg_id"]
    ]
    disease_genes = (
        edges[edges["display_relation"] == "associated with"]
        .groupby("target_primekg_id")["source_primekg_id"]
        .apply(set)
        .to_dict()
    )
    proteins_by_drug = {}
    for row in drug_proteins.itertuples(index=False):
        proteins_by_drug.setdefault(row.source_primekg_id, []).append(
            (row.target_primekg_id, row.display_relation)
        )

    candidates = []
    with torch.inference_mode():
        for disease_id in sorted(test["target_primekg_id"].unique()):
            disease_label = f"disease:{disease_id}"
            rt_batch = torch.tensor(
                [[indication_relation_id, entity_to_id[disease_label]]],
                dtype=torch.long,
            )
            scores = model.score_h(
                rt_batch,
                heads=drug_model_ids,
            ).squeeze(0)

            for drug_id, known_disease_id in indications:
                if known_disease_id == disease_id:
                    scores[drug_position[drug_id]] = float("-inf")

            top_scores, top_positions = torch.topk(
                scores,
                k=settings["top_k"],
            )
            for rank, (score, position) in enumerate(
                zip(top_scores.tolist(), top_positions.tolist()),
                start=1,
            ):
                drug_id = drug_primekg_ids[position]
                candidates.append(
                    {
                        "disease_primekg_id": disease_id,
                        "disease_name": names[disease_id],
                        "drug_primekg_id": drug_id,
                        "drug_name": names[drug_id],
                        "model": "TransE",
                        "model_score": score,
                        "model_rank": rank,
                    }
                )

    kept = []
    removed = []
    explanations = []
    generated_at = datetime.now(timezone.utc).isoformat()

    for candidate in candidates:
        pair = (
            candidate["drug_primekg_id"],
            candidate["disease_primekg_id"],
        )
        if pair in contraindications:
            removed.append(
                {
                    **candidate,
                    "rule_outcome": "removed_contraindication",
                }
            )
            continue

        supported_genes = disease_genes.get(
            candidate["disease_primekg_id"],
            set(),
        )
        support_paths = []
        for gene_id, relation in proteins_by_drug.get(
            candidate["drug_primekg_id"],
            [],
        ):
            if gene_id in supported_genes:
                support_paths.append((gene_id, relation))

        support_paths = support_paths[: settings["max_support_paths"]]
        outcome = "kept_off_label" if pair in off_label else "kept"
        kept.append(
            {
                **candidate,
                "off_label_use": pair in off_label,
                "support_path_count": len(support_paths),
                "rule_outcome": outcome,
            }
        )

        for gene_id, relation in support_paths:
            explanations.append(
                {
                    "drug_primekg_id": candidate["drug_primekg_id"],
                    "drug_name": candidate["drug_name"],
                    "disease_primekg_id": candidate["disease_primekg_id"],
                    "disease_name": candidate["disease_name"],
                    "drug_gene_relation": relation,
                    "gene_primekg_id": gene_id,
                    "gene_name": names[gene_id],
                    "gene_disease_relation": "associated with",
                }
            )

    kept_frame = pd.DataFrame(kept)
    removed_frame = pd.DataFrame(removed)
    explanations_frame = pd.DataFrame(explanations)

    evolved = kept_frame[
        [
            "drug_primekg_id",
            "disease_primekg_id",
            "model",
            "model_score",
            "model_rank",
            "rule_outcome",
            "support_path_count",
        ]
    ].copy()
    evolved.insert(2, "relation", "repurposing_candidate_for")
    evolved["generated_at"] = generated_at
    evolved["status"] = "proposed"

    kept_frame.to_csv(paths["final_filtered_rankings"], index=False)
    removed_frame.to_csv(paths["removed_by_logic_filter"], index=False)
    explanations_frame.to_csv(paths["rule_explanations"], index=False)
    evolved.to_csv(paths["evolved_candidate_edges"], index=False)

    runtime = {
        "model": "TransE",
        "diseases": int(test["target_primekg_id"].nunique()),
        "top_k_per_disease": settings["top_k"],
        "candidates_scored_by_rules": len(candidates),
        "candidates_kept": len(kept),
        "contraindications_removed": len(removed),
        "support_paths_written": len(explanations),
        "runtime_seconds": time.perf_counter() - start,
    }
    pd.DataFrame([runtime]).to_csv(paths["logic_runtime"], index=False)

    print("Logic filtering complete")
    print(f"  diseases: {runtime['diseases']}")
    print(f"  candidates kept: {len(kept):,}")
    print(f"  contraindications removed: {len(removed):,}")
    print(f"  support paths written: {len(explanations):,}")


if __name__ == "__main__":
    main()
