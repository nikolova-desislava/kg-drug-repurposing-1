"""Train and evaluate a simple TransE baseline with PyKEEN."""

import json
import os
from pathlib import Path

import yaml

# Keep library caches inside writable project/tmp directories.
os.environ.setdefault("PYSTOW_HOME", str(Path(".cache/pystow").resolve()))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    settings = config["kge"]
    seed = config["project"]["random_seed"]

    train = TriplesFactory.from_path(paths["kge_train"])
    valid = TriplesFactory.from_path(
        paths["kge_valid"],
        entity_to_id=train.entity_to_id,
        relation_to_id=train.relation_to_id,
    )
    test = TriplesFactory.from_path(
        paths["kge_test"],
        entity_to_id=train.entity_to_id,
        relation_to_id=train.relation_to_id,
    )

    result = pipeline(
        training=train,
        validation=valid,
        testing=test,
        model="TransE",
        model_kwargs={"embedding_dim": settings["embedding_dim"]},
        optimizer="Adam",
        optimizer_kwargs={"lr": settings["learning_rate"]},
        training_kwargs={
            "num_epochs": settings["epochs"],
            "batch_size": settings["batch_size"],
        },
        negative_sampler_kwargs={
            "num_negs_per_pos": config["negative_sampling"][
                "negatives_per_positive"
            ]
        },
        stopper="early",
        stopper_kwargs={"frequency": 2, "patience": 2},
        evaluation_kwargs={"batch_size": 128},
        random_seed=seed,
        device="cpu",
    )

    model_dir = Path(paths["transe_model_dir"])
    metrics_path = Path(paths["transe_metrics"])
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    result.save_to_directory(model_dir)
    metrics_path.write_text(
        json.dumps(result.metric_results.to_flat_dict(), indent=2) + "\n"
    )

    metrics = result.metric_results
    print("TransE training complete")
    print(f"  MRR: {metrics.get_metric('mrr'):.4f}")
    print(f"  Hits@1: {metrics.get_metric('hits@1'):.4f}")
    print(f"  Hits@3: {metrics.get_metric('hits@3'):.4f}")
    print(f"  Hits@10: {metrics.get_metric('hits@10'):.4f}")


if __name__ == "__main__":
    main()
