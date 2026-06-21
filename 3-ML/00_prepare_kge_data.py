"""Create leakage-safe triple files for PyKEEN."""

from pathlib import Path

import pandas as pd
import yaml


def to_triples(edges):
    """Convert an edge table to labeled head-relation-tail triples."""
    triples = pd.DataFrame()
    triples["head"] = (
        edges["source_type"] + ":" + edges["source_primekg_id"].astype(str)
    )
    triples["relation"] = edges["relation"]
    triples["tail"] = (
        edges["target_type"] + ":" + edges["target_primekg_id"].astype(str)
    )
    return triples


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]

    train = pd.read_csv(paths["training_graph_edges"])
    valid = pd.read_csv(paths["indication_valid"])
    test = pd.read_csv(paths["indication_test"])

    train_triples = to_triples(train)
    valid_triples = to_triples(valid)
    test_triples = to_triples(test)

    train_triples.to_csv(
        paths["kge_train"], sep="\t", index=False, header=False
    )
    valid_triples.to_csv(
        paths["kge_valid"], sep="\t", index=False, header=False
    )
    test_triples.to_csv(
        paths["kge_test"], sep="\t", index=False, header=False
    )

    train_set = set(train_triples.itertuples(index=False, name=None))
    valid_set = set(valid_triples.itertuples(index=False, name=None))
    test_set = set(test_triples.itertuples(index=False, name=None))

    assert not train_set & valid_set
    assert not train_set & test_set
    assert not valid_set & test_set

    print("KGE data prepared")
    print(f"  training triples: {len(train_triples):,}")
    print(f"  validation triples: {len(valid_triples):,}")
    print(f"  test triples: {len(test_triples):,}")


if __name__ == "__main__":
    main()
