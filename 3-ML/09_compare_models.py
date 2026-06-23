"""Create one table comparing all trained models."""

import json
from pathlib import Path

import pandas as pd
import yaml


def main():
    paths = yaml.safe_load(Path("config.yaml").read_text())["paths"]
    metric_files = [
        ("TransE", paths["transe_drug_metrics"]),
        ("ComplEx", paths["complex_drug_metrics"]),
        ("GNN dot product", paths["gnn_metrics"]),
        ("GNN MLP", paths["gnn_mlp_metrics"]),
    ]

    rows = []
    for model, path in metric_files:
        if not Path(path).exists():
            continue
        metrics = json.loads(Path(path).read_text())
        rows.append(
            {
                "model": model,
                "mrr": metrics["mrr"],
                "hits_at_1": metrics["hits_at_1"],
                "hits_at_3": metrics["hits_at_3"],
                "hits_at_10": metrics["hits_at_10"],
                "median_rank": metrics["median_rank"],
            }
        )

    comparison = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    comparison.to_csv(paths["model_comparison"], index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
