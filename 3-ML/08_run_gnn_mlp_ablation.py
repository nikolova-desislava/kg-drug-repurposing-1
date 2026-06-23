"""Train and evaluate the GNN with an MLP decoder."""

import importlib.util
from pathlib import Path

import yaml


def load_script(filename, name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    paths = yaml.safe_load(Path("config.yaml").read_text())["paths"]
    training = load_script("06_train_hetero_gnn.py", "train_gnn")
    evaluation = load_script("07_evaluate_hetero_gnn.py", "evaluate_gnn")

    training.train(
        "mlp",
        paths["gnn_mlp_model"],
        paths["gnn_mlp_training_metrics"],
    )
    evaluation.evaluate(
        paths["gnn_mlp_model"],
        paths["gnn_mlp_metrics"],
        paths["gnn_mlp_test_ranks"],
    )


if __name__ == "__main__":
    main()
