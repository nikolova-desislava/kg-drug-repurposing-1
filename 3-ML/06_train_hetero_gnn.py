"""Train a simple heterogeneous GraphSAGE model."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch_geometric.nn import HeteroConv, SAGEConv


TARGET_EDGE = ("drug", "indication", "disease")


class HeteroGNN(nn.Module):
    def __init__(self, data, hidden_dim, decoder="dot_product"):
        super().__init__()
        self.decoder_name = decoder
        self.embeddings = nn.ModuleDict(
            {
                node_type: nn.Embedding(data[node_type].num_nodes, hidden_dim)
                for node_type in data.node_types
            }
        )
        self.conv1 = HeteroConv(
            {
                edge_type: SAGEConv((-1, -1), hidden_dim)
                for edge_type in data.edge_types
            },
            aggr="sum",
        )
        if decoder == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
        self.conv2 = HeteroConv(
            {
                edge_type: SAGEConv((-1, -1), hidden_dim)
                for edge_type in data.edge_types
            },
            aggr="sum",
        )

    def encode(self, edge_index_dict):
        x_dict = {
            node_type: embedding.weight
            for node_type, embedding in self.embeddings.items()
        }
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {node_type: x.relu() for node_type, x in x_dict.items()}
        return self.conv2(x_dict, edge_index_dict)

    def decode(self, z_dict, edge_index):
        drug = z_dict["drug"][edge_index[0]]
        disease = z_dict["disease"][edge_index[1]]
        if self.decoder_name == "mlp":
            return self.mlp(torch.cat([drug, disease], dim=1)).squeeze(1)
        return (drug * disease).sum(dim=1)


def known_drug_disease_pairs(data):
    target = data[TARGET_EDGE]
    known = set()

    for split in ("train", "val", "test"):
        edge_index = getattr(target, f"{split}_edge_label_index")
        known.update(map(tuple, edge_index.t().tolist()))

    for relation in ("contraindication", "off_label_use"):
        edge_index = data["drug", relation, "disease"].edge_index
        known.update(map(tuple, edge_index.t().tolist()))

    return known


def sample_negatives(count, data, known, generator):
    negatives = set()
    while len(negatives) < count:
        drug = torch.randint(
            data["drug"].num_nodes,
            (1,),
            generator=generator,
        ).item()
        disease = torch.randint(
            data["disease"].num_nodes,
            (1,),
            generator=generator,
        ).item()
        if (drug, disease) not in known:
            negatives.add((drug, disease))

    return torch.tensor(list(negatives), dtype=torch.long).t()


def link_loss(model, z_dict, positive_edges, negative_edges):
    positive_scores = model.decode(z_dict, positive_edges)
    negative_scores = model.decode(z_dict, negative_edges)
    scores = torch.cat([positive_scores, negative_scores])
    labels = torch.cat(
        [
            torch.ones_like(positive_scores),
            torch.zeros_like(negative_scores),
        ]
    )
    return F.binary_cross_entropy_with_logits(scores, labels)


def train(decoder, model_path, metrics_path):
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    settings = config["gnn"]
    seed = config["project"]["random_seed"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    data = torch.load(paths["heterodata"], weights_only=False)
    target = data[TARGET_EDGE]
    known = known_drug_disease_pairs(data)

    train_negative = sample_negatives(
        target.train_edge_label_index.shape[1],
        data,
        known,
        generator,
    )
    validation_negative = sample_negatives(
        target.val_edge_label_index.shape[1],
        data,
        known,
        generator,
    )

    model = HeteroGNN(data, settings["hidden_dim"], decoder)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=settings["learning_rate"],
    )

    best_loss = float("inf")
    epochs_without_improvement = 0
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        z_dict = model.encode(data.edge_index_dict)
        train_loss = link_loss(
            model,
            z_dict,
            target.train_edge_label_index,
            train_negative,
        )
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            z_dict = model.encode(data.edge_index_dict)
            validation_loss = link_loss(
                model,
                z_dict,
                target.val_edge_label_index,
                validation_negative,
            ).item()

        print(
            f"epoch {epoch:02d} "
            f"train_loss={train_loss.item():.4f} "
            f"val_loss={validation_loss:.4f}"
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden_dim": settings["hidden_dim"],
                    "decoder": decoder,
                    "best_epoch": epoch,
                    "validation_loss": best_loss,
                },
                model_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == settings["patience"]:
                break

    Path(metrics_path).write_text(
        json.dumps(
            {
                "decoder": decoder,
                "best_epoch": torch.load(
                    model_path,
                    weights_only=False,
                )["best_epoch"],
                "best_validation_loss": best_loss,
            },
            indent=2,
        )
        + "\n"
    )
    print("GNN training complete")


def main():
    config = yaml.safe_load(Path("config.yaml").read_text())
    paths = config["paths"]
    train(
        "dot_product",
        paths["gnn_model"],
        paths["gnn_training_metrics"],
    )


if __name__ == "__main__":
    main()
