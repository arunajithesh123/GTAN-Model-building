import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_self_loops

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")


class GTANLayer(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads=4):
        super().__init__()
        self.gat = GATConv(
            in_feats,
            out_feats // num_heads,
            heads=num_heads,
            concat=True,
        )
        self.gate = nn.Linear(out_feats, out_feats)
        self.elu = nn.ELU()

    def forward(self, edge_index, feat):
        h = self.gat(feat, edge_index)
        h = h.view(h.size(0), -1)
        gate = torch.sigmoid(self.gate(h))
        h = gate * h
        h = self.elu(h)
        return h


class GTAN(nn.Module):
    def __init__(self, in_feats=432, hidden=64, dropout=0.3):
        super().__init__()
        self.layer1 = GTANLayer(in_feats, hidden)
        self.layer2 = GTANLayer(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, edge_index, features):
        edge_index = edge_index.to(device)
        features = features.to(device)
        h = self.layer1(edge_index, features)
        h = self.dropout(h)
        h = self.layer2(edge_index, h)
        h = self.dropout(h)
        return self.classifier(h)

    def predict(self, edge_index, features):
        return torch.sigmoid(self.forward(edge_index, features))


if __name__ == "__main__":
    row = torch.randint(0, 10, (20,))
    col = torch.randint(0, 10, (20,))
    edge_index = torch.stack([row, col], dim=0)
    edge_index, _ = add_self_loops(edge_index, num_nodes=10)
    edge_index = edge_index.to(device)
    feat = torch.randn(10, 432).to(device)

    model = GTAN().to(device)
    logits = model(edge_index, feat)
    preds = model.predict(edge_index, feat)

    print(f"Output shape: {logits.shape}")
    print(f"First 5 predictions: {preds[:5].detach().squeeze().tolist()}")
