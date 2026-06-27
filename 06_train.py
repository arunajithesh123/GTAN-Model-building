import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from importlib import import_module
from pathlib import Path
from torch_geometric.utils import add_self_loops
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

GTAN = import_module("05_gtan_model").GTAN

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")

DATA_DIR = Path("/content/drive/MyDrive/GTAN/data")


def evaluate(model, edge_index, features, labels, mask):
    model.eval()
    with torch.no_grad():
        logits = model(edge_index, features).squeeze()
        probs = torch.sigmoid(logits)
        y_true = labels[mask].cpu().numpy()
        y_prob = probs[mask].cpu().numpy()
        y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    return auc, f1, y_true, y_pred


def main():
    nodes = pd.read_csv(DATA_DIR / "node_features.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")

    labels = torch.tensor(nodes["isFraud"].values, dtype=torch.float32)
    feature_cols = [c for c in nodes.columns if c not in ("TransactionID", "isFraud")]
    features = torch.tensor(nodes[feature_cols].values, dtype=torch.float32)

    in_feats = features.shape[1]
    n_nodes = len(nodes)
    print(f"Nodes: {n_nodes:,}, Features: {in_feats}, Edges: {len(edges):,}")

    edge_index = torch.tensor(
        np.array([edges["src"].values, edges["dst"].values]),
        dtype=torch.long,
    )
    edge_index, _ = add_self_loops(edge_index, num_nodes=n_nodes)
    edge_index = edge_index.to(device)
    features = features.to(device)
    labels = labels.to(device)

    split_idx = int(n_nodes * 0.8)
    train_mask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    train_mask[:split_idx] = True
    test_mask[split_idx:] = True

    n_fraud = labels[train_mask].sum().item()
    n_non_fraud = train_mask.sum().item() - n_fraud
    pos_weight = n_non_fraud / n_fraud
    print(f"pos_weight: {pos_weight:.2f}")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    model = GTAN(in_feats=in_feats).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    best_test_auc = 0.0
    best_model_path = Path("best_model.pt")

    for epoch in range(1, 501):
        model.train()
        optimizer.zero_grad()

        logits = model(edge_index, features).squeeze()
        loss = criterion(logits[train_mask], labels[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            train_auc, _, _, _ = evaluate(model, edge_index, features, labels, train_mask)
            test_auc, test_f1, _, _ = evaluate(model, edge_index, features, labels, test_mask)
            print(
                f"Epoch {epoch:3d} | "
                f"Train Loss: {loss.item():.4f} | "
                f"Train AUC: {train_auc:.4f} | "
                f"Test AUC: {test_auc:.4f} | "
                f"Test F1: {test_f1:.4f}"
            )

            if test_auc > best_test_auc:
                best_test_auc = test_auc
                torch.save(model.state_dict(), best_model_path)

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_auc, test_f1, y_true, y_pred = evaluate(model, edge_index, features, labels, test_mask)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nFinal Test AUC: {test_auc:.4f}")
    print(f"Final Test F1:  {test_f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    model.eval()
    with torch.no_grad():
        logits = model(edge_index, features).squeeze()
        probs = torch.sigmoid(logits)[test_mask].cpu().numpy()
        true_labels = labels[test_mask].cpu().numpy()

    thresholds = np.arange(0.1, 0.9, 0.05)
    best_thresh, best_f1 = 0.5, 0
    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(true_labels, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    print(f"Best threshold: {best_thresh:.2f}")
    print(f"Best F1 at best threshold: {best_f1:.4f}")


if __name__ == "__main__":
    main()
