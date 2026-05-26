import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            outputs = model(inputs).squeeze(1)
            preds = torch.sigmoid(outputs).round().cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    metrics = {
        "accuracy":  accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall":    recall_score(all_labels, all_preds, zero_division=0),
        "f1":        f1_score(all_labels, all_preds, zero_division=0),
    }
    for name, val in metrics.items():
        print(f"  {name:10s}: {val:.4f}")
    return metrics
