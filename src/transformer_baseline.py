import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class DistilBertSentimentDataset(Dataset):
    def __init__(self, split, tokenizer, max_len):
        self.texts = split["text"]
        self.labels = split["label"]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def get_distilbert_dataloaders(train_split, val_split, test_split, config):
    tokenizer = AutoTokenizer.from_pretrained(config["distilbert_model"])
    max_len = config["distilbert_max_len"]
    batch_size = config["distilbert_batch_size"]

    train_loader = DataLoader(
        DistilBertSentimentDataset(train_split, tokenizer, max_len),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        DistilBertSentimentDataset(val_split, tokenizer, max_len),
        batch_size=batch_size,
    )
    test_loader = DataLoader(
        DistilBertSentimentDataset(test_split, tokenizer, max_len),
        batch_size=batch_size,
    )
    return train_loader, val_loader, test_loader


def train_distilbert(model, train_loader, val_loader, config, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["distilbert_lr"])

    for epoch in range(config["distilbert_epochs"]):
        model.train()
        train_loss, train_preds, train_labels = 0.0, [], []
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            outputs.loss.backward()
            optimizer.step()
            train_loss += outputs.loss.item()
            train_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())
            train_labels.extend(labels.cpu().tolist())

        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
                val_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())
                val_labels.extend(labels.cpu().tolist())

        train_acc = accuracy_score(train_labels, train_preds)
        val_acc = accuracy_score(val_labels, val_preds)
        print(
            f"Epoch {epoch + 1:02d}/{config['distilbert_epochs']}  "
            f"train_loss={train_loss / len(train_loader):.4f}  "
            f"val_loss={val_loss / len(val_loader):.4f}  "
            f"val_acc={val_acc:.4f}"
        )


def evaluate_distilbert(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(batch["labels"].tolist())

    metrics = {
        "accuracy":  accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall":    recall_score(all_labels, all_preds, zero_division=0),
        "f1":        f1_score(all_labels, all_preds, zero_division=0),
    }
    for name, val in metrics.items():
        print(f"  {name:10s}: {val:.4f}")
    return metrics
