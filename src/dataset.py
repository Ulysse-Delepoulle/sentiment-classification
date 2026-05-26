import re
import torch
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset


def load_rotten_tomatoes():
    ds = load_dataset("rotten_tomatoes")
    return ds["train"], ds["validation"], ds["test"]


def simple_tokenize(text: str) -> list:
    """Lowercase and extract alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(word2vec) -> dict:
    return {word: idx for idx, word in enumerate(word2vec.key_to_index.keys())}


def encode_split(split, vocab: dict, max_len: int):
    encoded = []
    for text in split["text"]:
        tokens = [vocab[w] for w in simple_tokenize(text) if w in vocab]
        tokens = tokens[:max_len]
        tokens += [0] * (max_len - len(tokens))
        encoded.append(tokens)
    texts = torch.tensor(encoded, dtype=torch.long)
    labels = torch.tensor(split["label"], dtype=torch.float32)
    return texts, labels


def get_dataloaders(train_split, val_split, test_split, vocab: dict, config: dict):
    max_len = config["max_len"]
    batch_size = config["batch_size"]

    train_x, train_y = encode_split(train_split, vocab, max_len)
    val_x, val_y = encode_split(val_split, vocab, max_len)
    test_x, test_y = encode_split(test_split, vocab, max_len)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size)

    return train_loader, val_loader, test_loader
