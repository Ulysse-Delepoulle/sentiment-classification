import gensim.downloader
import numpy as np
import torch


def load_word2vec(model_name: str = "word2vec-google-news-300", limit: int = 500_000):
    """Download (cached) and load Word2Vec. limit=None loads all 3M vectors (~3.6 GB RAM)."""
    from gensim.models import KeyedVectors
    path = gensim.downloader.load(model_name, return_path=True)
    return KeyedVectors.load_word2vec_format(path, binary=True, limit=limit)


def find_oov_words(tokens: list, word2vec) -> list:
    seen = set()
    oov = []
    for token in tokens:
        if token not in word2vec and token not in seen:
            oov.append(token)
            seen.add(token)
    return oov


def build_embedding_matrix(vocab: dict, word2vec, embedding_dim: int) -> torch.Tensor:
    """Build embedding matrix; OOV words receive zero vectors."""
    matrix = np.zeros((len(vocab), embedding_dim), dtype=np.float32)
    for word, idx in vocab.items():
        if word in word2vec:
            matrix[idx] = word2vec[word]
    return torch.tensor(matrix)
