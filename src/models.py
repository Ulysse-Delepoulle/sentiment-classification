import torch
import torch.nn as nn


class SentimentRNN(nn.Module):
    """Vanilla RNN with frozen pretrained embeddings."""

    def __init__(self, embedding_matrix: torch.Tensor, hidden_size: int, output_size: int = 1):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True)
        _, embedding_dim = embedding_matrix.shape
        self.rnn = nn.RNN(embedding_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.embedding(x)
        _, hidden = self.rnn(x)
        return self.fc(hidden.squeeze(0))


class SentimentBiLSTM(nn.Module):
    """Bidirectional LSTM with frozen pretrained embeddings."""

    def __init__(self, embedding_matrix: torch.Tensor, hidden_size: int, output_size: int = 1,
                 num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True)
        _, embedding_dim = embedding_matrix.shape
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=num_layers,
                            bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        # Concatenate final forward and backward hidden states
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(self.dropout(hidden))


class SentimentBiGRU(nn.Module):
    """Bidirectional GRU with max-pooling over time and dropout."""

    def __init__(self, embedding_matrix: torch.Tensor, hidden_size: int, output_size: int = 1,
                 num_layers: int = 1, dropout: float = 0.3, freeze: bool = True):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=freeze)
        _, embedding_dim = embedding_matrix.shape
        self.gru = nn.GRU(embedding_dim, hidden_size, num_layers=num_layers,
                          bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.gru(x)
        out, _ = out.max(dim=1)  # max pooling over time steps
        return self.fc(self.dropout(out))


class SentimentCNN(nn.Module):
    """TextCNN with multiple parallel filter sizes (Kim 2014)."""

    def __init__(self, embedding_matrix: torch.Tensor, num_filters: int,
                 filter_sizes: list, output_size: int = 1,
                 dropout: float = 0.3, freeze: bool = True):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=freeze)
        _, embedding_dim = embedding_matrix.shape
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim)) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), output_size)

    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)          # (batch, 1, seq_len, embed_dim)
        pooled = []
        for conv in self.convs:
            c = torch.relu(conv(x)).squeeze(3)       # (batch, num_filters, seq_len - fs + 1)
            c = c.max(dim=2).values                  # (batch, num_filters)
            pooled.append(c)
        x = torch.cat(pooled, dim=1)                 # (batch, num_filters * n_filters)
        return self.fc(self.dropout(x))
