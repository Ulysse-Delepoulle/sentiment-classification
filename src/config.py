CONFIG = {
    "seed": 42,
    "w2v_model": "word2vec-google-news-300",
    "w2v_limit": 500_000,   # top-N words only; keeps RAM under ~700 MB on Colab
    "embedding_dim": 300,
    "max_len": 100,
    "batch_size": 32,
    "hidden_size": 128,
    "num_layers": 1,
    "dropout": 0.3,
    "learning_rate": 1e-3,
    "epochs": 20,
    "patience": 3,
    # CNN-specific
    "num_filters": 128,
    "filter_sizes": [2, 3, 4],
    # DistilBERT (beyond assignment scope)
    "distilbert_model":      "distilbert-base-uncased",
    "distilbert_epochs":     3,
    "distilbert_batch_size": 16,
    "distilbert_max_len":    128,
    "distilbert_lr":         2e-5,
}
