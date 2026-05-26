# Sentiment Classification with Pretrained Word2Vec

Binary sentiment classification on the [Rotten Tomatoes](https://huggingface.co/datasets/rotten_tomatoes) dataset (8.5k samples, positive/negative labels), using pretrained Word2Vec embeddings (Google News, 300-d). The project explores a progression of architectures from a vanilla RNN baseline through bidirectional recurrent models and a convolutional approach, with OOV handling and embedding fine-tuning as enhancements.

**Course:** SC4002 Natural Language Processing - Nanyang Technological University, exchange semester Fall 2024  
**Type:** Group project

---

## Models

| Model | Embeddings | Notes |
|---|---|---|
| RNN | Frozen | Baseline |
| BiLSTM | Frozen | Bidirectional, gating |
| BiGRU | Frozen | Max-pool over time |
| TextCNN | Frozen | Parallel n-gram filters (Kim 2014) |
| BiGRU | Fine-tuned | Embedding layer unfrozen |
| DistilBERT | Fine-tuned | **Beyond assignment scope** - transformer comparison |

OOV tokens are assigned zero vectors. All hyperparameters live in `src/config.py`.

---

## Setup

```bash
pip install -r requirements.txt
```

The Word2Vec model (~1.6 GB download) is fetched automatically via `gensim` on first run. Only the top 500k words are loaded into RAM (~700 MB) to stay within Colab memory limits.

---

## Usage

Open and run [`notebooks/sentiment_classification.ipynb`](notebooks/sentiment_classification.ipynb) - it covers the full pipeline from data loading through all five models and a results comparison.

The `src/` modules can also be imported independently for experimentation.

---

## Structure

```
├── src/
│   ├── config.py       # Hyperparameters
│   ├── embeddings.py   # Word2Vec loading, OOV handling, embedding matrix
│   ├── dataset.py      # Data loading, tokenisation, DataLoaders
│   ├── models.py       # RNN, BiLSTM, BiGRU, TextCNN
│   ├── train.py        # Training loop with early stopping
│   └── evaluate.py     # Test-set metrics
├── notebooks/
│   └── sentiment_classification.ipynb
└── requirements.txt
```

---

## Credits

Group project - SC4002 Natural Language Processing, Nanyang Technological University (NTU), Singapore, exchange semester Fall 2024.
