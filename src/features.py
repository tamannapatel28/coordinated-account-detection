"""
Feature extraction: TF-IDF vectors and sentence-transformer embeddings.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(texts_train, texts_val, max_features: int = 10_000, min_df: int = 2):
    """Fit TF-IDF on train, transform both splits."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )
    X_train = vec.fit_transform(texts_train)
    X_val = vec.transform(texts_val)
    return X_train, X_val, vec


ENGLISH_MODEL = "all-MiniLM-L6-v2"
MULTILINGUAL_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def embed_texts(texts, model_name: str = ENGLISH_MODEL, chunk_words: int = 100, batch_size: int = 64):
    """
    Embed a list of (potentially long) texts using a sentence-transformer.
    Splits each text into chunk_words-word chunks, embeds each, then mean-pools.
    Returns (n_texts, embedding_dim) numpy array.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    embeddings = []

    for text in texts:
        words = text.split()
        chunks = [
            " ".join(words[i : i + chunk_words])
            for i in range(0, max(len(words), 1), chunk_words)
        ]
        chunk_embs = model.encode(chunks, batch_size=batch_size, show_progress_bar=False)
        embeddings.append(chunk_embs.mean(axis=0))

    return np.array(embeddings)
