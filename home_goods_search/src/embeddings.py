"""Text embedder. 'lsa' (TF-IDF + SVD, CPU-fast, no downloads) or 'sbert' (Sentence-BERT)."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SBERT_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, kind: str = "lsa", dim: int = 128, model_name: str = SBERT_DEFAULT):
        self.kind, self.dim, self.model_name = kind, dim, model_name
        self._model = None

    def __getstate__(self):  # never pickle the (large) transformer
        d = self.__dict__.copy()
        d["_model"] = None
        return d

    def fit(self, texts):
        if self.kind == "lsa":
            self.tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=300_000)
            X = self.tfidf.fit_transform(texts)
            n_comp = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42).fit(X)
        return self

    def encode(self, texts, batch_size: int = 256) -> np.ndarray:
        texts = list(texts)
        if self.kind == "sbert":
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            return self._model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                      show_progress_bar=len(texts) > 5000).astype(np.float32)
        Z = self.svd.transform(self.tfidf.transform(texts))
        return normalize(Z).astype(np.float32)
