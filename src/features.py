"""
Feature Extraction Module
Supports TF-IDF, Count Vectorizer, and Bigrams for Sentiment Analysis
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
import joblib
import os


class FeatureExtractor:
    """
    Feature extraction using TF-IDF, BoW, or LSA (dimensionality reduction).
    
    Parameters:
        method      : 'tfidf' | 'bow' | 'lsa'
        max_features: Maximum vocabulary size
        ngram_range : Tuple (min_n, max_n) for n-gram extraction
        use_lsa     : Reduce TF-IDF to dense features via SVD
        n_components: Dimensions for LSA
    """

    def __init__(
        self,
        method: str = 'tfidf',
        max_features: int = 50000,
        ngram_range: tuple = (1, 2),
        use_lsa: bool = False,
        n_components: int = 200
    ):
        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_lsa = use_lsa
        self.n_components = n_components
        self.vectorizer = None
        self.svd = None
        self._build_vectorizer()

    def _build_vectorizer(self):
        common_params = dict(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True if self.method == 'tfidf' else False
        )

        if self.method in ('tfidf', 'lsa'):
            self.vectorizer = TfidfVectorizer(**common_params)
        elif self.method == 'bow':
            params = common_params.copy()
            params.pop('sublinear_tf', None)
            self.vectorizer = CountVectorizer(**params)
        else:
            raise ValueError(f"Unknown method: {self.method}. Choose 'tfidf', 'bow', or 'lsa'.")

        if self.use_lsa or self.method == 'lsa':
            self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)

    def fit_transform(self, texts):
        """Fit vectorizer and transform training texts."""
        X = self.vectorizer.fit_transform(texts)
        if self.svd:
            X = self.svd.fit_transform(X)
            print(f"[LSA] Explained variance: {self.svd.explained_variance_ratio_.sum():.3f}")
        return X

    def transform(self, texts):
        """Transform new texts using fitted vectorizer."""
        X = self.vectorizer.transform(texts)
        if self.svd:
            X = self.svd.transform(X)
        return X

    def get_feature_names(self):
        """Return vocabulary feature names (TF-IDF / BoW only)."""
        return self.vectorizer.get_feature_names_out()

    def get_top_features(self, n: int = 20):
        """Return top N features by IDF score (TF-IDF only)."""
        if not hasattr(self.vectorizer, 'idf_'):
            return []
        feature_names = self.get_feature_names()
        idf_scores = self.vectorizer.idf_
        top_idx = np.argsort(idf_scores)[-n:][::-1]
        return [(feature_names[i], round(idf_scores[i], 4)) for i in top_idx]

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.vectorizer, os.path.join(path, 'vectorizer.pkl'))
        if self.svd:
            joblib.dump(self.svd, os.path.join(path, 'svd.pkl'))
        print(f"[FeatureExtractor] Saved to {path}")

    @classmethod
    def load(cls, path: str):
        """Load a saved FeatureExtractor from disk."""
        obj = cls.__new__(cls)
        obj.vectorizer = joblib.load(os.path.join(path, 'vectorizer.pkl'))
        svd_path = os.path.join(path, 'svd.pkl')
        obj.svd = joblib.load(svd_path) if os.path.exists(svd_path) else None
        return obj
