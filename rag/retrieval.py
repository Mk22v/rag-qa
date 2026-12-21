"""Deterministic local baselines. Fit every retriever on exactly the same passages."""

import re
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from .documents import Passage, chunk_text

METHODS = ("tfidf", "char", "lsa", "hybrid")


@dataclass(frozen=True)
class Hit:
    id: str
    passage: Passage
    score: float

    def record(self):
        p = self.passage
        return {
            "id": self.id,
            "text": p.text,
            "score": round(self.score, 5),
            **p.location(p.start, p.end),
        }


def terms(text):
    return {w for w in re.findall(r"(?u)\b\w\w+\b", text.casefold()) if w not in ENGLISH_STOP_WORDS}


class Index:
    def __init__(self, documents, method="tfidf", size=500, overlap=100):
        if method not in METHODS:
            raise ValueError("Unknown retrieval method.")
        self.method = method
        self.chunks = [p for doc in documents for p in chunk_text(doc, size, overlap)]
        if not self.chunks:
            raise ValueError("No readable text. Add a UTF-8 TXT, PDF or DOCX file.")
        texts = [p.text for p in self.chunks]
        self.vocabulary = set().union(*(terms(s) for s in texts))
        if not self.vocabulary:
            raise ValueError("No searchable terms in the documents.")
        self.words = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        if method != "char":
            self.word_matrix = self.words.fit_transform(texts)
        if method in ("char", "hybrid"):
            self.char_matrix = self.chars.fit_transform(texts)
        self.projector = None
        if method in ("lsa", "hybrid") and min(self.word_matrix.shape) > 1:
            # Latent semantic analysis uses only this local corpus, with no model download.
            self.projector = TruncatedSVD(
                n_components=min(128, max(1, min(self.word_matrix.shape) // 2)), random_state=0
            )
            self.dense = normalize(self.projector.fit_transform(self.word_matrix))

    def _scores(self, query):
        if self.method in ("char", "hybrid"):
            char = (self.char_matrix @ self.chars.transform([query]).T).toarray().ravel()
            if self.method == "char":
                return char
        q = self.words.transform([query])
        word = (self.word_matrix @ q.T).toarray().ravel()
        if self.method == "tfidf":
            return word
        semantic = word
        if self.projector is not None:
            semantic = (self.dense @ normalize(self.projector.transform(q)).T).ravel()
        if self.method == "lsa":
            return semantic
        return 0.55 * word + 0.30 * char + 0.15 * semantic

    def search(self, query, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if not query.strip():
            return []
        scores = self._scores(query)
        order = np.argsort(-scores, kind="stable")
        return [
            Hit(f"P{n}", self.chunks[i], float(scores[i]))
            for n, i in enumerate(order[:top_k], 1)
            if scores[i] > 1e-8
        ]
