"""Auto-categorise expense notes with TF-IDF vectors and cosine-similarity nearest neighbours.

Words *and* character trigrams are used, so spelling variants such as "biryani"/"biriyani" or
"careem"/"kareem" still match. Every expense the user labels becomes a new training example,
so the categoriser learns from corrections.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .linalg import cosine_matrix
from .sample import NOTES

KEYWORDS = {
    "Transport": ["careem", "indrive", "uber", "bykea", "rickshaw", "bus", "metro", "taxi", "fuel", "petrol", "cng", "pathao"],
    "Eating out & delivery": ["foodpanda", "biryani", "pizza", "burger", "kfc", "mcdonald", "shawarma", "karahi",
                              "broast", "restaurant", "cafe", "dinner", "lunch", "zinger"],
    "Chai & snacks": ["chai", "tea", "paratha", "samosa", "pakora", "biscuit", "chips", "juice", "coffee", "snack", "dhaba"],
    "Study": ["photocopy", "print", "book", "stationery", "notes", "calculator", "lab", "assignment", "pen", "register"],
    "Mobile & internet": ["easyload", "load", "bundle", "package", "data", "internet", "wifi", "netflix", "recharge"],
    "Shopping": ["shirt", "shoes", "daraz", "jeans", "clothes", "sweater", "toiletries", "shampoo", "bedsheet"],
    "Outings & fun": ["cinema", "movie", "trip", "outing", "bowling", "gaming", "concert", "picnic", "treat"],
    "Health": ["medicine", "pharmacy", "doctor", "panadol", "clinic", "vitamin", "hospital"],
    "Food & mess": ["mess", "grocery", "groceries", "milk", "bread", "eggs", "fruit"],
}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", str(text).lower())
    grams = [f"#{w[i:i + 3]}" for w in words if len(w) >= 3 for i in range(len(w) - 2)]
    return words + grams


class Categoriser:
    def __init__(self, k: int = 5, min_sim: float = 0.15):
        self.k, self.min_sim = k, min_sim
        self.notes: list[str] = []
        self.labels: list[str] = []

    def fit(self, notes, labels):
        pairs = [(str(n), str(c)) for n, c in zip(notes, labels, strict=False) if str(n).strip() and str(c).strip()]
        seed = [(n, c) for c, ns in NOTES.items() for n in ns]          # built-in starter examples
        allp = seed + pairs
        self.notes = [n for n, _ in allp]
        self.labels = [c for _, c in allp]
        docs = [tokens(n) for n in self.notes]
        df = Counter(t for d in docs for t in set(d))
        self.vocab = {t: i for i, t in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)])
        self.M = np.vstack([self._vec(d) for d in docs]) if docs else np.zeros((0, len(self.vocab)))
        return self

    def _vec(self, toks) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, c in Counter(toks).items():
            j = self.vocab.get(t)
            if j is not None:
                v[j] = c
        return v * self.idf

    def predict(self, note: str) -> tuple[str, float, str]:
        """Return ``(category, confidence 0–1, method)`` where method is "similar notes", "keyword" or "default"."""
        text = str(note).lower()
        if not text.strip():
            return "Other", 0.0, "default"
        q = self._vec(tokens(text))
        if q.any() and len(self.M):
            sims = cosine_matrix(q[None, :], self.M)[0]
            top = np.argsort(-sims)[: self.k]
            if sims[top[0]] >= self.min_sim:
                votes: dict[str, float] = {}
                for j in top:
                    votes[self.labels[j]] = votes.get(self.labels[j], 0.0) + max(sims[j], 0.0)
                best = max(votes, key=votes.get)
                conf = votes[best] / max(sum(votes.values()), 1e-9) * min(1.0, sims[top[0]] / 0.5)
                return best, float(round(conf, 2)), "similar notes"
        words = re.findall(r"[a-z]+", text)
        for cat, kws in KEYWORDS.items():
            if any(w.startswith(kw) for w in words for kw in kws):      # whole words, so "steak" is not "tea"
                return cat, 0.6, "keyword"
        return "Other", 0.2, "default"
