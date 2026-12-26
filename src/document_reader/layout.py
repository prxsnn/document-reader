"""Which documents were printed with the same form, and which forms the reader knows.

The benchmark's "unseen template" test is about TV stations. Many stations use the
same billing program, so those documents look almost the same as the training ones.
Here documents are grouped by where the form's own words stand on the first page.
"""

import json
import math
import re
from collections import Counter

import numpy as np


def form_words(page):
    """'invoice@3': a word and the eighth of the page's width where it starts."""
    found = set()
    for word, box in zip(page.words, page.boxes, strict=True):
        word = re.sub(r"[^A-Za-z]", "", word).lower()
        if len(word) > 2:
            found.add(f"{word}@{int(box[0] * 8)}")
    return found


def likeness(documents):
    """How alike the first pages are, from 0 to 1, for every pair."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [" ".join(sorted(form_words(d.pages[0]))) for d in documents]
    # Words in one or two documents are names, not part of a form.
    words = TfidfVectorizer(token_pattern=r"\S+", binary=True, min_df=3, max_df=0.9)
    table = words.fit_transform(texts)
    return (table @ table.T).toarray()


def groups(documents, apart=0.75):
    """A form number for every document, the largest group first."""
    from sklearn.cluster import AgglomerativeClustering

    far = np.clip(1 - likeness(documents), 0, None)
    raw = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=apart,
    ).fit_predict(far)
    names, counts = np.unique(raw, return_counts=True)
    place = {n: i for i, n in enumerate(names[np.argsort(-counts, kind="stable")])}
    return np.array([place[r] for r in raw])


class KnownForms:
    """Remembers the forms of the training documents. Anything else goes to a person.

    A model is often sure of itself on a form it has never seen, so its own sureness
    cannot be the only guard.
    """

    def __init__(self, sets, least=0.0):
        times = Counter(w for words in sets for w in words)
        # A word in one document is a name. A word in nearly all of them says nothing.
        kept = {w: n for w, n in times.items() if 2 <= n <= 0.9 * len(sets)}
        self.weight = {w: math.log((1 + len(sets)) / (1 + n)) + 1 for w, n in kept.items()}
        self.sets = [words & kept.keys() for words in sets]
        self.sizes = [self._size(words) for words in self.sets]
        self.least = least

    def _size(self, words):
        return math.sqrt(sum(self.weight[w] ** 2 for w in words)) or 1.0

    def likeness(self, page):
        """How close the page is to the nearest known form, from 0 to 1."""
        words = form_words(page) & self.weight.keys()
        size = self._size(words)
        return max(
            sum(self.weight[w] ** 2 for w in words & other) / (size * other_size)
            for other, other_size in zip(self.sets, self.sizes, strict=True)
        )

    def knows(self, page):
        return self.likeness(page) >= self.least

    def save(self, path):
        with open(path, "w") as file:
            json.dump({"least": self.least, "forms": [sorted(s) for s in self.sets]}, file)

    @classmethod
    def load(cls, path):
        with open(path) as file:
            saved = json.load(file)
        return cls([set(s) for s in saved["forms"]], saved["least"])
