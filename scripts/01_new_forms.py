"""Make a harder test: whole groups of forms that training never sees.

Writes results/forms.json (the form group of every document, and how many of the
benchmark's own "unseen" documents share a form with training) and
data/forms-split.json with train, valid, test (known forms) and new (new forms).
data/forms2-split.json is the same with other large forms kept away, to see how much of a
result depends on the choice of the forms.
"""

import json

import numpy as np

from document_reader.data import load, split
from document_reader.layout import groups

FOLDER = "data/ad-buy-form"
documents = load(FOLDER)
names = list(documents)
form = dict(zip(names, groups(list(documents.values())).tolist(), strict=True))
shared = []
for size in (10, 50, 100, 200):
    for seed in range(3):
        parts = split(FOLDER, "unk", size, seed)
        known = {form[n] for n in parts["train"]}
        shared.append(float(np.mean([form[n] in known for n in parts["test"]])))
sizes = np.bincount(list(form.values()))
print(
    "groups",
    len(sizes),
    "largest",
    sizes[:10],
    "benchmark's unseen with a known form",
    shared,
)

# Every third of the ten largest groups, and all the small ones, are kept away from training.
large = [g for g in range(len(sizes)) if sizes[g] >= 30]
small = {g for g in range(len(sizes)) if sizes[g] < 10}
kept_away = {}
for title, first in (("forms", 2), ("forms2", 1)):
    new = set(large[first::3]) | small
    kept_away[title] = sorted(new)
    rest = [n for n in names if form[n] not in new]
    np.random.default_rng(0).shuffle(rest)
    parts = {
        "train": rest[:200],
        "valid": rest[200:300],
        "test": rest[300:],
        "new": [n for n in names if form[n] in new],
    }
    print(title, {k: len(v) for k, v in parts.items()}, "groups kept away:", sorted(new))
    with open(f"data/{title}-split.json", "w") as file:
        json.dump(parts, file)
with open("results/forms.json", "w") as file:
    result = {"form": form, "kept_away": kept_away["forms"], "benchmark_shared": shared}
    json.dump({**result, "kept_away_second": kept_away["forms2"]}, file)
