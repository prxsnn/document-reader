"""Read validation and test documents with the trained small reader.

python scripts/03_read_small.py <split> <documents> <seed>
"""

import json
import pickle
import sys
import time

from document_reader.data import load, split
from document_reader.read import read
from document_reader.score import f1, item_fields_f1
from document_reader.small import SmallReader

kind, size, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
name = f"small{'-move' if 'move' in sys.argv else ''}-{kind}-{size}-{seed}"
documents = load("data/ad-buy-form")
parts = split("data/ad-buy-form", kind, size, seed)
reader = SmallReader(f"models/{name}")
report = {}
for part in [p for p in parts if p != "train"]:
    names, began, found = parts[part], time.time(), {}
    for n in names:
        found[n] = read(documents[n].pages, reader.scores(documents[n].pages))
    took = time.time() - began
    plain = {
        n: (
            {k: v.text for k, v in r.header.items()},
            [{k: v.text for k, v in i.values.items()} for i in r.items],
        )
        for n, r in found.items()
    }
    wanted = [documents[n] for n in names]
    report[part] = {
        **f1(wanted, plain),
        "inside_lines": item_fields_f1(wanted, plain),
        "seconds_per_page": took / sum(len(d.pages) for d in wanted),
    }
    with open(f"results/{name}-{part}.pkl", "wb") as file:
        pickle.dump(found, file)
with open(f"results/{name}.json", "w") as file:
    json.dump(report, file, indent=1)
print(json.dumps(report, indent=1))
