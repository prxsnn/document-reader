"""Read pages with the vision model and keep every word it wrote. Goes on after a break.

    python scripts/06_read_vision.py <name> [--adapter models/vision] [--parts valid test new]

Writes results/pages-<name>.jsonl: document, page, text, and the chance of each token.
"""

import argparse
import json
from pathlib import Path

import torch

from document_reader.data import load, split
from document_reader.vision import BASE, VisionReader, pictures

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--base", default=BASE)
parser.add_argument("--adapter")
parser.add_argument("--split", default="forms")
parser.add_argument("--parts", nargs="+", default=["valid", "test", "new"])
parser.add_argument("--batch", type=int, default=6)
parser.add_argument("--most", type=int, default=1500)
parser.add_argument("--documents", type=int, help="only the first so many of each part")
args = parser.parse_args()

documents, parts = load("data/ad-buy-form"), split("data/ad-buy-form", args.split)
path = Path(f"results/pages-{args.name}.jsonl")
done = set()
if path.exists():
    done = {(r["document"], r["page"]) for r in map(json.loads, path.read_text().splitlines())}
left = [
    (name, page.number, len(page.words))
    for part in args.parts
    for name in parts[part][: args.documents]
    for page in documents[name].pages
    if (name, page.number) not in done
]
left.sort(key=lambda x: x[2])  # pages of the same length together, so that few wait for others
gpu = torch.cuda.is_available()
reader = VisionReader(
    args.base,
    args.adapter,
    dtype=torch.float16 if gpu else torch.bfloat16,
    device_map="cuda" if gpu else "cpu",
)
print(len(done), "pages done,", len(left), "to go", flush=True)
with open(path, "a") as file:
    for at in range(0, len(left), args.batch):
        group = left[at : at + args.batch]
        shots = [list(pictures(documents[n].path))[k] for n, k, _ in group]
        for (name, number, _), (text, pieces) in zip(
            group, reader.write(shots, args.most), strict=True
        ):
            row = {"document": name, "page": number, "text": text}
            row["pieces"] = [[a, b, round(p, 5)] for a, b, p in pieces]
            print(json.dumps(row), file=file, flush=True)
        print(f"{at + len(group)} of {len(left)}", flush=True)
