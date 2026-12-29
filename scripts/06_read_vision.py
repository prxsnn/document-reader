"""Read pages with the vision model and keep every word it wrote. Goes on after a break.

    python scripts/06_read_vision.py <name> [--adapter models/vision] [--parts valid test new]

Writes results/pages-<name>.jsonl: document, page, text, and the chance of each token.
With `--shown 1`, the model first sees a training page with its right answer. That is the fair test
for a model that was not trained: it then knows the format, and what is left is how well it reads.
With `--share 0/2` and `1/2`, two GPUs divide the pages. Each writes its own file.
"""

import argparse
import json
import zlib
from pathlib import Path

import torch

from document_reader.data import load, split
from document_reader.page_text import write_page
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
parser.add_argument("--shown", type=int, default=0, help="training pages shown with their answers")
parser.add_argument("--four-bit", action="store_true", help="for a larger model on 16 GB")
parser.add_argument("--kind", help="float16 or bfloat16")
parser.add_argument("--share", default="0/1")
args = parser.parse_args()

documents, parts = load("data/ad-buy-form"), split("data/ad-buy-form", args.split)
share, shares = map(int, args.share.split("/"))
path = Path(f"results/pages-{args.name}{f'.{share}' if shares > 1 else ''}.jsonl")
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
if shares > 1:  # the same page always goes to the same share, also after a break
    left = [x for x in left if zlib.crc32(f"{x[0]} {x[1]}".encode()) % shares == share]


def example(name):
    """The first page with its right answer, if it shows how nearly every field looks."""
    answer = write_page(documents[name], documents[name].pages[0])
    header, lines = answer.split("\nlines:")
    if header.count(": -") <= 1 and lines.count(" | -") == 0 and 3 <= lines.count("\n") <= 12:
        return next(pictures(documents[name].path)), answer


shown = []
for name in parts["train"] if args.shown else ():
    if len(shown) < args.shown and (found := example(name)):
        shown.append(found)
gpu = torch.cuda.is_available()
kind = getattr(torch, args.kind or ("float16" if gpu else "bfloat16"))
options = {"dtype": kind, "device_map": "cuda" if gpu else "cpu"}
if args.four_bit:
    from transformers import BitsAndBytesConfig

    options["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kind
    )
reader = VisionReader(args.base, args.adapter, **options)
print(len(done), "pages done,", len(left), "to go", flush=True)
with open(path, "a") as file:
    for at in range(0, len(left), args.batch):
        group = left[at : at + args.batch]
        shots = [list(pictures(documents[n].path))[k] for n, k, _ in group]
        for (name, number, _), (text, pieces) in zip(
            group, reader.write(shots, args.most, shown), strict=True
        ):
            row = {"document": name, "page": number, "text": text}
            row["pieces"] = [[a, b, round(p, 5)] for a, b, p in pieces]
            print(json.dumps(row), file=file, flush=True)
        print(f"{at + len(group)} of {len(left)}", flush=True)
