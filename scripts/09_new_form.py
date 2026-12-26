"""How many corrected documents does the reader need to learn a new form?

    python scripts/09_new_form.py <model name> <how many> [<how many> ...]

Takes the largest form that training never saw. A few of its documents play the part of
those that a person corrected; 50 others are the test. Old documents are mixed in, so that
the known forms are not forgotten.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from document_reader.data import load, split
from document_reader.learn import examples, loss_of
from document_reader.read import read
from document_reader.score import f1
from document_reader.small import SmallReader

name, sizes = sys.argv[1], [int(x) for x in sys.argv[2:]]
STEPS, TOGETHER = 60, 8
documents, names = load("data/ad-buy-form"), split("data/ad-buy-form", "forms")
form = json.loads(Path("results/forms.json").read_text())
largest = form["kept_away"][0]
same_form = [n for n in names["new"] if form["form"][n] == largest]
rng = np.random.default_rng(0)
rng.shuffle(same_form)
test, corrected = same_form[:50], same_form[50:]
known = names["test"][:50]


def scores(reader, which):
    texts = {}
    for n in which:
        found = read(documents[n].pages, reader.scores(documents[n].pages))
        lines = [{k: v.text for k, v in i.values.items()} for i in found.items]
        texts[n] = {k: v.text for k, v in found.header.items()}, lines
    result = f1([documents[n] for n in which], texts)
    return {k: round(result[k], 4) for k in ("header", "line_item", "micro")}


for size in sizes:
    torch.manual_seed(0)
    reader, began = SmallReader(f"models/{name}-forms-200-0"), time.time()
    if size:
        model = reader.model
        model.train()
        new = examples([documents[n] for n in corrected[:size]], reader.tokenizer)
        old = examples([documents[n] for n in names["train"][:60]], reader.tokenizer)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        for step in range(STEPS):
            for group in optimizer.param_groups:
                group["lr"] = 1e-4 * (1 - step / STEPS)
            part = [new[i] for i in rng.integers(0, len(new), TOGETHER // 2)]
            part += [old[i] for i in rng.integers(0, len(old), TOGETHER // 2)]
            loss = loss_of(model, part, reader.tokenizer.mask_token_id)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
    row = {"corrected": size, "seconds": round(time.time() - began)}
    row |= {"new form": scores(reader, test), "known forms": scores(reader, known)}
    print(json.dumps(row), flush=True)
    with open(f"results/new-form-{name}.jsonl", "a") as file:
        print(json.dumps(row), file=file)
