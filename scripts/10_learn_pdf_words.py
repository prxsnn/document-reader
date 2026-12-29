"""Teach the reader the words that PDFs contain, besides the scanner's words it already knows.

    python scripts/10_learn_pdf_words.py <model folder> <new model folder> [rounds] [forms2]

Every document is seen twice in a round: with the scanner's words and with the PDF's words.
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from document_reader.data import load, split
from document_reader.learn import examples, loss_of, moved
from document_reader.pdf_labels import on_pdf_words
from document_reader.small import SmallReader, save

old, out = sys.argv[1], Path(sys.argv[2])
rounds = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 3
BATCH, RATE = 8, 5e-5
torch.manual_seed(0)
documents = load("data/ad-buy-form")
kind = "forms2" if "forms2" in sys.argv else "forms"
scanned = [documents[n] for n in split("data/ad-buy-form", kind)["train"]]
printed = [d for d in map(on_pdf_words, scanned) if d]
reader = SmallReader(old)
model, tokenizer = reader.model, reader.tokenizer
cuts = examples(scanned + printed, tokenizer)
print(len(printed), "documents have words in the PDF,", len(cuts), "windows", flush=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
steps, step = rounds * -(-len(cuts) // BATCH), 0
model.train()
for turn in range(rounds):
    order, rng = random.Random(turn).sample(cuts, len(cuts)), np.random.default_rng(turn)
    began, losses = time.time(), []
    for at in range(0, len(order), BATCH):
        for group in optimizer.param_groups:
            group["lr"] = RATE * min((step + 1) / 50, 1 - step / steps)
        part = [(c[0], moved(c[1], rng), *c[2:]) for c in order[at : at + BATCH]]
        loss = loss_of(model, part, tokenizer.mask_token_id, 0.15)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        step += 1
        if step % 50 == 0:
            note = f"step {step} of {steps}, loss {np.mean(losses[-50:]):.4f}"
            print(note, f"{time.time() - began:.0f}s", flush=True)
out.mkdir(parents=True, exist_ok=True)
save(model, tokenizer, out)
about = {"from": old, "rounds": rounds, "windows": len(cuts), "pdf documents": len(printed)}
(out / "about.json").write_text(json.dumps(about))
