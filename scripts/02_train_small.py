"""Train the small reader on a CPU. Continues where it stopped.

python scripts/02_train_small.py <split> <documents> <seed> [epochs] [move]
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from document_reader.data import load, split
from document_reader.learn import examples, loss_of, moved
from document_reader.small import BASE, new_model, save

kind, size, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 12
move = "move" in sys.argv
out = Path(f"models/small{'-move' if move else ''}-{kind}-{size}-{seed}")
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(seed)
documents = load("data/ad-buy-form")
names = split("data/ad-buy-form", kind, size, seed)["train"]
tokenizer = AutoTokenizer.from_pretrained(BASE)
cuts = examples([documents[n] for n in names], tokenizer)
model = new_model()
new = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
optimizer = torch.optim.AdamW(
    [{"params": model.encoder.parameters(), "lr": 1e-4}, {"params": new, "lr": 1e-3}],
    weight_decay=0.01,
)
BATCH = 8
steps = epochs * -(-len(cuts) // BATCH)
schedule = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, [1e-4, 1e-3], total_steps=steps, pct_start=0.1, anneal_strategy="linear"
)
done, saved = 0, out / "training.pt"
if saved.exists():
    state = torch.load(saved, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    done = state["epoch"]

for epoch in range(done, epochs):
    model.train()
    order = list(range(len(cuts)))
    random.Random(1000 * seed + epoch).shuffle(order)
    began, losses, rng = time.time(), [], np.random.default_rng(1000 * seed + epoch)
    for at in range(0, len(order), BATCH):
        part = [cuts[i] for i in order[at : at + BATCH]]
        if move:
            part = [(cut[0], moved(cut[1], rng), *cut[2:]) for cut in part]
        loss = loss_of(model, part, tokenizer.mask_token_id, 0.15 if move else 0.05)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if len(losses) % 50 == 0:
            print(
                f"  step {len(losses)} {np.mean(losses[-50:]):.3f} {time.time() - began:.0f}s",
                flush=True,
            )
    print(
        f"epoch {epoch + 1} loss {np.mean(losses):.4f} {time.time() - began:.0f}s",
        flush=True,
    )
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save({**state, "schedule": schedule.state_dict(), "epoch": epoch + 1}, saved)

save(model, tokenizer, out)
saved.unlink()
about = {
    "split": kind,
    "documents": size,
    "seed": seed,
    "epochs": epochs,
    "windows": len(cuts),
}
(out / "about.json").write_text(json.dumps(about))
