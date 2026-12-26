"""Fine-tune the vision model with LoRA. Needs a GPU; the free one on Colab is enough.

    python scripts/05_train_vision.py [--base Qwen/Qwen3-VL-2B-Instruct] [--four-bit]

Saves after every round and every 100 steps, and goes on from there after a break.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

from document_reader.data import load, split
from document_reader.page_text import write_page
from document_reader.vision import BASE, pictures, question

parser = argparse.ArgumentParser()
parser.add_argument("--base", default=BASE)
parser.add_argument("--split", default="forms")
parser.add_argument("--documents", type=int, default=200)
parser.add_argument("--out", default="models/vision")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--rate", type=float, default=1e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--together", type=int, default=4, help="pages per step")
parser.add_argument("--four-bit", action="store_true", help="for the 4B model on 16 GB")
parser.add_argument("--stop", type=int, help="stop after this many steps, to try it out")
args = parser.parse_args()

TOGETHER = args.together
out, gpu = Path(args.out), torch.cuda.is_available()
out.mkdir(parents=True, exist_ok=True)
random.seed(0)
torch.manual_seed(0)

processor = AutoProcessor.from_pretrained(args.base)
kind = torch.float16 if gpu else torch.bfloat16
options = {"dtype": kind, "device_map": "cuda" if gpu else "cpu"}
if args.four_bit:
    from transformers import BitsAndBytesConfig

    options["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=kind
    )
model = AutoModelForImageTextToText.from_pretrained(args.base, **options)
state = out / "training.pt"
if state.exists():
    model = PeftModel.from_pretrained(model, out, is_trainable=True)
else:
    # Only the part that writes text is changed. The part that sees stays as it is.
    parts = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(
        model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, target_modules=parts)
    )
weights = [p for p in model.parameters() if p.requires_grad]
for p in weights:
    p.data = p.data.float()  # small updates get lost in half precision
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False
model.train()

documents = load("data/ad-buy-form")
names = split("data/ad-buy-form", args.split, args.documents)["train"]
pages = [(n, k) for n in names for k in range(len(documents[n].pages))]
steps = args.rounds * math.ceil(len(pages) / TOGETHER)
optimizer = torch.optim.AdamW(weights, lr=args.rate, weight_decay=0.0)
warm = max(steps // 20, 1)
schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: min((s + 1) / warm, max(0.05, (steps - s) / max(steps - warm, 1))),
)
scaler = torch.amp.GradScaler(enabled=gpu)
step = 0
if state.exists():
    saved = torch.load(state, weights_only=True)
    optimizer.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["schedule"])
    scaler.load_state_dict(saved["scaler"])
    step = saved["step"]
print(f"{len(pages)} pages, {steps} steps, starting at {step}, {sum(p.numel() for p in weights):,}")


def example(name, number):
    """Input of one page. The labels cover only the answer."""
    picture = list(pictures(documents[name].path))[number]
    answer = write_page(documents[name], documents[name].pages[number])
    reply = [{"role": "assistant", "content": [{"type": "text", "text": answer}]}]
    form = {"tokenize": True, "return_dict": True, "return_tensors": "pt"}
    asked = processor.apply_chat_template(question(picture), add_generation_prompt=True, **form)
    whole = processor.apply_chat_template(question(picture) + reply, **form)
    labels = whole["input_ids"].clone()
    labels[:, : asked["input_ids"].shape[1]] = -100
    return {**whole, "labels": labels}


def save():
    model.save_pretrained(out)
    processor.save_pretrained(out)
    parts = {"optimizer": optimizer, "schedule": schedule, "scaler": scaler}
    torch.save({**{k: v.state_dict() for k, v in parts.items()}, "step": step}, state)


log, began = out / "log.jsonl", time.time()
while step < min(steps, args.stop or steps):
    turn, at = divmod(step, math.ceil(len(pages) / TOGETHER))
    order = random.Random(turn).sample(pages, len(pages))
    total = 0.0
    group = order[at * TOGETHER : (at + 1) * TOGETHER]
    for name, number in group:
        inputs = {k: v.to(model.device) for k, v in example(name, number).items()}
        with torch.autocast(model.device.type, kind):
            loss = model(**inputs).loss / len(group)
        scaler.scale(loss).backward()
        total += loss.item()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    schedule.step()
    step += 1
    with log.open("a") as file:
        print(json.dumps({"step": step, "loss": round(total, 4)}), file=file)
    if step % 10 == 0:
        print(
            f"step {step} of {steps}, loss {total:.4f}, {time.time() - began:.0f}s",
            flush=True,
        )
    if step % 100 == 0:
        save()
save()
about = {k: v for k, v in vars(args).items() if k != "stop"}
(out / "about.json").write_text(json.dumps({**about, "pages": len(pages), "steps": step}, indent=1))
