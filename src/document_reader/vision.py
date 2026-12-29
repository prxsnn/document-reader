"""A vision model that looks at the picture of a page and writes its fields."""

import pypdfium2 as pdfium
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessor

from .page_text import PROMPT, reading_of
from .pdf import upright

BASE = "Qwen/Qwen3-VL-2B-Instruct"
PIXELS = 1_300_000  # about 1,270 picture tokens per page
MOST = 1500  # tokens written per page; the longest page needs about 1,250


def pictures(path, pixels=PIXELS):
    """Every page of a PDF as a picture of about the same size."""
    pdf = pdfium.PdfDocument(path)
    try:
        for page in pdf:
            width, height = page.get_size()
            yield upright(page, (pixels / (width * height)) ** 0.5)
    finally:
        pdf.close()


def question(picture, shown=()):
    """The page and what to copy from it. `shown` are other pages with their right answers."""
    talk = []
    for seen, answer in [*shown, (picture, None)]:
        content = [{"type": "image", "image": seen}, {"type": "text", "text": PROMPT}]
        talk.append({"role": "user", "content": content})
        if answer is not None:
            talk.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return talk


def pieces_of(tokenizer, ids, chances):
    """Where each written token sits in the text: (text, [(start, end, chance), ...])."""
    text, pieces = "", []
    for n in range(len(ids)):
        longer = tokenizer.decode(ids[: n + 1], skip_special_tokens=True)
        pieces.append((len(text), len(longer), float(chances[n])))
        text = longer
    return text, pieces


class Chances(LogitsProcessor):
    """Notes how likely each chosen token was. The most likely one is always taken."""

    def __init__(self):
        self.seen = []

    def __call__(self, ids, scores):
        self.seen.append(scores.float().softmax(-1).amax(-1).cpu())
        return scores


class VisionReader:
    def __init__(self, base=BASE, adapter=None, device=None, **options):
        self.processor = AutoProcessor.from_pretrained(adapter or base)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(base, **options)
        if adapter:
            from peft import PeftModel

            # A shared GPU of Hugging Face is only imitated at the start, and reading a file straight
            # onto it fails. So everything is read into normal memory first, and moved below.
            self.model = PeftModel.from_pretrained(self.model, adapter, torch_device="cpu")
        if device:
            self.model.to(device)
        self.model.eval()

    @torch.inference_mode()
    def write(self, pages, most=MOST, shown=()):
        """Read a batch of page pictures. Returns [(text, pieces), ...]."""
        inputs = self.processor.apply_chat_template(
            [question(p, shown) for p in pages],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(self.model.device)
        ends = self.model.generation_config.eos_token_id
        ends = ends if isinstance(ends, list) else [ends]
        notes = Chances()
        out = self.model.generate(
            **inputs, max_new_tokens=most, do_sample=False, logits_processor=[notes]
        )
        new = out[:, inputs["input_ids"].shape[1] :]
        chances = torch.stack(notes.seen, 1).numpy()
        result = []
        for row, chance in zip(new.tolist(), chances, strict=True):
            length = next((n for n, i in enumerate(row) if i in ends), len(row))
            keep = min(length + 1, len(row))  # the end token counts for the last value
            result.append(pieces_of(self.processor.tokenizer, row[:keep], chance[:keep]))
        return result

    def read(self, path, batch=4):
        shots = list(pictures(path))
        written = []
        for at in range(0, len(shots), batch):
            written += self.write(shots[at : at + batch])
        return reading_of(written)
