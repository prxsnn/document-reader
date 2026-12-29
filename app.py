"""The demo page: send an invoice, see what was read and what a person should check."""

import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
import pypdfium2 as pdfium
import torch
from PIL import ImageDraw

from document_reader.approve import decide, sums_agree
from document_reader.engine import Engine, reason
from document_reader.fields import HEADER, ITEM
from document_reader.page_text import reading_of
from document_reader.pdf import upright
from document_reader.small import SmallReader

ROOT = Path(__file__).parent


def _load(folder):
    global _small
    torch.set_num_threads(1)  # a forked process can hang when it shares threads with its parent
    _small = SmallReader(folder)


def _scores(pages):
    return _small.scores(pages)


class OwnProcess:
    """The small reader on the CPU, in a process of its own.

    On a Space, this process has no GPU, and each question with a GPU runs in a copy of it. Reading on
    the CPU makes transformers ask how many GPUs there are. The answer, none, is remembered, and every
    later copy fails with "No CUDA GPUs are available". So the asking happens somewhere else.
    """

    def __init__(self, folder):
        self.folder = folder
        self.start()

    def start(self):
        context = multiprocessing.get_context("fork")
        self.pool = ProcessPoolExecutor(1, context, initializer=_load, initargs=(self.folder,))
        self.pool.submit(int).result()  # starts it now, while this process is small

    def scores(self, pages):
        try:
            return self.pool.submit(_scores, pages).result()
        except BrokenProcessPool:  # such as no memory left
            self.start()
            return self.pool.submit(_scores, pages).result()


class SharedGpu:
    """The small reader on the free shared GPU of a Hugging Face Space, and on the CPU when no GPU is free."""

    def __init__(self, folder, slow):
        import spaces

        self.fast = spaces.GPU(duration=10)(SmallReader(folder, "cuda").scores)
        self.slow = slow.scores

    def scores(self, pages):
        try:
            return self.fast(pages)
        except Exception as error:  # no free minutes left, or the queue is too long
            print("no GPU:", type(error).__name__, flush=True)
            return self.slow(pages)


def vision_reader():
    """The fine-tuned vision model, on the shared GPU of a Hugging Face Space. None elsewhere."""
    folder = ROOT / "models" / "vision"
    if not (os.environ.get("SPACES_ZERO_GPU") and folder.exists()):
        return None
    import spaces

    from document_reader.vision import VisionReader

    reader = VisionReader(adapter=str(folder), dtype=torch.bfloat16, device="cuda")
    reader.read = spaces.GPU(duration=gpu_seconds)(reader.read)
    return reader


class WithExamples:
    """The vision model. Without GPU time, it still has its earlier readings of the made-up examples."""

    def __init__(self, vision, folder):
        self.vision, self.saved = vision, {}
        for path in folder.glob("*.json"):
            self.saved[path.with_suffix(".pdf").read_bytes()] = json.loads(path.read_text())

    def read(self, path):
        try:
            return self.vision.read(path)
        except Exception as error:
            written = self.saved.get(Path(path).read_bytes())
            if written is None:
                raise
            print("saved example:", type(error).__name__, flush=True)
            found = reading_of(written)
            found.readers = (
                f"the vision model, which read this example earlier, because {reason(error)}"
            )
            return found


def gpu_seconds(path):
    """How long to book the GPU. A visitor has few free minutes a day, and a long booking is refused sooner."""
    pdf = pdfium.PdfDocument(path)
    try:
        return min(30 + 30 * ((len(pdf) + 3) // 4), 120)  # four pages are read at the same time
    finally:
        pdf.close()


FOLDER = os.environ.get("MODEL", str(ROOT / "models" / "small"))
APART = OwnProcess(FOLDER) if os.environ.get("SPACES_ZERO_GPU") else None
ENGINE = Engine(FOLDER, vision_reader())
if ENGINE.vision:
    ENGINE.vision = WithExamples(ENGINE.vision, ROOT / "examples")
if APART:
    # The small reader is quick on a CPU, but a free Space must use its GPU for something.
    ENGINE.small = APART if ENGINE.vision else SharedGpu(FOLDER, APART)
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.pdf"))
GREEN, ORANGE, MOST_PAGES = "#1a7f4b", "#c2570c", 10
INTRO = """# Document reader
Send an invoice or contract for TV advertising as a PDF. The reader copies the fields and says which ones a person must check.
It passes a value only when it is sure, when the **form is one it knows**, and when the **lines add up to the total**."""


def named(field):
    return field.replace("_", " ").replace("desc", "description")


def drawn(path, decided):
    """The pages with a box around every value: green passed, orange needs a person."""
    shots, pdf = [], pdfium.PdfDocument(path)
    try:
        for page in list(pdf)[:MOST_PAGES]:
            shots.append(upright(page, 1.6))
    finally:
        pdf.close()
    for _, _, value, _, why in decided:
        if value.box and value.page < len(shots):
            shot = shots[value.page]
            x0, y0, x1, y1 = value.box
            box = (
                x0 * shot.width - 3,
                y0 * shot.height - 3,
                x1 * shot.width + 3,
                y1 * shot.height + 3,
            )
            ImageDraw.Draw(shot).rectangle(box, outline=ORANGE if why else GREEN, width=3)
    return shots


def what_happens(reason, amount_passes):
    """One entry for a whole line, whose amount can pass alone."""
    if not reason:
        return "✅ passes"
    return f"✅ amount, 👤 the rest: {reason}" if amount_passes else f"👤 {reason}"


def look(path):
    if not path:
        return "Choose a PDF first.", [], [], []
    start = time.perf_counter()
    try:
        reading = ENGINE(path)
    except pdfium.PdfiumError:
        return "This file could not be opened as a PDF.", [], [], []
    if not any(v.text for v in reading.header.values()) and not reading.items:
        return "Nothing was found. A scanned page without text needs the vision model.", [], [], []
    decided = decide(reading, ENGINE.limits)
    header = [
        [named(field), value.text or "(none)", f"👤 {why}" if why else "✅ passes", f"{sure:.2f}"]
        for line, field, value, sure, why in decided
        if line is None
    ]
    passed = sum(why == "" for line, *_, why in decided if line is None)
    add_up = {True: "yes", False: "**no**", None: "cannot tell"}[sums_agree(reading)]
    text = (
        f"**{passed} of {len(HEADER)} header fields pass without a person.** "
        f"Known form: {'yes' if reading.known else '**no**'}. Lines add up to the total: {add_up}.\n\n"
        f"Read in {time.perf_counter() - start:.1f} seconds by {reading.readers}."
    )
    reasons = {line: why for line, *_, why in decided if why}
    proved = {line for line, field, *_, why in decided if field == "sub_amount" and not why}
    lines = [
        [
            *(i.values[f].text if f in i.values else "" for f in ITEM),
            what_happens(reasons.get(n), n in proved),
            f"{i.sure:.2f}",
        ]
        for n, i in enumerate(reading.items)
    ]
    return text, drawn(path, decided), header, lines


def page():
    with gr.Blocks(title="Document reader", delete_cache=(600, 1800)) as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                file = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
                button = gr.Button("Read", variant="primary")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, file, label="Made-up examples")
                verdict = gr.Markdown()
                header = gr.Dataframe(
                    headers=["Field", "Value", "What happens", "Sure"],
                    wrap=True,
                    column_widths=["22%", "40%", "25%", "13%"],
                    label="Header",
                    interactive=False,
                )
            with gr.Column(scale=1):
                shots = gr.Gallery(label="Pages", columns=1, height=760, object_fit="contain")
        lines = gr.Dataframe(
            headers=[*map(named, ITEM), "What happens", "Sure"],
            wrap=True,
            label="Lines",
            interactive=False,
        )
        button.click(look, file, [verdict, shots, header, lines])
    return demo


if __name__ == "__main__":
    page().queue(max_size=20).launch(max_file_size="20mb")
