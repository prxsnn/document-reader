"""Loads the VRDU ad-buy documents: words with positions, and the labelled fields."""

import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fields import KIND


@dataclass
class Page:
    number: int
    words: list  # in rows, from top to bottom and left to right
    boxes: np.ndarray  # x0, y0, x1, y1 between 0 and 1
    rows: np.ndarray  # which row each word is in
    spans: list = field(default_factory=list)  # place of each word in the document's text


@dataclass
class Document:
    name: str
    path: Path
    pages: list
    header: dict  # field -> the texts that count as right
    items: list  # one dict per line item: field -> text
    marks: list = field(default_factory=list)  # (field, item number or None, spans)


def rows_of(boxes):
    """Group words into rows. A word joins a row when its middle is near the row's middle."""
    middle = (boxes[:, 1] + boxes[:, 3]) / 2
    height = max(float(np.median(boxes[:, 3] - boxes[:, 1])), 1e-4) if len(boxes) else 1.0
    row = np.zeros(len(boxes), dtype=int)
    current, start = -1, -1.0
    for i in np.argsort(middle, kind="stable"):
        if current < 0 or middle[i] - start > 0.6 * height:
            current, start = current + 1, middle[i]
        row[i] = current
    return row


def make_page(number, words, boxes, spans=None):
    """Put the words in row order. The scanner's own order often goes column by column."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    rows = rows_of(boxes)
    order = np.lexsort((boxes[:, 0], rows)) if len(words) else []
    return Page(
        number,
        [words[i] for i in order],
        boxes[order] if len(words) else boxes,
        rows[order] if len(words) else rows,
        [spans[i] for i in order] if spans else [],
    )


# 06/02/20, 6/2/2020, 06-02-2020, Jun02/20
DATE = re.compile(
    r"(?<![\d/])(?:\d{1,2}/\d{1,2}/(?:20\d\d|\d\d)|\d{1,2}-\d{1,2}-20\d\d|[A-Z][a-z]{2}\d{1,2}/\d\d)"
    r"(?!\d|/\d)"
)


def whole_dates(tokens, text):
    """Make every printed date one word.

    The scanner cuts '06/02/20-06/08/20' into '06/02/', '20-06' and '/08/20', so no
    group of its words is a date. Returns [(text, box, (start, end)), ...].
    """
    if not tokens:
        return []
    first = min(t["segments"][0][0] for t in tokens)
    last = max(t["segments"][0][1] for t in tokens)
    dates, words, used = list(DATE.finditer(text, first, last)), [], set()
    for token in tokens:
        a, b = token["segments"][0]
        b -= len(token["text"]) - len(token["text"].rstrip())
        inside = [d for d in dates if a < d.end() and b > d.start()]
        cut = [d for d in inside if (d.start(), d.end()) != (a, b)]
        if not cut:
            words.append((token["text"].strip(), token["bbox"][1:], (a, b)))
            continue
        for date in cut:
            if date.span() not in used:
                used.add(date.span())
                words.append((date.group(), _box(tokens, *date.span()), date.span()))
        for piece in re.finditer(r"\S+", _blank(token["text"], a, inside)):
            at = (a + piece.start(), a + piece.end())
            words.append((piece.group(), _box([token], *at), at))
    return words


def _blank(text, start, dates):
    """The token's text with the letters that belong to a date replaced by spaces."""
    return "".join(
        " " if any(d.start() <= start + i < d.end() for d in dates) else c
        for i, c in enumerate(text)
    )


def _box(tokens, start, end):
    """The box around text[start:end], cutting words in proportion to their letters."""
    parts = []
    for token in tokens:
        a, b = token["segments"][0]
        if a < end and b > start:
            x0, y0, x1, y1 = token["bbox"][1:]
            wide = (x1 - x0) / max(b - a, 1)
            parts.append((x0 + wide * max(start - a, 0), y0, x1 - wide * max(b - end, 0), y1))
    x0, y0, x1, y1 = zip(*parts, strict=True)
    return [min(x0), min(y0), max(x1), max(y1)]


def whole_label(text, label, spans):
    """A date label that the scanner cut short, completed from the printed text."""
    if DATE.fullmatch(label.replace(" ", "")):
        return label, spans
    start, end = spans[0][0], spans[-1][1]
    base = max(start - 12, 0)
    near = [(d.start() + base, d.end() + base, d) for d in DATE.finditer(text[base : end + 12])]
    shared = [(min(b, end) - max(a, start), -a, d.group(), (a, b)) for a, b, d in near]
    best = max(shared, default=(0, 0, "", ()))
    return (best[2], [best[3]]) if best[0] > 0 else (label, spans)


def _document(raw, folder, repair):
    text, pages = raw["ocr"]["text"], []
    for number, page in enumerate(raw["ocr"]["pages"]):
        tokens = [t for t in page["tokens"] if t["text"].strip()]
        if repair:
            words = whole_dates(tokens, text)
        else:
            words = [(t["text"].strip(), t["bbox"][1:], tuple(t["segments"][0])) for t in tokens]
        words = list(zip(*words, strict=True)) or [(), (), ()]
        pages.append(make_page(number, *map(list, words)))

    header, items, marks = {}, [], []

    def add(name, item, entity):
        label, spans = " ".join(entity[0].split()), entity[2]
        if repair and KIND[name] == "date":
            label, spans = whole_label(text, label, spans)
        marks.append((name, item, spans))
        return label

    for name, found in raw["annotations"]:
        if isinstance(name, list):
            number = len(items)
            items.append({f: add(f, number, e) for f, e in zip(name, found[0], strict=True)})
        else:
            header[name] = [add(name, None, e) for e in found]
    return Document(raw["filename"], folder / raw["file_path"], pages, header, items, marks)


def load(folder, repair=True):
    """All documents by name. `folder` is VRDU's ad-buy-form folder.

    With `repair`, dates that the scanner cut into pieces are put together again,
    in the words and in the labels. Without it, everything is as published.
    """
    folder = Path(folder) / "main"
    with gzip.open(folder / "dataset.jsonl.gz", "rt") as lines:
        found = (_document(json.loads(line), folder, repair) for line in lines)
        return {d.name: d for d in found}


def split(folder, kind="forms", train=200, seed=0):
    """Names of the documents for training, choosing limits and testing.

    `forms` is our own split (scripts/01_new_forms.py) with a fourth part, `new`: forms that
    training never saw. `forms2` is the same with other forms kept away. `unk`, `kno` and `mixed` are the benchmark's own lists.
    """
    folder = Path(folder)
    if kind in ("forms", "forms2"):
        return json.loads((folder.parent / f"{kind}-split.json").read_text())
    pattern = f"DeepForm-{kind}_template-train_{train}-test_*-valid_100-SD_{seed}.json"
    (path,) = (folder / "few_shot-splits").glob(pattern)
    names = json.loads(path.read_text())
    return {part: names[part] for part in ("train", "valid", "test")}
